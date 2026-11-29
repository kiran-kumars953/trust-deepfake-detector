"""Datasets: face crops extracted from labelled videos.

Input is a CSV with columns `path,label` (label: 0 = real, 1 = fake) and an
optional `split` column (train / val / test). Face crops are extracted once and
cached as PNG files, so training epochs only read small images.
"""
from __future__ import annotations

import csv
import hashlib
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .faces import FaceCropper, detector_name
from .model import CLIP_MEAN, CLIP_STD
from .sbi import self_blend
from .video import face_crops


@dataclass
class VideoItem:
    path: str
    label: int
    split: str = "train"


def read_manifest(csv_path: str | Path, split: str | None = None) -> list[VideoItem]:
    items = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            item = VideoItem(row["path"], int(row["label"]), row.get("split") or "train")
            if split is None or item.split == split:
                items.append(item)
    return items


def _cache_one(job: tuple[str, str, int, int]) -> None:
    video, vdir, frames, size = job
    vdir = Path(vdir)
    if vdir.exists() and any(vdir.glob("*.png")):
        return
    vdir.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    for i, face in enumerate(face_crops(video, frames, FaceCropper(size=size))):
        cv2.imwrite(str(vdir / f"{i:03d}.png"), cv2.cvtColor(face, cv2.COLOR_RGB2BGR))


def cache_faces(items: list[VideoItem], cache_dir: str | Path, frames: int, size: int = 224,
                workers: int = 1) -> list[tuple[Path, int, str]]:
    """Extract face crops for every video once (in parallel when workers > 1); return (png, label, video) rows."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    det = detector_name()
    dirs = [cache_dir / hashlib.sha1(f"{it.path}|{frames}|{size}|{det}".encode()).hexdigest()[:16] for it in items]
    jobs = [(str(it.path), str(d), frames, size) for it, d in zip(items, dirs, strict=True)]
    t0, step = time.time(), max(1, len(jobs) // 10)
    if workers > 1:
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            for i, _ in enumerate(pool.map(_cache_one, jobs), 1):
                if i % step == 0 or i == len(jobs):
                    print(f"  faces: {i}/{len(jobs)} videos ({time.time() - t0:.0f}s)", flush=True)
    else:
        for i, job in enumerate(jobs, 1):
            _cache_one(job)
            if len(jobs) >= 10 and (i % step == 0 or i == len(jobs)):
                print(f"  faces: {i}/{len(jobs)} videos ({time.time() - t0:.0f}s)", flush=True)
    rows = []
    for it, d in zip(items, dirs, strict=True):
        rows += [(p, it.label, it.path) for p in sorted(d.glob("*.png"))]
    return rows


def to_tensor(face_rgb: np.ndarray, size: int = 224) -> torch.Tensor:
    if face_rgb.shape[0] != size or face_rgb.shape[1] != size:
        face_rgb = cv2.resize(face_rgb, (size, size), interpolation=cv2.INTER_AREA)
    x = torch.from_numpy(face_rgb).float().div(255).permute(2, 0, 1)
    mean = torch.tensor(CLIP_MEAN).view(3, 1, 1)
    std = torch.tensor(CLIP_STD).view(3, 1, 1)
    return (x - mean) / std


def _augment(face: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    if rng.random() < 0.5:
        face = face[:, ::-1].copy()
    if rng.random() < 0.3:  # JPEG re-compression, as on social media uploads
        q = int(rng.integers(40, 95))
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(face, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])
        if ok:
            face = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return face


class FaceDataset(Dataset):
    """Face crops with labels. In training, real faces can also be turned into
    self-blended fakes (`sbi_prob`), which adds hard synthetic negatives."""

    def __init__(self, rows, size: int = 224, train: bool = False, sbi_prob: float = 0.0, seed: int = 0):
        self.rows = rows
        self.size = size
        self.train = train
        self.sbi_prob = sbi_prob
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx):
        path, label, video = self.rows[idx]
        face = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        if self.train:
            if label == 0 and self.rng.random() < self.sbi_prob:
                face, _ = self_blend(face, self.rng)
                label = 1
            face = _augment(face, self.rng)
        return to_tensor(face, self.size), torch.tensor(float(label)), str(video)
