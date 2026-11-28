"""Shared inference helpers used by the CLI, the evaluator and the web app."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from .data import to_tensor
from .faces import FaceCropper
from .metrics import aggregate
from .model import TrustDetector
from .video import face_crops


@dataclass
class VideoResult:
    path: str
    score: float  # probability the video is FAKE
    label: str  # "FAKE", "REAL" or "NO_FACE"
    frames_used: int
    frame_scores: list[float] = field(default_factory=list)


@torch.no_grad()
def score_faces(model: TrustDetector, faces: list[np.ndarray], device: str = "cpu", batch: int = 16) -> list[float]:
    model.eval()
    size = model.encoder.config.image_size
    out: list[float] = []
    for i in range(0, len(faces), batch):
        x = torch.stack([to_tensor(f, size) for f in faces[i : i + batch]]).to(device)
        out += torch.sigmoid(model(x)).float().cpu().tolist()
    return out


def predict_video(
    model: TrustDetector,
    path: str,
    frames: int = 32,
    threshold: float = 0.5,
    aggregation: str = "mean",
    device: str = "cpu",
    cropper: FaceCropper | None = None,
) -> VideoResult:
    cropper = cropper or FaceCropper(size=model.encoder.config.image_size)
    faces = face_crops(path, frames, cropper)
    if not faces:
        return VideoResult(path, float("nan"), "NO_FACE", 0)
    scores = score_faces(model, faces, device)
    video_score = aggregate(scores, aggregation)
    return VideoResult(path, video_score, "FAKE" if video_score >= threshold else "REAL", len(faces), scores)
