"""Video frame sampling."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .faces import FaceCropper


def sample_indices(total: int, n: int) -> list[int]:
    """Evenly spaced frame indices covering the whole video."""
    if total <= 0 or n <= 0:
        return []
    if total <= n:
        return list(range(total))
    return [int(round(i)) for i in np.linspace(0, total - 1, n)]


def read_frames(path: str | Path, n: int) -> list[np.ndarray]:
    """Read `n` evenly spaced BGR frames from a video file."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {path}")
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frames: list[np.ndarray] = []
        if total > 0:
            for idx in sample_indices(total, n):
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, frame = cap.read()
                if ok:
                    frames.append(frame)
        if not frames:  # some containers report no frame count: fall back to a full read
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            allf = []
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                allf.append(frame)
            frames = [allf[i] for i in sample_indices(len(allf), n)]
        return frames
    finally:
        cap.release()


def face_crops(path: str | Path, n: int, cropper: FaceCropper) -> list[np.ndarray]:
    """Evenly sampled RGB face crops from a video (frames without a face are skipped)."""
    crops = []
    for frame in read_frames(path, n):
        face = cropper.crop(frame)
        if face is not None:
            crops.append(face)
    return crops
