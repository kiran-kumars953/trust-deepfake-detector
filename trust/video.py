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
    """Read `n` evenly spaced BGR frames from a video file.

    Frames are read sequentially with grab()/retrieve(): seeking in long-GOP H.264 decodes from the
    previous keyframe on every seek, which is several times slower than one sequential pass.
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {path}")
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:  # some containers report no frame count: decode everything, then sample
            allf = []
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                allf.append(frame)
            return [allf[i] for i in sample_indices(len(allf), n)]
        wanted = set(sample_indices(total, n))
        last = max(wanted)
        frames: list[np.ndarray] = []
        for idx in range(last + 1):
            if not cap.grab():
                break
            if idx in wanted:
                ok, frame = cap.retrieve()
                if ok:
                    frames.append(frame)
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
