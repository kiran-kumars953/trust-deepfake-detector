"""Face detection and cropping.

Uses OpenCV's bundled Haar cascade so the project runs anywhere without extra
model downloads. Crops are square, padded by a margin, and always clamped to
the frame, so faces near the border never produce empty or wrapped crops.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Box:
    x: int
    y: int
    w: int
    h: int

    @property
    def area(self) -> int:
        return self.w * self.h


def square_crop_box(box: Box, frame_w: int, frame_h: int, margin: float = 0.3) -> Box:
    """Expand a face box to a square with `margin` padding, clamped to the frame."""
    cx, cy = box.x + box.w / 2, box.y + box.h / 2
    side = max(box.w, box.h) * (1 + 2 * margin)
    side = min(side, frame_w, frame_h)
    x0 = int(round(cx - side / 2))
    y0 = int(round(cy - side / 2))
    x0 = max(0, min(x0, frame_w - int(side)))
    y0 = max(0, min(y0, frame_h - int(side)))
    s = int(side)
    return Box(x0, y0, s, s)


class FaceCropper:
    """Finds the largest face in a frame and returns a fixed-size RGB crop."""

    def __init__(self, size: int = 224, margin: float = 0.3, min_face: int = 40):
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self._detector = cv2.CascadeClassifier(cascade_path)
        if self._detector.empty():
            raise RuntimeError(f"Could not load face detector from {cascade_path}")
        self.size = size
        self.margin = margin
        self.min_face = min_face

    def detect(self, frame_bgr: np.ndarray) -> Box | None:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        faces = self._detector.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(self.min_face, self.min_face)
        )
        if len(faces) == 0:
            return None
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        return Box(int(x), int(y), int(w), int(h))

    def crop(self, frame_bgr: np.ndarray, box: Box | None = None) -> np.ndarray | None:
        """Return an RGB face crop of shape (size, size, 3), or None if no face."""
        box = box or self.detect(frame_bgr)
        if box is None:
            return None
        h, w = frame_bgr.shape[:2]
        sq = square_crop_box(box, w, h, self.margin)
        face = frame_bgr[sq.y : sq.y + sq.h, sq.x : sq.x + sq.w]
        if face.size == 0:
            return None
        face = cv2.resize(face, (self.size, self.size), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
