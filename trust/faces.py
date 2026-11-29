"""Face detection and cropping.

Two detectors:
- "yunet": OpenCV's YuNet CNN face detector (MIT licence, opencv_zoo). More robust to pose, lighting and small faces.
  The 230 KB ONNX model is downloaded once and verified against a pinned SHA-256.
- "haar": OpenCV's bundled Haar cascade, which needs no download.

"auto" (the default) uses YuNet when its model file is present and falls back to Haar per frame when YuNet finds
nothing. The choice can be set with the TRUST_FACE_DETECTOR environment variable, so worker processes inherit it.
Crops are square, padded by a margin, and always clamped to the frame.
"""
from __future__ import annotations

import hashlib
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

YUNET_URL = ("https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
             "face_detection_yunet/face_detection_yunet_2023mar.onnx")
YUNET_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
DEFAULT_YUNET_PATH = Path.home() / ".cache" / "trust" / "face_detection_yunet_2023mar.onnx"


def yunet_path() -> Path:
    return Path(os.environ.get("TRUST_YUNET_MODEL", DEFAULT_YUNET_PATH))


def download_yunet(dest: str | Path | None = None) -> Path:
    """Download the YuNet model once and verify its SHA-256 (raises on mismatch)."""
    dest = Path(dest) if dest else yunet_path()
    if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() == YUNET_SHA256:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    data = urllib.request.urlopen(YUNET_URL, timeout=60).read()
    digest = hashlib.sha256(data).hexdigest()
    if digest != YUNET_SHA256:
        raise RuntimeError(f"YuNet model checksum mismatch: {digest}")
    dest.write_bytes(data)
    return dest


def use_detector(name: str) -> str:
    """Select the detector for this process and its workers ("auto", "yunet" or "haar"); fetch YuNet if needed."""
    name = name.lower()
    if name in {"auto", "yunet"}:
        try:
            download_yunet()
        except Exception as exc:  # no network: auto falls back to Haar, an explicit yunet request fails loudly
            if name == "yunet":
                raise
            print(f"YuNet unavailable ({exc}); using the Haar cascade")
    os.environ["TRUST_FACE_DETECTOR"] = name
    resolved = detector_name()
    os.environ["TRUST_FACE_DETECTOR"] = resolved
    return resolved


def detector_name() -> str:
    """Resolved detector for this process: 'yunet' or 'haar'."""
    choice = os.environ.get("TRUST_FACE_DETECTOR", "auto").lower()
    if choice == "auto":
        return "yunet" if yunet_path().exists() else "haar"
    if choice not in {"yunet", "haar"}:
        raise ValueError(f"unknown face detector: {choice}")
    return choice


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

    def __init__(self, size: int = 224, margin: float = 0.3, min_face: int = 40, detect_width: int = 640,
                 detector: str | None = None, score_threshold: float = 0.6):
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self._detector = cv2.CascadeClassifier(cascade_path)
        if self._detector.empty():
            raise RuntimeError(f"Could not load face detector from {cascade_path}")
        self.detector = detector or detector_name()
        self._yunet = None
        if self.detector == "yunet":
            path = yunet_path()
            if not path.exists():
                raise FileNotFoundError(f"YuNet model not found at {path}; call trust.faces.download_yunet()")
            self._yunet = cv2.FaceDetectorYN.create(str(path), "", (320, 320), score_threshold, 0.3, 5000)
        self.size = size
        self.margin = margin
        self.min_face = min_face
        self.detect_width = detect_width  # detection runs on a downscaled copy; cropping uses full resolution

    def detect(self, frame_bgr: np.ndarray) -> Box | None:
        if self._yunet is not None:
            box = self._detect_yunet(frame_bgr)
            if box is not None:
                return box
        return self._detect_haar(frame_bgr)

    def _detect_yunet(self, frame_bgr: np.ndarray) -> Box | None:
        scale = 1.0
        img = frame_bgr
        if self.detect_width and img.shape[1] > self.detect_width:
            scale = img.shape[1] / self.detect_width
            img = cv2.resize(img, (self.detect_width, int(round(img.shape[0] / scale))), interpolation=cv2.INTER_AREA)
        self._yunet.setInputSize((img.shape[1], img.shape[0]))
        _, faces = self._yunet.detect(img)
        if faces is None or len(faces) == 0:
            return None
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])[:4]
        if w * scale < self.min_face or h * scale < self.min_face:
            return None
        return Box(int(max(0, x) * scale), int(max(0, y) * scale), int(w * scale), int(h * scale))

    def _detect_haar(self, frame_bgr: np.ndarray) -> Box | None:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        scale = 1.0
        if self.detect_width and gray.shape[1] > self.detect_width:
            scale = gray.shape[1] / self.detect_width
            gray = cv2.resize(gray, (self.detect_width, int(round(gray.shape[0] / scale))), interpolation=cv2.INTER_AREA)
        min_side = max(20, int(self.min_face / scale))
        faces = self._detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(min_side, min_side))
        if len(faces) == 0:
            return None
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        return Box(int(x * scale), int(y * scale), int(w * scale), int(h * scale))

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
