"""Self-blended augmentation.

Creates a synthetic "fake" from a single real face: a lightly altered copy of the
face (colour, sharpness, scale and position jitter) is blended back onto the
original through a soft, randomly deformed mask. The result carries the blending
boundaries and colour mismatches that face-swap deepfakes leave behind, so the
detector learns those artifacts instead of the quirks of one fake generator.
"""
from __future__ import annotations

import cv2
import numpy as np


def _random_mask(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    """Soft elliptical mask roughly covering the inner face, in [0, 1]."""
    mask = np.zeros((h, w), np.float32)
    center = (int(w * rng.uniform(0.45, 0.55)), int(h * rng.uniform(0.48, 0.58)))
    axes = (int(w * rng.uniform(0.22, 0.32)), int(h * rng.uniform(0.28, 0.40)))
    cv2.ellipse(mask, center, axes, float(rng.uniform(-15, 15)), 0, 360, 1.0, -1)
    # deform the boundary so it is not a perfect ellipse
    k = int(max(3, (min(h, w) // 12) | 1))
    mask = cv2.dilate(mask, np.ones((k, k), np.uint8)) if rng.random() < 0.5 else cv2.erode(
        mask, np.ones((k, k), np.uint8)
    )
    blur = int(max(3, (min(h, w) // int(rng.uniform(6, 14))) | 1))
    mask = cv2.GaussianBlur(mask, (blur, blur), 0)
    return np.clip(mask, 0.0, 1.0)


def _alter(face: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Slightly change colour, sharpness, scale and position of a face."""
    img = face.astype(np.float32)
    img = img * rng.uniform(0.9, 1.1, size=(1, 1, 3)) + rng.uniform(-12, 12, size=(1, 1, 3))
    if rng.random() < 0.5:
        img = cv2.GaussianBlur(img, (3, 3), 0)
    else:
        blurred = cv2.GaussianBlur(img, (0, 0), 1.0)
        img = cv2.addWeighted(img, 1.5, blurred, -0.5, 0)
    h, w = img.shape[:2]
    scale = rng.uniform(0.95, 1.05)
    dx, dy = rng.uniform(-0.03, 0.03) * w, rng.uniform(-0.03, 0.03) * h
    m = np.float32([[scale, 0, dx + (1 - scale) * w / 2], [0, scale, dy + (1 - scale) * h / 2]])
    img = cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_REFLECT)
    return np.clip(img, 0, 255)


def self_blend(face_rgb: np.ndarray, rng: np.random.Generator | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return (fake_rgb_uint8, mask) made by blending an altered copy of `face_rgb` onto itself."""
    rng = rng or np.random.default_rng()
    h, w = face_rgb.shape[:2]
    source = _alter(face_rgb, rng)
    mask = _random_mask(h, w, rng) * rng.choice([0.25, 0.5, 0.75, 1.0])
    out = source * mask[..., None] + face_rgb.astype(np.float32) * (1 - mask[..., None])
    return np.clip(out, 0, 255).astype(np.uint8), mask
