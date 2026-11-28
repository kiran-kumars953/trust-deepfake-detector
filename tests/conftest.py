import cv2
import numpy as np
import pytest
from transformers import CLIPVisionConfig

from trust.model import TrustDetector


@pytest.fixture
def tiny_model():
    cfg = CLIPVisionConfig(image_size=32, patch_size=8, hidden_size=32, intermediate_size=64,
                           num_hidden_layers=2, num_attention_heads=2)
    return TrustDetector.from_config(cfg).eval()


@pytest.fixture
def synthetic_video(tmp_path):
    """A 40-frame 160x120 video whose frames get brighter over time."""
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (160, 120))
    assert writer.isOpened()
    for i in range(40):
        frame = np.full((120, 160, 3), i * 5, np.uint8)
        cv2.rectangle(frame, (50, 30), (110, 90), (200, 180, 160), -1)
        writer.write(frame)
    writer.release()
    return path
