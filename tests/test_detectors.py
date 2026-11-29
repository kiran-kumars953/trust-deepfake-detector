import hashlib

import numpy as np
import pytest

from trust import faces
from trust.faces import Box, FaceCropper


def test_detector_name_from_env(monkeypatch, tmp_path):
    monkeypatch.setenv("TRUST_YUNET_MODEL", str(tmp_path / "missing.onnx"))
    monkeypatch.setenv("TRUST_FACE_DETECTOR", "auto")
    assert faces.detector_name() == "haar"          # auto falls back when the model is absent
    monkeypatch.setenv("TRUST_FACE_DETECTOR", "haar")
    assert faces.detector_name() == "haar"
    monkeypatch.setenv("TRUST_FACE_DETECTOR", "nope")
    with pytest.raises(ValueError):
        faces.detector_name()


def test_yunet_box_is_mapped_back_to_full_resolution(monkeypatch):
    monkeypatch.setenv("TRUST_FACE_DETECTOR", "haar")
    cropper = FaceCropper(size=64, detect_width=640)

    class FakeYuNet:
        def setInputSize(self, size):
            assert size == (640, 360)               # 1920x1080 downscaled 3x
        def detect(self, img):
            return 1, np.array([[10, 10, 20, 20, *[0] * 10, 0.9], [100, 50, 60, 60, *[0] * 10, 0.95]], np.float32)

    cropper._yunet = FakeYuNet()
    assert cropper.detect(np.zeros((1080, 1920, 3), np.uint8)) == Box(300, 150, 180, 180)  # largest face wins


def test_yunet_miss_falls_back_to_haar(monkeypatch):
    monkeypatch.setenv("TRUST_FACE_DETECTOR", "haar")
    cropper = FaceCropper(size=64)

    class NoFaces:
        def setInputSize(self, size):
            pass
        def detect(self, img):
            return 1, None

    cropper._yunet = NoFaces()
    monkeypatch.setattr(cropper, "_detect_haar", lambda frame: Box(1, 2, 3, 4))
    assert cropper.detect(np.zeros((120, 160, 3), np.uint8)) == Box(1, 2, 3, 4)


def test_download_rejects_wrong_checksum(monkeypatch, tmp_path):
    class Resp:
        def read(self):
            return b"not the model"
    monkeypatch.setattr(faces.urllib.request, "urlopen", lambda url, timeout: Resp())
    with pytest.raises(RuntimeError, match="checksum"):
        faces.download_yunet(tmp_path / "m.onnx")
    assert not (tmp_path / "m.onnx").exists()


def test_download_accepts_pinned_checksum(monkeypatch, tmp_path):
    payload = b"model-bytes"
    monkeypatch.setattr(faces, "YUNET_SHA256", hashlib.sha256(payload).hexdigest())

    class Resp:
        def read(self):
            return payload
    monkeypatch.setattr(faces.urllib.request, "urlopen", lambda url, timeout: Resp())
    assert faces.download_yunet(tmp_path / "m.onnx").read_bytes() == payload


def test_use_detector_auto_falls_back_offline(monkeypatch, tmp_path):
    monkeypatch.setenv("TRUST_FACE_DETECTOR", "auto")
    monkeypatch.setenv("TRUST_YUNET_MODEL", str(tmp_path / "m.onnx"))
    def offline(url, timeout):
        raise OSError("no network")
    monkeypatch.setattr(faces.urllib.request, "urlopen", offline)
    assert faces.use_detector("auto") == "haar"
    with pytest.raises(OSError):
        faces.use_detector("yunet")
