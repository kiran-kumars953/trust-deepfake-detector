import json

import torch

from trust import predict
from trust.faces import Box, FaceCropper
from trust.inference import predict_video
from trust.model import load_checkpoint, save_checkpoint


def test_only_layernorm_and_head_are_trainable(tiny_model):
    trainable = {n for n, p in tiny_model.named_parameters() if p.requires_grad}
    assert trainable, "something must be trainable"
    for name in trainable:
        assert name.startswith("head.") or "norm" in name or "layrnorm" in name, name
    assert any("pre_layrnorm" in n for n in trainable)
    assert tiny_model.trainable_fraction() < 0.2


def test_forward_shape_and_gradients(tiny_model):
    x = torch.randn(3, 3, 32, 32)
    logits = tiny_model(x)
    assert logits.shape == (3,)
    logits.sum().backward()
    frozen = next(p for n, p in tiny_model.named_parameters() if n.endswith("layers.0.self_attn.q_proj.weight"))
    assert frozen.grad is None


def test_checkpoint_roundtrip(tiny_model, tmp_path):
    path = tmp_path / "m.pt"
    save_checkpoint(tiny_model, str(path), {"note": "test"})
    loaded, extra = load_checkpoint(str(path))
    x = torch.randn(2, 3, 32, 32)
    assert torch.allclose(tiny_model(x), loaded(x), atol=1e-6)
    assert extra == {"note": "test"}


class FixedBoxCropper(FaceCropper):
    def detect(self, frame_bgr):
        return Box(50, 30, 60, 60)


def test_predict_video_end_to_end(tiny_model, synthetic_video):
    r = predict_video(tiny_model, str(synthetic_video), frames=6, cropper=FixedBoxCropper(size=32))
    assert r.frames_used == 6 and len(r.frame_scores) == 6
    assert 0.0 <= r.score <= 1.0 and r.label in {"FAKE", "REAL"}


def test_predict_video_without_faces(tiny_model, synthetic_video):
    r = predict_video(tiny_model, str(synthetic_video), frames=4, cropper=FaceCropper(size=32))
    assert r.label == "NO_FACE" and r.frames_used == 0


def test_predict_cli(tiny_model, synthetic_video, tmp_path, capsys, monkeypatch):
    path = tmp_path / "m.pt"
    save_checkpoint(tiny_model, str(path))
    monkeypatch.setattr(predict, "FaceCropper", FixedBoxCropper)
    predict.main(["--model", str(path), "--frames", "4", str(synthetic_video)])
    out = json.loads(capsys.readouterr().out)
    assert out[0]["prediction"] in {"FAKE", "REAL"} and out[0]["frames_used"] == 4
