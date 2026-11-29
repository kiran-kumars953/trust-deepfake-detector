"""manifest -> train -> evaluate on tiny synthetic videos with a tiny random encoder."""
import json

import cv2
import numpy as np
from transformers import CLIPVisionConfig

from trust import data, evaluate, manifest, train
from trust.faces import Box, FaceCropper
from trust.metrics import best_threshold
from trust.model import TrustDetector, load_checkpoint


class FixedBoxCropper(FaceCropper):
    def detect(self, frame_bgr):
        return Box(40, 20, 80, 80)


def _video(path, seed):
    rng = np.random.default_rng(seed)
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (160, 120))
    for _ in range(12):
        w.write(rng.integers(0, 255, (120, 160, 3), dtype=np.uint8))
    w.release()


def test_best_threshold_separates_classes():
    assert best_threshold([0, 0, 1, 1], [0.1, 0.3, 0.6, 0.9]) == 0.6
    assert best_threshold([1, 1], [0.2, 0.4]) == 0.5


def test_train_then_evaluate(tmp_path, monkeypatch):
    root = tmp_path / "data"
    for label in ("real", "fake"):
        (root / label).mkdir(parents=True)
        for i in range(4):
            _video(root / label / f"{label}{i}.avi", (100 if label == "fake" else 0) + i)
    csv = tmp_path / "manifest.csv"
    manifest.main([str(root), "--out", str(csv), "--val", "0.5", "--test", "0.0", "--seed", "3"])

    tiny = CLIPVisionConfig(image_size=32, patch_size=8, hidden_size=32, intermediate_size=64,
                            num_hidden_layers=2, num_attention_heads=2)
    monkeypatch.setattr(TrustDetector, "from_pretrained", classmethod(lambda cls, name: cls.from_config(tiny)))
    monkeypatch.setattr(data, "FaceCropper", FixedBoxCropper)
    monkeypatch.setattr(evaluate, "FaceCropper", FixedBoxCropper)

    out = tmp_path / "run"
    train.main(["--manifest", str(csv), "--cache", str(tmp_path / "cache"), "--out", str(out),
                "--frames", "3", "--epochs", "2", "--batch", "2", "--workers", "0",
                "--extract-workers", "1", "--detector", "haar"])
    assert (out / "best.pt").exists()
    history = json.loads((out / "history.json").read_text())
    assert len(history) == 2 and all(np.isfinite(h["train_loss"]) for h in history)

    _, extra = load_checkpoint(str(out / "best.pt"))
    assert 0.0 <= extra["threshold"] <= 1.0
    assert extra["detector"] == "haar"

    evaluate.main(["--model", str(out / "best.pt"), "--manifest", str(csv), "--split", "val",
                   "--frames", "3", "--out", str(tmp_path / "res")])
    metrics = json.loads((tmp_path / "res" / "metrics.json").read_text())
    assert metrics["threshold"] == extra["threshold"]
    assert sum(metrics["confusion_matrix"].values()) == len(
        [line for line in csv.read_text().splitlines()[1:] if line.endswith(",val")])


def test_parallel_face_cache_matches_sequential(tmp_path):
    from trust.data import VideoItem, cache_faces
    vids = []
    for i in range(3):
        _video(tmp_path / f"v{i}.avi", i)
        vids.append(VideoItem(str(tmp_path / f"v{i}.avi"), i % 2, "train"))
    seq = cache_faces(vids, tmp_path / "c1", frames=3, size=32, workers=1)
    par = cache_faces(vids, tmp_path / "c2", frames=3, size=32, workers=2)
    assert [(p.name, lab) for p, lab, _ in seq] == [(p.name, lab) for p, lab, _ in par]
