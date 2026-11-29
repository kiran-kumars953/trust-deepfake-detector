"""Measure a trained model on a labelled test set.

Example:
    python -m trust.evaluate --model runs/exp1/best.pt --manifest data/manifest.csv --split test --out results/
Writes metrics.json (accuracy, precision, recall, F1, AUC, EER, confusion matrix)
and predictions.csv (one row per video).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import torch

from .data import read_manifest
from .faces import FaceCropper, use_detector
from .inference import predict_video
from .metrics import classification_report
from .model import load_checkpoint


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--frames", type=int, default=32)
    ap.add_argument("--threshold", type=float, default=None,
                    help="default: the threshold tuned on validation and saved in the checkpoint")
    ap.add_argument("--aggregation", default="mean", choices=["mean", "median", "top25"])
    ap.add_argument("--detector", default=None, choices=["auto", "yunet", "haar"],
                    help="default: the detector the checkpoint was trained with")
    ap.add_argument("--out", default="results")
    args = ap.parse_args(argv)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, extra = load_checkpoint(args.model, device)
    threshold = args.threshold if args.threshold is not None else float((extra or {}).get("threshold", 0.5))
    use_detector(args.detector or (extra or {}).get("detector", "haar"))
    cropper = FaceCropper(size=model.encoder.config.image_size)
    items = read_manifest(args.manifest, args.split)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    labels, scores, skipped = [], [], 0
    with open(out / "predictions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "label", "score", "prediction", "frames_used"])
        for item in items:
            r = predict_video(model, item.path, args.frames, threshold, args.aggregation, device, cropper)
            w.writerow([item.path, item.label, f"{r.score:.6f}", r.label, r.frames_used])
            if math.isnan(r.score):
                skipped += 1
                continue
            labels.append(item.label)
            scores.append(r.score)

    report = classification_report(labels, scores, threshold)
    report["videos_without_faces"] = skipped
    (out / "metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
