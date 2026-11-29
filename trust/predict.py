"""Classify one or more videos as REAL or FAKE.

Example:
    python -m trust.predict --model runs/exp1/best.pt clip1.mp4 clip2.mp4
"""
from __future__ import annotations

import argparse
import json

import torch

from .faces import FaceCropper, use_detector
from .inference import predict_video
from .model import load_checkpoint


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--model", required=True)
    ap.add_argument("--frames", type=int, default=32)
    ap.add_argument("--threshold", type=float, default=None,
                    help="default: the threshold tuned on validation and saved in the checkpoint")
    ap.add_argument("--aggregation", default="mean", choices=["mean", "median", "top25"])
    ap.add_argument("--detector", default=None, choices=["auto", "yunet", "haar"],
                    help="default: the detector the checkpoint was trained with")
    args = ap.parse_args(argv)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, extra = load_checkpoint(args.model, device)
    threshold = args.threshold if args.threshold is not None else float((extra or {}).get("threshold", 0.5))
    use_detector(args.detector or (extra or {}).get("detector", "haar"))
    cropper = FaceCropper(size=model.encoder.config.image_size)
    results = []
    for path in args.videos:
        r = predict_video(model, path, args.frames, threshold, args.aggregation, device, cropper)
        results.append({"video": r.path, "prediction": r.label,
                        "fake_probability": None if r.label == "NO_FACE" else round(r.score, 4),
                        "frames_used": r.frames_used})
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
