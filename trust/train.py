"""Train the detector.

Example:
    python -m trust.train --manifest data/manifest.csv --cache data/faces --out runs/exp1
"""
from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import FaceDataset, cache_faces, read_manifest
from .faces import use_detector
from .metrics import aggregate, best_threshold, classification_report
from .model import DEFAULT_ENCODER, TrustDetector, save_checkpoint


def video_level(videos, labels, probs, method="mean"):
    per_video = defaultdict(list)
    truth = {}
    for v, y, p in zip(videos, labels, probs, strict=True):
        per_video[v].append(p)
        truth[v] = y
    keys = sorted(per_video)
    return np.array([truth[k] for k in keys]), np.array([aggregate(per_video[k], method) for k in keys])


@torch.no_grad()
def run_eval(model, loader, device):
    model.eval()
    vids, ys, ps = [], [], []
    for x, y, v in loader:
        ps += torch.sigmoid(model(x.to(device))).float().cpu().tolist()
        ys += y.int().tolist()
        vids += list(v)
    labels, scores = video_level(vids, ys, ps)
    threshold = best_threshold(labels, scores)
    return classification_report(labels, scores, threshold)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True, help="CSV with path,label,split columns")
    ap.add_argument("--cache", required=True, help="folder for extracted face crops")
    ap.add_argument("--out", required=True, help="output folder for checkpoints and logs")
    ap.add_argument("--encoder", default=DEFAULT_ENCODER)
    ap.add_argument("--frames", type=int, default=32, help="frames sampled per video")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--sbi", type=float, default=0.3, help="chance a real training face becomes a self-blended fake")
    ap.add_argument("--workers", type=int, default=2, help="DataLoader workers")
    ap.add_argument("--extract-workers", type=int, default=4, help="parallel processes for face extraction")
    ap.add_argument("--detector", default="auto", choices=["auto", "yunet", "haar"], help="face detector")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    detector = use_detector(args.detector)
    print(f"Face detector: {detector}", flush=True)

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    model = TrustDetector.from_pretrained(args.encoder).to(device)
    size = model.encoder.config.image_size
    print(f"Trainable parameters: {model.trainable_fraction():.4%} of the model")

    t0 = time.time()
    train_rows = cache_faces(read_manifest(args.manifest, "train"), args.cache, args.frames, size, args.extract_workers)
    val_rows = cache_faces(read_manifest(args.manifest, "val"), args.cache, args.frames, size, args.extract_workers)
    print(f"Cached {len(train_rows)} train and {len(val_rows)} val face crops in {time.time() - t0:.0f}s", flush=True)
    train_dl = DataLoader(FaceDataset(train_rows, size, train=True, sbi_prob=args.sbi, seed=args.seed),
                          batch_size=args.batch, shuffle=True, num_workers=args.workers, drop_last=True)
    val_dl = DataLoader(FaceDataset(val_rows, size), batch_size=args.batch, num_workers=args.workers)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    steps = max(1, args.epochs * len(train_dl))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    loss_fn = torch.nn.BCEWithLogitsLoss()
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_auc, history = -1.0, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, total = time.time(), 0.0
        for x, y, _ in train_dl:
            x, y = x.to(device), y.to(device)
            with torch.autocast(device_type=device, enabled=use_amp):
                loss = loss_fn(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= scale:  # the scaler skips the update on overflow; keep the schedule in step
                sched.step()
            total += loss.item()
        report = run_eval(model, val_dl, device)
        entry = {"epoch": epoch, "train_loss": total / max(1, len(train_dl)), "val": report, "secs": round(time.time() - t0, 1)}
        history.append(entry)
        print(f"epoch {epoch}: loss {entry['train_loss']:.4f}  val AUC {report['auc']:.4f}  "
              f"val acc {report['accuracy']:.4f} @ threshold {report['threshold']:.3f}", flush=True)
        if report["auc"] > best_auc:
            best_auc = report["auc"]
            extra = {"epoch": epoch, "val": report, "frames": args.frames, "threshold": report["threshold"],
                     "detector": detector, "encoder": args.encoder}
            save_checkpoint(model, str(out / "best.pt"), extra)
    (out / "history.json").write_text(json.dumps(history, indent=2))
    print(f"Best validation AUC: {best_auc:.4f} -> {out / 'best.pt'}")


if __name__ == "__main__":
    main()
