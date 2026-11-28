"""Classic CNN + LSTM deepfake baseline, trained and tested on the same split and face crops as TRUST.

Architecture follows the common CNN-RNN detector design (Guera & Delp, AVSS 2018): an ImageNet ResNeXt-50
encodes each 112x112 face crop, an LSTM reads the frame sequence, and a linear layer classifies the video.
The whole network is fine-tuned (Adam, lr 1e-5, weight decay 1e-5, cross-entropy).

    python benchmarks/cnn_lstm_baseline.py --manifest manifest.csv --cache cache_seq --out runs/baseline
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from trust.data import cache_faces, read_manifest  # noqa: E402
from trust.metrics import best_threshold, classification_report  # noqa: E402

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


class CnnLstm(nn.Module):
    def __init__(self, pretrained: bool = True, hidden: int = 2048):
        super().__init__()
        from torchvision.models import ResNeXt50_32X4D_Weights, resnext50_32x4d
        net = resnext50_32x4d(weights=ResNeXt50_32X4D_Weights.IMAGENET1K_V1 if pretrained else None)
        self.encoder = nn.Sequential(*list(net.children())[:-1])  # -> (N, 2048, 1, 1)
        self.lstm = nn.LSTM(2048, hidden, batch_first=True)
        self.drop = nn.Dropout(0.4)
        self.head = nn.Linear(hidden, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, T, 3, H, W)
        b, t = x.shape[:2]
        f = self.encoder(x.flatten(0, 1)).flatten(1).view(b, t, -1)
        out, _ = self.lstm(f)
        return self.head(self.drop(out.mean(dim=1)))


class Sequences(Dataset):
    def __init__(self, rows, seq_len: int, size: int = 112, train: bool = False):
        by_video = defaultdict(list)
        for png, label, video in rows:
            by_video[video].append((png, label))
        self.items = [(v, sorted(p for p, _ in fs), fs[0][1]) for v, fs in by_video.items()]
        self.seq_len, self.size, self.train = seq_len, size, train

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        video, pngs, label = self.items[i]
        idx = np.linspace(0, len(pngs) - 1, self.seq_len).round().astype(int)  # pad by repeating frames
        flip = self.train and np.random.rand() < 0.5
        frames = []
        for j in idx:
            img = cv2.cvtColor(cv2.imread(str(pngs[j])), cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_AREA)
            if flip:
                img = img[:, ::-1]
            frames.append(((img.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1))
        return torch.from_numpy(np.stack(frames)), label, video


@torch.no_grad()
def score(model, loader, device):
    model.eval()
    videos, labels, probs = [], [], []
    for x, y, v in loader:
        p = torch.softmax(model(x.to(device)).float(), dim=1)[:, 1]
        videos += list(v)
        labels += y.tolist()
        probs += p.cpu().tolist()
    return videos, labels, probs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=20)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--extract-workers", type=int, default=4)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    splits = {s: read_manifest(args.manifest, s) for s in ("train", "val", "test")}
    rows = {s: cache_faces(items, args.cache, args.frames, 224, args.extract_workers) for s, items in splits.items()}
    data = {s: Sequences(r, args.frames, train=(s == "train")) for s, r in rows.items()}
    print({s: len(d) for s, d in data.items()}, "videos with faces", flush=True)
    loaders = {s: DataLoader(d, batch_size=args.batch, shuffle=(s == "train"), num_workers=args.workers)
               for s, d in data.items()}

    model = CnnLstm(pretrained=not args.no_pretrained).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    loss_fn = nn.CrossEntropyLoss()
    best_auc, history = -1.0, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, total = time.time(), 0.0
        for x, y, _ in loaders["train"]:
            loss = loss_fn(model(x.to(device)), y.to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(y)
        _, vy, vp = score(model, loaders["val"], device)
        rep = classification_report(vy, vp, best_threshold(vy, vp))
        history.append({"epoch": epoch, "train_loss": total / len(data["train"]), "val_auc": rep["auc"],
                        "val_acc": rep["accuracy"], "threshold": rep["threshold"], "secs": round(time.time() - t0, 1)})
        print(f"epoch {epoch}: loss {history[-1]['train_loss']:.4f}  val AUC {rep['auc']:.4f}  "
              f"val acc {rep['accuracy']:.4f} @ {rep['threshold']:.3f}", flush=True)
        if rep["auc"] > best_auc:
            best_auc = rep["auc"]
            torch.save({"state_dict": model.state_dict(), "threshold": rep["threshold"], "epoch": epoch}, out / "best.pt")
    (out / "history.json").write_text(json.dumps(history, indent=2))

    ckpt = torch.load(out / "best.pt", map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    tv, ty, tp = score(model, loaders["test"], device)
    metrics = classification_report(ty, tp, ckpt["threshold"])
    metrics["best_epoch"] = ckpt["epoch"]
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    with open(out / "predictions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["video", "label", "fake_probability", "prediction"])
        for v, y, p in zip(tv, ty, tp, strict=True):
            w.writerow([Path(v).name, y, f"{p:.6f}", "FAKE" if p >= ckpt["threshold"] else "REAL"])
    print(f"TEST: n {len(ty)}  accuracy {metrics['accuracy']:.4f}  AUC {metrics['auc']:.4f}  (best epoch {ckpt['epoch']})")


if __name__ == "__main__":
    main()
