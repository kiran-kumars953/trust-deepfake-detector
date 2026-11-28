"""Rebuild comparison.png from the files in this folder and its parent (no model or GPU needed).

    python results/dfdc_sample/baseline_cnn_lstm/make_figures.py
"""
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

here = Path(__file__).parent


def load(path):
    return {Path(r["video"]).name: (int(r["label"]), float(r["fake_probability"]))
            for r in csv.DictReader(open(path)) if r["fake_probability"]}


def roc(y, s):
    o = np.argsort(-s)
    tpr = np.concatenate([[0], np.cumsum(y[o] == 1) / (y == 1).sum()])
    fpr = np.concatenate([[0], np.cumsum(y[o] == 0) / (y == 0).sum()])
    return fpr, tpr


trust, base = load(here.parent / "predictions.csv"), load(here / "predictions.csv")
cmp = json.loads((here / "comparison.json").read_text())
common = sorted(set(trust) & set(base))
y = np.array([trust[v][0] for v in common])
names = ["TRUST (CLIP ViT-B/16, LayerNorm-tuned)", "Baseline (ResNeXt-50 + LSTM, full fine-tune)"]
colors = ["#2563eb", "#9ca3af"]

fig, ax = plt.subplots(1, 3, figsize=(18, 5.2))
for name, preds, c in zip(names, (trust, base), colors, strict=True):
    fpr, tpr = roc(y, np.array([preds[v][1] for v in common]))
    ax[0].plot(fpr, tpr, lw=2.5, color=c, label=f"{name.split(' (')[0]}  AUC {cmp[name]['auc']:.3f}")
ax[0].plot([0, 1], [0, 1], "--", color="lightgrey")
ax[0].set(xlabel="False positive rate", ylabel="True positive rate",
          title=f"ROC on the same {len(common)} held-out test videos")
ax[0].legend(loc="lower right")

metrics = [("auc", "ROC-AUC"), ("accuracy", "Accuracy"), ("balanced_accuracy", "Balanced acc."), ("f1", "F1")]
x = np.arange(len(metrics))
for i, (name, c) in enumerate(zip(names, colors, strict=True)):
    vals = [cmp[name][k] for k, _ in metrics]
    bars = ax[1].bar(x + (i - 0.5) * 0.38, vals, 0.38, color=c, label=name.split(" (")[0])
    ax[1].bar_label(bars, fmt="%.3f", fontsize=9, padding=2)
ax[1].set(xticks=x, xticklabels=[m for _, m in metrics], ylim=(0.7, 1.0), title="Same test videos, thresholds from validation")
d = cmp["auc_difference_trust_minus_baseline"]
ax[1].text(0.02, 0.04, f"AUC diff {d['mean']:+.3f}, 95% CI [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]: statistically a tie",
           transform=ax[1].transAxes, fontsize=9)
ax[1].legend(loc="upper right")

params = [40_705, 56_554_818]
bars = ax[2].bar(["TRUST", "Baseline"], params, color=colors)
ax[2].set_yscale("log")
ax[2].bar_label(bars, labels=["40,705", "56,554,818"], padding=3)
ax[2].set(ylabel="trainable weights (log scale)", title="Weights trained: ~1,400x fewer for TRUST", ylim=(1e4, 3e8))

fig.suptitle("Head-to-head on the DFDC sample: TRUST matches a fully fine-tuned CNN + LSTM with ~1,400x fewer trained weights",
             fontsize=13)
plt.tight_layout()
plt.savefig(here / "comparison.png", dpi=150)
print("saved comparison.png")
