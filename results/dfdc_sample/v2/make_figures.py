"""Rebuild the v2 proof figure from the files in this folder and its parents (no model or GPU needed).

    python results/dfdc_sample/v2/make_figures.py
"""
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

here = Path(__file__).parent
runs = {"TRUST v2": here, "TRUST v1": here.parent, "CNN+LSTM baseline": here.parent / "baseline_cnn_lstm"}
colors = {"TRUST v2": "#2563eb", "TRUST v1": "#93c5fd", "CNN+LSTM baseline": "#f59e0b"}
test = {r["path"]: int(r["label"]) for r in csv.DictReader(open(here / "test_videos.csv"))}


def scores(folder):
    out = {}
    for r in csv.DictReader(open(folder / "predictions.csv")):
        p = r.get("fake_probability") or r.get("score")
        if p:
            out[Path(r.get("video") or r["path"]).name] = float(p)
    return out


def roc(y, s):
    o = np.argsort(-s)
    tpr = np.concatenate([[0], np.cumsum(y[o] == 1) / (y == 1).sum()])
    fpr = np.concatenate([[0], np.cumsum(y[o] == 0) / (y == 0).sum()])
    return fpr, tpr, float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))


S = {k: scores(v) for k, v in runs.items()}
T = {k: json.loads((v / "metrics.json").read_text())["threshold"] for k, v in runs.items()}
fig, ax = plt.subplots(1, 3, figsize=(18, 5.3))

# 1) every test video counts: correct, wrong, or no face found
names = list(runs)
for i, k in enumerate(names):
    correct = sum((S[k][v] >= T[k]) == bool(lbl) for v, lbl in test.items() if v in S[k])
    scored = sum(v in S[k] for v in test)
    wrong, noface = scored - correct, len(test) - scored
    ax[0].bar(i, correct, color=colors[k])
    ax[0].bar(i, wrong, bottom=correct, color="#ef4444")
    ax[0].bar(i, noface, bottom=correct + wrong, color="#d1d5db", hatch="//")
    ax[0].text(i, len(test) + 2, f"{correct / len(test):.1%}", ha="center", fontsize=13, weight="bold")
ax[0].bar(0, 0, color="#ef4444", label="wrong")
ax[0].bar(0, 0, color="#d1d5db", hatch="//", label="no face found (counted wrong)")
ax[0].set(xticks=range(3), xticklabels=names, ylim=(0, len(test) + 30), ylabel="test videos",
          title=f"Accuracy over all {len(test)} held-out test videos")
ax[0].legend(loc="upper center", ncol=2, fontsize=9)

# 2) ROC on the videos every model could score
common = sorted(set(test) & set.intersection(*(set(s) for s in S.values())))
y = np.array([test[v] for v in common])
for k in names:
    fpr, tpr, auc = roc(y, np.array([S[k][v] for v in common]))
    ax[1].plot(fpr, tpr, lw=2.5 if k == "TRUST v2" else 1.8, color=colors[k], label=f"{k}: AUC {auc:.3f}")
ax[1].plot([0, 1], [0, 1], "--", color="grey")
ax[1].set(xlabel="False positive rate", ylabel="True positive rate",
          title=f"ROC on the {len(common)} test videos all three could score")
ax[1].legend(loc="lower right")

# 3) model selection used validation only
for f, lab, c in (("history_vit_b16.json", "Candidate A: ViT-B/16", "#64748b"),
                  ("history_vit_l14.json", "Candidate B: ViT-L/14 (chosen)", "#2563eb")):
    h = json.loads((here / "candidates" / f).read_text())
    a = [e["val"]["auc"] for e in h]
    ax[2].plot([e["epoch"] for e in h], a, "o-", color=c, lw=2, label=f"{lab}, best {max(a):.4f}")
ax[2].set(xlabel="epoch", ylabel="validation AUC", ylim=(0.85, 0.96),
          title="Candidate picked on validation AUC; test run once")
ax[2].legend(loc="lower right")

fig.suptitle("TRUST v2 vs v1 vs CNN+LSTM baseline on the same DFDC held-out test split (Kaggle T4, 29 Nov 2026)",
             fontsize=13)
plt.tight_layout()
plt.savefig(here / "proof_v2.png", dpi=150)
print(f"common videos {len(common)}")
