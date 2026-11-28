"""Rebuild the proof figures from the files in this folder (no model or GPU needed).

    python results/dfdc_sample/make_figures.py
"""
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

here = Path(__file__).parent
rows = [r for r in csv.DictReader(open(here / "predictions.csv")) if r["prediction"] != "NO_FACE"]
m = json.loads((here / "metrics.json").read_text())
hist = json.loads((here / "history.json").read_text())
y = np.array([int(r["label"]) for r in rows])
s = np.array([float(r["fake_probability"]) for r in rows])
pred = (s >= m["threshold"]).astype(int)

# ROC from scratch (no sklearn needed)
order = np.argsort(-s)
tps, fps = np.cumsum(y[order] == 1), np.cumsum(y[order] == 0)
tpr = np.concatenate([[0], tps / max(1, (y == 1).sum())])
fpr = np.concatenate([[0], fps / max(1, (y == 0).sum())])
cm = np.array([[((y == 0) & (pred == 0)).sum(), ((y == 0) & (pred == 1)).sum()],
               [((y == 1) & (pred == 0)).sum(), ((y == 1) & (pred == 1)).sum()]])
acc = (pred == y).mean()

fig, ax = plt.subplots(1, 3, figsize=(17, 5))
ax[0].plot(fpr, tpr, lw=2.5, color="#2563eb", label=f"ROC-AUC = {m['auc']:.3f}")
ax[0].plot([0, 1], [0, 1], "--", color="grey")
ax[0].set(xlabel="False positive rate", ylabel="True positive rate", title=f"ROC on {len(y)} held-out test videos")
ax[0].legend(loc="lower right")
ax[1].imshow(cm, cmap="Blues")
for (i, j), v in np.ndenumerate(cm):
    ax[1].text(j, i, int(v), ha="center", va="center", fontsize=20, color="white" if v > cm.max() / 2 else "black")
ax[1].set(xticks=[0, 1], yticks=[0, 1], xticklabels=["REAL", "FAKE"], yticklabels=["REAL", "FAKE"],
          xlabel="Predicted", ylabel="Actual", title=f"Confusion matrix: accuracy {acc:.1%} (threshold {m['threshold']:.3f})")
ep = [h["epoch"] for h in hist]
ax[2].plot(ep, [h["val_auc"] for h in hist], "o-", lw=2, label="validation AUC")
ax[2].plot(ep, [h["val_acc"] for h in hist], "s--", lw=2, label="validation accuracy")
ax2 = ax[2].twinx()
ax2.plot(ep, [h["train_loss"] for h in hist], "^:", color="grey", label="train loss")
ax2.set_ylabel("train loss")
ax[2].set(xlabel="epoch", ylim=(0.4, 1.0), title="Training (best epoch picked by validation AUC)")
h1, l1 = ax[2].get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax[2].legend(h1 + h2, l1 + l2, loc="lower right")
fig.suptitle("TRUST on the DFDC sample: held-out test split, never seen in training (Kaggle T4 GPU, 28 Nov 2026)", fontsize=13)
plt.tight_layout()
plt.savefig(here / "proof.png", dpi=150)
print(f"accuracy {acc:.4f}  auc {m['auc']:.4f}  n {len(y)}  cm {cm.tolist()}")
