"""Compare two runs on the videos both scored: paired metrics plus a bootstrap CI on the AUC difference.

    python benchmarks/compare.py results/dfdc_sample runs/baseline --out results/dfdc_sample/comparison
    python benchmarks/compare.py runs/new runs/old --names "TRUST v2" "TRUST v1" --out cmp_v2_v1
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from trust.metrics import classification_report  # noqa: E402


def load(path):
    out = {}
    for r in csv.DictReader(open(path)):
        p = r.get("fake_probability") or r.get("score")
        if p:
            out[Path(r.get("video") or r["path"]).name] = (int(r["label"]), float(p))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("trust_dir")
    ap.add_argument("baseline_dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--names", nargs=2, default=["TRUST (CLIP ViT-B/16, LayerNorm-tuned)",
                                                 "Baseline (ResNeXt-50 + LSTM, full fine-tune)"])
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tm = json.loads(Path(a.trust_dir, "metrics.json").read_text())
    bm = json.loads(Path(a.baseline_dir, "metrics.json").read_text())
    t = load(Path(a.trust_dir, "predictions.csv"))
    b = load(Path(a.baseline_dir, "predictions.csv"))
    common = sorted(set(t) & set(b))
    assert all(t[v][0] == b[v][0] for v in common), "label mismatch between runs"
    y = [t[v][0] for v in common]
    res = {"videos_compared": len(common), "fake": int(sum(y)), "real": len(y) - int(sum(y))}
    models = ((a.names[0], t, tm), (a.names[1], b, bm))
    for name, preds, m in models:
        r = classification_report(y, [preds[v][1] for v in common], m["threshold"])
        tp, tn = r["confusion_matrix"]["tp"], r["confusion_matrix"]["tn"]
        fp, fn = r["confusion_matrix"]["fp"], r["confusion_matrix"]["fn"]
        bal = 0.5 * (tp / max(1, tp + fn) + tn / max(1, tn + fp))
        res[name] = {"auc": r["auc"], "accuracy": r["accuracy"], "balanced_accuracy": bal, "f1": r["f1"],
                     "eer": r["eer"], "confusion_matrix": r["confusion_matrix"], "threshold": m["threshold"],
                     }
    (out / "comparison.json").write_text(json.dumps(res, indent=2))
    print(f"Same {len(common)} held-out test videos ({res['fake']} fake / {res['real']} real), "
          "each model's threshold tuned on validation:")
    print(f"{'model':48s} {'AUC':>6s} {'acc':>6s} {'bal.acc':>8s} {'F1':>6s} {'EER':>6s}")
    for k, v in res.items():
        if isinstance(v, dict):
            print(f"{k:48s} {v['auc']:6.3f} {v['accuracy']:6.3f} {v['balanced_accuracy']:8.3f} {v['f1']:6.3f} {v['eer']:6.3f}")
    rng = np.random.default_rng(0)
    yt = np.array(y)
    st = np.array([t[v][1] for v in common])
    sb = np.array([b[v][1] for v in common])
    diffs = []
    for _ in range(2000):  # paired bootstrap of the AUC difference
        i = rng.integers(0, len(yt), len(yt))
        if yt[i].min() == yt[i].max():
            continue
        ta = classification_report(yt[i], st[i])["auc"]
        ba = classification_report(yt[i], sb[i])["auc"]
        diffs.append(ta - ba)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    key = "auc_difference_trust_minus_baseline" if a.names == ap.get_default("names") else "auc_difference_first_minus_second"
    res[key] = {"mean": float(np.mean(diffs)), "ci95": [float(lo), float(hi)]}
    (out / "comparison.json").write_text(json.dumps(res, indent=2))
    print(f"AUC difference ({a.names[0]} - {a.names[1]}): {np.mean(diffs):+.3f}, 95% bootstrap CI [{lo:+.3f}, {hi:+.3f}]")


if __name__ == "__main__":
    main()
