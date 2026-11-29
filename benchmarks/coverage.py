"""Accuracy over ALL test videos, counting videos with no detected face as errors.

    python benchmarks/coverage.py manifest.csv "TRUST v1=results/dfdc_sample" "TRUST v2=runs/results_v2"
"""
import csv
import json
import sys
from pathlib import Path


def main(argv=None):
    argv = argv if argv is not None else sys.argv[1:]
    manifest, runs = argv[0], argv[1:]
    test = {Path(r["path"]).name: int(r["label"]) for r in csv.DictReader(open(manifest)) if r["split"] == "test"}
    print(f"{'model':40s} {'scored':>7s} {'no face':>8s} {'acc (scored)':>13s} {'acc (all, no face = wrong)':>27s}")
    out = {}
    for spec in runs:
        name, folder = spec.split("=", 1)
        m = json.loads(Path(folder, "metrics.json").read_text())
        rows = list(csv.DictReader(open(Path(folder, "predictions.csv"))))
        thr = m["threshold"]
        correct = scored = 0
        for r in rows:
            v = Path(r.get("video") or r["path"]).name
            p = r.get("fake_probability") or r.get("score")
            if v not in test or not p:
                continue
            scored += 1
            correct += int((float(p) >= thr) == bool(test[v]))
        out[name] = {"scored": scored, "no_face": len(test) - scored, "accuracy_scored": correct / scored,
                     "accuracy_all": correct / len(test)}
        o = out[name]
        print(f"{name:40s} {scored:7d} {o['no_face']:8d} {o['accuracy_scored']:13.4f} {o['accuracy_all']:27.4f}")
    return out


if __name__ == "__main__":
    main()
