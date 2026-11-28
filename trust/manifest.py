"""Build the path,label,split CSV that train/evaluate read.

Expected layout (any nesting below the class folders is fine):

    DATA/real/**/*.mp4                      generic layout
    DATA/fake/**/*.mp4

    DATA/Celeb-real, DATA/YouTube-real      Celeb-DF-v2 layout, used as-is
    DATA/Celeb-synthesis

    DATA/metadata.json + DATA/*.mp4         DFDC layout (labels read from metadata.json)

Celeb-DF-v2 users can pass --test-list List_of_testing_videos.txt so the
official test split is used; everything else is split into train/val.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
CLASS_DIRS = {0: ("real", "Celeb-real", "YouTube-real"), 1: ("fake", "Celeb-synthesis")}


def groups_from_metadata(root: Path) -> dict[str, str]:
    """DFDC: map every video to its source video, so a fake and its original share a split."""
    meta = root / "metadata.json"
    if not meta.exists():
        return {}
    return {name: info.get("original") or name for name, info in json.loads(meta.read_text()).items()}


def collect(root: Path) -> list[tuple[Path, int]]:
    meta = root / "metadata.json"
    if meta.exists():  # DFDC: {"abc.mp4": {"label": "FAKE"|"REAL", "original": ...}, ...}
        labels = json.loads(meta.read_text())
        return [(root / name, 1 if info["label"].upper() == "FAKE" else 0)
                for name, info in sorted(labels.items()) if (root / name).exists()]
    rows = []
    for label, subs in CLASS_DIRS.items():
        for sub in subs:
            for p in sorted((root / sub).rglob("*")):
                if p.suffix.lower() in VIDEO_EXT:
                    rows.append((p, label))
    return rows


def load_test_list(path: Path) -> set[str]:
    names = set()
    for line in path.read_text().splitlines():
        parts = line.split()
        if parts:
            names.add(Path(parts[-1]).name)
    return names


def build(root: Path, val: float = 0.1, test: float = 0.15, test_list: Path | None = None, seed: int = 42):
    rows = collect(root)
    fixed_test = load_test_list(test_list) if test_list else None
    group_of = groups_from_metadata(root)
    rng = random.Random(seed)
    group_split: dict[str, str] = {}
    out = []
    for path, label in rows:
        if fixed_test is not None and path.name in fixed_test:
            out.append((str(path), label, "test"))
            continue
        group = group_of.get(path.name, path.name)
        if group not in group_split:
            r = rng.random()
            if fixed_test is not None:
                group_split[group] = "val" if r < val else "train"
            else:
                group_split[group] = "test" if r < test else ("val" if r < test + val else "train")
        out.append((str(path), label, group_split[group]))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", help="folder containing real/ and fake/ (or the Celeb-DF-v2 folders)")
    ap.add_argument("--out", default="manifest.csv")
    ap.add_argument("--val", type=float, default=0.1)
    ap.add_argument("--test", type=float, default=0.15)
    ap.add_argument("--test-list", help="official test list (Celeb-DF-v2)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    rows = build(Path(args.root), args.val, args.test, Path(args.test_list) if args.test_list else None, args.seed)
    if not rows:
        raise SystemExit(f"no videos found in the class folders under {args.root}")
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "label", "split"])
        w.writerows(rows)
    counts = {}
    for _, label, split in rows:
        counts[(split, label)] = counts.get((split, label), 0) + 1
    for split in ("train", "val", "test"):
        print(f"{split:5s}  real={counts.get((split, 0), 0):5d}  fake={counts.get((split, 1), 0):5d}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
