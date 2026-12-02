#!/usr/bin/env python3
"""Chia frame tu lam thanh train/test theo thoi gian, va xoa cac o bi reject.

Vi frame duoc lay deu theo thoi gian nen chia theo thu tu la chia theo thoi gian:
nua dau video -> train, nua sau -> test, bo --gap frame o giua de khong co cap
frame gan nhu trung nhau nam o hai split.

    python src/split_own.py --root data/own --ratio 0.67 --gap 2
    python src/split_own.py --root data/own --reject data/own/reject.txt
"""
from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path


def load_meta(root: Path) -> list[dict]:
    rows = []
    with (root / "meta.csv").open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            rows.append(row)
    rows.sort(key=lambda r: float(r["time_s"]))
    return rows


def do_reject(root: Path, reject_file: Path) -> int:
    cells = [ln.strip() for ln in reject_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    mapping = {}
    review = root / "review.csv"
    if review.exists():
        with review.open(encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                mapping[row["cell"]] = row["name"]
    removed = 0
    for cell in cells:
        cell = cell.split()[0]
        name = mapping.get(cell, cell if cell.endswith(".jpg") else None)
        if not name:
            print(f"  bo qua {cell!r}: khong tim thay trong review.csv")
            continue
        img = root / "images" / name
        lbl = root / "labels" / f"{Path(name).stem}.txt"
        for p in (img, lbl):
            if p.exists():
                p.unlink()
        removed += 1
    return removed


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--ratio", type=float, default=0.67)
    ap.add_argument("--gap", type=int, default=2)
    ap.add_argument("--reject", default="")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    root = Path(args.root)
    if not (root / "images").is_dir():
        print(f"FAIL khong thay {root / 'images'}", file=sys.stderr)
        return 1

    if args.reject:
        n = do_reject(root, Path(args.reject))
        print(f"da xoa {n} cap anh/nhan bi reject")

    if (root / "train").exists() and not args.force:
        print(f"FAIL {root / 'train'} da ton tai, dung --force de lam lai", file=sys.stderr)
        return 1
    for split in ("train", "test"):
        for sub in ("images", "labels"):
            d = root / split / sub
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True, exist_ok=True)

    meta = {r["name"]: r for r in load_meta(root)}
    names = sorted((root / "images").glob("*.jpg"), key=lambda p: float(meta[p.name]["time_s"]))
    n = len(names)
    if n < 10:
        print(f"FAIL chi con {n} anh", file=sys.stderr)
        return 1
    cut = int(round(n * args.ratio))
    train_names = names[: max(0, cut - args.gap)]
    test_names = names[cut:]
    kept_samples = []
    for split, group in (("train", train_names), ("test", test_names)):
        for p in group:
            shutil.copy2(p, root / split / "images" / p.name)
            lbl = root / "labels" / f"{p.stem}.txt"
            (root / split / "labels" / f"{p.stem}.txt").write_text(
                lbl.read_text(encoding="utf-8") if lbl.exists() else "", encoding="utf-8")
        kept_samples.append((split, len(group), group[0].name if group else "-",
                             group[-1].name if group else "-"))
    for split, count, first, last in kept_samples:
        print(f"{split:5s}: {count:3d} anh  ({first} .. {last})")
    if len(test_names) < 5:
        print("WARN tap own test qua nho, ket qua se khong on dinh")
    return 0


if __name__ == "__main__":
    sys.exit(main())
