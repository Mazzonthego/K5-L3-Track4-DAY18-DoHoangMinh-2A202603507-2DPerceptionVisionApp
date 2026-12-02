#!/usr/bin/env python3
"""Gop dataset cong khai (box2boxcam) voi phan du lieu tu lam thanh 1 dataset YOLO.

- train = public/train + own/train
- val   = public/val            (chi dung de chon epoch/nguong)
- test  = public/test + own/test (chi do mot lan)

File duoc hardlink neu cung o dia (nhanh, khong ton dung luong), neu khong thi copy.
Ghi kem stats.json de REPORT trich ra so lieu that.

    python src/build_combined.py --public data/box2boxcam --own data/own \
        --out data/combined --max-train 600 --max-val 292
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
from pathlib import Path

IMG_EXT = (".jpg", ".jpeg", ".png")


def place(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def find_split(root: Path, split: str) -> list[Path]:
    """Tim thu muc anh cua 1 split trong ca 2 kieu layout (flat / split-first)."""
    for cand in (root / split / "images", root / "images" / split, root / split):
        if cand.is_dir():
            files = sorted(p for p in cand.iterdir() if p.suffix.lower() in IMG_EXT)
            if files:
                return files
    return []


def label_for(root: Path, split: str, stem: str) -> Path | None:
    for cand in (root / split / "labels" / f"{stem}.txt",
                 root / "labels" / split / f"{stem}.txt",
                 root / "labels" / f"{stem}.txt"):
        if cand.exists():
            return cand
    return None


def add(imgs: list[Path], root: Path, split: str, out: Path, tag: str, stats: dict) -> int:
    n = 0
    for img in imgs:
        dst = out / "images" / split / img.name
        if dst.exists():
            dst = out / "images" / split / f"{tag}_{img.name}"
        place(img, dst)
        lbl = label_for(root, split, img.stem)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        target = out / "labels" / split / f"{dst.stem}.txt"
        target.write_text(lbl.read_text(encoding="utf-8") if lbl else "",
                          encoding="utf-8")
        n += 1
    return n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--public", required=True)
    ap.add_argument("--own", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-train", type=int, default=0, help="0 = dung het")
    ap.add_argument("--max-val", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    public, out = Path(args.public), Path(args.out)
    if not public.is_dir():
        print(f"FAIL khong thay dataset cong khai {public}", file=sys.stderr)
        return 1
    for split in ("train", "val", "test"):
        for sub in ("images", "labels"):
            (out / sub / split).mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    stats: dict[str, dict] = {}

    own = Path(args.own) if args.own else None
    own_train = find_split(own, "train") if own and (own / "train").is_dir() else []
    own_test = find_split(own, "test") if own and (own / "test").is_dir() else []

    pub_train = find_split(public, "train")
    pub_val = find_split(public, "val")
    if not pub_val and pub_train:
        # val chua tai xong / khong co -> tach 10% train lam val (co dinh seed)
        rng.shuffle(pub_train)
        n_val = max(20, int(0.1 * len(pub_train)))
        pub_val, pub_train = pub_train[:n_val], pub_train[n_val:]
        print(f"WARN khong co public/val, tach {n_val} anh tu train lam val")
    if args.max_train and len(pub_train) > args.max_train:
        pub_train = sorted(rng.sample(pub_train, args.max_train))
    if args.max_val and len(pub_val) > args.max_val:
        pub_val = sorted(rng.sample(pub_val, args.max_val))
    pub_test = find_split(public, "test")

    stats["train"] = {
        "public": add(pub_train, public, "train", out, "pub", stats),
        "own": add(own_train, own, "train", out, "own", stats) if own_train else 0,
    }
    stats["val"] = {"public": add(pub_val, public, "val", out, "pub", stats), "own": 0}
    stats["test"] = {
        "public": add(pub_test, public, "test", out, "pub", stats),
        "own": add(own_test, own, "test", out, "own", stats) if own_test else 0,
    }

    yaml_text = (
        "# Sinh boi src/build_combined.py\n"
        f"path: {out.resolve()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n"
        "  0: ball\n"
    )
    (out / "dataset.yaml").write_text(yaml_text, encoding="utf-8")
    (out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    for split, d in stats.items():
        total = sum(d.values())
        print(f"{split:5s}: {total:4d} anh  {d}")
    print(f"OK dataset -> {out}  (yaml: {out / 'dataset.yaml'})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
