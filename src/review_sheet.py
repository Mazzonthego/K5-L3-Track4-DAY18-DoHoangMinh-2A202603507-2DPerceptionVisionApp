#!/usr/bin/env python3
"""Tao contact sheet de soat nhan auto-label bang mat.

Moi o la 1 anh (320x180) co ve box va so thu tu. review.csv anh xa so thu tu
-> ten file de nguoi soat ghi cac so sai vao reject.txt.

    python src/review_sheet.py --images data/own/images --labels data/own/labels \
        --out data/own/contact_sheet.jpg
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

CELL_W, CELL_H = 320, 180


def read_boxes(path: Path, w: int, h: int) -> list[tuple[int, int, int, int]]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        cx, cy, bw, bh = (float(v) for v in parts[1:5])
        out.append((int((cx - bw / 2) * w), int((cy - bh / 2) * h),
                    int((cx + bw / 2) * w), int((cy + bh / 2) * h)))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cols", type=int, default=6)
    args = ap.parse_args()

    images = sorted(Path(args.images).glob("*.jpg"))
    if not images:
        print(f"FAIL khong co anh trong {args.images}", file=sys.stderr)
        return 1
    labels = Path(args.labels)
    cols = args.cols
    rows = (len(images) + cols - 1) // cols
    sheet = np.full((rows * CELL_H, cols * CELL_W, 3), 32, np.uint8)

    mapping = []
    for i, path in enumerate(images):
        img = cv2.imread(str(path))
        if img is None:
            continue
        h, w = img.shape[:2]
        for x1, y1, x2, y2 in read_boxes(labels / f"{path.stem}.txt", w, h):
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            cv2.drawMarker(img, (cx, cy), (0, 200, 255), cv2.MARKER_CROSS, 12, 1)
        thumb = cv2.resize(img, (CELL_W, CELL_H), interpolation=cv2.INTER_AREA)
        r, c = divmod(i, cols)
        sheet[r * CELL_H:(r + 1) * CELL_H, c * CELL_W:(c + 1) * CELL_W] = thumb
        cv2.putText(sheet, f"{i:03d}", (c * CELL_W + 4, r * CELL_H + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.rectangle(sheet, (c * CELL_W, r * CELL_H),
                      (c * CELL_W + CELL_W - 1, r * CELL_H + CELL_H - 1), (70, 70, 70), 1)
        mapping.append((i, path.name))

    wcount = labels and len(list(labels.glob("*.txt")))
    cv2.imwrite(args.out, sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    with (Path(args.out).parent / "review.csv").open("w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["cell", "name"])
        wr.writerows(mapping)
    print(f"OK contact sheet {args.out} ({len(images)} anh, {wcount} label)")
    print("Soat bang mat: ghi so o sai vao reject.txt (moi dong 1 so), roi chay lenh xoa.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
