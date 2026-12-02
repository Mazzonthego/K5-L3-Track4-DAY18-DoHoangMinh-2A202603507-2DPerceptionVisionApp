#!/usr/bin/env python3
"""Render full frames (khong crop) de soat toan khung hinh.

    python src/zoom_full.py --video data/raw_match.mp4 --times 434,600,622 \
        --out data/out --prefix fullA --cols 1 --per-page 3
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import cv2
import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", default="data/out")
    ap.add_argument("--prefix", default="full")
    ap.add_argument("--times", required=True)
    ap.add_argument("--width", type=int, default=900)
    ap.add_argument("--cols", type=int, default=1)
    ap.add_argument("--per-page", type=int, default=3)
    args = ap.parse_args()

    times = [float(x) for x in args.times.split(",") if x.strip()]
    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    tiles = []
    for t in times:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        h, w = frame.shape[:2]
        nh = int(h * args.width / w)
        img = cv2.resize(frame, (args.width, nh), interpolation=cv2.INTER_CUBIC)
        cv2.putText(img, f"t={t:.0f}s", (12, 34), cv2.FONT_HERSHEY_SIMPLEX,
                    1.0, (0, 255, 255), 3, cv2.LINE_AA)
        tiles.append(img)
    cap.release()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pages = [tiles[i:i + args.per_page] for i in range(0, len(tiles), args.per_page)]
    for p, page in enumerate(pages):
        th = max(t.shape[0] for t in page)
        canvas = np.zeros((th * len(page) + 8 * (len(page) - 1), args.width * args.cols, 3),
                          dtype=np.uint8)
        for i, tile in enumerate(page):
            canvas[i * (th + 8):i * (th + 8) + tile.shape[0], 0:args.width] = tile
        path = out / f"{args.prefix}_p{p + 1}.jpg"
        cv2.imwrite(str(path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        print(f"OK {path} ({len(page)} frames)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
