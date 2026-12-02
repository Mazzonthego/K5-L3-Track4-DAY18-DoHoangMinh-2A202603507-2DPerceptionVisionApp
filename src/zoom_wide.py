#!/usr/bin/env python3
"""Crop vung rong (khong can co detect) de soat bang mat cac khoang mat bong.

    python src/zoom_wide.py --video data/raw_match.mp4 --times 74,78,82,86 \
        --out data/out --prefix wide1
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
    ap.add_argument("--prefix", default="wide")
    ap.add_argument("--times", required=True)
    ap.add_argument("--crop", type=int, default=360, help="chiều ngang crop (px)")
    ap.add_argument("--zoom", type=int, default=480)
    ap.add_argument("--cols", type=int, default=2)
    ap.add_argument("--per-page", type=int, default=4)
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
        c = args.crop
        x1 = max(0, min(w - c, w // 2 - c // 2))
        y1 = max(0, min(h - c, h // 2 - c // 2))
        crop = frame[y1:y1 + c, x1:x1 + c].copy()
        crop = cv2.resize(crop, (args.zoom, args.zoom), interpolation=cv2.INTER_CUBIC)
        cv2.rectangle(crop, (0, 0), (args.zoom - 1, args.zoom - 1), (0, 200, 255), 3)
        cv2.putText(crop, f"t={t:.0f}s", (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 255, 255), 2, cv2.LINE_AA)
        tiles.append(crop)
    cap.release()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pages = [tiles[i:i + args.per_page] for i in range(0, len(tiles), args.per_page)]
    for p, page in enumerate(pages):
        rows = math.ceil(len(page) / args.cols)
        canvas = np.zeros((rows * args.zoom, args.cols * args.zoom, 3), dtype=np.uint8)
        for i, tile in enumerate(page):
            r, c = divmod(i, args.cols)
            canvas[r * args.zoom:(r + 1) * args.zoom,
                   c * args.zoom:(c + 1) * args.zoom] = tile
        path = out / f"{args.prefix}_p{p + 1}.jpg"
        cv2.imwrite(str(path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        print(f"OK {path} ({len(page)} tiles)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
