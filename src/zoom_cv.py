#!/usr/bin/env python3
"""Zoom vao cac ung vien CV (vat sang nho) de soi bang mat co phai bong khong.

    python src/zoom_cv.py --video data/raw_match.mp4 --times 616,622,628 --out data/out --prefix cvz
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from find_ball_cv import candidates  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", default="data/out")
    ap.add_argument("--prefix", default="cvz")
    ap.add_argument("--times", required=True)
    ap.add_argument("--top", type=int, default=3)
    ap.add_argument("--crop", type=int, default=90)
    ap.add_argument("--zoom", type=int, default=300)
    ap.add_argument("--cols", type=int, default=3)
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
        cands = candidates(frame)[:args.top]
        for score, x, y, w, h, area in cands:
            c = args.crop
            x1 = max(0, min(frame.shape[1] - c, x + w // 2 - c // 2))
            y1 = max(0, min(frame.shape[0] - c, y + h // 2 - c // 2))
            crop = frame[y1:y1 + c, x1:x1 + c]
            if crop.size == 0:
                continue
            crop = cv2.resize(crop, (args.zoom, args.zoom), interpolation=cv2.INTER_CUBIC)
            cv2.rectangle(crop, (0, 0), (args.zoom - 1, args.zoom - 1), (0, 200, 255), 3)
            cv2.putText(crop, f"t={t:.0f}s {w}x{h} s={score:.2f}", (8, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
            tiles.append(crop)
    cap.release()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pages = [tiles[i:i + args.cols * 2] for i in range(0, len(tiles), args.cols * 2)]
    for p, page in enumerate(pages):
        rows = math.ceil(len(page) / args.cols)
        canvas = np.zeros((rows * args.zoom, args.cols * args.zoom, 3), dtype=np.uint8)
        for i, tile in enumerate(page):
            r, c = divmod(i, args.cols)
            canvas[r * args.zoom:(r + 1) * args.zoom,
                   c * args.zoom:(c + 1) * args.zoom] = tile
        path = out / f"{args.prefix}_p{p + 1}.jpg"
        cv2.imwrite(str(path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        print(f"OK {path} ({len(page)} tiles)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
