#!/usr/bin/env python3
"""Soi bang mat cac vung YOLO bao mat bong: crop 160px quanh vi tri detect gan nhat
o mot model khac (1280/conf 0.05), phong to 4x de quyet dinh co bong that hay khong.

    python src/zoom_cross.py --video data/raw_match.mp4 --det data/out/v1280_ft5_420.csv \
        --times 430,434,438,442 --out data/out --prefix x420 --crop 200
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import cv2
import numpy as np


def load(path: Path):
    rows = []
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            rows.append((float(r["time_s"]), float(r["cx"]), float(r["cy"]),
                         float(r["w_px"]), float(r["h_px"]), float(r["conf"])))
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--det", default="")
    ap.add_argument("--out", default="data/out")
    ap.add_argument("--prefix", default="x")
    ap.add_argument("--times", required=True)
    ap.add_argument("--crop", type=int, default=200)
    ap.add_argument("--zoom", type=int, default=420)
    ap.add_argument("--cols", type=int, default=2)
    args = ap.parse_args()

    dets = load(Path(args.det)) if args.det else []
    times = [float(x) for x in args.times.split(",") if x.strip()]
    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    tiles = []
    for t in times:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        near = [d for d in dets if abs(d[0] - t) <= 0.6]
        if near:
            _, cx, cy, w, h, c = min(near, key=lambda d: abs(d[0] - t))
            label = f"t={t:.0f}s det {w:.0f}px c={c:.2f}"
        else:
            cx, cy = frame.shape[1] / 2, frame.shape[0] / 2
            label = f"t={t:.0f}s NO DET"
        c = args.crop
        x1 = max(0, min(frame.shape[1] - c, int(cx) - c // 2))
        y1 = max(0, min(frame.shape[0] - c, int(cy) - c // 2))
        crop = frame[y1:y1 + c, x1:x1 + c]
        if crop.size == 0:
            continue
        crop = cv2.resize(crop, (args.zoom, args.zoom), interpolation=cv2.INTER_CUBIC)
        cv2.rectangle(crop, (0, 0), (args.zoom - 1, args.zoom - 1), (0, 200, 255), 3)
        cv2.putText(crop, label, (8, 26), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 255), 2, cv2.LINE_AA)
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
        cv2.imwrite(str(path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY], 90])
        print(f"OK {path} ({len(page)} tiles)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
