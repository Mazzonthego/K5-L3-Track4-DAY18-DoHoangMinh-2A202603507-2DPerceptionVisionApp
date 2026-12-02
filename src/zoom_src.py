#!/usr/bin/env python3
"""Zoom quanh vi tri detect cua 1 nguon (hires) de soat bang mat cac moc thoi gian.

    python src/zoom_src.py --video data/raw_match.mp4 \
        --detections data/out/detections_hires.csv --times 1265,1270,1275 \
        --out data/out --prefix zoomH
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
    ap.add_argument("--detections", required=True)
    ap.add_argument("--out", default="data/out")
    ap.add_argument("--prefix", default="zoom")
    ap.add_argument("--times", required=True)
    ap.add_argument("--crop", type=int, default=120)
    ap.add_argument("--zoom", type=int, default=480)
    ap.add_argument("--cols", type=int, default=2)
    ap.add_argument("--per-page", type=int, default=4)
    args = ap.parse_args()

    times = [float(x) for x in args.times.split(",") if x.strip()]
    dets = load(Path(args.detections))
    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    tiles = []
    for t in times:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        h, w = frame.shape[:2]
        near = None
        if dets:
            i = min(range(len(dets)), key=lambda k: abs(dets[k][0] - t))
            if abs(dets[i][0] - t) <= 3.0:
                near = dets[i]
        if near:
            cx, cy = int(near[1]), int(near[2])
        else:
            cx, cy = w // 2, h // 2
        x1 = max(0, min(w - args.crop, cx - args.crop // 2))
        y1 = max(0, min(h - args.crop, cy - args.crop // 2))
        crop = frame[y1:y1 + args.crop, x1:x1 + args.crop].copy()
        crop = cv2.resize(crop, (args.zoom, args.zoom), interpolation=cv2.INTER_CUBIC)
        if near:
            cv2.rectangle(crop, (0, 0), (args.zoom - 1, args.zoom - 1), (0, 220, 0), 3)
            tag = f"BALL c={near[5]:.2f} s={max(near[3], near[4]):.0f}"
        else:
            cv2.rectangle(crop, (0, 0), (args.zoom - 1, args.zoom - 1), (0, 200, 255), 3)
            tag = "NO-DET"
        cv2.putText(crop, f"t={t:.0f}s {tag}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 255, 255), 2, cv2.LINE_AA)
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
