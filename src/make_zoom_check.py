#!/usr/bin/env python3
"""Sinh trang soát nhanh: zoom quanh bóng tai cac moc thoi gian bat buoc.

Dung khi can quyet dinh bang mat mot moc (bat dau / ket thuc doan bong ngoai cuoc):
moi moc lay 1 frame, cat 240 px quanh vi tri bong gan nhat, phong to 2 lan.

    python src/make_zoom_check.py --video data/raw_match.mp4 \
        --detections data/out/detections.csv --out data/out \
        --times 1230,1240,1255,1270
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import cv2
import numpy as np


def load_detections(path: Path):
    rows = []
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            rows.append((float(r["time_s"]), float(r["cx"]), float(r["cy"])))
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--detections", default="")
    ap.add_argument("--out", default="data/out")
    ap.add_argument("--times", required=True, help="danh sach giay, tach bang dau phay")
    ap.add_argument("--crop", type=int, default=240)
    ap.add_argument("--zoom", type=int, default=480)
    ap.add_argument("--cols", type=int, default=2)
    ap.add_argument("--per-page", type=int, default=4)
    args = ap.parse_args()

    times = [float(x) for x in args.times.split(",") if x.strip()]
    dets = load_detections(Path(args.detections)) if args.detections else []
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
        tag = "BALL" if near else "NO-DET"
        cv2.rectangle(crop, (0, 0), (args.zoom - 1, args.zoom - 1), (0, 200, 255), 3)
        cv2.putText(crop, f"t={t:.0f}s {tag}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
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
        path = out / f"zoom_p{p + 1}.jpg"
        cv2.imwrite(str(path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        print(f"OK {path} ({len(page)} tiles)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
