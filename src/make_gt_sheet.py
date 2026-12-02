#!/usr/bin/env python3
"""Sinh contact sheet (frame toan canh) + crop sheet (zoom quanh bong) de gan nhan tay.

Dung de lam GT cho doan "bong ngoai cuoc": moi mau lay theo buoi `step` giay,
ve khung doan quanh vi tri bong gan nhat (tu detections.csv), roi cat zoom 240 px.

    python src/make_gt_sheet.py --video data/raw_match.mp4 --detections data/out/detections.csv \
        --out data/out --start 660 --duration 240 --step 5
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import cv2
import numpy as np


def load_detections(path: Path) -> list[tuple[float, float, float]]:
    rows = []
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            # bo qua detection chua duoc xac nhan (nhieu don le)
            if r.get("confirmed") == "0":
                continue
            rows.append((float(r["time_s"]), float(r["cx"]), float(r["cy"])))
    return rows


def nearest(dets, t):
    if not dets:
        return None
    i = min(range(len(dets)), key=lambda k: abs(dets[k][0] - t))
    return dets[i] if abs(dets[i][0] - t) <= 3.0 else None


def build_tiles(video: str, dets, start: float, duration: float, step: float,
                crop_size: int = 240):
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    full_tiles, crop_tiles = [], []
    times = [start + i * step for i in range(int(duration / step))]
    for t in times:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        h, w = frame.shape[:2]
        det = nearest(dets, t)
        ann = frame.copy()
        if det:
            cx, cy = det[1], det[2]
            cv2.circle(ann, (int(cx), int(cy)), 26, (0, 255, 255), 3)
            x1 = max(0, int(cx - crop_size / 2))
            y1 = max(0, int(cy - crop_size / 2))
            crop = frame[y1:y1 + crop_size, x1:x1 + crop_size]
            if crop.size == 0:
                crop = frame[0:min(crop_size, h), 0:min(crop_size, w)]
        else:
            crop = frame[0:min(crop_size, h), 0:min(crop_size, w)]
        crop = cv2.resize(crop, (crop_size, crop_size), interpolation=cv2.INTER_CUBIC)
        cv2.putText(crop, f"t={t:.0f}s", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 255, 255), 2, cv2.LINE_AA)
        small = cv2.resize(ann, (480, 270), interpolation=cv2.INTER_AREA)
        cv2.putText(small, f"t={t:.0f}s", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 255, 255), 2, cv2.LINE_AA)
        full_tiles.append(small)
        crop_tiles.append(crop)
    cap.release()
    return full_tiles, crop_tiles


def grid(tiles, cols, path: Path, per_page: int = 20):
    """Chia thanh nhieu trang, moi trang toi da per_page o (de soi tay khong bi nho qua)."""
    if not tiles:
        return
    h, w = tiles[0].shape[:2]
    pages = [tiles[i:i + per_page] for i in range(0, len(tiles), per_page)]
    stem = path.stem
    for p, page in enumerate(pages):
        rows = math.ceil(len(page) / cols)
        canvas = np.zeros((rows * h, cols * w, 3), dtype=np.uint8)
        for i, tile in enumerate(page):
            r, c = divmod(i, cols)
            canvas[r * h:(r + 1) * h, c * w:(c + 1) * w] = tile
        out = path.with_name(f"{stem}_p{p + 1}.jpg")
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        print(f"OK {out} ({len(page)} tiles)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--detections", default="")
    ap.add_argument("--out", default="data/out")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--duration", type=float, default=240.0)
    ap.add_argument("--step", type=float, default=5.0)
    ap.add_argument("--cols", type=int, default=5)
    args = ap.parse_args()

    dets = load_detections(Path(args.detections)) if args.detections else []
    full, crops = build_tiles(args.video, dets, args.start, args.duration, args.step)
    out = Path(args.out)
    grid(full, args.cols, out / "gt_sheet_full.jpg")
    grid(crops, args.cols, out / "gt_sheet_crop.jpg")
    return 0

if __name__ == "__main__":
    sys.exit(main())
