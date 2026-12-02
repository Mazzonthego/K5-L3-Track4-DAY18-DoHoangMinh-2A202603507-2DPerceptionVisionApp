#!/usr/bin/env python3
"""Lay frame tu video tran dau cua minh (own data).

Frame duoc lay deu theo thoi gian, loai frame mo (Laplacian variance thap) va
ghi lai meta.csv (name, frame_idx, time_s, sharpness). Viec chia train/test
theo thoi gian do src/split_own.py lam sau, de hai frame ke nhau khong nam o
hai split khac nhau.

    python src/make_own_frames.py --video data/raw_match.mp4 --out data/own \
        --count 120 --start 0.03 --end 0.95
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np


def sharpness(frame: np.ndarray) -> float:
    h, w = frame.shape[:2]
    scale = 480.0 / max(w, 1)
    small = cv2.resize(frame, (480, max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--count", type=int, default=120)
    ap.add_argument("--start", type=float, default=0.03, help="ti le thoi luong bat dau")
    ap.add_argument("--end", type=float, default=0.95, help="ti le thoi luong ket thuc")
    ap.add_argument("--min-sharp", type=float, default=35.0)
    ap.add_argument("--quality", type=int, default=95)
    args = ap.parse_args()

    out = Path(args.out)
    img_dir = out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"FAIL khong mo duoc video {args.video}", file=sys.stderr)
        return 1
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if n <= 0:
        print("FAIL khong doc duoc so frame", file=sys.stderr)
        return 1
    print(f"video: {w}x{h} @ {fps:.2f} fps, {n} frames = {n / fps / 60:.1f} phut")

    f0 = int(n * args.start)
    f1 = int(n * args.end)
    targets = np.linspace(f0, max(f0 + 1, f1), args.count).astype(int)

    rows = []
    kept = 0
    for k, target in enumerate(targets):
        best = None
        for shift in (0, 6, -6, 15, -15, 30, -30):
            idx = int(np.clip(target + shift, 0, n - 1))
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            score = sharpness(frame)
            if best is None or score > best[2]:
                best = (idx, frame, score)
            if score >= args.min_sharp:
                break
        if best is None:
            continue
        idx, frame, score = best
        name = f"own_{k:04d}.jpg"
        cv2.imwrite(str(img_dir / name), frame, [int(cv2.IMWRITE_JPEG_QUALITY), args.quality])
        rows.append((name, idx, round(idx / fps, 3), round(score, 2)))
        kept += 1
        if kept % 20 == 0:
            print(f"  {kept}/{args.count} frames")

    cap.release()
    with (out / "meta.csv").open("w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["name", "frame_idx", "time_s", "sharpness"])
        wr.writerows(rows)
    print(f"OK {kept} frame -> {img_dir} (meta: {out / 'meta.csv'})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
