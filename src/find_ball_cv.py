#!/usr/bin/env python3
"""Tim bong bang CV co ban (khong dung YOLO) de gan nhan tay GT doc lap.

Bong = vam sang trong, nho, tren nen co. Cach:
  1. HSV: loai nen co (H trong khoang xanh la) bang phan doan mau.
  2. Vam sang: S thap va V cao -> mau trang/xam.
  3. connectedComponents, loc vong tròn nho (6..60 px), dien tich/circumference hop ly.

Ket qua CSV: time_s, x, y, w, h, score, area  (nhieu dong duoc ghi ra neu co).
Dung khi muon kiem tra mot khoang thoi gian co that su co bong hay khong.

    python src/find_ball_cv.py --video data/raw_match.mp4 --start 400 --duration 60 \
        --out data/out/cv_ball.csv
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import cv2
import numpy as np


def candidates(frame: np.ndarray) -> list[tuple[float, int, int, int, int, float]]:
    h, w = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    # nen co: hue xanh la (35..95 theo OpenCV 0..179), sat cao
    grass = ((H >= 30) & (H <= 95) & (S > 55) & (V > 40)).astype(np.uint8)
    grass = cv2.morphologyEx(grass, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    # vat sang: sat thap, value cao, va KHONG phai nen co
    bright = ((S < 90) & (V > 165)).astype(np.uint8)
    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = (bright & (1 - grass)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    n, lab, stats, cent = cv2.connectedComponentsWithStats(mask, 8)
    out = []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        side = max(bw, bh)
        if side < 4 or side > 70 or area < 8:
            continue
        if area / float(bw * bh) < 0.42:      # phai gan tron
            continue
        ar = bw / float(max(bh, 1))
        if ar < 0.45 or ar > 2.2:
            continue
        cx, cy = cent[i]
        # diem so voi vung vien giong mau trang -> mau la do duoi/an sau vam sang
        patch = frame[max(0, y - 4):y + bh + 4, max(0, x - 4):x + bw + 4]
        score = float(np.mean(patch)) / 255.0 if patch.size else 0.0
        out.append((score, int(x), int(y), int(bw), int(bh), float(area)))
    out.sort(reverse=True)
    return out[:5]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", default="data/out/cv_ball.csv")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--fps", type=float, default=2.0)
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    rows = []
    t = args.start
    n = 0
    while t < args.start + args.duration:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        for score, x, y, w, h, area in candidates(frame):
            rows.append([round(t, 2), x, y, w, h, round(score, 3), int(area)])
        n += 1
        t += 1.0 / args.fps
    cap.release()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["time_s", "x", "y", "w", "h", "score", "area"])
        wr.writerows(rows)
    times = sorted({r[0] for r in rows})
    print(f"OK {n} mau, {len(rows)} ung vien, {len(times)} mau co ung vien -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
