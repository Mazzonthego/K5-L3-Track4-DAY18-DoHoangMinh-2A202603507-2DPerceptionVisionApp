#!/usr/bin/env python3
"""Tim bong theo MAU CAM/DO tren nen co (khong dung YOLO) -> GT doc lap.

Bong trong video nay mau cam. Cach:
  1. HSV: mau cam/do = H trong [0..18] U[170..179], S cao, V vua-cao.
  2. Loai vung mau cam lon (a,o) va loai vung bao qua san (H 5..25, S>60, V>120, dien tich lon).
  3. connectedComponents, loc blob nho (4..40 px), gan tron, khong cham bien.

CSV: time_s, x, y, w, h, score, area  (nhieu dong duoc ghi ra neu co).
Moi mau co it nhat mot ung vien -> co bong.

    python src/find_ball_color.py --video data/raw_match.mp4 --start 400 --duration 300 \
        --out data/out/color_ball.csv
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

BALL = ((np.array([0, 0, 90]), np.array([18, 255, 255])),
        (np.array([170, 0, 90]), np.array([179, 255, 255])))


def candidates(frame: np.ndarray) -> list[tuple[float, int, int, int, int, float]]:
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for lo, hi in BALL:
        mask |= cv2.inRange(hsv, lo, hi)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    n, lab, stats, cent = cv2.connectedComponentsWithStats(mask, 8)
    out = []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        side = max(bw, bh)
        if side < 4 or side > 40 or area < 6:
            continue
        if area / float(bw * bh) < 0.5:          # phai gan tron
            continue
        if bw > 3 * bh or bh > 3 * bw:
            continue
        # so sanh mau voi nen xung quanh: bong phai khac net bi san (xanh)
        cx, cy = int(cent[i][0]), int(cent[i][1])
        pad = 4
        x1, x2 = max(0, x - pad), min(frame.shape[1], x + bw + pad)
        y1, y2 = max(0, y - pad), min(frame.shape[0], y + bh + pad)
        ring = frame[y1:y2, x1:x2].copy()
        inner = frame[y:y + bh, x:x + bw]
        if ring.size == 0 or inner.size == 0:
            continue
        ring_hsv = cv2.cvtColor(ring, cv2.COLOR_BGR2HSV)
        ring_mask = np.ones(ring_hsv.shape[:2], dtype=bool)
        ry1, ry2 = (y1 - y + pad), (y2 - y - pad)
        rx1, rx2 = (x1 - x + pad), (x2 - x - pad)
        if ry2 > ry1 and rx2 > rx1:
            ring_mask[ry1:ry2, rx1:rx2] = False
        rh, rs, rv = ring_hsv[..., 0], ring_hsv[..., 1], ring_hsv[..., 2]
        grass_ring = ((rh >= 30) & (rh <= 95) & (rs > 55)).any()
        if not grass_ring:
            continue                              # nen khong phai co -> bo
        inner_hsv = cv2.cvtColor(inner, cv2.COLOR_BGR2HSV)
        score = float(np.mean(inner_hsv[..., 1])) / 255.0   # sat mau trong box
        out.append((score, int(x), int(y), int(bw), int(bh), float(area)))
    out.sort(reverse=True)
    return out[:5]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", default="data/out/color_ball.csv")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--fps", type=float, default=2.0)
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    # doc TUAN TU: seek trong video 29 phutc o 60 fps rat ton CPU
    step = max(1, int(round(fps / args.fps)))
    first = int(args.start * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    rows = []
    n = 0
    idx = first
    end = first + int(args.duration * fps)
    while idx < end:
        ok = cap.grab()
        if not ok:
            break
        if idx % step == 0:
            ok, frame = cap.retrieve()
            if not ok or frame is None:
                break
            t = idx / fps
            for score, x, y, w, h, area in candidates(frame):
                rows.append([round(t, 2), x, y, w, h, round(score, 3), int(area)])
            n += 1
        idx += 1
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
