#!/usr/bin/env python3
"""Quet cua so demo bang model nop (ft5) o do phan giai cao de so sanh recall
voi baseline@960. Ket qua: data/out/detections_hires_ft5.csv
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
from ultralytics import YOLO


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default="data/out/detections_hires_ft5.csv")
    ap.add_argument("--start", type=float, default=1180.0)
    ap.add_argument("--duration", type=float, default=300.0)
    ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--conf", type=float, default=0.10)
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    model = YOLO(args.model)
    rows = []
    t = args.start
    n = 0
    while t < args.start + args.duration:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        res = model.predict(frame, imgsz=args.imgsz, conf=args.conf, verbose=False, device="cpu")[0]
        boxes = []
        if res.boxes is not None and len(res.boxes) > 0:
            xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            for b, c in zip(xyxy, confs):
                boxes.append((float(c), b))
        if boxes:
            c, b = max(boxes, key=lambda x: x[0])
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            rows.append([round(t, 2), round(cx, 1), round(cy, 1),
                         round(b[2] - b[0], 1), round(b[3] - b[1], 1), round(c, 3), len(boxes)])
        n += 1
        t += 1.0 / args.fps
    cap.release()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["time_s", "cx", "cy", "w_px", "h_px", "conf", "n_boxes"])
        wr.writerows(rows)
    print(f"OK {n} mau, {len(rows)} co detect -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
