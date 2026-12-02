#!/usr/bin/env python3
"""Lay 3 anh loi that tren tap test: bo sot bong nho, box sai, bao nham anh nen.

    python src/make_errors.py --model models/best.pt --data data/combined2 \
        --out docs/errors --imgsz 640 --conf 0.25
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml
from ultralytics import YOLO


def load_gt(label_path: Path, w: int, h: int) -> list[list[float]]:
    boxes = []
    if not label_path.exists():
        return boxes
    for line in label_path.read_text(encoding="utf-8").splitlines():
        p = line.split()
        if len(p) < 5:
            continue
        cx, cy, bw, bh = (float(v) for v in p[1:5])
        boxes.append([(cx - bw / 2) * w, (cy - bh / 2) * h,
                      (cx + bw / 2) * w, (cy + bh / 2) * h])
    return boxes


def draw(frame, gts, preds, title):
    for g in gts:
        cv2.rectangle(frame, (int(g[0]), int(g[1])), (int(g[2]), int(g[3])),
                      (0, 220, 0), 2)
        cv2.putText(frame, "GT", (int(g[0]), max(12, int(g[1]) - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 0), 1, cv2.LINE_AA)
    for b, c in preds:
        cv2.rectangle(frame, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])),
                      (0, 0, 255), 2)
        cv2.putText(frame, f"{c:.2f}", (int(b[0]), max(12, int(b[3]) + 14)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
    cv2.putText(frame, title, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (255, 255, 255), 2, cv2.LINE_AA)
    return frame


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="docs/errors")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--limit", type=int, default=160, help="so anh quet de tim loi")
    args = ap.parse_args()

    root = Path(args.data)
    cfg = yaml.safe_load((root / "dataset.yaml").read_text(encoding="utf-8"))
    images = sorted(Path(cfg["path"]).joinpath("images", "test").glob("*"))
    # uu tien anh tu lam (bong nho, giong video demo)
    images = [p for p in images if p.name.startswith("own_")] + \
             [p for p in images if not p.name.startswith("own_")]
    model = YOLO(args.model)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    miss, fp, best_fp = None, None, None
    for img in images[: args.limit]:
        frame = cv2.imread(str(img))
        if frame is None:
            continue
        h, w = frame.shape[:2]
        gts = load_gt(root / "labels" / "test" / f"{img.stem}.txt", w, h)
        res = model.predict(frame, imgsz=args.imgsz, conf=args.conf, verbose=False,
                            device="cpu")[0]
        preds = []
        if res.boxes is not None and len(res.boxes):
            xyxy = res.boxes.xyxy.cpu().numpy()
            cs = res.boxes.conf.cpu().numpy()
            preds = [(xyxy[i], float(cs[i])) for i in range(len(cs))]
        if gts and not preds and miss is None:
            miss = (img, frame.copy(), gts, preds,
                    f"BO SOT: {len(gts)} bong GT, 0 box  ({img.name})")
        if not gts and preds and fp is None:
            fp = (img, frame.copy(), gts, preds, f"BAO NHAM anh nen ({img.name})")
        if gts and preds and best_fp is None:
            giou, ok = 0.0, False
            for g in gts:
                for b, _ in preds:
                    x1, y1 = max(g[0], b[0]), max(g[1], b[1])
                    x2, y2 = min(g[2], b[2]), min(g[3], b[3])
                    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
                    union = (g[2] - g[0]) * (g[3] - g[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
                    if union > 0 and inter / union > giou:
                        giou = inter / union
            ok = giou >= 0.1
            if not ok:
                best_fp = (img, frame.copy(), gts, preds,
                           f"BOX LECH: IoU tot nhat {giou:.2f} ({img.name})")
        if miss and fp and best_fp:
            break

    picked = [("err1.jpg", miss), ("err2.jpg", fp), ("err3.jpg", best_fp)]
    n = 0
    for name, item in picked:
        if item is None:
            continue
        img, frame, gts, preds, title = item
        frame = draw(frame, gts, preds, title)
        frame = cv2.resize(frame, None, fx=900 / frame.shape[1],
                           fy=900 / frame.shape[1])
        cv2.imwrite(str(out / name), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        print(f"{name}: {title}")
        n += 1
    print(f"OK {n} anh loi -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
