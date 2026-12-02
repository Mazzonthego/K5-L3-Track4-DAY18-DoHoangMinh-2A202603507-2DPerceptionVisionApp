#!/usr/bin/env python3
"""Auto-label bang model co san (box2boxcam) roi de nguoi soat lai.

Model nay chi co 1 class `ball`, nen nhan sinh ra luon la class 0. Moi anh giu
toi da --max-boxes box co conf >= --conf (san bong phu co the co bong phu nam
san nen khong ep ve 1 box).

    python src/autolabel.py --images data/own/images \
        --model data/models/box2boxcam-ball-v1.0.pt \
        --out data/own/labels --imgsz 960 --conf 0.25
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
    ap.add_argument("--images", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--max-boxes", type=int, default=3)
    ap.add_argument("--batch", type=int, default=4)
    args = ap.parse_args()

    images = sorted(Path(args.images).glob("*.jpg"))
    if not images:
        print(f"FAIL khong co anh trong {args.images}", file=sys.stderr)
        return 1
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    model = YOLO(args.model)
    rows = []
    buf: list[Path] = []
    done = 0

    def flush(buf: list[Path]) -> None:
        nonlocal done
        if not buf:
            return
        results = model.predict([str(p) for p in buf], imgsz=args.imgsz, conf=args.conf,
                                verbose=False, device="cpu")
        for path, res in zip(buf, results):
            h, w = res.orig_shape
            boxes = []
            if res.boxes is not None and len(res.boxes) > 0:
                xyxy = res.boxes.xyxy.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()
                order = confs.argsort()[::-1][: args.max_boxes]
                for i in order:
                    x1, y1, x2, y2 = xyxy[i]
                    cx = ((x1 + x2) / 2) / w
                    cy = ((y1 + y2) / 2) / h
                    bw = (x2 - x1) / w
                    bh = (y2 - y1) / h
                    boxes.append((cx, cy, bw, bh, float(confs[i])))
            lines = [f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}" for cx, cy, bw, bh, _ in boxes]
            (out / f"{path.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""),
                                                  encoding="utf-8")
            rows.append((path.name, len(boxes), round(max([b[4] for b in boxes], default=0.0), 3),
                         round(max([b[2] * w for b in boxes], default=0.0), 1)))
        done += len(buf)
        print(f"  auto-label {done}/{len(images)}")

    for p in images:
        buf.append(p)
        if len(buf) >= args.batch:
            flush(buf)
            buf = []
    flush(buf)

    with (out.parent / "autolabel.csv").open("w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["name", "n_boxes", "max_conf", "max_box_width_px"])
        wr.writerows(rows)
    n_empty = sum(1 for r in rows if r[1] == 0)
    print(f"OK {len(rows)} nhan, {n_empty} anh khong co bong -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
