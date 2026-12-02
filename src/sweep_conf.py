#!/usr/bin/env python3
"""Sweep nguong confidence tren TAP VAL (khong dung test de chon nguong).

Mot lan predict moi anh (pred-conf 0.01), sau do tinh P/R/F1 cho nhieu nguong.
    python src/sweep_conf.py --model models/best.pt --data data/combined2 \
        --split val --imgsz 640 --out docs/val-sweep.txt
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_detection import load_gt, match_image  # noqa: E402

CONFS = [0.05, 0.10, 0.15, 0.25, 0.40]


def collect(model, root: Path, split: str, imgsz: int, pred_conf: float, batch: int):
    """Tra ve list (name, [(score, box)...], gt_boxes) cho tung anh."""
    images = sorted((root / f"images/{split}").glob("*"))
    images = [p for p in images if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
    out = []
    for i in range(0, len(images), batch):
        chunk = images[i:i + batch]
        frames = [cv2.imread(str(p)) for p in chunk]
        valid = [(p, f) for p, f in zip(chunk, frames) if f is not None]
        if not valid:
            continue
        results = model.predict([f for _, f in valid], imgsz=imgsz, conf=pred_conf,
                                verbose=False, device="cpu")
        for (path, frame), res in zip(valid, results):
            h, w = frame.shape[:2]
            gts = load_gt(root / f"labels/{split}" / f"{path.stem}.txt", w, h)
            dets = []
            if res.boxes is not None and len(res.boxes) > 0:
                xyxy = res.boxes.xyxy.cpu().numpy()
                cs = res.boxes.conf.cpu().numpy()
                order = np.argsort(-cs)
                dets = [(float(cs[k]), xyxy[k].tolist()) for k in order]
            out.append((path.name, dets, gts))
    return out


def metrics_at(samples, conf: float):
    tp = fp = n_gt = 0
    for _, dets, gts in samples:
        n_gt += len(gts)
        sel = [d for d in dets if d[0] >= conf]
        matched = match_image(sel, gts, 0.5)
        n_tp = sum(1 for _, is_tp in matched if is_tp)
        tp += n_tp
        fp += len(sel) - n_tp
    r = tp / n_gt if n_gt else 0.0
    p = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return r, p, f1, n_gt, len(samples)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--pred-conf", type=float, default=0.01)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    data_root = Path(args.data)
    cfg = yaml.safe_load((data_root / "dataset.yaml").read_text(encoding="utf-8"))
    root = Path(cfg.get("path") or data_root)
    model = YOLO(args.model)
    samples = collect(model, root, args.split, args.imgsz, args.pred_conf, args.batch)
    own = [s for s in samples if s[0].startswith("own_")]

    lines = [f"# Val sweep: model={args.model} split={args.split} imgsz={args.imgsz}", ""]
    lines.append("| tap | conf | n_anh | n_gt | recall | precision | F1 |")
    lines.append("|---|---|---|---|---|---|---|")
    best = None
    for tag, subset in (("all", samples), ("own_", own)):
        if not subset:
            continue
        for c in CONFS:
            r, p, f1, n_gt, n_img = metrics_at(subset, c)
            lines.append(f"| {tag} | {c:.2f} | {n_img} | {n_gt} | {r:.3f} | {p:.3f} | {f1:.3f} |")
            if tag == "all":
                score = f1
                if best is None or score > best[0]:
                    best = (score, c, r, p, f1)
    if best:
        lines += ["", f"Chon conf theo F1 tren val: conf={best[1]:.2f} "
                      f"(R={best[2]:.3f}, P={best[3]:.3f}, F1={best[4]:.3f})"]
    text = "\n".join(lines) + "\n"
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
