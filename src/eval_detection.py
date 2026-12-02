#!/usr/bin/env python3
"""Do chat luong detect tren tap test (public test + own test), mot lan duy nhat.

Bao: precision / recall / F1 @ IoU 0.5, mAP@0.5, mAP@0.5:0.95, recall rieng cho
bong <= 16 px, va so false positive tren 100 anh khong co bong.

    python src/eval_detection.py --model models/best.pt --data data/combined \
        --imgsz 640 --conf 0.25 --out docs/test-metrics.txt
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml
from ultralytics import YOLO

IOU_SWEEP = [round(0.5 + 0.05 * i, 2) for i in range(10)]


def load_gt(label_path: Path, w: int, h: int):
    boxes = []
    if not label_path.exists():
        return boxes
    for line in label_path.read_text(encoding="utf-8").splitlines():
        p = line.split()
        if len(p) < 5:
            continue
        cx, cy, bw, bh = (float(v) for v in p[1:5])
        x1, y1 = (cx - bw / 2) * w, (cy - bh / 2) * h
        x2, y2 = (cx + bw / 2) * w, (cy + bh / 2) * h
        boxes.append([x1, y1, x2, y2])
    return boxes


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[:, :, 0] * wh[:, :, 1]
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


def match_image(dets, gts, thr):
    """dets: list (score, box) da sort giam dan. Tra ve list (score, is_tp)."""
    used = np.zeros(len(gts), dtype=bool)
    out = []
    if not gts:
        return [(d[0], False) for d in dets]
    g = np.array(gts, dtype=np.float32)
    for score, box in dets:
        ious = iou_matrix(np.array([box], dtype=np.float32), g)[0]
        ious[used] = -1
        j = int(np.argmax(ious)) if len(ious) else -1
        if j >= 0 and ious[j] >= thr:
            used[j] = True
            out.append((score, True))
        else:
            out.append((score, False))
    return out


def average_precision(scored, n_gt):
    if n_gt == 0 or not scored:
        return 0.0
    scored = sorted(scored, key=lambda x: -x[0])
    tp = np.cumsum([1 if s[1] else 0 for s in scored])
    fp = np.cumsum([0 if s[1] else 1 for s in scored])
    rec = tp / n_gt
    prec = tp / np.maximum(tp + fp, 1e-9)
    # envelope + 101-point interpolation (kieu COCO)
    mrec = np.concatenate([[0.0], rec, [1.0]])
    mpre = np.concatenate([[0.0], prec, [0.0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    xs = np.linspace(0, 1, 101)
    return float(np.mean(np.interp(xs, mrec, mpre)))


def evaluate(model, data_root: Path, split: str, imgsz: int, conf: float,
             pred_conf: float, batch: int, prefix_filter: str = "") -> dict:
    cfg = yaml.safe_load((data_root / "dataset.yaml").read_text(encoding="utf-8"))
    root = Path(cfg.get("path") or data_root)
    images = sorted((root / f"images/{split}").glob("*"))
    images = [p for p in images if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
    if prefix_filter:
        images = [p for p in images if p.name.startswith(prefix_filter)]

    per_iou = {t: [] for t in IOU_SWEEP}
    n_gt = 0
    small_gt = 0
    small_hit = 0
    tp = fp = 0
    empty_images = 0
    empty_fp = 0
    n_pred = 0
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
            n_gt += len(gts)
            if not gts:
                empty_images += 1
            dets = []
            if res.boxes is not None and len(res.boxes) > 0:
                xyxy = res.boxes.xyxy.cpu().numpy()
                cs = res.boxes.conf.cpu().numpy()
                order = np.argsort(-cs)
                dets = [(float(cs[k]), xyxy[k].tolist()) for k in order]
            n_pred += sum(1 for s, _ in dets if s >= conf)

            # P/R/F1 tai nguong conf
            sel = [d for d in dets if d[0] >= conf]
            matched = match_image(sel, gts, 0.5)
            n_tp = sum(1 for _, is_tp in matched if is_tp)
            tp += n_tp
            fp += len(sel) - n_tp
            if not gts:
                empty_fp += len(sel)
            # recall bong nho
            if gts:
                g = np.array(gts, dtype=np.float32)
                widths = g[:, 2] - g[:, 0]
                heights = g[:, 3] - g[:, 1]
                small_idx = np.where(np.maximum(widths, heights) <= 16)[0]
                small_gt += len(small_idx)
                if len(small_idx) and sel:
                    d = np.array([b for _, b in sel], dtype=np.float32)
                    m = iou_matrix(d, g)
                    hit = set()
                    for row in m:
                        j = int(np.argmax(row))
                        if row[j] >= 0.5:
                            hit.add(j)
                    small_hit += sum(1 for j in small_idx if j in hit)
            # mAP sweep
            for thr in IOU_SWEEP:
                per_iou[thr].extend(match_image(dets, gts, thr))

    recall = tp / n_gt if n_gt else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    aps = {thr: average_precision(per_iou[thr], n_gt) for thr in IOU_SWEEP}
    return {
        "split": split, "prefix": prefix_filter or "all", "n_images": len(images),
        "n_gt": n_gt, "n_pred": n_pred,
        "recall": recall, "precision": precision, "f1": f1,
        "map50": aps[0.5], "map5095": float(np.mean(list(aps.values()))),
        "small_gt": small_gt, "small_recall": (small_hit / small_gt) if small_gt else 0.0,
        "empty_images": empty_images,
        "fp_per_100_empty": (100.0 * empty_fp / empty_images) if empty_images else 0.0,
    }


def write_report(path: Path, rows: list[dict], meta: dict) -> None:
    lines = ["# Ball detection - ket qua tren tap test (khong dung de chon model)", ""]
    lines += [f"{k}: {v}" for k, v in meta.items()]
    lines += ["", "## Bang so lieu", "",
              "| tap | so anh | so bong GT | recall@0.5 | precision@0.5 | F1@0.5 | mAP@0.5 | mAP@0.5:0.95 |",
              "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['prefix']}/{r['split']} | {r['n_images']} | {r['n_gt']} | "
                     f"{r['recall']:.3f} | {r['precision']:.3f} | {r['f1']:.3f} | "
                     f"{r['map50']:.3f} | {r['map5095']:.3f} |")
    lines += ["", "## Dong tong hop (dung cho REPORT.md)", ""]
    total = next((r for r in rows if r["prefix"] == "all"), rows[-1])
    lines.append(f"Kết quả test: Recall@IoU0.5 = {total['recall']:.3f}")
    lines.append(f"Kết quả test: Precision@IoU0.5 = {total['precision']:.3f}")
    lines.append(f"Kết quả test: F1@IoU0.5 = {total['f1']:.3f}")
    lines.append(f"Kết quả test: mAP@0.5 = {total['map50']:.3f}")
    lines.append(f"Kết quả test: mAP@0.5:0.95 = {total['map5095']:.3f}")
    lines.append(f"Kết quả test: SmallBallRecall@IoU0.5 = {total['small_recall']:.3f}")
    lines.append(f"Kết quả test: FPper100EmptyImages = {total['fp_per_100_empty']:.1f}")
    lines += ["", "## Chi tiet", "",
              f"- Bong nho (<=16 px) trong tap test: {total['small_gt']}, "
              f"recall {total['small_recall']:.3f}",
              f"- Anh khong co bong: {total['empty_images']}, "
              f"FP/100 anh = {total['fp_per_100_empty']:.1f}",
              f"- Tong so du doan (conf>={meta['conf']}): {total['n_pred']}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25, help="nguong de bao P/R")
    ap.add_argument("--pred-conf", type=float, default=0.01)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    data_root = Path(args.data)
    model = YOLO(args.model)
    rows = []
    rows.append(evaluate(model, data_root, args.split, args.imgsz, args.conf,
                         args.pred_conf, args.batch, prefix_filter=""))
    rows.append(evaluate(model, data_root, args.split, args.imgsz, args.conf,
                         args.pred_conf, args.batch, prefix_filter="own_"))
    rows = [r for r in rows if r["n_images"] > 0]
    meta = {"model": args.model, "imgsz": args.imgsz, "conf": args.conf,
            "dataset": str(data_root), "split": args.split}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_report(out, rows, meta)
    for r in rows:
        print(f"{r['prefix']:5s} n={r['n_images']:4d} R={r['recall']:.3f} P={r['precision']:.3f} "
              f"F1={r['f1']:.3f} mAP50={r['map50']:.3f} mAP={r['map5095']:.3f} "
              f"smallR={r['small_recall']:.3f}")
    print(f"OK -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
