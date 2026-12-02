#!/usr/bin/env python3
"""Do chat luong cat: so doan bong ngoai cuoc tim duoc va so giay bong song bi cat nham.

gt_dead.csv: cot start_s,end_s cho tung doan bong ngoai cuoc, do nguoi gan tay.
Chi can gan tren mot doan video ngan (vi du 5-10 phut cuoi) cung du de bao cao.

    python src/eval_cut.py --segments data/out/segments.json \
        --gt data/out/gt_dead.csv --out docs/cut-metrics.txt
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path


def overlap(a, b) -> float:
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--segments", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-overlap", type=float, default=0.5)
    args = ap.parse_args()

    seg = json.loads(Path(args.segments).read_text(encoding="utf-8"))
    cuts = [[float(s), float(e)] for s, e in seg.get("cuts", [])]
    gt = []
    with Path(args.gt).open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            s = float(row.get("start_s") or row.get("start"))
            e = float(row.get("end_s") or row.get("end"))
            if e > s:
                gt.append([s, e])

    gt_hit = 0
    for g in gt:
        best = max((overlap(g, c) / (g[1] - g[0]) for c in cuts), default=0.0)
        if best >= args.min_overlap:
            gt_hit += 1

    pred_tp = 0
    live_cut = 0.0
    for c in cuts:
        dur = c[1] - c[0]
        best = max((overlap(g, c) / dur for g in gt), default=0.0)
        if best >= args.min_overlap:
            pred_tp += 1
        live_cut += dur * (1.0 - max((overlap(g, c) for g in gt), default=0.0) / dur)

    summary = seg.get("summary", {})
    recall = gt_hit / len(gt) if gt else 0.0
    precision = pred_tp / len(cuts) if cuts else 0.0
    missed = len(gt) - gt_hit
    lines = [
        "# Chat luong cat bong ngoai cuoc",
        "",
        f"segments: {args.segments}",
        f"ground truth: {args.gt} ({len(gt)} doan, nguoi gan tay)",
        f"min-overlap: {args.min_overlap}",
        "",
        f"Kết quả test: CutRecall = {recall:.2f}  ({gt_hit}/{len(gt)} doan GT duoc cat)",
        f"Kết quả test: CutPrecision = {precision:.2f}  ({pred_tp}/{len(cuts)} doan cat trung GT)",
        f"Kết quả test: LiveSecondsCutWrongly = {live_cut:.1f}",
        "",
        f"- So doan bi bo sot: {missed}",
        f"- Tong thoi luong goc: {summary.get('duration_s', '?')} s",
        f"- Thoi luong bi cat: {summary.get('cut_seconds', '?')} s "
        f"({summary.get('cut_pct', '?')}%)",
        f"- Thoi luong giu lai: {summary.get('keep_seconds', '?')} s",
        f"- Runtime detect: {summary.get('runtime_s', '?')} s tren CPU",
        f"- Ty le frame thay bong: {summary.get('detected_frac', '?')}",
    ]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[6:9]))
    print(f"OK -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
