#!/usr/bin/env python3
"""Gop hai nguon bang chung (YOLO timeline + detector mau cam) de de xuat gt_dead.csv.

    python scripts/77_gt_propose.py --timeline data/demo400/timeline.csv \
        --color data/out/color_ball_400.csv --start 400 --end 700 --out data/out/gt_dead.csv

Quy tac:
  - "Co bong" = YOLO co detect da confirm HOAC detector mau cam tim thay ung vien.
  - Khoang dead = moc thoi gian lien tuc >= --min-gap giay ma khong co bang chung nao.
  - De chon cac moc >= --cut-guard (8 s) de cat nham it nhat 8 s nhu ngam so ban dau.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path


def load_times(path: Path, col: str = "time_s") -> set[float]:
    out = set()
    if not path.exists():
        return out
    with path.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            try:
                out.add(round(float(r[col]), 2))
            except (KeyError, ValueError):
                pass
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--timeline", required=True)
    ap.add_argument("--color", required=True)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=1e9)
    ap.add_argument("--min-gap", type=float, default=4.0)
    ap.add_argument("--cut-guard", type=float, default=8.0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    yolo = load_times(Path(args.timeline))
    color = load_times(Path(args.color))
    all_t = sorted(t for t in (yolo | color) if args.start <= t <= args.end)

    print(f"YOLO co detect: {len([t for t in yolo if args.start <= t <= args.end])} mau")
    print(f"Mau co ung vien cam: {len([t for t in color if args.start <= t <= args.end])} mau")
    only_color = sorted(t for t in color if args.start <= t <= args.end and t not in yolo)
    only_yolo = sorted(t for t in yolo if args.start <= t <= args.end and t not in color)
    print(f"Chi thay o mau cam (YOLO bo sot): {len(only_color)} mau")
    print(f"Chi thay o YOLO (khong thay mau cam): {len(only_yolo)} mau")

    # hop nhat theo moc 0.5s
    step = 0.5
    ts = []
    t = args.start
    while t <= args.end:
        ts.append(round(t, 2))
        t += step

    gaps = []
    cur = None
    for t in ts:
        has = t in yolo or t in color
        if not has:
            if cur is None:
                cur = [t, t]
            else:
                cur[1] = t
        else:
            if cur:
                gaps.append(tuple(cur))
                cur = None
    if cur:
        gaps.append(tuple(cur))

    print(f"\nKHOANG KHONG CO BANG CHUNG NAO (>= {args.min_gap}s):")
    for s, e in gaps:
        if e - s >= args.min_gap:
            print(f"  {s:8.1f} -> {e:8.1f}  ({e - s:6.1f}s)")

    sel = [(s, e) for s, e in gaps if e - s >= args.cut_guard]
    print(f"\nDe xuat {len(sel)} doan >= {args.cut_guard}s:")
    for s, e in sel:
        print(f"  {s:8.1f} -> {e:8.1f}  ({e - s:6.1f}s)")

    if args.out:
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", newline="", encoding="utf-8") as fh:
            wr = csv.writer(fh)
            wr.writerow(["start_s", "end_s"])
            for s, e in sel:
                wr.writerow([f"{s:.1f}", f"{e:.1f}"])
        print(f"\nDa ghi {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
