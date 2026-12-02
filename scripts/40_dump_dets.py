#!/usr/bin/env python3
"""Dump detections trong khoang thoi gian de kiem chung cut bang mat."""
import csv
import sys

lo = float(sys.argv[1])
hi = float(sys.argv[2])
rows = []
with open("data/out/detections.csv", encoding="utf-8") as fh:
    for r in csv.DictReader(fh):
        t = float(r["time_s"])
        if lo <= t <= hi:
            rows.append(r)
print(f"{len(rows)} detections trong [{lo}, {hi}]")
for r in rows:
    print(f"t={float(r['time_s']):8.2f} cx={float(r['cx']):7.1f} cy={float(r['cy']):7.1f} "
          f"w={float(r['w_px']):5.1f} h={float(r['h_px']):5.1f} conf={float(r['conf']):.3f}")
