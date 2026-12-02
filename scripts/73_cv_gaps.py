#!/usr/bin/env python3
"""In cac khoang khong co ung vien CV ball (de doi chieu khoang mat bong cua YOLO).

    python scripts/73_cv_gaps.py data/out/cv_ball.csv 400 700
"""
from __future__ import annotations

import csv
import sys

path = sys.argv[1]
t0 = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
t1 = float(sys.argv[3]) if len(sys.argv) > 3 else 1e9

times = []
with open(path, encoding="utf-8") as fh:
    for r in csv.DictReader(fh):
        t = float(r["time_s"])
        if t0 <= t <= t1:
            times.append((round(t, 2), int(r["w"]), int(r["h"]), float(r["score"])))

have = {t for t, _, _, _ in times}
ts = []
t = t0
while t <= t1:
    ts.append(round(t, 2))
    t += 0.5

print(f"{len(times)} ung vien CV, {len(have)} mau co ung vien")
runs = []
cur = None
for t in ts:
    if t not in have:
        if cur is None:
            cur = [t, t]
        else:
            cur[1] = t
    else:
        if cur:
            runs.append(cur)
            cur = None
if cur:
    runs.append(cur)
print("\nKHOANG KHONG CO UNG VIEN CV >= 4s:")
for s, e in runs:
    if e - s >= 4:
        print(f"  {s:8.1f} -> {e:8.1f}  ({e - s:6.1f}s)")

print("\nUng vien CV trong cac khoang YOLO bao mat bong:")
for lo, hi in ((425, 445), (588, 612), (615, 632)):
    sub = [x for x in times if lo <= x[0] <= hi]
    print(f"  {lo}-{hi}: {len(sub)} ung vien -> {sub[:12]}")
