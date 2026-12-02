#!/usr/bin/env python3
"""Tren timeline full scan (1 fps, imgsz 960), tim cac khoang bong bien mat lau.

    python scripts/58_gaps.py data/full/timeline.csv
"""
from __future__ import annotations

import csv
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "data/full/timeline.csv"
rows = []
with open(path, encoding="utf-8") as fh:
    for r in csv.DictReader(fh):
        rows.append((float(r["time_s"]), int(r["detected"]), float(r["missing_s"]),
                     float(r["static_s"])))

print(f"{len(rows)} mau")
runs = []
cur = None
for t, det, miss, st in rows:
    if not det:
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

print("\nKHOANG MAT BONG >= 8s:")
for s, e in runs:
    if e - s >= 8:
        print(f"  {s:8.1f} -> {e:8.1f}  ({e - s:6.1f}s)")

print("\nKHOANG BONG DUNG YEN >= 8s (static_s lon nhat):")
runs2 = []
cur = None
for t, det, miss, st in rows:
    if det and st >= 8:
        if cur is None:
            cur = [t, t]
        else:
            cur[1] = t
    else:
        if cur:
            runs2.append(cur)
            cur = None
if cur:
    runs2.append(cur)
for s, e in runs2:
    print(f"  {s:8.1f} -> {e:8.1f}  ({e - s:6.1f}s)")
