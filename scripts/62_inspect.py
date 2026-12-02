#!/usr/bin/env python3
"""In khoang mat bong / dung yen trong timeline cua 1 cua so ung vien.

    python scripts/62_inspect.py data/cand_400/timeline.csv
"""
from __future__ import annotations

import csv
import sys

path = sys.argv[1]
rows = []
with open(path, encoding="utf-8") as fh:
    for r in csv.DictReader(fh):
        rows.append(r)

print(f"{path}: {len(rows)} mau")
print("\nKHOANG MAT BONG (detected=0):")
runs = []
cur = None
for r in rows:
    t = float(r["time_s"])
    if int(r["detected"]) == 0:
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
for s, e in runs:
    if e - s >= 1.0:
        print(f"  {s:8.1f} -> {e:8.1f}  ({e - s:6.1f}s)")

print("\nFrame co 'state=out':")
for r in rows:
    if r["state"] == "out":
        print(f"  t={float(r['time_s']):8.1f} missing={r['missing_s']} static={r['static_s']} "
              f"speed={r['speed_px_s']}")
