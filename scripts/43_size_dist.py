#!/usr/bin/env python3
"""Phan bo kich thuoc box detect trong 1 cua so de chon nguong max-ball-px."""
import csv
import sys

lo = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0
hi = float(sys.argv[2]) if len(sys.argv) > 2 else 1e9
sizes = []
with open("data/out/detections.csv", encoding="utf-8") as fh:
    for r in csv.DictReader(fh):
        t = float(r["time_s"])
        if lo <= t <= hi:
            sizes.append((max(float(r["w_px"]), float(r["h_px"])), float(r["conf"]), t))
sizes.sort()
print(f"n={len(sizes)}")
for q in (0.05, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99):
    i = min(len(sizes) - 1, int(q * len(sizes)))
    print(f"q{q:.2f} max_side={sizes[i][0]:.1f}")
print("\n Cac box lon > 24 px (ung vien false positive):")
for s, c, t in sizes:
    if s > 24:
        print(f"  t={t:8.2f} side={s:5.1f} conf={c:.3f}")
