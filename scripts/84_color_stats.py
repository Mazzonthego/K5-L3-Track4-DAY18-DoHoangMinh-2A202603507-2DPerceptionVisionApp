#!/usr/bin/env python3
"""Phan tich phan bo ung vien mau de chon tieu chi 'co bang cam' + in bang chung."""
from __future__ import annotations

import csv
import sys
from collections import Counter

path = sys.argv[1]
rows = []
with open(path, encoding="utf-8") as fh:
    for r in csv.DictReader(fh):
        rows.append((float(r["time_s"]), int(r["w"]), int(r["h"]), float(r["score"]), int(r["area"])))

sizes = Counter(min(w, h) for _, w, h, _, _ in rows)
print("Phan bo canh nho (min(w,h)):")
for k in sorted(sizes):
    print(f"  {k:3d} px: {sizes[k]:5d}")

print("\nUng vien nho tron (4<=min(w,h)<=16, w/h trong [0.6,1.7]):")
good = [(t, w, h, s, a) for t, w, h, s, a in rows
        if 4 <= min(w, h) <= 16 and 0.6 <= w / max(h, 1) <= 1.7]
print(f"  {len(good)} ung vien tren {len({t for t, *_ in good})} mau")
for g in good[:25]:
    print(f"   t={g[0]:7.1f} {g[1]}x{g[2]} s={g[3]:.2f} a={g[4]}")
