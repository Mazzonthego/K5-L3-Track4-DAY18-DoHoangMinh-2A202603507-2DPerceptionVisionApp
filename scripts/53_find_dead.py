#!/usr/bin/env python3
"""Tim khoang 'bong ngoai cuoc' (bong khong xuat hien) bang 120 frame auto-label
trai video, dung de chon cua so demo co dead-ball that.
"""
from __future__ import annotations

import csv
from pathlib import Path

meta = {}
with open("data/own/meta.csv", encoding="utf-8") as fh:
    for r in csv.DictReader(fh):
        meta[r["name"]] = float(r["time_s"])

rows = []
with open("data/own/autolabel.csv", encoding="utf-8") as fh:
    for r in csv.DictReader(fh):
        rows.append((meta[r["name"]], int(r["n_boxes"]), float(r["max_conf"]),
                     float(r["max_box_width_px"])))

rows.sort()
print(f"{len(rows)} frame, thoi gian {rows[0][0]:.0f} -> {rows[-1][0]:.0f}")
print("\nFrame KHONG co bong (n_boxes=0):")
prev = None
for t, n, c, w in rows:
    if n == 0:
        gap = f" (sau {t - prev:.0f}s)" if prev is not None else ""
        print(f"  t={t:7.1f}{gap}")
    prev = t

print("\nKhoang lien tuc khong co bong (>= 12s):")
runs = []
cur = None
for t, n, c, w in rows:
    if n == 0:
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
    if e - s >= 12:
        print(f"  {s:7.1f} -> {e:7.1f}  ({e - s:5.1f}s)")

print("\nFrame co bong nho (0 < n_boxes, max_box_width_px < 8):")
for t, n, c, w in rows:
    if n > 0 and w < 8:
        print(f"  t={t:7.1f} n={n} conf={c:.2f} w={w:.1f}")
