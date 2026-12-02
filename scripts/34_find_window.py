#!/usr/bin/env python3
"""Tim vung thoi gian de chon cua so demo: join meta.csv (time) + autolabel.csv (co bong).

In cac dai khong co bong (>= N giay) - day la noi "bong ngoai cuoc / mat bong" manh nhat.
"""
import csv
from pathlib import Path

DATA = Path("/home/lenovo/lab18/data/own")
meta = {}
with (DATA / "meta.csv").open(encoding="utf-8") as fh:
    for r in csv.DictReader(fh):
        meta[r["name"]] = float(r["time_s"])
rows = []
with (DATA / "autolabel.csv").open(encoding="utf-8") as fh:
    for r in csv.DictReader(fh):
        t = meta.get(r["name"])
        if t is None:
            continue
        rows.append((t, int(r["n_boxes"]), float(r["max_conf"])))
rows.sort()
print(f"tong {len(rows)} frame, co bong {sum(1 for r in rows if r[1] > 0)}")
runs = []
cur = None
for t, n, c in rows:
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
print("\nDoan >= 20s khong thay bong (ung vien cho demo):")
for s, e in runs:
    if e - s >= 20:
        print(f"  {s:7.1f}s -> {e:7.1f}s  (dai {e - s:.0f}s)")
print("\n20 frame lien tiep khong co bong (chi dua vao kiem tra):")
best = []
for i in range(len(rows) - 1):
    if rows[i][1] == 0 and rows[i + 1][1] == 0:
        best.append((rows[i][0], rows[i + 1][0]))
for s, e in best[:40]:
    print(f"  {s:7.1f}s , {e:7.1f}s")
