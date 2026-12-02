#!/usr/bin/env python3
"""Hop 2 detector @960 thanh 'oracle' co bong trong khung (de nguoi soat bang mat).

Oracle = ft5 (model nop) @960 + baseline box2boxcam @960. O co detection nao -> bong
khong xuat hien trong khung; dung de soat va gan nhan tay gt_dead.csv.

    python scripts/56_oracle.py 1180 1480
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

START = float(sys.argv[1]) if len(sys.argv) > 1 else 1180.0
END = float(sys.argv[2]) if len(sys.argv) > 2 else 1480.0
OUT = Path("data/out")


def load(path: str):
    rows = []
    p = Path(path)
    if not p.exists():
        return rows
    with p.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            t = float(r["time_s"])
            if START <= t <= END:
                rows.append((round(t, 1), float(r["cx"]), float(r["cy"]),
                             float(r["w_px"]), float(r["h_px"]), float(r["conf"])))
    return rows


a = load("data/out/detections_hires_ft5.csv")   # ft5 @960
b = load("data/out/detections_hires.csv")       # baseline @960
ia = {r[0]: r for r in a}
ib = {r[0]: r for r in b}

ts = []
t = START
while t <= END + 1e-6:
    ts.append(round(t, 1))
    t += 0.5

rows = []
for t in ts:
    ra, rb = ia.get(t), ib.get(t)
    hit_a = ra is not None
    hit_b = rb is not None
    best = None
    for r in (ra, rb):
        if r and (best is None or r[5] > best[5]):
            best = r
    rows.append({
        "time_s": t,
        "ft5_hit": int(hit_a), "ft5_conf": ra[5] if ra else 0.0,
        "ft5_side": max(ra[3], ra[4]) if ra else 0.0,
        "base_hit": int(hit_b), "base_conf": rb[5] if rb else 0.0,
        "base_side": max(rb[3], rb[4]) if rb else 0.0,
        "oracle_hit": int(hit_a or hit_b),
        "oracle_cx": best[1] if best else 0.0,
        "oracle_cy": best[2] if best else 0.0,
        "oracle_side": max(best[3], best[4]) if best else 0.0,
        "oracle_conf": best[5] if best else 0.0,
    })

OUT.mkdir(parents=True, exist_ok=True)
with (OUT / "oracle.csv").open("w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

print(f"oracle {len(rows)} mau, co bong {sum(r['oracle_hit'] for r in rows)} "
      f"({100 * sum(r['oracle_hit'] for r in rows) / len(rows):.1f}%)")
print("\nKHOANG KHONG CO BONG (>= 4s):")
runs = []
cur = None
for r in rows:
    if not r["oracle_hit"]:
        if cur is None:
            cur = [r["time_s"], r["time_s"]]
        else:
            cur[1] = r["time_s"]
    else:
        if cur:
            runs.append(cur)
            cur = None
if cur:
    runs.append(cur)
for s, e in runs:
    if e - s >= 4:
        print(f"  {s:7.1f} -> {e:7.1f}  ({e - s:5.1f}s)")

print("\nBox oracle > 28px (khi duong nho/nguoi):")
for r in rows:
    if r["oracle_hit"] and r["oracle_side"] > 28:
        print(f"  t={r['time_s']:7.1f} side={r['oracle_side']:6.1f} conf={r['oracle_conf']:.3f} "
              f"(ft5 {r['ft5_conf']:.2f} / base {r['base_conf']:.2f})")
