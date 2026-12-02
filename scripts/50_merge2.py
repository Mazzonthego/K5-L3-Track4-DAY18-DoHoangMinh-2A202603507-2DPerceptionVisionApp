#!/usr/bin/env python3
"""Gop 2 nguon detect (ft5@640, ft5@960, baseline@960) va tim khoang KHONG co bong.

Output:
  data/out/merged_dets.csv   - bang thoi gian 2fps: co ball o dau
  data/out/gap_candidates.txt- cac khoang trong >= 3s de nguoi soat bang mat
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

START = float(sys.argv[1]) if len(sys.argv) > 1 else 1180.0
END = float(sys.argv[2]) if len(sys.argv) > 2 else 1480.0
OUT = Path("data/out")


def load(path: str, key: str = "time_s"):
    out = []
    p = Path(path)
    if not p.exists():
        return out
    with p.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            t = float(r[key])
            if START <= t <= END:
                out.append((round(t, 1), float(r["cx"]), float(r["cy"]),
                            float(r["w_px"]), float(r["h_px"]), float(r["conf"])))
    return out


srcs = {
    "ft5_640": load("data/out/detections.csv"),
    "ft5_960": load("data/out/detections_hires_ft5.csv"),
    "base_960": load("data/out/detections_hires.csv"),
}
for k, v in srcs.items():
    print(f"{k}: {len(v)} detect")

ts = []
t = START
while t <= END + 1e-6:
    ts.append(round(t, 1))
    t += 0.5

idx = {k: {r[0]: r for r in v} for k, v in srcs.items()}

merged = []
for t in ts:
    row = {"time_s": t}
    any_hit = False
    for k in srcs:
        hit = idx[k].get(t)
        row[f"{k}_hit"] = 1 if hit else 0
        row[f"{k}_conf"] = hit[5] if hit else 0.0
        row[f"{k}_side"] = max(hit[3], hit[4]) if hit else 0.0
        row[f"{k}_cx"] = hit[1] if hit else 0.0
        row[f"{k}_cy"] = hit[2] if hit else 0.0
        any_hit = any_hit or bool(hit)
    row["any_hit"] = 1 if any_hit else 0
    merged.append(row)

OUT.mkdir(parents=True, exist_ok=True)
with (OUT / "merged_dets.csv").open("w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(merged[0].keys()))
    w.writeheader()
    w.writerows(merged)

print("\n== KHOANG KHONG CO DETECT NAO (>= 3s) ==")
runs = []
cur = None
for r in merged:
    if not r["any_hit"]:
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
    if e - s >= 3:
        print(f"  {s:7.1f} -> {e:7.1f}  ({e - s:5.1f}s)")

print("\n== CHI 1 NGUON HIT (de xem phinh) ==")
for r in merged:
    hits = [k for k in srcs if r[f"{k}_hit"]]
    if len(hits) == 1:
        k = hits[0]
        print(f"  t={r['time_s']:7.1f} only={k:9s} conf={r[f'{k}_conf']:.3f} side={r[f'{k}_side']:5.1f}")
