#!/usr/bin/env python3
"""Ket hop 2 nguon detect (ft5 @640 va baseline @960) de xac dinh khoang co/khong co bong.

In cac dai >= 6 giay khong co detect nao (ung vien cho "bong ngoai cuoc"), kem thong ke
kich thuoc box de phan biet bong that voi vat the nho.
"""
import csv
import sys

START = float(sys.argv[1]) if len(sys.argv) > 1 else 1180.0
END = float(sys.argv[2]) if len(sys.argv) > 2 else 1480.0


def load(path, key="time_s"):
    out = []
    with open(path, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            t = float(r[key])
            if START <= t <= END:
                out.append((t, float(r["w_px"]), float(r["h_px"]), float(r["conf"])))
    return out


hi = load("data/out/detections_hires.csv")
lo = load("data/out/detections.csv")
print(f"hires(960) detect: {len(hi)}   ft5(640) detect: {len(lo)}")

hi_times = {round(t, 1) for t, *_ in hi}
lo_times = {round(t, 1) for t, *_ in lo}

# Chuoi mau 2 fps: 1180, 1180.5, ...
ts = []
t = START
while t <= END:
    ts.append(round(t, 1))
    t += 0.5

print("\nKhoang KHONG co detect (>= 6 s) - nguon: hires / ft5 / ca hai:")
runs = []
cur = None
for t in ts:
    h = t in hi_times
    l = t in lo_times
    if not h and not l:
        if cur is None:
            cur = [t, t, h, l]
        else:
            cur[1] = t
    else:
        if cur:
            runs.append(cur)
            cur = None
if cur:
    runs.append(cur)
for s, e, *_ in runs:
    if e - s >= 6:
        print(f"  {s:7.1f} -> {e:7.1f}   ({e - s:5.1f}s)")

print("\nChi HIRES co (ft5 bo sot) - >= 6 s:")
runs = []
cur = None
for t in ts:
    h = t in hi_times
    l = t in lo_times
    if h and not l:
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
    if e - s >= 6:
        print(f"  {s:7.1f} -> {e:7.1f}   ({e - s:5.1f}s)")

print("\nChi FT5 co, hires khong - >= 6 s:")
runs = []
cur = None
for t in ts:
    h = t in hi_times
    l = t in lo_times
    if l and not h:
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
    if e - s >= 6:
        print(f"  {s:7.1f} -> {e:7.1f}   ({e - s:5.1f}s)")

print("\nKich thuoc box hires (> 28 px = khi duong nho/nguoi):")
big = [(t, max(w, h), c) for t, w, h, c in hi if max(w, h) > 28]
for t, s, c in big:
    print(f"  t={t:7.1f} side={s:5.1f} conf={c:.3f}")
print(f"  (tong {len(big)}/{len(hi)})")
