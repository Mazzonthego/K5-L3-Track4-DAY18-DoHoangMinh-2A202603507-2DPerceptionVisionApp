#!/usr/bin/env python3
"""In cac dong detections trong khoang thoi gian cho truoc."""
import csv
import sys

path, t0, t1 = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
with open(path, encoding="utf-8") as fh:
    for r in csv.DictReader(fh):
        t = float(r["time_s"])
        if t0 <= t <= t1:
            print(f"t={t:8.2f} cx={r['cx']:>7} cy={r['cy']:>7} "
                  f"w={r['w_px']:>6} h={r['h_px']:>6} conf={r['conf']}")
