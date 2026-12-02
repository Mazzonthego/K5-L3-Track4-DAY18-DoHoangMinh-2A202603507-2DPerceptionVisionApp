#!/usr/bin/env python3
"""In cac dong detection trong khoang thoi gian cho de soi bang mat."""
from __future__ import annotations

import csv
import sys

path = sys.argv[1]
lo = float(sys.argv[2])
hi = float(sys.argv[3])
with open(path, encoding="utf-8") as fh:
    for r in csv.DictReader(fh):
        t = float(r["time_s"])
        if lo <= t <= hi:
            print(f"t={t:7.1f} cx={float(r['cx']):7.1f} cy={float(r['cy']):7.1f} "
                  f"w={float(r['w_px']):5.1f} h={float(r['h_px']):5.1f} "
                  f"conf={float(r['conf']):.3f} n={r.get('n_boxes')}")
