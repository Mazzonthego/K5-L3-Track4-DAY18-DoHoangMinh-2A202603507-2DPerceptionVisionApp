#!/usr/bin/env python3
"""In timeline quanh cac moc thoi gian de gan nhan tay."""
import sys
import pandas as pd

START = float(sys.argv[1]) if len(sys.argv) > 1 else 1180.0
END = float(sys.argv[2]) if len(sys.argv) > 2 else 1480.0

t = pd.read_csv("data/out/timeline.csv")
t["t_abs"] = t["time_s"]
cols = [c for c in ["t_abs", "detected", "inside_pitch", "outside_pitch", "speed_px_s",
                    "missing_s", "static_s", "cam_dx_px", "cam_dy_px", "state"] if c in t.columns]
sub = t[(t.t_abs >= START) & (t.t_abs <= END)][cols]
pd.set_option("display.width", 200)
pd.set_option("display.max_rows", 400)
for _, r in sub.iterrows():
    print(" ".join(f"{c}={r[c]}" for c in cols))
