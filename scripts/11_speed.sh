#!/usr/bin/env bash
# Do toc do train CPU voi yolo26n/yolo11n o imgsz nho, de chon cau hinh.
set -uo pipefail
cd /home/lenovo/lab18
PY=.venv/bin/python

$PY - <<'EOF'
import time, torch
from ultralytics import YOLO
torch.set_num_threads(4)
for name in ("yolo26n.pt", "yolo11n.pt"):
    try:
        m = YOLO(name)
        print(f"{name}: OK, params={sum(p.numel() for p in m.model.parameters())/1e6:.2f}M")
    except Exception as e:
        print(f"{name}: FAIL {type(e).__name__} {e}")
EOF
