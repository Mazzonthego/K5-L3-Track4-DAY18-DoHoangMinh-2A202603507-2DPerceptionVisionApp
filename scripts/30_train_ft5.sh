#!/usr/bin/env bash
# Fine-tune lan 3: tu chinh weights baseline box2boxcam voi LR THAP (0.002),
# freeze khong dung, 2 epoch duoc cap boi time=0.25h. Muc tieu: vuot baseline zero-shot tren val.
set -uo pipefail
LAB=/mnt/e/Vinuni/TRACK-04/K5-L3-Track4-DAY18-DoHoangMinh-2A202603507-2DPerceptionVisionApp
cd /home/lenovo/lab18
PY=.venv/bin/python

$PY - <<'EOF'
import time
from ultralytics import YOLO
t0 = time.time()
m = YOLO("data/models/box2boxcam-ball-v1.0.pt")
m.train(data="data/combined2/dataset.yaml", imgsz=640, epochs=6, batch=4, workers=2,
        device="cpu", seed=42, time=0.25, cache=False, single_cls=True,
        project="runs", name="ball_ft5", exist_ok=True, plots=False, val=True,
        lr0=0.002, lrf=0.05, cos_lr=True, warmup_epochs=0.5, mosaic=0.2, close_mosaic=3,
        scale=0.3, fliplr=0.5, hsv_v=0.3, patience=4)
print(f"train xong sau {time.time()-t0:.0f}s")
EOF

BEST=runs/detect/runs/ball_ft5/weights/best.pt
[ -f "$BEST" ] || BEST=runs/detect/runs/ball_ft5/weights/last.pt
cp "$BEST" "$LAB/models/best_ft5.pt"
cp runs/detect/runs/ball_ft5/results.csv "$LAB/docs/train-log-ft5.csv"
echo "== xong: $BEST =="
ls -la "$LAB/models"
