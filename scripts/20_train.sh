#!/usr/bin/env bash
# Buoc 4: gop dataset va fine-tune yolo26n tren CPU (nhe, vua 8GB RAM).
set -uo pipefail
LAB=/mnt/e/Vinuni/TRACK-04/K5-L3-Track4-DAY18-DoHoangMinh-2A202603507-2DPerceptionVisionApp
cd /home/lenovo/lab18
PY=.venv/bin/python

echo "== doi val labels tai xong =="
for i in $(seq 1 60); do
  n=$(ls data/box2boxcam/labels/val 2>/dev/null | wc -l)
  if [ "$n" -ge 292 ] || ! pgrep -f "hf download" >/dev/null; then break; fi
  sleep 5
done
echo "val labels: $(ls data/box2boxcam/labels/val | wc -l)"

echo "== build combined =="
$PY "$LAB/src/build_combined.py" --public data/box2boxcam --own data/own \
  --out data/combined2 --max-train 400 --max-val 150 2>&1 | tail -6

echo "== train yolo26n @640 batch4 =="
$PY - <<'EOF'
import time
from ultralytics import YOLO
t0 = time.time()
m = YOLO("yolo26n.pt")
m.train(data="data/combined2/dataset.yaml", imgsz=640, epochs=12, batch=4, workers=2,
        device="cpu", seed=42, time=0.20, cache=False, single_cls=True,
        project="runs", name="ball_ft2", exist_ok=True, plots=False, val=True,
        lr0=0.01, lrf=0.02, cos_lr=True, warmup_epochs=1.0, mosaic=0.2, close_mosaic=2,
        scale=0.4, fliplr=0.5, hsv_v=0.5, patience=5, dropout=0.0)
print(f"train xong sau {time.time()-t0:.0f}s")
EOF

BEST=runs/detect/runs/ball_ft2/weights/best.pt
[ -f "$BEST" ] || BEST=runs/detect/runs/ball_ft2/weights/last.pt
cp "$BEST" "$LAB/models/best.pt"
cp runs/detect/runs/ball_ft2/results.csv "$LAB/docs/train-log.csv"
echo "== xong: $BEST =="
ls -la "$LAB/models"
