#!/usr/bin/env bash
# Buoc 4 (lan 2): gop dataset dung nhan + fine-tune yolo26n tren CPU.
set -uo pipefail
LAB=/mnt/e/Vinuni/TRACK-04/K5-L3-Track4-DAY18-DoHoangMinh-2A202603507-2DPerceptionVisionApp
cd /home/lenovo/lab18
PY=.venv/bin/python

rm -rf data/combined2
echo "== build combined =="
$PY "$LAB/src/build_combined.py" --public data/box2boxcam --own data/own \
  --out data/combined2 --max-train 400 --max-val 140 2>&1 | tail -6

echo "== kiem tra nhan =="
$PY - <<'EOF'
from pathlib import Path
for s in ("train", "val", "test"):
    d = Path("data/combined2/labels") / s
    files = list(d.glob("*.txt"))
    nz = [f for f in files if f.stat().st_size > 2]
    print(f"{s}: {len(files)} label, {len(nz)} co box")
EOF

echo "== holy grail: train =="
$PY - <<'EOF'
import time
from ultralytics import YOLO
t0 = time.time()
m = YOLO("yolo26n.pt")
m.train(data="data/combined2/dataset.yaml", imgsz=640, epochs=20, batch=4, workers=2,
        device="cpu", seed=42, time=0.17, cache=False, single_cls=True,
        project="runs", name="ball_ft3", exist_ok=True, plots=False, val=True,
        lr0=0.01, lrf=0.02, cos_lr=True, warmup_epochs=1.0, mosaic=0.2, close_mosaic=2,
        scale=0.4, fliplr=0.5, hsv_v=0.5, patience=8)
print(f"train xong sau {time.time()-t0:.0f}s")
EOF

BEST=runs/detect/runs/ball_ft3/weights/best.pt
[ -f "$BEST" ] || BEST=runs/detect/runs/ball_ft3/weights/last.pt
cp "$BEST" "$LAB/models/best.pt"
cp runs/detect/runs/ball_ft3/results.csv "$LAB/docs/train-log.csv"
echo "== xong: $BEST =="
ls -la "$LAB/models"
