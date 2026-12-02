#!/usr/bin/env bash
# Buoc 3-4: split own theo thoi gian, gop dataset, bat dau train (co time cap).
set -euo pipefail
LAB=/mnt/e/Vinuni/TRACK-04/K5-L3-Track4-DAY18-DoHoangMinh-2A202603507-2DPerceptionVisionApp
cd /home/lenovo/lab18
PY=.venv/bin/python

echo "== split own theo thoi gian =="
$PY "$LAB/src/split_own.py" --root data/own --ratio 0.67 --gap 2 --force

echo "== build combined (subset cho CPU) =="
$PY "$LAB/src/build_combined.py" --public data/box2boxcam --own data/own \
  --out data/combined --max-train 400 --max-val 150

echo "== bat dau train (time cap 13 phut) =="
mkdir -p runs
$PY - <<'EOF'
from ultralytics import YOLO
m = YOLO("data/models/box2boxcam-ball-v1.0.pt")
m.train(data="data/combined/dataset.yaml", imgsz=640, epochs=10, batch=2, workers=2,
        device="cpu", patience=3, seed=42, time=0.22, cache=False,
        project="runs", name="ball_ft", exist_ok=True, plots=False, val=True,
        lr0=0.002, lrf=0.05, cos_lr=True, warmup_epochs=1.0, mosaic=0.3, close_mosaic=2)
EOF

cp runs/ball_ft/weights/best.pt "$LAB/models/best.pt"
cp runs/ball_ft/results.csv "$LAB/docs/train-log.csv"
echo "== xong train =="
ls -la "$LAB/models"
