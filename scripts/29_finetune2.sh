#!/usr/bin/env bash
# Fine-tune tiep tu model bong co san (box2boxcam, 1 class ball) tren data cua minh.
# Ly do: yolo26n tu COCO chi train 3 epoch CPU -> recall 0.041, kem hon zero-shot 0.324.
# Khoi tao tu checkpoint da hoc bong, lr nho, mosaic tat (it epoch).
set -euo pipefail
LAB=/mnt/e/Vinuni/TRACK-04/K5-L3-Track4-DAY18-DoHoangMinh-2A202603507-2DPerceptionVisionApp
cd /home/lenovo/lab18
.venv/bin/python - <<'PY'
from ultralytics import YOLO
m = YOLO("data/models/box2boxcam-ball-v1.0.pt")
m.train(data="data/combined2/dataset.yaml", imgsz=640, epochs=8, batch=4, workers=2,
        device="cpu", seed=42, time=0.15, single_cls=True, project="runs", name="ball_ft4",
        lr0=0.002, lrf=0.05, cos_lr=True, warmup_epochs=0.5, mosaic=0.0, scale=0.3,
        fliplr=0.5, hsv_v=0.4, patience=4, plots=False, exist_ok=True)
PY
cp runs/detect/runs/ball_ft4/weights/best.pt "$LAB/models/best_ft4.pt"
cp runs/detect/runs/ball_ft4/results.csv "$LAB/docs/train-log-ft4.csv"
ls -la "$LAB/models"
