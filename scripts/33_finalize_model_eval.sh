#!/usr/bin/env bash
# Dong goi weights cuoi + do tren test tach rieng (model fine-tune ft5, conf chon tren val).
set -uo pipefail
LAB=/mnt/e/Vinuni/TRACK-04/K5-L3-Track4-DAY18-DoHoangMinh-2A202603507-2DPerceptionVisionApp
cd /home/lenovo/lab18
PY=.venv/bin/python

echo "== chon model theo VAL: ft5 (fine-tune tu baseline, lr0=0.002, 2 epoch) =="
cp "$LAB/models/best_ft5.pt" "$LAB/models/best.pt"
cp "$LAB/models/best_ft5.pt" /home/lenovo/lab18/models/best.pt
cp "$LAB/docs/train-log-ft5.csv" "$LAB/docs/train-log.csv"
rm -f "$LAB/models/best_ft4.pt"
cp /home/lenovo/lab18/models/best_ft3_yolo26n.pt "$LAB/models/best_ft3_yolo26n.pt"
cp "$LAB/docs/test-metrics.txt" "$LAB/docs/test-metrics-ft3-yolo26n.txt"

echo "== do tren TEST (396 public + 40 own), conf=0.10 (chon tren val) =="
$PY "$LAB/src/eval_detection.py" --model "$LAB/models/best.pt" --data data/combined2 \
  --split test --imgsz 640 --conf 0.10 --out "$LAB/docs/test-metrics.txt"

echo "== do lai baseline o conf=0.25 de so sanh cung nguong chon tren val =="
$PY "$LAB/src/eval_detection.py" --model data/models/box2boxcam-ball-v1.0.pt \
  --data data/combined2 --split test --imgsz 640 --conf 0.25 \
  --out "$LAB/docs/test-metrics-baseline.txt"

echo "== so sanh =="
for f in test-metrics.txt test-metrics-baseline.txt test-metrics-ft3-yolo26n.txt; do
  echo "--- $f"; grep -E "Kết quả test" "$LAB/docs/$f" | head -8
done
ls -la "$LAB/models"
