#!/usr/bin/env bash
# Buoc 5: do tren tap test (public test + own test) cho model da fine-tune,
# va do baseline pretrained tren cung tap de so sanh.
set -euo pipefail
LAB=/mnt/e/Vinuni/TRACK-04/K5-L3-Track4-DAY18-DoHoangMinh-2A202603507-2DPerceptionVisionApp
cd /home/lenovo/lab18
PY=.venv/bin/python

echo "== fine-tuned model =="
$PY "$LAB/src/eval_detection.py" \
  --model "$LAB/models/best.pt" --data data/combined2 \
  --imgsz 640 --conf 0.25 --out "$LAB/docs/test-metrics.txt"

echo "== baseline zero-shot (box2boxcam, chua fine-tune tren data nay) =="
$PY "$LAB/src/eval_detection.py" \
  --model data/models/box2boxcam-ball-v1.0.pt --data data/combined2 \
  --imgsz 640 --conf 0.25 --out "$LAB/docs/test-metrics-baseline.txt"

echo "== so sanh =="
grep -E 'Kết quả test' "$LAB/docs/test-metrics.txt" | head -8
echo "---"
grep -E 'Kết quả test' "$LAB/docs/test-metrics-baseline.txt" | head -8
