#!/usr/bin/env bash
# Do tren test voi model/conf da chot tren val, va lay 3 anh loi.
#   bash scripts/30_test_eval.sh models/best_ft4.pt 0.15
set -euo pipefail
LAB=/mnt/e/Vinuni/TRACK-04/K5-L3-Track4-DAY18-DoHoangMinh-2A202603507-2DPerceptionVisionApp
cd /home/lenovo/lab18
PY=.venv/bin/python
MODEL=${1:-models/best.pt}
CONF=${2:-0.25}
echo "== test: $MODEL conf=$CONF =="
$PY "$LAB/src/eval_detection.py" --model "$LAB/$MODEL" --data data/combined2 \
  --split test --imgsz 640 --conf "$CONF" --out "$LAB/docs/test-metrics.txt"
echo "== anh loi =="
$PY "$LAB/src/make_errors.py" --model "$LAB/$MODEL" --data data/combined2 \
  --out "$LAB/docs/errors" --imgsz 640 --conf "$CONF"
