#!/usr/bin/env bash
# Chon nguong conf tren VAL (khong dung test) cho model truyen vao.
#   bash scripts/28_val_sweep.sh models/best_ft4.pt
set -uo pipefail
LAB=/mnt/e/Vinuni/TRACK-04/K5-L3-Track4-DAY18-DoHoangMinh-2A202603507-2DPerceptionVisionApp
cd /home/lenovo/lab18
PY=.venv/bin/python
MODEL=${1:-models/best.pt}
TAG=$(basename "$MODEL" .pt)
for c in 0.05 0.10 0.15 0.25 0.40; do
  $PY "$LAB/src/eval_detection.py" --model "$LAB/$MODEL" --data data/combined2 \
    --split val --imgsz 640 --conf "$c" --pred-conf 0.01 \
    --out "docs/_val_${TAG}_$c.txt" 2>&1 | grep -E "^all" | sed "s/^/conf $c  /"
done
