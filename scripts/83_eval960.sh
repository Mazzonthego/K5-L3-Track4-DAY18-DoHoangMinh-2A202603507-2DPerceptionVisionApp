#!/usr/bin/env bash
# Do lai tren VAL va TEST o imgsz=960 (dung do phan giai app that su su dung).
# conf van chot 0.10 tren VAL.
set -uo pipefail
LAB=/mnt/e/Vinuni/TRACK-04/K5-L3-Track4-DAY18-DoHoangMinh-2A202603507-2DPerceptionVisionApp
cd /home/lenovo/lab18
PY=.venv/bin/python

echo "== val sweep ft5 @960 =="
$PY "$LAB/src/sweep_conf.py" --model "$LAB/models/best.pt" --data data/combined2 \
  --split val --imgsz 960 --out "$LAB/docs/val-sweep-ft5-imgsz960.txt"

echo "== test ft5 @960 conf 0.10 =="
$PY "$LAB/src/eval_detection.py" --model "$LAB/models/best.pt" --data data/combined2 \
  --split test --imgsz 960 --conf 0.10 --out "$LAB/docs/test-metrics-imgsz960.txt"

echo "== test baseline @960 conf 0.25 =="
$PY "$LAB/src/eval_detection.py" --model data/models/box2boxcam-ball-v1.0.pt \
  --data data/combined2 --split test --imgsz 960 --conf 0.25 \
  --out "$LAB/docs/test-metrics-baseline-imgsz960.txt"

echo "== xong =="
cat "$LAB/docs/test-metrics-imgsz960.txt"
