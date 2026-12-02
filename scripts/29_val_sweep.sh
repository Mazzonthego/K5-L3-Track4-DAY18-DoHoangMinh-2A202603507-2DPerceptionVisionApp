#!/usr/bin/env bash
# Chon nguong conf tren VAL cho 2 model ung vien: ft4 (fine-tune tu baseline) va baseline.
set -uo pipefail
LAB=/mnt/e/Vinuni/TRACK-04/K5-L3-Track4-DAY18-DoHoangMinh-2A202603507-2DPerceptionVisionApp
cd /home/lenovo/lab18
PY=.venv/bin/python

echo "== ft4 (fine-tune 1 epoch tu box2boxcam) =="
$PY "$LAB/src/sweep_conf.py" --model "$LAB/models/best.pt" --data data/combined2 \
  --split val --imgsz 640 --out "$LAB/docs/val-sweep-ft4.txt"

echo "== baseline box2boxcam =="
$PY "$LAB/src/sweep_conf.py" --model data/models/box2boxcam-ball-v1.0.pt --data data/combined2 \
  --split val --imgsz 640 --out "$LAB/docs/val-sweep-baseline.txt"

echo "== ft3 (yolo26n 3 epoch, yeu) =="
$PY "$LAB/src/sweep_conf.py" --model "$LAB/models/best_ft3_yolo26n.pt" --data data/combined2 \
  --split val --imgsz 640 --out "$LAB/docs/val-sweep-ft3.txt"
