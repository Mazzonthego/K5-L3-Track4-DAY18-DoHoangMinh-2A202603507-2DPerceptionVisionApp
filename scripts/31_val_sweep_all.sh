#!/usr/bin/env bash
# Sweep val cho ft5 (fine-tune LR thap tu baseline) va ft4, de chon model + conf.
set -uo pipefail
LAB=/mnt/e/Vinuni/TRACK-04/K5-L3-Track4-DAY18-DoHoangMinh-2A202603507-2DPerceptionVisionApp
cd /home/lenovo/lab18
PY=.venv/bin/python

echo "== ft5 (fine-tune tu baseline, lr0=0.002, 2 epoch) =="
$PY "$LAB/src/sweep_conf.py" --model "$LAB/models/best_ft5.pt" --data data/combined2 \
  --split val --imgsz 640 --out "$LAB/docs/val-sweep-ft5.txt"

echo "== ft4 (fine-tune tu baseline, lr0=0.01, 1 epoch) =="
$PY "$LAB/src/sweep_conf.py" --model "$LAB/models/best_ft4.pt" --data data/combined2 \
  --split val --imgsz 640 --out "$LAB/docs/val-sweep-ft4.txt"

echo "== baseline =="
$PY "$LAB/src/sweep_conf.py" --model data/models/box2boxcam-ball-v1.0.pt --data data/combined2 \
  --split val --imgsz 640 --out "$LAB/docs/val-sweep-baseline.txt"
