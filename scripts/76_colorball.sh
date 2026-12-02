#!/usr/bin/env bash
# Quet mau CAM de lay GT doc lap (khong dung YOLO) cho cua so demo 400..700.
set -uo pipefail
LAB=/mnt/e/Vinuni/TRACK-04/K5-L3-Track4-DAY18-DoHoangMinh-2A202603507-2DPerceptionVisionApp
cd /home/lenovo/lab18
PY=.venv/bin/python
$PY "$LAB/src/find_ball_color.py" --video data/raw_match.mp4 --start 400 --duration 300 \
  --fps 2 --out data/out/color_ball_400.csv
$PY "$LAB/src/find_ball_color.py" --video data/raw_match.mp4 --start 60 --duration 100 \
  --fps 2 --out data/out/color_ball_60.csv
$PY "$LAB/src/find_ball_color.py" --video data/raw_match.mp4 --start 860 --duration 100 \
  --fps 2 --out data/out/color_ball_860.csv
