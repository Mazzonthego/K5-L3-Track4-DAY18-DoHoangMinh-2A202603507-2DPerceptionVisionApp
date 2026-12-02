#!/usr/bin/env bash
# Quet CV (khong YOLO) vung demo 400..700 de doi chieu khoang mat bong.
set -uo pipefail
LAB=/mnt/e/Vinuni/TRACK-04/K5-L3-Track4-DAY18-DoHoangMinh-2A202603507-2DPerceptionVisionApp
cd /home/lenovo/lab18
PY=.venv/bin/python
$PY "$LAB/src/find_ball_cv.py" --video data/raw_match.mp4 --start 400 --duration 300 \
  --fps 2 --out data/out/cv_ball.csv
