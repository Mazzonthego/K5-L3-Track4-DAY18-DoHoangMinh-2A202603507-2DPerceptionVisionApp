#!/usr/bin/env bash
# Cua so demo moi: 400..700s (chua 2 khoang mat bong that 430-442 va 618-627).
set -uo pipefail
LAB=/mnt/e/Vinuni/TRACK-04/K5-L3-Track4-DAY18-DoHoangMinh-2A202603507-2DPerceptionVisionApp
cd /home/lenovo/lab18
PY=.venv/bin/python
mkdir -p data/demo400
$PY "$LAB/src/detect_video.py" --video data/raw_match.mp4 --model "$LAB/models/best.pt" \
  --out data/demo400 --fps 2 --imgsz 960 --conf 0.10 \
  --start 400 --max-seconds 300 --stills 6 2>&1 | tail -4
