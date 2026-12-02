#!/usr/bin/env bash
# Quet TOAN video bang model nop o imgsz=960 (bong xa can do phan giai cao).
# Muc dich: tim cac khoang bong that su bien mat >= 10s de chon cua so demo.
set -uo pipefail
LAB=/mnt/e/Vinuni/TRACK-04/K5-L3-Track4-DAY18-DoHoangMinh-2A202603507-2DPerceptionVisionApp
cd /home/lenovo/lab18
mkdir -p data/full
.venv/bin/python "$LAB/src/detect_video.py" --video data/raw_match.mp4 \
  --model "$LAB/models/best.pt" --out data/full \
  --fps 1 --imgsz 960 --conf 0.10 --min-cut 999 --stills 0
