#!/usr/bin/env bash
# Quet cua so demo bang model baseline imgsz=960 de dinh vi ball (phuc vu gan nhan tay GT).
set -uo pipefail
LAB=/mnt/e/Vinuni/TRACK-04/K5-L3-Track4-DAY18-DoHoangMinh-2A202603507-2DPerceptionVisionApp
cd /home/lenovo/lab18
.venv/bin/python "$LAB/src/make_hires_scan.py" \
  --video data/raw_match.mp4 --model data/models/box2boxcam-ball-v1.0.pt \
  --out data/out/detections_hires.csv --start 1180 --duration 300 --fps 2 --imgsz 960 --conf 0.25
