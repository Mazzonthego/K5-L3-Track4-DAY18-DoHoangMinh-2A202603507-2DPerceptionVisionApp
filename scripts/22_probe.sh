#!/usr/bin/env bash
# Do nhanh ca mot doan dai de tim cua so co doan bong ngoai cuoc.
#   bash scripts/22_probe.sh 600 600 1     # start=600s, dai 600s, 1 fps
set -uo pipefail
LAB=/mnt/e/Vinuni/TRACK-04/K5-L3-Track4-DAY18-DoHoangMinh-2A202603507-2DPerceptionVisionApp
cd /home/lenovo/lab18
START=${1:-600}
DUR=${2:-600}
FPS=${3:-1}
OUT=${4:-data/probe}
.venv/bin/python "$LAB/src/detect_video.py" \
  --video data/raw_match.mp4 --model "$LAB/models/best.pt" --out "$OUT" \
  --fps "$FPS" --imgsz 640 --conf 0.25 --start "$START" --max-seconds "$DUR" --stills 0
