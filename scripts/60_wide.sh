#!/usr/bin/env bash
# Soat bang mat 4 khoang mat bong >= 8s tim duoc o full scan (imgsz 960).
set -uo pipefail
LAB=/mnt/e/Vinuni/TRACK-04/K5-L3-Track4-DAY18-DoHoangMinh-2A202603507-2DPerceptionVisionApp
cd /home/lenovo/lab18
PY=.venv/bin/python
$PY "$LAB/src/zoom_wide.py" --video data/raw_match.mp4 --out data/out --prefix wideA \
  --times 70,76,82,88 --crop 420 --zoom 480
$PY "$LAB/src/zoom_wide.py" --video data/raw_match.mp4 --out data/out --prefix wideB \
  --times 426,434,440,446 --crop 420 --zoom 480
$PY "$LAB/src/zoom_wide.py" --video data/raw_match.mp4 --out data/out --prefix wideC \
  --times 614,620,626,632 --crop 420 --zoom 480
$PY "$LAB/src/zoom_wide.py" --video data/raw_match.mp4 --out data/out --prefix wideD \
  --times 890,896,902,908 --crop 420 --zoom 480
