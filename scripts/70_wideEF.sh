#!/usr/bin/env bash
# Soat bang mat khoang 585..612 (cut moi sinh ra sau debounce).
set -uo pipefail
LAB=/mnt/e/Vinuni/TRACK-04/K5-L3-Track4-DAY18-DoHoangMinh-2A202603507-2DPerceptionVisionApp
cd /home/lenovo/lab18
PY=.venv/bin/python
$PY "$LAB/src/zoom_wide.py" --video data/raw_match.mp4 --out data/out --prefix wideE \
  --times 586,592,598,604 --crop 420 --zoom 480
$PY "$LAB/src/zoom_wide.py" --video data/raw_match.mp4 --out data/out --prefix wideF \
  --times 608,612,616,620 --crop 420 --zoom 480
