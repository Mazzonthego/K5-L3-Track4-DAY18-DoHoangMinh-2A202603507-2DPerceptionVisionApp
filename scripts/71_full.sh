#!/usr/bin/env bash
# Soat toan khung hinh trong khoang cho de gan nhan tay GT (bong co that hay khong).
set -uo pipefail
LAB=/mnt/e/Vinuni/TRACK-04/K5-L3-Track4-DAY18-DoHoangMinh-2A202603507-2DPerceptionVisionApp
cd /home/lenovo/lab18
PY=.venv/bin/python
$PY "$LAB/src/zoom_full.py" --video data/raw_match.mp4 --out data/out --prefix fullA \
  --times 425,432,438,444 --width 820
$PY "$LAB/src/zoom_full.py" --video data/raw_match.mp4 --out data/out --prefix fullB \
  --times 594,600,606,612 --width 820
$PY "$LAB/src/zoom_full.py" --video data/raw_match.mp4 --out data/out --prefix fullC \
  --times 616,622,628,634 --width 820
