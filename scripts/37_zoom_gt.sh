#!/usr/bin/env bash
# Zoom check cho cac moc thoi gian de gan nhan tay GT (bong co that hay khong).
set -uo pipefail
LAB=/mnt/e/Vinuni/TRACK-04/K5-L3-Track4-DAY18-DoHoangMinh-2A202603507-2DPerceptionVisionApp
cd /home/lenovo/lab18
PY=.venv/bin/python
SRC=$LAB/src/make_zoom_check.py
T=/mnt/c/Users/LENOVO/AppData/Local/Temp/opencode

run() {
  local tag=$1; shift
  $PY "$SRC" --video data/raw_match.mp4 --detections data/out/detections.csv \
    --out data/out --times "$1" >/dev/null 2>&1
  cp data/out/zoom_p1.jpg "$T/zoom_$tag.jpg"
  echo "OK $T/zoom_$tag.jpg  times=$1"
}

run A 1225,1240,1255,1268
run B 1280,1290,1300,1315
run C 1425,1440,1455,1470
run D 1485,1495,1360,1380
run E 1200,1215,1390,1400
ls -la "$T"/zoom_?.jpg
