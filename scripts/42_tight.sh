#!/usr/bin/env bash
# Crop rat sat + phong to 8 lan de kiem chung box co that la bong hay vat the nho.
set -uo pipefail
LAB=/mnt/e/Vinuni/TRACK-04/K5-L3-Track4-DAY18-DoHoangMinh-2A202603507-2DPerceptionVisionApp
cd /home/lenovo/lab18
PY=.venv/bin/python
SRC=$LAB/src/make_zoom_check.py
T=/mnt/c/Users/LENOVO/AppData/Local/Temp/opencode

run() {
  local tag=$1; local times=$2
  $PY "$SRC" --video data/raw_match.mp4 --detections data/out/detections.csv \
    --out data/out --times "$times" --crop 120 --zoom 480 >/dev/null 2>&1
  cp data/out/zoom_p1.jpg "$T/tight_$tag.jpg"
  echo "OK tight_$tag.jpg times=$times"
}

run bag 1240,1236,1245
run lost2 1263,1260,1268
run cut3 1430,1437,1442
run real 1255,1252,1277
