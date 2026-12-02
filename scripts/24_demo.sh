#!/usr/bin/env bash
# Chay pipeline tren cua so demo va xuat artefacts vao docs/demo.
#   bash scripts/24_demo.sh 660 240 2 640 0.10
set -uo pipefail
LAB=/mnt/e/Vinuni/TRACK-04/K5-L3-Track4-DAY18-DoHoangMinh-2A202603507-2DPerceptionVisionApp
cd /home/lenovo/lab18
START=${1:-660}
DUR=${2:-240}
FPS=${3:-2}
IMGSZ=${4:-640}
CONF=${5:-0.10}
PY=.venv/bin/python
mkdir -p "$LAB/docs/demo"

echo "== detect $START..$((START+DUR))s @ ${FPS}fps imgsz=$IMGSZ conf=$CONF =="
$PY "$LAB/src/detect_video.py" --video data/raw_match.mp4 --model "$LAB/models/best.pt" \
  --out data/out --fps "$FPS" --imgsz "$IMGSZ" --conf "$CONF" \
  --start "$START" --max-seconds "$DUR" --stills 4 || exit 1

cp data/out/segments.json data/out/timeline.csv data/out/detections.csv "$LAB/docs/demo/"
rm -rf "$LAB/docs/demo/stills"
cp -r data/out/stills "$LAB/docs/demo/stills"

echo "== cat video =="
$PY "$LAB/src/cut_video.py" --video data/raw_match.mp4 --segments data/out/segments.json \
  --out "$LAB/docs/demo/demo-cut.mp4" --max-seconds 40 --crf 27 --scale 854 || exit 1
ls -la "$LAB/docs/demo"
