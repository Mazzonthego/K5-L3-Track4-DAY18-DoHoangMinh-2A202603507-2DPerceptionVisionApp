#!/usr/bin/env bash
# Test nhanh pipeline detect + cat tren 60 giay dau bang model pretrained (imgsz 640).
set -euo pipefail
LAB=/mnt/e/Vinuni/TRACK-04/K5-L3-Track4-DAY18-DoHoangMinh-2A202603507-2DPerceptionVisionApp
cd /home/lenovo/lab18
PY=.venv/bin/python

time $PY "$LAB/src/detect_video.py" \
  --video data/raw_match.mp4 \
  --model data/models/box2boxcam-ball-v1.0.pt \
  --out data/out_test --fps 2 --imgsz 640 --max-seconds 60 --stills 3

python3 -c "import json;d=json.load(open('data/out_test/segments.json'));print(json.dumps(d['summary'],indent=1)[:900])"

time $PY "$LAB/src/cut_video.py" \
  --video data/raw_match.mp4 \
  --segments data/out_test/segments.json \
  --out data/out_test/trimmed.mp4 --max-seconds 40

ls -la data/out_test data/out_test/stills
