#!/usr/bin/env bash
# Phong to cac vi tri baseline@1280 cho thay trong khoang 588..606 (nghi ngo cut sai).
set -uo pipefail
LAB=/mnt/e/Vinuni/TRACK-04/K5-L3-Track4-DAY18-DoHoangMinh-2A202603507-2DPerceptionVisionApp
cd /home/lenovo/lab18
PY=.venv/bin/python
$PY "$LAB/src/crop_at.py" --video data/raw_match.mp4 --out data/out --prefix dotA \
  --spec 588.5:458:241,590:428:232,594:418:225,595:397:225,598.5:406:224,603.5:378:230,605:366:226,607.5:412:219 \
  --crop 110 --zoom 380 --cols 4
