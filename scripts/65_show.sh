#!/usr/bin/env bash
set -uo pipefail
cd /home/lenovo/lab18
PY=.venv/bin/python
LAB=/mnt/e/Vinuni/TRACK-04/K5-L3-Track4-DAY18-DoHoangMinh-2A202603507-2DPerceptionVisionApp
echo "== cand_400 dets 425..445 =="
$PY "$LAB/scripts/64_show_dets.py" data/cand_400/detections.csv 425 445
echo "== cand_580 dets 600..640 =="
$PY "$LAB/scripts/64_show_dets.py" data/cand_580/detections.csv 600 640
echo "== cand_580 segments =="
cat data/cand_580/segments.json
