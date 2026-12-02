#!/usr/bin/env bash
set -uo pipefail
cd /home/lenovo/lab18
PY=.venv/bin/python
LAB=/mnt/e/Vinuni/TRACK-04/K5-L3-Track4-DAY18-DoHoangMinh-2A202603507-2DPerceptionVisionApp
for d in 400 60 860 580; do
  echo "===== cand2_$d ====="
  $PY "$LAB/scripts/62_inspect.py" "data/cand2_$d/timeline.csv"
  echo
done
