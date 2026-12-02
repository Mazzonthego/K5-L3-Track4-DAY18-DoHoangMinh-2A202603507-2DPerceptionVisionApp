#!/usr/bin/env bash
# Chay lai 4 cua so ung vien voi logic debounce moi (confirm=2).
set -uo pipefail
LAB=/mnt/e/Vinuni/TRACK-04/K5-L3-Track4-DAY18-DoHoangMinh-2A202603507-2DPerceptionVisionApp
cd /home/lenovo/lab18
PY=.venv/bin/python
for w in "400 100" "60 100" "860 100" "580 100"; do
  set -- $w
  ST=$1; DU=$2
  echo "===== window $ST + $DU ====="
  mkdir -p "data/cand2_$ST"
  $PY "$LAB/src/detect_video.py" --video data/raw_match.mp4 --model "$LAB/models/best.pt" \
    --out "data/cand2_$ST" --fps 2 --imgsz 960 --conf 0.10 \
    --start "$ST" --max-seconds "$DU" --stills 0 2>&1 | tail -3
done
