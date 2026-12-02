#!/usr/bin/env bash
# Quet lai cac khoang YOLO bao "mat bong" bang 2 model @ imgsz 1280, conf 0.05
# de kiem chung khoang do co that su khong co bong hay khong.
set -uo pipefail
LAB=/mnt/e/Vinuni/TRACK-04/K5-L3-Track4-DAY18-DoHoangMinh-2A202603507-2DPerceptionVisionApp
cd /home/lenovo/lab18
PY=.venv/bin/python
for w in "420 30" "580 40" "610 30" "68 25" "888 25"; do
  set -- $w
  ST=$1; DU=$2
  for m in ft5 base; do
    if [ "$m" = "ft5" ]; then MODEL="$LAB/models/best.pt"; else MODEL="data/models/box2boxcam-ball-v1.0.pt"; fi
    $PY "$LAB/src/make_hires_scan.py" --video data/raw_match.mp4 --model "$MODEL" \
      --out "data/out/v1280_${m}_${ST}.csv" --start "$ST" --duration "$DU" --fps 2 \
      --imgsz 1280 --conf 0.05
  done
done
