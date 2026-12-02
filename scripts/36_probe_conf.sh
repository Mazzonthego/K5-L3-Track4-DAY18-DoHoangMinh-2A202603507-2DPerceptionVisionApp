#!/usr/bin/env bash
# So sanh nhanh 2 nguong conf tren cua so demo (logic cat moi).
set -uo pipefail
LAB=/mnt/e/Vinuni/TRACK-04/K5-L3-Track4-DAY18-DoHoangMinh-2A202603507-2DPerceptionVisionApp
cd /home/lenovo/lab18
PY=.venv/bin/python
START=${1:-1180}
DUR=${2:-300}
for c in 0.05 0.10; do
  echo "===== conf=$c ====="
  $PY "$LAB/src/detect_video.py" --video data/raw_match.mp4 --model "$LAB/models/best.pt" \
    --out "data/probe_c$c" --fps 2 --imgsz 640 --conf "$c" \
    --start "$START" --max-seconds "$DUR" --stills 0 2>&1 | tail -3
  $PY - <<EOF
import json
d = json.load(open("data/probe_c$c/segments.json"))
print("cuts:", d["cuts"])
print("cut_pct", d["summary"]["cut_pct"], "detected_frac", d["summary"]["detected_frac"])
EOF
done
