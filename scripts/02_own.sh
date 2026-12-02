#!/usr/bin/env bash
# Buoc 2-3: kiem tra dataset cong khai + auto-label 120 frame tu lam.
set -euo pipefail
LAB=/mnt/e/Vinuni/TRACK-04/K5-L3-Track4-DAY18-DoHoangMinh-2A202603507-2DPerceptionVisionApp
cd /home/lenovo/lab18
PY=.venv/bin/python

$PY - <<'EOF'
from pathlib import Path
for s in ("train", "val", "test"):
    d = Path("data/box2boxcam/images") / s
    print(f"public/{s:5s}: {len(list(d.glob('*.jpg')))} anh")
print(Path("data/box2boxcam/dataset.yaml").read_text())
EOF

du -sh data/box2boxcam

echo "== autolabel =="
$PY "$LAB/src/autolabel.py" \
  --images data/own/images \
  --model data/models/box2boxcam-ball-v1.0.pt \
  --out data/own/labels \
  --imgsz 960 --conf 0.25

echo "== review sheet =="
$PY "$LAB/src/review_sheet.py" \
  --images data/own/images --labels data/own/labels \
  --out data/own/contact_sheet.jpg
