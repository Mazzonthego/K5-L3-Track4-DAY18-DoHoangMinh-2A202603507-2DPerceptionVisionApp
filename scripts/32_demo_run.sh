#!/usr/bin/env bash
# Chay pipeline demo tren cua so video: detect -> GT sheet -> cat video -> copy artefacts.
#   bash scripts/32_demo_run.sh <start_s> <dur_s> <conf> [model] [fps] [imgsz]
set -uo pipefail
LAB=/mnt/e/Vinuni/TRACK-04/K5-L3-Track4-DAY18-DoHoangMinh-2A202603507-2DPerceptionVisionApp
cd /home/lenovo/lab18
PY=.venv/bin/python
START=${1:-660}
DUR=${2:-240}
CONF=${3:-0.10}
MODEL=${4:-$LAB/models/best.pt}
FPS=${5:-2}
IMGSZ=${6:-960}
OUT=data/out
mkdir -p "$LAB/docs/demo"

echo "== detect ${START}s + ${DUR}s, conf=$CONF, imgsz=$IMGSZ, model=$(basename "$MODEL") =="
rm -rf "$OUT/stills" "$OUT/gt_sheet_full.jpg" "$OUT/gt_sheet_crop.jpg"
rm -f "$OUT"/gt_sheet_*_p*.jpg
$PY "$LAB/src/detect_video.py" --video data/raw_match.mp4 --model "$MODEL" \
  --out "$OUT" --fps "$FPS" --imgsz "$IMGSZ" --conf "$CONF" \
  --start "$START" --max-seconds "$DUR" --stills 6 || exit 1

echo "== GT sheets (de gan nhan tay) =="
$PY "$LAB/src/make_gt_sheet.py" --video data/raw_match.mp4 --detections "$OUT/detections.csv" \
  --out "$OUT" --start "$START" --duration "$DUR" --step 5 --cols 5 || exit 1

echo "== cat video =="
$PY "$LAB/src/cut_video.py" --video data/raw_match.mp4 --segments "$OUT/segments.json" \
  --out "$LAB/docs/demo/demo-cut.mp4" --max-seconds 60 --crf 28 --scale 854 || exit 1

cp "$OUT/segments.json" "$OUT/timeline.csv" "$OUT/detections.csv" "$LAB/docs/demo/"
cp "$OUT"/gt_sheet_*_p*.jpg "$LAB/docs/demo/"
rm -f "$LAB/docs/demo/gt_sheet_full.jpg" "$LAB/docs/demo/gt_sheet_crop.jpg"
rm -rf "$LAB/docs/demo/stills"
cp -r "$OUT/stills" "$LAB/docs/demo/stills"
echo "== xong =="
ls -la "$LAB/docs/demo"
python3 - <<'EOF'
import json
d = json.load(open("data/out/segments.json"))
print(json.dumps(d["summary"], indent=2, ensure_ascii=False))
print("cuts:", d["cuts"])
print("keep:", d["keep"])
EOF
