#!/usr/bin/env bash
# Zoom quanh vi tri detect cua baseline@960 tai cac moc thoi gian can soat.
set -uo pipefail
LAB=/mnt/e/Vinuni/TRACK-04/K5-L3-Track4-DAY18-DoHoangMinh-2A202603507-2DPerceptionVisionApp
cd /home/lenovo/lab18
PY=.venv/bin/python
# vung cut 1 (1234-1249) - nghuyen do la dau cau thu
$PY "$LAB/src/zoom_src.py" --video data/raw_match.mp4 \
  --detections data/out/detections_hires.csv \
  --times 1236,1240,1244,1248 --out data/out --prefix zoomH_c1 --crop 120 --zoom 480
# vung cut 2 (1261-1278) - mat bong
$PY "$LAB/src/zoom_src.py" --video data/raw_match.mp4 \
  --detections data/out/detections_hires.csv \
  --times 1262,1266,1270,1274 --out data/out --prefix zoomH_c2 --crop 120 --zoom 480
# vung cut 3 (1427-1444)
$PY "$LAB/src/zoom_src.py" --video data/raw_match.mp4 \
  --detections data/out/detections_hires.csv \
  --times 1428,1432,1436,1440 --out data/out --prefix zoomH_c3 --crop 120 --zoom 480
# khoang chi HIRES co (ft5 bo sot) 1335-1372
$PY "$LAB/src/zoom_src.py" --video data/raw_match.mp4 \
  --detections data/out/detections_hires.csv \
  --times 1336,1344,1352,1360,1368,1372 --out data/out --prefix zoomH_g1 --crop 120 --zoom 480
# khoang 1397-1405 va 1424-1431
$PY "$LAB/src/zoom_src.py" --video data/raw_match.mp4 \
  --detections data/out/detections_hires.csv \
  --times 1398,1404,1424,1430 --out data/out --prefix zoomH_g2 --crop 120 --zoom 480
