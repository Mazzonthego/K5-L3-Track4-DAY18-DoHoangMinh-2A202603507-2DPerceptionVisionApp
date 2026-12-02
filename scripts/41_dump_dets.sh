#!/usr/bin/env bash
set -uo pipefail
cd /home/lenovo/lab18
D=/mnt/e/Vinuni/TRACK-04/K5-L3-Track4-DAY18-DoHoangMinh-2A202603507-2DPerceptionVisionApp/scripts/40_dump_dets.py
PY=.venv/bin/python
echo "=== cut1 vung 1230-1252 ==="; $PY "$D" 1230 1252
echo "=== cut2 vung 1256-1280 ==="; $PY "$D" 1256 1280
echo "=== cut3 vung 1425-1445 ==="; $PY "$D" 1425 1445
