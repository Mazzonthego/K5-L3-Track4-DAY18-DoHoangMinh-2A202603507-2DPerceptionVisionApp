#!/usr/bin/env bash
set -uo pipefail
cd /home/lenovo/lab18
PY=.venv/bin/python
LAB=/mnt/e/Vinuni/TRACK-04/K5-L3-Track4-DAY18-DoHoangMinh-2A202603507-2DPerceptionVisionApp
echo "=== ft5@1280 420-450 ==="
$PY "$LAB/scripts/78_show_rows.py" data/out/v1280_ft5_420.csv 428 444
echo "=== base@1280 420-450 ==="
$PY "$LAB/scripts/78_show_rows.py" data/out/v1280_base_420.csv 428 444
