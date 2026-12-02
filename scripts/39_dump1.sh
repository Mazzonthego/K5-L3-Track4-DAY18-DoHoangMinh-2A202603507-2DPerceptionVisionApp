#!/usr/bin/env bash
set -uo pipefail
cd /home/lenovo/lab18
D=/mnt/e/Vinuni/TRACK-04/K5-L3-Track4-DAY18-DoHoangMinh-2A202603507-2DPerceptionVisionApp/scripts/38_dump_timeline.py
echo "=== 1225-1290 ==="
.venv/bin/python "$D" 1225 1290
echo "=== 1420-1460 ==="
.venv/bin/python "$D" 1420 1460
