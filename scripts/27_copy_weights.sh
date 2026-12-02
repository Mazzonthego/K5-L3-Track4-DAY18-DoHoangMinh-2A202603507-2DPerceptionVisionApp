#!/usr/bin/env bash
# Copy best.pt + results.csv tu run train vao repo.
set -euo pipefail
LAB=/mnt/e/Vinuni/TRACK-04/K5-L3-Track4-DAY18-DoHoangMinh-2A202603507-2DPerceptionVisionApp
BEST=/home/lenovo/lab18/runs/detect/runs/ball_ft3/weights/best.pt
mkdir -p "$LAB/models"
cp "$BEST" "$LAB/models/best.pt"
cp /home/lenovo/lab18/runs/detect/runs/ball_ft3/results.csv "$LAB/docs/train-log.csv"
ls -la "$LAB/models" "$LAB/docs/train-log.csv"
