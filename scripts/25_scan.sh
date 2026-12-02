#!/usr/bin/env bash
# Quet nhanh ca video: 1 anh / 30 s, ghep 5x4 kem timestamp de tim doan bong ngoai cuoc.
# Nhe hon nhieu so voi chay YOLO ca video.
set -euo pipefail
LAB=/mnt/e/Vinuni/TRACK-04/K5-L3-Track4-DAY18-DoHoangMinh-2A202603507-2DPerceptionVisionApp
cd /home/lenovo/lab18
mkdir -p data/scan
rm -f data/scan/*.jpg
ffmpeg -hide_banner -loglevel error -i data/raw_match.mp4 \
  -vf "fps=1/30,scale=384:216,drawtext=text='%{pts\:hms}':x=6:y=6:fontsize=18:fontcolor=yellow:box=1:boxcolor=black@0.6,tile=5x4" \
  -q:v 3 data/scan/scan_%02d.jpg
ls -la data/scan
