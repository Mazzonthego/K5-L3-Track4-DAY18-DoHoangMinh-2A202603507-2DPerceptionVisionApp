#!/usr/bin/env bash
# Sinh 3 anh loi that tren tap test cho model final + chay app Streamlit de chup anh.
set -uo pipefail
LAB=/mnt/e/Vinuni/TRACK-04/K5-L3-Track4-DAY18-DoHoangMinh-2A202603507-2DPerceptionVisionApp
cd /home/lenovo/lab18
PY=.venv/bin/python

echo "== 3 anh loi tren test (model final, conf 0.10) =="
rm -f "$LAB/docs/errors"/*.jpg
$PY "$LAB/src/make_errors.py" --model "$LAB/models/best.pt" --data data/combined2 \
  --out "$LAB/docs/errors" --imgsz 640 --conf 0.10 --limit 200
ls -la "$LAB/docs/errors"

echo "== khoi dong Streamlit (demo=1) =="
pkill -f "streamlit run app.py" 2>/dev/null || true
cd "$LAB"
nohup /home/lenovo/lab18/.venv/bin/streamlit run app.py --server.port 8501 \
  --server.address 0.0.0.0 --server.headless true > /tmp/streamlit.log 2>&1 &
sleep 12
curl -s -o /dev/null -w "HTTP %{http_code}\n" "http://localhost:8501/?demo=1"
tail -5 /tmp/streamlit.log
