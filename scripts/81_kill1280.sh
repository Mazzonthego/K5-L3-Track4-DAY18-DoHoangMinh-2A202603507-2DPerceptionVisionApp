#!/usr/bin/env bash
# Dung quet @1280 (da du thong tin) de giai phong CPU cho quet mau + pipeline demo.
pkill -f "75_v1280.sh" 2>/dev/null || true
pkill -f "make_hires_scan.py" 2>/dev/null || true
sleep 2
ps aux | grep -E "make_hires_scan|find_ball_color" | grep -v grep | cut -c1-140
echo "--- da dung quet 1280 ---"
