#!/usr/bin/env bash
ps aux | grep -E "find_ball_color|make_hires_scan" | grep -v grep | cut -c1-170
echo "--- ls out ---"
ls -la /home/lenovo/lab18/data/out/ | grep -E "v1280|color_ball"
