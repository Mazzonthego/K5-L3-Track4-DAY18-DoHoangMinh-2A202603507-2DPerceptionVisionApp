#!/usr/bin/env bash
set -uo pipefail
cd /home/lenovo/lab18
for s in train val test; do
  printf '%s images=%s labels=%s\n' "$s" \
    "$(ls data/box2boxcam/images/$s 2>/dev/null | wc -l)" \
    "$(ls data/box2boxcam/labels/$s 2>/dev/null | wc -l)"
done
ps -p 3198 >/dev/null 2>&1 && echo HF_RUNNING || echo HF_DONE
du -sh data/box2boxcam
