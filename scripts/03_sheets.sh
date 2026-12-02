#!/usr/bin/env bash
# Tao 2 contact sheet nho hon de soat nhan bang mat.
set -euo pipefail
cd /home/lenovo/lab18
.venv/bin/python - <<'EOF'
import cv2, numpy as np
from pathlib import Path
imgs = sorted(Path("data/own/images").glob("*.jpg"))
labels = Path("data/own/labels")
CW, CH, COLS = 240, 135, 6
for part in range(2):
    group = imgs[part * 60:(part + 1) * 60]
    rows = (len(group) + COLS - 1) // COLS
    sheet = np.full((rows * CH, COLS * CW, 3), 30, np.uint8)
    for i, p in enumerate(group):
        img = cv2.imread(str(p))
        h, w = img.shape[:2]
        lp = labels / f"{p.stem}.txt"
        if lp.exists():
            for line in lp.read_text().splitlines():
                c = line.split()
                if len(c) < 5:
                    continue
                cx, cy, bw, bh = (float(v) for v in c[1:5])
                x1, y1 = int((cx - bw / 2) * w), int((cy - bh / 2) * h)
                x2, y2 = int((cx + bw / 2) * w), int((cy + bh / 2) * h)
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 3)
                cv2.circle(img, ((x1 + x2) // 2, (y1 + y2) // 2), 22, (0, 200, 255), 3)
        t = cv2.resize(img, (CW, CH), interpolation=cv2.INTER_AREA)
        r, c = divmod(i, COLS)
        sheet[r*CH:(r+1)*CH, c*CW:(c+1)*CW] = t
        cv2.putText(sheet, f"{part*60+i:03d}", (c*CW+3, r*CH+14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
    out = f"/mnt/e/Vinuni/TRACK-04/K5-L3-Track4-DAY18-DoHoangMinh-2A202603507-2DPerceptionVisionApp/docs/_sheet{part}.jpg"
    cv2.imwrite(out, sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    print(out, sheet.shape)
EOF
