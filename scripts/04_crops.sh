#!/usr/bin/env bash
# Montage cac crop quanh box de soat nhan nhanh (anh nho, de xem).
set -euo pipefail
cd /home/lenovo/lab18
.venv/bin/python - <<'EOF'
import cv2, numpy as np, csv
from pathlib import Path
imgs = sorted(Path("data/own/images").glob("*.jpg"))
labels = Path("data/own/labels")
picked = imgs[::10][:12]
CW = CH = 128
sheet = np.full((3 * CH, 4 * CW, 3), 30, np.uint8)
for i, p in enumerate(picked):
    img = cv2.imread(str(p))
    h, w = img.shape[:2]
    cx = cy = None
    lp = labels / f"{p.stem}.txt"
    if lp.exists():
        line = (lp.read_text().splitlines() or [""])[0].split()
        if len(line) >= 5:
            bx, by, bw, bh = (float(v) for v in line[1:5])
            cx, cy, bw, bh = bx * w, by * h, bw * w, bh * h
    if cx is None:
        crop = cv2.resize(img, (CW, CH))
    else:
        half = int(max(24, max(bw, bh) * 3))
        x1, y1 = max(0, int(cx - half)), max(0, int(cy - half))
        x2, y2 = min(w, int(cx + half)), min(h, int(cy + half))
        crop = cv2.resize(img[y1:y2, x1:x2], (CW, CH), interpolation=cv2.INTER_NEAREST)
        x1, y1 = max(0, int(cx - bw / 2)), max(0, int(cy - bh / 2))
        x2, y2 = min(w, int(cx + bw / 2)), min(h, int(cy + bh / 2))
        cv2.rectangle(crop, (x1, y1), (x2, y2), (0, 255, 0), 2)
    r, c = divmod(i, 4)
    sheet[r*CH:(r+1)*CH, c*CW:(c+1)*CW] = crop
    cv2.putText(sheet, f"{p.stem[-4:]}", (c*CW+2, r*CH+12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
out = "/mnt/e/Vinuni/TRACK-04/K5-L3-Track4-DAY18-DoHoangMinh-2A202603507-2DPerceptionVisionApp/docs/_crops.jpg"
cv2.imwrite(out, sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
print("crops ->", out)
# thong ke nhan
rows = list(csv.DictReader(open("data/own/autolabel.csv")))
n_ball = sum(1 for r in rows if int(r["n_boxes"]) > 0)
widths = [float(r["max_box_width_px"]) for r in rows if int(r["n_boxes"]) > 0]
print(f"frame co bong: {n_ball}/{len(rows)}, width px: min={min(widths):.1f} "
      f"median={np.median(widths):.1f} max={max(widths):.1f}")
print("val public:", len(list(Path("data/box2boxcam/images/val").glob("*.jpg"))) if Path("data/box2boxcam/images/val").exists() else "chua tai xong")
EOF
