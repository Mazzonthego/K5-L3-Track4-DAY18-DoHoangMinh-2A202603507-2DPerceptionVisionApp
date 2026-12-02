#!/usr/bin/env bash
# Thumbnail gon hon de xem truc tiep (2 nua cua cua so).
set -euo pipefail
LAB=/mnt/e/Vinuni/TRACK-04/K5-L3-Track4-DAY18-DoHoangMinh-2A202603507-2DPerceptionVisionApp
cd /home/lenovo/lab18
START=${1:-600}
DUR=${2:-300}
STEP=${3:-10}
.venv/bin/python - "$START" "$DUR" "$STEP" "$LAB" <<'EOF'
import sys, cv2, numpy as np
start, dur, step, lab = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
cap = cv2.VideoCapture("data/raw_match.mp4")
fps = cap.get(cv2.CAP_PROP_FPS)
CW, CH, COLS = 256, 144, 5
times = [start + i * step for i in range(int(dur // step))]
half = (len(times) + 1) // 2
for part in range(2):
    group = times[part * half:(part + 1) * half]
    if not group:
        continue
    rows = (len(group) + COLS - 1) // COLS
    sheet = np.full((rows * CH, COLS * CW, 3), 25, np.uint8)
    for i, t in enumerate(group):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
        ok, fr = cap.read()
        if not ok:
            break
        fr = cv2.resize(fr, (CW, CH), interpolation=cv2.INTER_AREA)
        r, c = divmod(i, COLS)
        sheet[r*CH:(r+1)*CH, c*CW:(c+1)*CW] = fr
        cv2.putText(sheet, f"{int(t)}", (c*CW+4, r*CH+16), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0, 255, 255), 1, cv2.LINE_AA)
    out = f"{lab}/docs/_w{part}.jpg"
    cv2.imwrite(out, sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 62])
    print(out, sheet.shape)
cap.release()
EOF
