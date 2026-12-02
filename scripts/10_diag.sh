#!/usr/bin/env bash
# Kiem tra tinh trang dataset va moi truong truoc khi train lai.
set -uo pipefail
cd /home/lenovo/lab18

echo "== tai xong chua =="
ps -p 3198 >/dev/null 2>&1 && echo "hf download DANG CHAY" || echo "hf download DA XONG"

echo "== so file =="
for s in train val test; do
  n_img=$(ls data/box2boxcam/images/$s 2>/dev/null | wc -l)
  n_lbl=$(ls data/box2boxcam/labels/$s 2>/dev/null | wc -l)
  empty=$(find data/box2boxcam/labels/$s -name '*.txt' -size -2c 2>/dev/null | wc -l)
  echo "$s: images=$n_img labels=$n_lbl empty_labels=$empty"
done

echo "== kich thuoc anh mau =="
.venv/bin/python - <<'EOF'
from pathlib import Path
import cv2, random, collections
for s in ("train", "val", "test"):
    imgs = sorted((Path("data/box2boxcam/images") / s).glob("*.jpg"))
    if not imgs:
        print(s, "rong"); continue
    shapes = collections.Counter()
    for p in random.Random(0).sample(imgs, min(12, len(imgs))):
        im = cv2.imread(str(p))
        shapes[im.shape[:2]] += 1
    print(s, len(imgs), "anh, shape:", dict(shapes))
    lp = Path("data/box2boxcam/labels") / s
    nz = [f for f in lp.glob("*.txt") if f.stat().st_size > 2]
    print("   label khong rong:", len(nz))
    if nz:
        print("   sample:", nz[0].read_text().strip()[:80])
EOF

echo "== runs cu =="
find runs -name '*.pt' -o -name 'results.csv' 2>/dev/null | head
