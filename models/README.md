# Model

| File | Mô tả |
|---|---|
| `best.pt` | **Model nộp**: YOLO26s (9,95M tham số) fine-tune 1 class `ball` từ `box2boxcam-ball-v1.0.pt`, 2 epoch CPU (20,3 MB, EMA + optimizer đã strip). |
| `best_ft3_yolo26n.pt` | Lần fine-tune đầu (YOLO26n từ COCO, 3 epoch, 5,4 MB) — dùng để so sánh ablation trong REPORT. |

## Model nộp (`best.pt`)

- Khởi tạo: `box2boxcam-ball-v1.0.pt` (pretrained cho bài toán bóng, AGPL-3.0) → fine-tune trên
  `data/combined2` (478 ảnh train: 400 public + 78 ảnh video của tôi; val 140 public).
- Cấu hình: `imgsz=640, batch=4, epochs=6 nhưng cap time=0.25h (15 phút) → 2 epoch,
  lr0=0.002 (AdamW), lrf=0.05, cos_lr, warmup 0,5 epoch, mosaic=0.2, close_mosaic=3,
  scale=0.3, fliplr=0.5, hsv_v=0.3, single_cls, seed=42, device=cpu`.
- Log train thật: [`../docs/train-log.csv`](../docs/train-log.csv) (2 epoch: mAP50 val 0,454 → 0,491).
- Vì sao khởi tạo từ model public: lần fine-tune từ `yolo26n.pt` (COCO) chỉ đạt mAP50 val 0,187
  và recall test 0,041 — yếu hơn nhiều; xem `docs/test-metrics-ft3-yolo26n.txt`.
- Nếu có GPU: chạy lại `scripts/30_train_ft5.sh` với `epochs=50, time=0` để train đủ.

Model pretrained gốc (`box2boxcam-ball-v1.0.pt`, AGPL-3.0) **không** đưa vào repo;
`src/autolabel.py` và `step.md` có lệnh tải từ Hugging Face.
