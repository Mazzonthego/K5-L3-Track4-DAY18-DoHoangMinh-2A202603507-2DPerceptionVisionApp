# Model

`best.pt` — YOLO26n fine-tune 1 class `ball` (26 MB, gồm EMA).

- Khởi tạo: `yolo26n.pt` (COCO pretrained), fine-tune trên `data/combined2`.
- Dữ liệu: 478 ảnh train (400 public + 78 own), 140 ảnh val (public), 436 ảnh test.
- Cấu hình: `imgsz=640, batch=4, time cap 10,2 phút, single_cls, lr0=0.01, cos_lr,
  mosaic=0.2, close_mosaic=2, scale=0.4, fliplr=0.5, hsv_v=0.5`, seed 42, CPU.
- Log train thật: [`../docs/train-log.csv`](../docs/train-log.csv) (2 epoch: mAP50 0,132 → 0,187
  trên val).
- Không commit dataset/video (dung lượng lớn); xem `step.md` để tải lại.

Model pretrained dùng để auto-label + làm baseline (`box2boxcam-ball-v1.0.pt`, AGPL-3.0) **không**
được đưa vào repo; script `src/autolabel.py` tải từ Hugging Face.
