# Dữ liệu

## 1. Công khai — box2boxcam football ball detection

- Nguồn: <https://huggingface.co/datasets/Totorotibo84/box2boxcam-football-ball-detection-dataset>
- License: **CC BY 4.0**
- Nội dung: ảnh 1920×1080 trích từ các trận bóng phủi quay bằng camera cố định, 1 class `ball`.
- Chia sẵn: 1673 train / 292 val / 396 test. Tập **test là trận khác** với train.
- Trong repo này chỉ dùng để train/val/test; ảnh gốc không được commit (dung lượng lớn).

Tải lại:

```sh
hf download Totorotibo84/box2boxcam-football-ball-detection-dataset \
  --repo-type dataset --local-dir data/box2boxcam
```

## 2. Tự làm — 120 frame từ video YouTube

- Video: <https://youtu.be/U9XsE1fFYm4> — "Fc Bùi Chu 22/7/2026", kênh FC Bùi Chu Hà Nội,
  1280×720, 59.94 fps, 28:58. Quay bằng điện thoại trên tripod, một góc máy, đèn cao áp.
- Trích 120 frame cách đều ~14 s (`src/make_own_frames.py`), lưu `data/own/images/`,
  thời điểm trong video ghi ở `data/own/meta.csv`.
- Auto-label bằng `box2boxcam-ball-v1.0.pt` (`imgsz=960, conf=0.25`), rồi soát bằng contact sheet
  (`docs/data/sheet0.jpg`, `docs/data/sheet1.jpg`) và ảnh crop quanh box (`docs/data/crops.jpg`).
- 75/120 frame có bóng; bóng rộng 7,8–42,3 px, trung vị 14,9 px.
- Chia theo thời gian: 78 frame đầu → train, 40 frame cuối → test, chừa 2 frame gap.

Ảnh trong thư mục này chỉ là ảnh soát nhãn, không phải toàn bộ dataset.
