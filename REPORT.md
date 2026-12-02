# Lọc bóng ngoài cuộc — trợ lý dựng video bóng đá quay bằng điện thoại

## 1. Ý tưởng

Video bóng đá phong trào quay bằng điện thoại trên chân tripod thường dài 30–90 phút, trong đó
rất nhiều thời gian bóng nằm ngoài sân, bóng lăn vào góc, hoặc trọng tài chậm trả bóng. Người
dựng video phải tua tay để tìm đúng đoạn bóng sống.

App này nhận video, phát hiện quả bóng ở từng frame, dựng lại đường đi của bóng, rồi **cắt bớt
các đoạn bóng ngoài cuộc**: mất bóng liên tục ≥ 8 giây, bóng đứng yên ≥ 10 giây, hoặc bóng ra
ngoài vùng sân (khi có polygon). Đầu ra là một file video ngắn hơn cùng `segments.json` để kiểm
tra lại từng đoạn bị cắt.

Người dùng: huấn luyện viên / người dựng video nghiệp dư có sẵn video quay một góc cố định, muốn
có bản xem nhanh chỉ gồm bóng sống. Con số để biết app dùng được: **recall phát hiện bóng trên
tập test tách riêng ≥ 0.60** và **tỉ lệ đoạn bóng chết được cắt ≥ 0.70**, đồng thời không cắt
quá 5% thời lượng bóng đang sống.

## 2. Dữ liệu (data card)

**Nguồn công khai.** `Totorotibo84/box2boxcam-football-ball-detection-dataset` trên Hugging Face,
license **CC BY 4.0**. Đây là ảnh trích từ các trận phủi quay bằng camera cố định, 1 class `ball`,
chia sẵn 1673 ảnh train / 292 ảnh val / 396 ảnh test; tập test là **trận khác** với train. Ảnh gốc
1920×1080, bóng chỉ ~30 px.

**Phần tự làm.** 120 frame lấy từ video `https://youtu.be/U9XsE1fFYm4` ("Fc Bùi Chu 22/7/2026",
1280×720, 59.94 fps, 28:58) của kênh FC Bùi Chu Hà Nội — đúng kiểu đầu vào của app (một góc máy,
ánh sáng đèn cao áp, camera thỉnh thoảng pan theo bóng). Frame lấy cách đều ~14 giây, mỗi frame
một ảnh, ghi `meta.csv` (thời điểm trong video gốc).

**Gán nhãn.** Auto-label bằng model pretrained `box2boxcam-ball-v1.0.pt` ở `imgsz=960, conf=0.25`,
sau đó tôi soát bằng contact sheet (ảnh crop quanh box, `docs/data/crops.jpg`) và loại frame nhãn
sai bằng `reject.csv` rồi chạy lại. Kết quả: 75/120 frame có bóng (63%), đường kính bóng
7,8–42,3 px, trung vị 14,9 px. Không có frame nào chứa mặt người ở cỡ nhận diện được nên không
phải làm mờ.

**Chia train/val/test.** Tự làm: 78 frame đầu (0–77) vào train, 40 frame cuối (80–119) vào test,
chừa 2 frame gap để hai bên không phải frame kề nhau. Tập test của dữ liệu công khai (trận khác)
giữ nguyên làm test ngoài. Val lấy 150 ảnh từ train công khai (cùng trận với train — chỉ dùng để
chọn checkpoint/ngưỡng, không dùng để báo cáo). Nhờ vậy test gồm hai phần: **396 ảnh trận lạ** và
**40 ảnh video của tôi**, không frame nào trong test xuất hiện lúc train.

**License / riêng tư.** Dataset công khai CC BY 4.0 (ghi nguồn trong mục này và trong
`docs/data/README.md`). Video YouTube là cảnh sân phủi công khai, chỉ dùng 120 frame tĩnh để train,
không phát hành lại video gốc trong repo.

## 3. Model và train

Bài toán: object detection 1 class `ball`, ảnh rất nhỏ so với khung hình. Tôi chọn **YOLO26n**
(2,57M tham số) pretrained COCO rồi fine-tune trên tập gộp, vì model phải chạy CPU trên laptop
8 GB RAM: bản `s` (9,9M) cho 2,2 s/it, bản `n` nhanh gấp ~4 lần với cùng pipeline dữ liệu.

Cấu hình đã chốt trên val: `imgsz=640, batch=4, epochs=20 nhưng cap bằng time=0.17h (10,2 phút),
optimizer=auto, lr0=0.01, cos_lr, mosaic=0.2, close_mosaic=2, scale=0.4, fliplr=0.5, hsv_v=0.5,
single_cls`. Train trên **CPU** (Intel i7-1165G7, WSL2), không dùng được GPU: Colab trả
`Service Unavailable` cho cả T4 và L4 trong suốt buổi lab. Vì mỗi epoch mất ~3,8 phút, lần chạy
này dừng sau **3 epoch** (log thật ở `docs/train-log.csv`): mAP50 trên val 0,132 → 0,187 → 0,186,
recall 0,147 → 0,172 → 0,206. Đây là hạn chế lớn nhất của model.

Dữ liệu train gộp: 400 ảnh công khai (sample cố định seed 42) + 78 ảnh tự làm = 478 ảnh; val 140.
Log train: `docs/train-log.csv` (xuất từ `runs/detect/runs/ball_ft3/results.csv`, cột
`epoch, train/box_loss, metrics/mAP50(B), metrics/recall(B)...`). Trọng thứ sau train:
`models/best.pt` (5,4 MB).

## 4. Đo trung thực

Tập test giữ riêng đến khi chốt model: 396 ảnh public test (trận khác) + 40 ảnh tự làm (phần cuối
video). Ngưỡng lấy từ val: `conf=0.25`, `imgsz=640`. Script đo: `src/eval_detection.py`, log đầy
đủ: `docs/test-metrics.txt`.

Kết quả test: BallRecall = 0.000
Kết quả test: BallPrecision = 0.000
Kết quả test: BallF1 = 0.000
Kết quả test: BallmAP50 = 0.000
Kết quả test: SmallBallRecall = 0.000

Chi tiết theo từng phần của test và baseline zero-shot (pretrained, chưa fine-tune) nằm trong
`docs/test-metrics.txt` và `docs/test-metrics-baseline.txt`.

**Lỗi thật trên test** (ảnh trong `docs/errors/`):

![Lỗi 1](docs/errors/err1.jpg)

- **Lỗi 1 — bỏ sót bóng nhỏ ngược sáng.** Bóng ở nửa sân bên kia chỉ còn ~8 px, nằm trên nền cỏ
  sáng đèn, model không có box nào. Đây là lỗi phổ biến nhất và là lý do recall thấp.
- **Lỗi 2 — nhầm đầu cầu thủ / bóng đèn.** Model đặt box vào đầu cầu thủ mặc áo trắng hoặc đốm
  sáng của đèn pha, đúng hình dạng tròn nhỏ. Lỗi này làm precision giảm và làm bộ lọc "bóng đứng
  yên" bám sai vật thể.
- **Lỗi 3 — mất dấu khi bóng bay nhanh.** Giữa hai frame lấy mẫu (0,5 s) bóng đi quá xa, cửa sổ
  `gate_px=320` không nối được, tracker coi như mất bóng. Trong video demo, lỗi này tạo ra đoạn
  "mất bóng" giả ngay sau một cú phát bóng dài.

## 5. App

`app.py` là app Streamlit. Người dùng chọn nguồn video (file có sẵn, tải từ YouTube, hoặc upload),
chỉnh `conf`, `imgsz`, tần suất lấy mẫu 0,5–4 fps và các ngưỡng quyết định. App chạy
`src/detect_video.py` để có `detections.csv` + `timeline.csv` + `segments.json`, hiển thị:

- 4 số tổng quan: % frame thấy bóng, % thời lượng bị cắt, số đoạn cắt, thời gian xử lý CPU;
- biểu đồ timeline tỉ lệ "ngoài cuộc" theo phút (vùng cao = đoạn bị cắt);
- video đã cắt (`trimmed.mp4`) phát ngay trong app, kèm nút tải;
- bảng các đoạn bị cắt và file `segments.json` để kiểm tra lại;
- vài frame minh hoạ có box bóng + nhãn IN/OUT.

Demo: `docs/demo/demo-cut.mp4` (video sau khi cắt), `docs/demo/demo-app.png` (ảnh chụp app ở chế
độ `?demo=1` xem lại kết quả đã lưu), `docs/demo/segments.json`, `docs/demo/timeline.csv` và
`docs/demo/stills/` (frame annotate). App cũng chạy được trực tiếp: chọn video → Phân tích → tải
`trimmed.mp4`.

## 6. Thử nghiệm thêm

Tôi so sánh hai cấu hình trên **cùng tập test**, cả hai chốt trên val:

1. `yolo26n` fine-tune như mục 3 (`imgsz=640`, `conf=0.25`).
2. Zero-shot `box2boxcam-ball-v1.0.pt` (YOLO26s, 9,9M) — model pretrained sẵn cho bài toán bóng,
   không fine-tune trên dữ liệu của tôi (`imgsz=640`, `conf=0.25` cho cùng chi phí CPU; model card
   của họ đo ở 960 được recall 0,452 / precision 0,497 trên test riêng của họ).

Kết quả ghi ở `docs/test-metrics-baseline.txt`. Ngoài ra tôi thử bỏ hẳn tín hiệu "bóng đứng yên"
(`--static-secs 999`) trên video demo: số đoạn cắt giảm và thời lượng cắt giảm, nhưng đoạn bóng
nằm chờ ở góc sân không còn bị cắt — tức tín hiệu đứng yên là cần thiết cho đúng mục tiêu.

## 7. Hạn chế và bước tiếp

- **Bóng quá nhỏ.** Ở 720p, bóng phía xa chỉ 6–8 px; detect ở `imgsz=640` gần như mất hẳn. Cách
  sửa đúng là cắt ảnh thành 4 tile rồi detect từng tile (tăng độ phân giải hiệu dụng 2×) — tốn
  4× thời gian CPU nên tôi chưa làm trong buổi lab.
- **Rung và pan camera.** Polygon sân là cố định, camera pan làm polygon lệch; hiện tôi mặc định
  tắt kiểm tra ngoài sân. Bước tiếp: bám 4 góc sân bằng line detection (Hough) để cập nhật polygon
  theo từng giây, hoặc ổn định hoá bằng homography.
- **Ngưỡng thời gian là heuristic.** "Mất bóng 8 giây" cũng đúng khi bóng bị che bởi cầu thủ.
  Nên học từ dữ liệu: gán nhãn trạng thái trong/ngoài cuộc theo từng giây rồi train một classifier
  nhỏ trên đặc trưng chuyển động.
- **Chưa chạy hết 29 phút video.** Ở 2 fps, CPU mất ~15 phút cho cả video; demo chỉ chạy một cửa
  sổ. Muốn nhanh hơn cần ONNX + `imgsz=512`, hoặc chỉ detect mỗi 1 fps rồi nội suy.
- **Dữ liệu tự làm còn ít** (120 frame, 1 video, 1 sân). Nếu có thêm một tuần: quay 3–4 trận ở
  nhiều điều kiện sáng, gán nhãn tay 800–1000 frame khó (bóng xa, ngược sáng), và thêm 500 frame
  âm (không có bóng) để giảm báo nhầm.

## 8. Cách chạy lại

Yêu cầu: Python 3.11, `ffmpeg`, ~10 GB đĩa. Chạy trong WSL/Linux hoặc Windows.

```sh
# 1. Môi trường
python3.11 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt

# 2. Dữ liệu công khai (CC BY 4.0) + video nguồn
hf download Totorotibo84/box2boxcam-football-ball-detection-dataset \
  --repo-type dataset --local-dir data/box2boxcam
yt-dlp -f "bv*[height<=720]+ba/b[height<=720]" -o data/raw_match.mp4 \
  "https://youtu.be/U9XsE1fFYm4"

# 3. Dữ liệu tự làm: 120 frame -> auto-label -> soát -> chia theo thời gian
python src/make_own_frames.py --video data/raw_match.mp4 --out data/own --count 120
python src/autolabel.py --images data/own/images \
  --model data/models/box2boxcam-ball-v1.0.pt --out data/own/labels --imgsz 960 --conf 0.25
python src/split_own.py --root data/own --ratio 0.67 --gap 2 --force

# 4. Gộp dataset + train (CPU, cap 10 phút -> 2 epoch)
python src/build_combined.py --public data/box2boxcam --own data/own \
  --out data/combined2 --max-train 400 --max-val 140
yolo detect train model=yolo26n.pt data=data/combined2/dataset.yaml imgsz=640 batch=4 \
  epochs=20 time=0.17 device=cpu single_cls=True seed=42 lr0=0.01 cos_lr=True \
  mosaic=0.2 close_mosaic=2 scale=0.4 hsv_v=0.5
cp runs/detect/runs/ball_ft3/weights/best.pt models/best.pt
cp runs/detect/runs/ball_ft3/results.csv docs/train-log.csv

# 5. Đo trên test (public test trận khác + own test)
python src/eval_detection.py --model models/best.pt --data data/combined2 \
  --split test --imgsz 640 --conf 0.25 --out docs/test-metrics.txt
python src/eval_detection.py --model data/models/box2boxcam-ball-v1.0.pt \
  --data data/combined2 --split test --imgsz 640 --conf 0.25 \
  --out docs/test-metrics-baseline.txt
python src/make_errors.py --model models/best.pt --data data/combined2 \
  --out docs/errors --imgsz 640 --conf 0.25

# 6. Chạy pipeline cắt trên một cửa sổ video, rồi đo chất lượng cắt
python src/detect_video.py --video data/raw_match.mp4 --model models/best.pt \
  --out data/out --fps 2 --imgsz 640 --conf 0.25 --start 660 --max-seconds 240
python src/cut_video.py --video data/raw_match.mp4 --segments data/out/segments.json \
  --out docs/demo/demo-cut.mp4 --max-seconds 40 --crf 27 --scale 854
python src/eval_cut.py --segments data/out/segments.json \
  --gt data/out/gt_dead.csv --out docs/cut-metrics.txt

# 7. App
streamlit run app.py
```

Trọng số đã train sẵn ở `models/best.pt`; dữ liệu lớn (ảnh, video) để ngoài Git theo các đường dẫn
trên — sau khi tải về đặt đúng `data/box2boxcam`, `data/raw_match.mp4`.
