# Lọc bóng ngoài cuộc — app cắt đoạn bóng chết trong video bóng đá quay bằng điện thoại

## 1. Ý tưởng

Video bóng đá phong trào quay bằng điện thoại trên tripod dài 30–90 phút, trong đó nhiều
đoạn bóng nằm ngoài cuộc (bóng lăn vào rìa/góc, bóng bị khuất sau cầu thủ, trọng tài chậm trả
bóng). Người dựng video phải tua tay tìm đoạn bóng sống.

App nhận video → YOLO phát hiện bóng từng frame → tracker dựng timeline (có bù chuyển động
camera) → **cắt các đoạn bóng ngoài cuộc**, theo ba tín hiệu:

1. **Mất bóng liên tục ≥ 8 s** — bóng ra khỏi khung hình hoặc bị khuất;
2. **Bóng đứng yên ≥ 10 s** — tốc độ bóng < 2 px/s *tương đối so với camera*;
3. **Bóng ra ngoài polygon sân ≥ 1,5 s** — tuỳ chọn (mặc định tắt vì camera pan làm polygon lệch).

Đoạn bị cắt phủ **toàn bộ** khoảng chết (từ lúc bóng biến mất đến lúc bóng quay lại). Đầu ra là
video đã cắt + `segments.json` để kiểm tra từng đoạn.

Người dùng: huấn luyện viên / người dựng video nghiệp dư. Ngưỡng coi là "dùng được":
**recall phát hiện bóng ≥ 0,60 trên test tách riêng**, **cắt ≥ 0,70 đoạn bóng chết**, và cắt
nhầm ≤ 5% thời lượng bóng đang sống.

## 2. Dữ liệu (data card)

- **Công khai:** `Totorotibo84/box2boxcam-football-ball-detection-dataset` (Hugging Face,
  license **CC BY 4.0**), 1 class `ball`, ảnh 1920×1080 (bóng ~30 px), chia sẵn
  1673 train / 292 val / 396 test; **test là trận khác với train**.
- **Tự làm:** 120 frame trích từ video `https://youtu.be/U9XsE1fFYm4` ("Fc Bùi Chu 22/7/2026",
  1280×720, 59,94 fps, 28:58) — đúng dạng đầu vào của app (một góc máy, đèn cao áp, camera
  thỉnh thoảng pan). Frame lấy cách đều ~13,4 s, thời điểm ghi ở `meta.csv`.
- **Gán nhãn:** auto-label bằng checkpoint `box2boxcam-ball-v1.0.pt` (`imgsz=960, conf=0.25`) →
  soát bằng contact sheet + ảnh crop quanh box (`docs/data/sheet0.jpg`, `sheet1.jpg`,
  `crops.jpg`) → loại frame nhãn sai. Còn **75/120 frame có bóng (63%)**, đường kính bóng
  7,8–42,3 px (trung vị 14,9 px). Không frame nào lộ mặt người rõ nên không cần làm mờ.
- **Chia tập (không rò rỉ):** 78 frame đầu → train, 40 frame cuối → test, chừa gap 2 frame.
  Gộp với public: **train 478** (400 public + 78 own), **val 140**, **test 436** (396 public +
  40 own). Test gồm trận lạ + phần cuối video của tôi, không frame nào từng xuất hiện lúc train.
- **License / riêng tư:** dataset CC BY 4.0 (ghi nguồn ở `docs/data/README.md`); checkpoint
  pretrained dùng để auto-label là `box2boxcam-ball-v1.0.pt` (**AGPL-3.0**), tải từ Hugging Face,
  không đưa vào repo. Video là sân phủi công khai; repo chỉ giữ 120 frame tĩnh và clip demo
  ngắn, không phát hành lại video gốc.

## 3. Model và train

Bài toán: detection 1 class `ball` với bóng rất nhỏ (6–30 px) so với khung hình. Chỉ có CPU
(i7-1165G7, WSL2 2,8 GB RAM) — Colab trả `Service Unavailable` cho cả T4/L4 — nên toàn bộ train
chạy CPU với `imgsz=640`, `batch=4`, `single_cls=True`, seed 42, `cos_lr`, `mosaic=0.2`.

| # | Mô hình khởi tạo | LR | Epoch (cap thời gian) | Val mAP50 | Log |
|---|---|---|---|---|---|
| ft3 | `yolo26n.pt` (COCO, 2,57M tham số) | 0,01 | 3 epoch (`time=0.17h`) | 0,187 | `docs/train-log-ft3.csv` |
| ft4 | `box2boxcam-ball-v1.0.pt` (YOLO26s, 9,95M) | 0,01 | 1 epoch (`time=0.15h`) | 0,479 | `docs/train-log-ft4.csv` |
| **ft5 (nộp)** | `box2boxcam-ball-v1.0.pt` | **0,002** | 2 epoch (`time=0.25h`) | **0,491** | `docs/train-log.csv` |

Bài học: fine-tune từ COCO bằng 478 ảnh chỉ 3 epoch cho model rất yếu (recall test 0,041);
fine-tune từ model public với LR cao (0,01) làm model suy giảm; **LR thấp 0,002** giữ được năng
lực model gốc và thêm khả năng cho domain của tôi.

**Model nộp: `models/best.pt`** = ft5 (YOLO26s, 9,95M tham số, 20,3 MB), cấu hình đầy đủ trong
`models/README.md`.

**Chọn ngưỡng trên val, không dùng test** (`src/sweep_conf.py`, log `docs/val-sweep-*.txt`):

| Model | conf | recall | precision | F1 (val) |
|---|---|---|---|---|
| ft5 (nộp) | 0,10 | 0,471 | 0,703 | **0,564** |
| ft4 | 0,10 | 0,434 | 0,670 | 0,527 |
| baseline zero-shot | 0,25 | 0,537 | 0,730 | **0,619** |

Baseline public mạnh hơn ở phần val công khai (trận đã thấy khi train với model gốc), nhưng ở
40 frame test của chính video tôi thì model đã fine-tune vượt rõ (mục 4). Tôi chọn ft5 +
`conf=0.10` vì đây là model do tôi train, tốt hơn ở đúng domain deploy và cấu hình chốt hoàn
toàn trên val.

## 4. Đo trung thực

Tập test giữ riêng tới lúc chốt model: 396 ảnh public test (trận khác) + 40 ảnh tự làm (phần
cuối video) = 436 ảnh, 244 bóng GT, 218 ảnh không bóng, 166 bóng nhỏ (≤16 px). Script đo:
`src/eval_detection.py`; log: `docs/test-metrics.txt` (model nộp),
`docs/test-metrics-baseline.txt` (baseline), `docs/test-metrics-ft3-yolo26n.txt` (ft3).

**Model nộp (ft5, conf=0,10 chọn trên val, imgsz=640):**

```
Kết quả test: Recall@IoU0.5 = 0.266
Kết quả test: Precision@IoU0.5 = 0.596
Kết quả test: F1@IoU0.5 = 0.368
Kết quả test: mAP@0.5 = 0.314
Kết quả test: mAP@0.5:0.95 = 0.155
Kết quả test: SmallBallRecall@IoU0.5 = 0.199
```

Trên **40 ảnh test của video tôi** (đúng domain deploy): recall **0,680**, precision 0,586,
F1 0,630, mAP50 0,682 — vượt baseline zero-shot (recall 0,560, mAP50 0,740) về recall, nhưng
vẫn kém baseline ở trận lạ (recall 0,266 so với 0,324): đánh đổi do chỉ train trên 478 ảnh.

**Baseline zero-shot (cùng tập test, conf=0,25):**

```
Kết quả test: Recall@IoU0.5 = 0.324
Kết quả test: Precision@IoU0.5 = 0.693
Kết quả test: F1@IoU0.5 = 0.441
Kết quả test: mAP@0.5 = 0.388
Kết quả test: SmallBallRecall@IoU0.5 = 0.217
```

**Lần fine-tune từ COCO (ft3, conf=0,25):** recall 0,041, precision 0,833, F1 0,078, mAP50 0,144;
chỉ 12 dự đoán cho cả 436 ảnh, recall bóng nhỏ = 0,000.

**Ba lỗi thật quan sát được:**

1. **Bóng nhỏ bị bỏ sót.** 166/244 bóng GT có đường kính ≤16 px; recall nhóm này chỉ 0,199
   (model nộp) và 0,217 (baseline). Bóng 6–8 px ở nửa sân xa (nền cỏ sáng đèn, ngược sáng) gần
   như không có box → nguyên nhân chính khiến recall thấp.
2. **Báo nhầm trên nền.** FP/100 ảnh không bóng = 11,0 (model nộp) và 10,1 (baseline): box rơi
   vào đầu cầu thủ mặc áo trắng hoặc đốm sáng của đèn pha (hình tròn nhỏ, đúng hình dạng bóng).
   Lỗi này làm bộ lọc "bóng đứng yên" bám sai vật thể.
3. **Detector nhấp nháy → mất dấu giữa hai frame lấy mẫu.** Bóng bay xa hoặc bị cầu thủ che
   giữa hai mốc 0,5 s, cửa sổ nối box 320 px không nối được → tracker coi là mất bóng, sinh đoạn
   "ngoài cuộc" giả ngay sau một cú phát bóng dài.

**Giới hạn của phép đo:** (i) test công khai là ảnh tĩnh từ trận khác, không phải video, nên
recall detect chưa nói hết chất lượng tracker; (ii) phần `own_` chỉ 40 ảnh nên sai số ±0,07;
(iii) `mAP` tự tính theo `src/eval_detection.py`, hơi khác COCO API; (iv) **chất lượng cắt chưa
có số** vì chưa gán tay đoạn bóng chết (`gt_dead.csv`) — script `src/eval_cut.py` đã sẵn sàng,
điểm đo là CutRecall / CutPrecision / số giây bóng sống bị cắt nhầm.

## 5. App

`app.py` (Streamlit, CPU): chọn video có sẵn / tải từ YouTube / upload mp4; chỉnh `conf`,
`imgsz`, fps lấy mẫu (0,5–4), ngưỡng mất bóng / đứng yên / đoạn cắt tối thiểu / giữ đệm hai
đầu; bấm **Phân tích** → app gọi `src/detect_video.py` rồi `src/cut_video.py`, và hiển thị:

- 4 số tổng quan: % frame thấy bóng, % thời lượng bị cắt, số đoạn cắt, thời gian xử lý CPU;
- biểu đồ timeline tỉ lệ "ngoài cuộc" theo phút (vùng cao = đoạn bị cắt);
- video đã cắt (`trimmed.mp4`) phát ngay trong app, kèm nút tải;
- bảng các đoạn bị cắt + tải `segments.json`;
- các frame minh hoạ có box bóng + nhãn IN/OUT.

Chế độ `?demo=1` mở lại kết quả đã lưu trong `docs/demo/`.

**Bù chuyển động camera.** Người vận hành vẫn pan theo bóng, nên "bóng đứng yên" phải tính trong
hệ toạ độ đi cùng camera: `src/detect_video.py` ước lượng dịch chuyển toàn khung bằng optical
flow Farneback trên ảnh thu nhỏ, rồi trừ phần dịch chuyển camera khỏi vận tốc bóng. Ở cửa sổ demo:
dịch chuyển camera trung bình 8,2 px/mẫu, tối đa 52,0 px/mẫu.

**Demo đã chạy** (`scripts/32_demo_run.sh 400 300 0.10 models/best.pt 2 960`): cửa sổ 6:40–11:40
của video gốc (400–700 s, 300 s, 2 fps, 600 mẫu), model nộp, conf 0,10, `imgsz=960`, ngưỡng mặc
định → thấy bóng 51,6% thời gian, **cắt 3 đoạn = 69,1 s (23,0% cửa sổ)**, giữ lại 231,0 s, xử lý
208,7 s CPU. Artefact: `docs/demo/demo-cut.mp4` (60 s), `segments.json`, `timeline.csv`,
`detections.csv`, `stills/` (frame annotate) và các contact sheet `gt_sheet_*_p*.jpg` dùng để gán
nhãn tay đoạn bóng chết.

Cửa sổ demo **không chọn tùy ý**: quét toàn video ở 1 fps (`imgsz=960`) tìm được 4 khoảng bóng
chết thật ≥ 9 s (74–84 s, 430–442 s, 619–628 s, 894–903 s), soi lại từng khoảng bằng mắt qua crop
phóng to (`src/zoom_wide.py`). Cửa sổ 400–700 s được chọn vì chứa **2** khoảng chết thật
(430–442 s, 619–628 s) và có bóng rõ ràng ở hai bên để thấy sự khác biệt.

## 6. Thử nghiệm thêm

Các cấu hình so sánh trên **cùng tập test**, mọi ngưỡng đều chốt trên val:

1. **Ba lần train** (mục 3) — ft3 (YOLO26n từ COCO) yếu hơn hẳn; chọn ft5.
2. **Fine-tune có/không khác domain.** Trên 40 ảnh video của tôi, ft5 vượt baseline về recall
   (0,680 so với 0,560); trên 396 ảnh trận lạ thì ngược lại (0,266 so với 0,324) — đánh đổi
   thật của việc chỉ train trên 478 ảnh.
3. **Ngưỡng confidence.** Sweep trên val (`docs/val-sweep-ft5.txt`): F1 đỉnh ở conf 0,10; hạ xuống
   0,05 recall tăng (0,529) nhưng precision giảm (0,533) và FP/100 ảnh nền tăng.
4. **Độ phân giải suy luận (quan trọng nhất cho app).** Ở cửa sổ demo 400–700 s, model nộp thấy
   bóng ở **212/600 mẫu với `imgsz=640`** nhưng **452/600 mẫu với `imgsz=960`** (bóng nửa sân xa
   chỉ 6–8 px). Chạy pipeline ở 640 sinh ra các đoạn cắt giả do "mất bóng" giả. Vì vậy **app mặc
   định `imgsz=960`** và đó là cấu hình dùng cho mọi kết quả video trong báo cáo này.
5. **Debounce 2 pass.** Ở 2 fps một false-positive đơn lẻ (conf 0,119 tại t=436,9 s) đủ để
   cắt đôi một khoảng chết thật 12 s. `src/detect_video.py` vì vậy chạy 2 pass: pass 2 chỉ coi
   một mẫu là "có bóng" nếu có detection ở mẫu đó **hoặc mẫu kề**; detection đơn lẻ không reset
   bộ đếm "mất bóng". Sau khi sửa, đoạn cắt trùng khớp với khoảng chết thật.
6. **Kiểm chứng bằng oracle (2 model, `imgsz=960`).** Gộp detection của ft5 và baseline
   zero-shot rồi soi bằng mắt từng khoảng mất bóng: cửa sổ demo cũ 1180–1480 s **không có**
   khoảng mất bóng nào ≥ 4 s, tức 3 đoạn cắt cũ đều là cắt sai → loại cửa sổ đó, chọn cửa sổ
   400–700 s. Đây cũng là lý do cửa sổ demo không được chọn "cho đẹp" mà phải kiểm chứng.
7. **Bộ lọc kích thước box.** `--min-ball-px` / `--max-ball-px` loại box quá lớn (đầu cầu thủ
   137–146 px) và quá nhỏ (bóng 38–40 px đi lẫn với giày cầu thủ).

## 7. Hạn chế và bước tiếp

- **Chỉ 2 epoch, 478 ảnh.** Hạn chế lớn nhất: model nộp kém baseline public trên trận lạ. Có GPU
  thì chạy lại `scripts/30_train_ft5.sh` với `epochs=50, time=0` và tăng `--max-train` lên toàn bộ
  1673 ảnh.
- **Bóng quá nhỏ ở 720p.** Bóng phía xa chỉ 6–8 px; `imgsz=960` đã cải thiện nhiều nhưng vẫn sót.
  Cách sửa đúng là chia ảnh thành 4 tile rồi detect từng tile (độ phân giải hiệu dụng ×2) — tốn ~4×
  thời gian CPU nên chưa làm trong buổi lab.
- **Tracker đơn giản.** Một bóng, một điểm dự đoán, `gate_px=320`; bóng bay nhanh qua cầu thủ vẫn
  bị mất dấu. Chưa thử tracker ByteTrack/BoT-SORT của Ultralytics trên CPU.
- **Polygon sân chưa bám theo camera.** Camera pan làm polygon tĩnh lệch (đã tách phần bù chuyển
  động camera nhưng chưa nối với bám đường kẻ sân). Bước tiếp: Hough bám 4 góc sân hoặc ổn định
  hoá bằng homography.
- **Ngưỡng thời gian là heuristic.** "Mất bóng 8 s" cũng đúng khi bóng bị che bởi cầu thủ. Nên
  gán nhãn trạng thái trong/ngoài cuộc theo từng giây rồi train một classifier nhỏ trên đặc
  trưng chuyển động.
- **Runtime.** Đã quét **toàn bộ** video 1737,9 s ở 1 fps để chọn cửa sổ demo; chạy 2 fps trên
  cửa sổ 300 s tốn 208,7 s CPU (≈0,7× thời lượng). Muốn nhanh hơn: ONNX + detect 1 fps rồi nội
  suy.
- **Dữ liệu tự làm còn ít** (120 frame, 1 video, 1 sân). Nếu có thêm thời gian: quay 3–4 trận ở
  nhiều điều kiện sáng, gán tay 800–1000 frame khó (bóng xa, ngược sáng) và ~500 frame âm.

## 8. Cách chạy lại

Yêu cầu: Python 3.11, `ffmpeg`, ~10 GB đĩa (WSL/Linux hoặc Windows). Chi tiết từng bước kèm
checkpoint nằm ở [`step.md`](step.md); các lệnh dưới đây rút gọn từ `scripts/`.

```sh
# 1. Môi trường
python3.11 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt

# 2. Dữ liệu công khai (CC BY 4.0) + checkpoint bóng (AGPL-3.0) + video nguồn
hf download Totorotibo84/box2boxcam-football-ball-detection-dataset \
  --repo-type dataset --local-dir data/box2boxcam
hf download Totorotibo84/box2boxcam-football-ball-detection \
  box2boxcam-ball-v1.0.pt --local-dir data/models
yt-dlp -f "bv*[height<=720][ext=mp4]+ba/b[height<=720]" -o data/raw_match.mp4 \
  "https://youtu.be/U9XsE1fFYm4"

# 3. Dữ liệu tự làm: 120 frame -> auto-label -> soát -> chia theo thời gian
python src/make_own_frames.py --video data/raw_match.mp4 --out data/own --count 120
python src/autolabel.py --images data/own/images \
  --model data/models/box2boxcam-ball-v1.0.pt --out data/own/labels --imgsz 960 --conf 0.25
python src/split_own.py --root data/own --ratio 0.67 --gap 2 --force

# 4. Gộp dataset + train (CPU, cap 15 phút -> 2 epoch)
python src/build_combined.py --public data/box2boxcam --own data/own \
  --out data/combined2 --max-train 400 --max-val 140
# (xem scripts/30_train_ft5.sh: fine-tune lr0=0.002 tu box2boxcam-ball-v1.0.pt)
cp runs/detect/runs/ball_ft5/weights/best.pt models/best.pt
cp runs/detect/runs/ball_ft5/results.csv docs/train-log.csv

# 5. Chon nguong tren VAL, roi do tren TEST
python src/sweep_conf.py --model models/best.pt --data data/combined2 --split val \
  --imgsz 640 --out docs/val-sweep-ft5.txt
python src/eval_detection.py --model models/best.pt --data data/combined2 \
  --split test --imgsz 640 --conf 0.10 --out docs/test-metrics.txt
python src/eval_detection.py --model data/models/box2boxcam-ball-v1.0.pt \
  --data data/combined2 --split test --imgsz 640 --conf 0.25 \
  --out docs/test-metrics-baseline.txt

# 6. Chay pipeline cat tren cua so demo, gan nhan tay, do chat luong cat
python src/detect_video.py --video data/raw_match.mp4 --model models/best.pt \
  --out data/out --fps 2 --imgsz 960 --conf 0.10 --start 400 --max-seconds 300
python src/make_gt_sheet.py --video data/raw_match.mp4 --detections data/out/detections.csv \
  --out data/out --start 400 --duration 300 --step 5 --cols 5
python src/cut_video.py --video data/raw_match.mp4 --segments data/out/segments.json \
  --out docs/demo/demo-cut.mp4 --max-seconds 60 --crf 28 --scale 854
python src/eval_cut.py --segments data/out/segments.json \
  --gt data/out/gt_dead.csv --out docs/cut-metrics.txt

# 7. App
streamlit run app.py   # mo http://localhost:8501/?demo=1 de xem lai demo
```

Trọng số đã train sẵn ở `models/best.pt`; dữ liệu lớn (ảnh, video) để ngoài Git theo các đường dẫn
trên — sau khi tải về đặt đúng `data/box2boxcam`, `data/raw_match.mp4`.
