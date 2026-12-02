# Demo

Sinh bởi `scripts/32_demo_run.sh` (detect + GT sheet + cắt video) và `src/eval_cut.py` (đo chất lượng cắt).

| File | Nội dung |
|---|---|
| `demo-cut.mp4` | các đoạn `keep` sau khi bỏ đoạn bóng ngoài cuộc (≤ 60 s, 854×480) |
| `segments.json` | `cuts` / `keep` / `summary` của lần chạy |
| `timeline.csv` | từng frame mẫu: có bóng?, tốc độ, mất bóng bao lâu, trạng thái in/out, `cam_dx/cam_dy` |
| `detections.csv` | box bóng được chọn mỗi frame mẫu |
| `stills/` | 6 frame annotate (box xanh = bóng, nhãn IN/OUT) |
| `gt_sheet_*_p*.jpg` | contact sheet 5 giây/lần để gán nhãn tay đoạn bóng chết |

## Tham số lần chạy

`scripts/32_demo_run.sh <start_s> <dur_s> <conf> [model] [fps] [imgsz]`

Tham số đã dùng cho bản demo nộp:

```
bash scripts/32_demo_run.sh <START> <DUR> 0.10 models/best.pt 2 960
```

- `imgsz = 960` — **bắt buộc**: bóng ở nửa sân xa chỉ 6–8 px, ở `imgsz=640` model mất bóng
  (212/600 mẫu có detect) trong khi ở 960 là 452/600. Dùng 640 sẽ sinh đoạn cắt giả.
- `conf = 0.10` — chọn trên **val** (`docs/val-sweep-ft5.txt`), không chọn trên test.
- `fps = 2` — 2 mẫu/giây.

Ngưỡng quyết định (mặc định): mất bóng ≥ 8 s, bóng đứng yên ≥ 10 s (< 2 px/s so với camera),
đoạn tối thiểu 10 s, giữ thêm 2 s hai đầu, cap cắt 60% cửa sổ. Polygon sân tắt (camera pan làm
polygon tĩnh lệch).

## Gán nhãn tay đoạn bóng chết

`gt_dead.csv` (cột `start_s,end_s`) là ground truth do người soát bằng mắt, **không nằm trong
repo** (xem `docs/cut-metrics.txt` để biết các đoạn GT đã dùng). Quy trình:

1. `src/make_gt_sheet.py` dựng contact sheet 5 giây/lần có box bóng vẽ lên.
2. `src/zoom_src.py` / `src/zoom_wide.py` phóng to 120–420 px quanh mốc cần phân định.
3. Ghi các đoạn bóng không có trong khung (≥ 8 s) vào `gt_dead.csv`.
4. `src/eval_cut.py --segments ... --gt ... --out docs/cut-metrics.txt` cho
   CutRecall / CutPrecision / số giây bóng sống bị cắt nhầm.
