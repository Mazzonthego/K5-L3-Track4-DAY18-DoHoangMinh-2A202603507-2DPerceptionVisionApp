# Demo

Sinh bởi `scripts/24_demo.sh` (detect + cut) và `src/eval_cut.py` (đo chất lượng cắt).

| File | Nội dung |
|---|---|
| `demo-cut.mp4` | các đoạn `keep` sau khi bỏ đoạn bóng ngoài cuộc (≤ 40 s, 854×480) |
| `segments.json` | `cuts` / `keep` / `summary` của lần chạy |
| `timeline.csv` | từng frame mẫu: có bóng?, tốc độ, mất bóng bao lâu, trạng thái in/out |
| `detections.csv` | box bóng được chọn mỗi frame mẫu |
| `stills/` | 4 frame annotate (box xanh = bóng, nhãn IN/OUT) |

Tham số lần chạy: `--fps 2 --imgsz 640 --conf 0.25`, cửa sổ video gốc
`12:00–16:00` (start 720 s, dài 240 s). Ngưỡng: mất bóng ≥ 8 s, bóng đứng yên ≥ 10 s
(< 2 px/s), đoạn tối thiểu 10 s, giữ thêm 2 s hai đầu, cap cắt 60% cửa sổ.

`gt_dead.csv` (ground truth do người gán tay) không nằm trong repo; xem `docs/cut-metrics.txt`
để biết các đoạn GT đã dùng.
