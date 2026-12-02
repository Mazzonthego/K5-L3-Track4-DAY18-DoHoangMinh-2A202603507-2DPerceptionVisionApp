# Checkpoint Day 18 · Track 4

Thời gian tính từ lúc bắt đầu lab. Đối chiếu đầu ra và cột tự kiểm ở cuối mỗi chặng.

| Thời gian | Việc làm | Đầu ra | Tự kiểm |
|---|---|---|---|
| 0:00–0:10 | Chọn ý tưởng và chỉ số đánh giá | Một câu mô tả app, người dùng và chỉ số mục tiêu | Giải thích được chỉ số cho biết app có đáp ứng nhu cầu của người dùng hay không. |
| 0:10–0:35 | Thu thập ảnh hoặc video | Dữ liệu có tên nguồn | Tra được nguồn, quyền dùng và số lượng ảnh. |
| 0:35–1:00 | Gán nhãn, soát nhãn và chia dữ liệu | Nhãn đã rà và danh sách train/val/test | Giải thích được vì sao ảnh cùng nguồn nằm chung một tập. Vẽ thử nhãn lên ảnh và rà từng ảnh test. |
| 1:00–1:20 | Train và chọn mô hình trên val | Trọng số, log train và ngưỡng đã chọn | Nếu máy chỉ có CPU, bắt đầu với [cấu hình nhẹ trong guide](guide/index.html#recipes). Ghi lý do chọn mô hình và ngưỡng trên val. |
| 1:20–1:40 | Đo test sau khi chốt mô hình, rồi thử app | Log test, phân tích lỗi và một lượt app chạy | Giữ nguyên mô hình, ngưỡng và tập test trong lượt đo cuối. Chạy app với một đầu vào và kiểm kết quả. |
| 1:40–2:00 | Hoàn thiện demo và báo cáo | Repo bài làm có `REPORT.md` | Chạy `python verify.py`. Mở demo và kiểm log, weights cùng các link theo [SUBMISSION.md](SUBMISSION.md). |
