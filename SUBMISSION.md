# Nộp bài K5 · Track 4 · Day 18

Bạn có thể làm cá nhân hoặc theo nhóm. Nộp URL repo GitHub **public** vào mục **Day 18 của Track 4 trên LMS** trước **23:59 ngày làm lab, giờ Việt Nam (GMT+7)**. Nếu Coach công bố mốc riêng, dùng mốc đó.

## Tên repo

| Hình thức | Mẫu tên repo |
|---|---|
| Cá nhân | `K5-L3-Track4-DAY18-<HoVaTen>-<MSSV>-2DPerceptionVisionApp` |
| Nhóm | `K5-L3-Track4-DAY18-<TenNhom>-2DPerceptionVisionApp` |

Viết họ tên hoặc tên nhóm không dấu, liền nhau. Nếu làm nhóm, dùng chung repo của trưởng nhóm. Mỗi thành viên tự dán cùng URL lên LMS bằng tài khoản của mình.

## File cần có

Bài Vision App đặt `REPORT.md` ở gốc repo cho cả bài cá nhân và bài nhóm. Đây là đường dẫn `verify.py` dùng để đọc báo cáo.

| File hoặc thư mục | Nội dung |
|---|---|
| `REPORT.md` | Báo cáo cho app theo 8 mục có sẵn. Mỗi mục bắt buộc có ít nhất 10 từ. Giữ tiêu đề mục 6 kể cả khi không làm thử nghiệm thêm. |
| Code và cấu hình chạy | Đặt mã trong `src/` hoặc chỉ rõ thư mục app trong mục 8. Ghi lệnh cài đặt, train, đo và chạy app. |
| Dữ liệu, weights và log | Ghi nguồn dữ liệu, cấu hình train và cách chia train/val/test. Đưa log và weights ra khỏi `runs/` trước khi nộp, hoặc ghi link Coach mở được. |
| Demo và ảnh lỗi | Đặt demo trong `docs/demo/` hoặc dùng tên như `docs/demo.gif`. Với tên khác, ghi `Demo: docs/man-hinh-app.png` ở mục 5. Demo online dùng `Demo: https://…`. Phân tích ảnh lỗi theo [mục 4 của báo cáo](REPORT.md#4-đo-trung-thực). |
| `TEAM.md` | Điền khi làm nhóm. Mỗi người ghi phần việc và điều đã học. Bài cá nhân có thể bỏ file mẫu này. |

## Lưu log và weights

Git bỏ qua `runs/`. Với Ultralytics, mở thư mục train đã in ra và chép `results.csv` sang `docs/train-log.csv`. Lưu đầu ra đo test vào `docs/test-metrics.txt`. Dẫn hai đường dẫn trong mục 3 và 4 của báo cáo.

Với weights tối đa 50 MB và được phép chia sẻ, chép checkpoint đã chọn sang `models/final.pt`. Ví dụ YOLO trong guide lưu ngưỡng đã chọn ở `models/conf.txt`. Nếu lưu dữ liệu hoặc weights ngoài repo, ghi link Coach mở được và vị trí cần đặt tệp sau khi tải ở mục 8.

## Trước khi gửi link

### 1. Kiểm tra bài ở máy

Chạy lệnh ở gốc repo với Python 3.10 trở lên. Nếu dùng môi trường ở ngoài repo trên Windows, xem [cách gọi Python của môi trường](README.md#môi-trường-python-trên-windows).

```sh
python verify.py
```

Khi thấy **ĐẠT KIỂM TRA ĐỊNH DẠNG**, chạy lại app bằng lệnh đã ghi trong báo cáo. Mở log, kiểm trọng số và thử từng link. Thử link công khai ở cửa sổ ẩn danh. Với link giới hạn quyền xem, cấp quyền cho Coach. File trên 50 MB lưu ở Drive, Hugging Face hoặc GitHub Release.

### 2. Commit và push lên fork

Làm trên nhánh mặc định của fork. Kiểm tra `origin` trỏ tới fork bài nộp của bạn hoặc của trưởng nhóm.

```sh
git remote -v
git status --short
```

Thêm tệp bài làm vào danh sách commit. Kiểm lại danh sách gồm báo cáo, code, cấu hình, demo và bằng chứng bạn lưu trong repo. Bỏ tệp riêng tư, token và tệp tạm khỏi danh sách trước khi commit.

```sh
git add --all
git diff --cached --name-only
```

Nếu lỡ thêm một tệp, dùng `git restore --staged -- "ten-tep"` với đúng đường dẫn tệp đó.

```sh
git commit -m "Hoan thanh Lab Day 18"
git push
git rev-parse HEAD
```

### 3. Mở repo và gửi link

Mở repo GitHub ở cửa sổ ẩn danh. Kiểm tra commit mới nhất trên nhánh mặc định, mở `REPORT.md` và demo từ trang GitHub rồi dán URL repo vào LMS. Lưu mã vừa in từ `git rev-parse HEAD` để Coach đối chiếu nếu repo có commit mới. Xem [quy định về phiên bản chấm](RULES.md#phiên-bản-chấm-và-nộp-muộn).
