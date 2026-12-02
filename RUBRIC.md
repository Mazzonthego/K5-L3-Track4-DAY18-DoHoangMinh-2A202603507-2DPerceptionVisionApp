# Chấm điểm Lab N18 · 100 điểm + 10 bonus

Chấm cách bạn làm, không chấm công nghệ bạn chọn. Một app đơn giản, đo trung thực, kể rõ ràng sẽ được điểm cao hơn
một app phức tạp có số không ai kiểm được.

| Điểm | Mục | Điểm cao khi |
|---:|---|---|
| 10 | **Ý tưởng** | Có người dùng và tình huống cụ thể; có một con số cho biết app "dùng được". |
| 20 | **Dữ liệu** | Bạn tự thu thập hoặc tuyển chọn và gán nhãn. Data card ghi rõ nguồn (phần nào tự làm, phần nào tải về), số lượng, cách gán, cách soát nhãn và license/riêng tư. Dữ liệu chia theo nguồn để không rò rỉ. |
| 15 | **Model và train** | Train hoặc fine-tune thật trên dữ liệu của bạn. Lựa chọn (model, kích thước ảnh, augmentation...) có lý do. Có log. |
| 25 | **Đo trung thực** | Đo trên test tách riêng sau khi chốt mô hình. Phân tích ít nhất ba lỗi thật nếu có đủ. Nếu có dưới ba lỗi, ghi số lỗi và phân tích toàn bộ lỗi thấy được. Kèm ảnh cho các lỗi đã nêu và ghi giới hạn của phép đo. |
| 20 | **App** | Chạy được theo hướng dẫn. Làm nhiều hơn vẽ box: đếm, cảnh báo, đo, quyết định... Có demo. |
| 10 | **Report, chạy lại được** | REPORT đủ mục. Người khác làm theo hướng dẫn thì chạy được. |
| +10 | **Sáng tạo / độ khó** | Ý tưởng lạ, ghép nhiều bài toán, dữ liệu khó tự làm, deploy thật (điện thoại, Pi, web công khai), hoặc một thí nghiệm cải tiến có so sánh công bằng. |

**Trần 50 điểm** nếu một trong các điều sau xảy ra:
- tập test bị dùng để train hoặc chọn cấu hình;
- số trong report không có log và không chạy lại ra được;
- dataset có sẵn được dùng nguyên vẹn nhưng khai là tự làm.

Repo private hoặc không chạy theo hướng dẫn: chấm trên những gì xem được.

**Gợi ý cho người chấm:** đọc mục 1 và 4 của REPORT trước. Rồi mở demo. Rồi chạy thử app nếu được. Cuối cùng mới
đọc code.
