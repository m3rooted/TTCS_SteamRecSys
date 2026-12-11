# Bảng phân chia công việc

**Đề tài** — Hệ khuyến nghị trò chơi Steam.

Hệ thống gợi ý game tương tự từ catalog Steam của FronkonGames. Đầu vào là tên hoặc AppID của một game mẫu. Hệ thống hoạt động mà không cần tài khoản hay lịch sử chơi.

| STT | Hạng mục công việc | Trạng thái | Người phụ trách |
| --- | --- | --- | --- |
| 1 | Thu thập catalog Steam Games Dataset của FronkonGames và xác định các cột cần dùng | Hoàn thành | Nguyễn Dương Quang |
| 2 | Đọc và kiểm tra CSV, xử lý lỗi tiêu đề, chuẩn hóa metadata và lọc các mục ngoài game nhận diện được | Hoàn thành | Nguyễn Dương Quang |
| 3 | Xây dựng hai mô hình cơ bản gồm xếp hạng theo độ phổ biến và Jaccard theo thể loại | Hoàn thành | Nguyễn Dương Quang |
| 4 | Xây dựng mô hình gợi ý theo nội dung bằng TF-IDF và cosine, sau đó kết hợp với độ phổ biến thành mô hình nâng cao | Hoàn thành | Nguyễn Dương Quang |
| 5 | Cài đặt lệnh gợi ý Top-K theo tên hoặc AppID của game mẫu và loại kết quả trùng tên | Hoàn thành | Lương Đức Khải An |
| 6 | Kiểm tra lệnh gợi ý, bộ đọc CSV, cách tính điểm và các trường hợp lỗi bằng dữ liệu mẫu và catalog thật | Hoàn thành | Lương Đức Khải An |
| 7 | Chạy thực nghiệm 500 truy vấn và so sánh bốn mô hình bằng Precision@10, NDCG@10 và Coverage@10 | Hoàn thành | Lương Đức Khải An |
| 8 | Tổng hợp bảng số liệu, vẽ biểu đồ và hoàn thiện báo cáo | Đang thực hiện | Lương Đức Khải An và Nguyễn Dương Quang |

Đã có [bảng số liệu thực nghiệm](reports/metadata_experiment.csv), [tài liệu lý thuyết](co_so_ly_thuyet.md) và [hướng dẫn chạy](README.md). Hạng mục cuối còn phần biểu đồ và báo cáo tổng hợp.
