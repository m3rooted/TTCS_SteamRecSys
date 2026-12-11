# Hệ khuyến nghị trò chơi Steam

Mini project tìm game tương tự từ catalog Steam. Bạn nhập tên hoặc AppID của một game mẫu và nhận danh sách Top-K. Hệ thống có thể chạy mà không cần tài khoản hay lịch sử chơi.

## Chạy chương trình

Dùng Python 3.12 trở lên. Mở PowerShell trong thư mục dự án, cài thư viện rồi tải dữ liệu.

```powershell
python -m pip install -r requirements.txt
python main.py download-data
```

CSV khoảng 400 MB được lưu ở `data/raw/games.csv`. Lệnh tải dùng bản FronkonGames đã ghim và kiểm tra SHA-256. Nếu đã có CSV khác, truyền `--data duong-dan.csv` khi gợi ý hoặc chạy thực nghiệm. [Bộ dữ liệu trên Kaggle](https://www.kaggle.com/datasets/fronkongames/steam-games-dataset) · [Bản CSV của FronkonGames](https://huggingface.co/datasets/FronkonGames/steam-games-dataset/blob/52ba62abfa707a2fa31f4d147c2777a9d9fbd2da/games.csv)

Bộ đọc bỏ các bản ghi có tên kết thúc bằng Playtest, Demo, Soundtrack, các mục chỉ có thể loại công cụ hoặc phim và hai sách số đã xác minh theo AppID. CSV thiếu cột loại sản phẩm, nên bộ lọc dựa vào các dấu hiệu có sẵn. [Sách Portal 2 trên Steam](https://store.steampowered.com/app/104600/) · [Sách Tomb Raider trên Steam](https://store.steampowered.com/app/233410/)

Nếu `.venv` đã có đủ thư viện, chạy các lệnh dưới đây bằng `.\.venv\Scripts\python.exe` thay cho `python`.

```powershell
python main.py recommend --game "Portal 2" --top-k 10
python main.py recommend --game 620 --model content --top-k 10
python main.py recommend --game "Portal 2" --model basic --top-k 10
python main.py recommend --game "Portal 2" --model popularity --top-k 10
```

## Các mô hình

| Tùy chọn | Cách tính điểm |
| --- | --- |
| `popularity` | Xếp theo số đánh giá tích cực (`Positive`) của game |
| `basic` | Tính độ trùng thể loại bằng Jaccard |
| `content` | Dùng TF-IDF và cosine trên tên, mô tả, thể loại, danh mục và tag |
| `advanced` (mặc định) | Kết hợp 85% điểm nội dung và 15% điểm phổ biến |

Chọn `content` để xếp hạng theo metadata. `popularity` và `advanced` dùng số đánh giá tích cực tổng hợp theo game.

Kết quả chỉ giữ ứng viên có điểm dương và lấy bản ghi có điểm cao nhất cho mỗi tên. Khi hai điểm bằng nhau, dòng đứng trước trong CSV được ưu tiên.

Lệnh gợi ý tự tạo vector TF-IDF từ CSV. Với catalog đầy đủ, bước này có thể mất vài chục giây.

## Thực nghiệm

```powershell
python main.py experiment --top-k 10 --queries 500 --seed 42
```

Thực nghiệm giữ riêng `Tags` để chấm độ liên quan giữa các game và bỏ cột này khi tạo đặc trưng. Kết quả gồm Precision@K, NDCG@K và độ phủ catalog. Các chỉ số phản ánh độ khớp tag. [Bảng kết quả](reports/metadata_experiment.csv) · [Phương pháp và công thức](co_so_ly_thuyet.md)

Lệnh trên lưu báo cáo kèm SHA-256 của CSV đầu vào. Với thiết lập khác, thêm `--output reports/thu-nghiem.csv` để lưu riêng.

## Đọc mã nguồn

1. `main.py` nhận lệnh và in kết quả.
2. `recommender.py` đọc CSV, tạo đặc trưng và xếp hạng game.
3. `experiment.py` tính chỉ số cho bốn mô hình.
