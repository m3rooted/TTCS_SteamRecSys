# Lý thuyết khuyến nghị game Steam

## 1. Bài toán

Từ một game mẫu, xếp hạng các game còn lại trong catalog để lấy Top-K. Catalog FronkonGames cung cấp tên, mô tả, thể loại, danh mục, tag và số đánh giá tổng hợp cho từng game. Để chọn đúng bản ghi khi nhiều game trùng tên, có thể nhập AppID. [Nguồn dữ liệu](https://www.kaggle.com/datasets/fronkongames/steam-games-dataset)

## 2. Cách tính điểm

**Phổ biến (`popularity`).** Lấy `log(1 + Positive)` của từng game rồi chia cho giá trị lớn nhất trong catalog. Log làm giảm khoảng cách giữa game có rất nhiều và rất ít lượt đánh giá. Khi toàn bộ số lượt đánh giá bằng 0, điểm phổ biến bằng 0.

**Cơ bản (`basic`).** Với hai game có tập thể loại $A$ và $B$, tính Jaccard bằng số thể loại chung chia cho tổng số thể loại khác nhau.

$$J(A,B)=\frac{|A\cap B|}{|A\cup B|}$$

Ví dụ, game mẫu thuộc `Action, Adventure`, ứng viên thuộc `Adventure, Indie`. Điểm Jaccard là $1/3$. Nếu cả hai tập đều rỗng, điểm bằng 0.

**Nội dung (`content`).** Nối tên, mô tả, thể loại, danh mục và tag thành một đoạn văn bản cho mỗi game. TF-IDF tăng trọng số cho các từ đặc trưng của từng game. Cosine đo mức giống nhau giữa hai vector TF-IDF.

$$\operatorname{cosine}(x,y)=\frac{x\cdot y}{\|x\|\|y\|}$$

**Nâng cao (`advanced`).** Lấy 85% điểm tương đồng nội dung và 15% điểm phổ biến. Tỷ lệ này ưu tiên sự giống nhau với game mẫu, đồng thời cộng thêm một phần nhỏ cho các game có nhiều lượt đánh giá tích cực.

$$s=0.85\times\text{cosine}+0.15\times\text{popularity}$$

## 3. Thiết kế thực nghiệm

1. Giữ `Tags` làm nhãn đánh giá và bỏ cột này khỏi đầu vào của mô hình.
2. Xáo trộn các AppID có tag với seed 42. Duyệt danh sách đến khi đủ 500 truy vấn hợp lệ hoặc hết ứng viên. Mỗi tên game chỉ được chọn một lần làm truy vấn.
3. Độ liên quan là Jaccard giữa tập tag của hai game. Bỏ qua truy vấn nếu không có ứng viên chung tag. Khi xếp hạng, bỏ game mẫu và các bản ghi cùng tên. Cả danh sách của mô hình lẫn danh sách lý tưởng chỉ lấy một bản ghi cho mỗi tên.
4. Chấm cả bốn mô hình trên cùng tập truy vấn và lấy trung bình.

| Chỉ số | Ý nghĩa |
| --- | --- |
| Precision@K | Số kết quả có ít nhất một tag chung chia cho K. Vị trí trống có điểm 0 |
| NDCG@K | Ưu tiên đưa game có Jaccard trên tag cao lên đầu danh sách |
| Coverage@K | Số tên game đã xuất hiện chia cho tổng số tên game trong catalog sau khi lọc |

Thực nghiệm chấm điểm bằng 0 cho mục thiếu tag và đo khả năng tìm game có tag tương tự. Để đo mức độ hài lòng của người chơi cần thêm dữ liệu phản hồi. [Kết quả thực nghiệm](reports/metadata_experiment.csv)
