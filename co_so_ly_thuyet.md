# Cơ sở lý thuyết hệ khuyến nghị trò chơi Steam

## 1. Bài toán khuyến nghị

Hệ khuyến nghị chọn và sắp xếp các mục để người dùng dễ tìm được nội dung phù hợp. Lọc theo nội dung dựa vào đặc trưng của các mục, còn lọc cộng tác khai thác mẫu tương tác giữa người dùng và các mục. Một hệ khuyến nghị lai kết hợp nhiều tín hiệu hoặc phương pháp để tính điểm. [Tổng quan các hướng khuyến nghị của Google](https://developers.google.com/machine-learning/recommendation/overview/candidate-generation) · [Burke, 2002](https://link.springer.com/article/10.1023/A:1021240730564)

Đề tài giải bài toán **xếp hạng Top-K theo một game mẫu (item-to-item)**. Gọi $I$ là catalog sau khi lọc, $q$ là game mẫu được chọn bằng tên hoặc AppID và $i$ là một game ứng viên. Mỗi mô hình tính điểm $s(q,i)$ rồi trả về tối đa $K$ game theo điểm giảm dần. Chương trình bỏ các bản ghi trùng tên chuẩn hóa với $q$, chỉ giữ ứng viên có điểm dương và lấy một bản ghi cho mỗi tên. Khi bằng điểm, bản ghi đứng trước trong CSV được ưu tiên.

Game mẫu cung cấp ngữ cảnh cho truy vấn hiện tại. Chương trình hoạt động mà không cần tài khoản, hồ sơ hay lịch sử mua và chơi của từng người.

## 2. Dữ liệu và biểu diễn

Dự án sử dụng **Steam Games Dataset** của FronkonGames. Mỗi bản ghi mô tả một ứng dụng trên Steam. Chương trình kiểm tra cấu trúc CSV, lọc các mục ngoài game có thể nhận diện và dùng AppID để phân biệt bản ghi. Khi xếp hạng và tính độ phủ, tên được chuẩn hóa Unicode, chữ hoa thường và khoảng trắng để nhận diện các bản ghi trùng tên. [Bộ dữ liệu trên Kaggle](https://www.kaggle.com/datasets/fronkongames/steam-games-dataset) · [Hồ sơ bộ dữ liệu do FronkonGames công bố](https://huggingface.co/datasets/FronkonGames/steam-games-dataset)

| Trường | Vai trò |
| --- | --- |
| `AppID`, tên | Tra cứu game mẫu. Tên cũng là đầu vào cho mô hình nội dung |
| Mô tả, thể loại, danh mục | Đặc trưng văn bản. Thể loại còn được dùng riêng trong mô hình Jaccard |
| `Tags` | Đặc trưng nội dung khi gợi ý. Trong thực nghiệm, giữ riêng để chấm mức độ liên quan |
| `Positive` | Số đánh giá tích cực tổng hợp theo game, dùng để tính độ phổ biến |
| Giá | Thông tin hiển thị trong kết quả |

`Positive` là thống kê theo game. Tag trên Steam có thể do nhà phát triển, người chơi hoặc kiểm duyệt viên Steam gắn. Hai tín hiệu này phản ánh thông tin ở cấp game. [Tài liệu Steamworks về tag](https://partner.steamgames.com/doc/store/tags)

## 3. Các phương pháp xếp hạng

### 3.1. Độ phổ biến

Mô hình `popularity` là đường cơ sở. Gọi $c_i$ là số đánh giá tích cực của game $i$. Chương trình dùng 0 cho giá trị thiếu, không hợp lệ hoặc âm. Điểm phổ biến là

$$
a_i = \ln(1+c_i), \qquad
s_{\mathrm{pop}}(i) =
\begin{cases}
\dfrac{a_i}{\max_{j\in I} a_j}, & \text{khi } \max_{j\in I} a_j > 0,\\
0, & \text{ngược lại}.
\end{cases}
$$

Phép log và chuẩn hóa đưa điểm về thang từ 0 đến 1 để kết hợp với điểm nội dung. Thứ tự theo độ phổ biến vẫn đi theo số đánh giá tích cực. Điểm của một ứng viên không thay đổi theo game mẫu.

### 3.2. Jaccard theo thể loại

Mô hình `basic` biểu diễn mỗi game bằng một tập thể loại. Gọi $G_q$ và $G_i$ là tập thể loại của game mẫu và ứng viên. Độ tương đồng bằng số thể loại chung chia cho số thể loại phân biệt trong cả hai tập. [Định nghĩa hệ số Jaccard trong tài liệu SciPy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.distance.jaccard.html)

$$
s_{\mathrm{basic}}(q,i) = J(G_q,G_i) = \dfrac{|G_q\cap G_i|}{|G_q\cup G_i|}.
$$

Ví dụ, game mẫu có `Action, Adventure` và ứng viên có `Adventure, Indie` thì điểm Jaccard bằng $1/3$. Khi cả hai tập rỗng, dự án quy ước điểm bằng 0.

### 3.3. TF-IDF và độ tương đồng cosine

Mô hình `content` ghép tên, mô tả, thể loại, danh mục và tag thành một văn bản cho mỗi game. Bộ vector hóa làm việc với từ đơn và giữ tối đa 50.000 đặc trưng. TF-IDF gán trọng số cao hơn cho từ xuất hiện nhiều trong một game và ít xuất hiện trong catalog. [Tài liệu scikit-learn về TF-IDF](https://scikit-learn.org/stable/modules/feature_extraction.html#tfidf-term-weighting)

Gọi $N$ là số bản ghi sau lọc, $\mathrm{tf}(t,i)$ là số lần từ $t$ xuất hiện trong văn bản của game $i$ và $\mathrm{df}(t)$ là số bản ghi chứa từ đó. Công thức khớp với thiết lập TF-IDF mặc định mà dự án dùng trong scikit-learn.

$$
\mathrm{idf}(t) = \ln\left(\dfrac{1+N}{1+\mathrm{df}(t)}\right)+1, \qquad
w_{t,i} = \mathrm{tf}(t,i)\,\mathrm{idf}(t).
$$

Với hai vector TF-IDF $\mathbf{v}_q$ và $\mathbf{v}_i$, điểm nội dung được tính bằng cosine.

$$
s_{\mathrm{content}}(q,i) =
\dfrac{\mathbf{v}_q\cdot\mathbf{v}_i}{\lVert\mathbf{v}_q\rVert_2\,\lVert\mathbf{v}_i\rVert_2}.
$$

Chương trình chuẩn hóa L2 các vector khác 0 khi tạo TF-IDF, nên tích vô hướng giữa hai vector đã chuẩn hóa cho ra điểm cosine. Nếu một vector bằng 0, mã hiện tại cho điểm 0.

### 3.4. Mô hình lai theo trọng số

Mô hình nâng cao `advanced` kết hợp độ tương đồng nội dung và độ phổ biến bằng tổng có trọng số. Cách tính ưu tiên đặc trưng của game mẫu và cộng thêm một phần điểm theo số đánh giá tích cực của ứng viên. [Burke, 2002, về hệ khuyến nghị lai](https://link.springer.com/article/10.1023/A:1021240730564)

$$
s_{\mathrm{advanced}}(q,i) =
0.85\,s_{\mathrm{content}}(q,i)+0.15\,s_{\mathrm{pop}}(i).
$$

Hai hệ số 0,85 và 0,15 là giá trị đặt trước trong mã. Bảng thực nghiệm hiện tại so sánh cấu hình này với ba phương pháp còn lại.

## 4. Thiết kế thực nghiệm

Trong thực nghiệm, dự án giữ riêng cột `Tags` để tạo **nhãn liên quan thay thế**. TF-IDF được xây dựng trên toàn bộ catalog sau lọc từ tên, mô tả, thể loại và danh mục. Với tập tag $T_q$ của game mẫu và tập tag $T_i$ của ứng viên, độ liên quan dùng để chấm là $g(q,i)=J(T_q,T_i)$. Mục thiếu tag có độ liên quan bằng 0.

Báo cáo dùng $K=10$ và seed 42. Chương trình xáo trộn các AppID có tag, lấy tối đa 500 truy vấn hợp lệ và chỉ lấy một truy vấn cho mỗi tên chuẩn hóa. Một truy vấn hợp lệ có ít nhất một ứng viên khác tên với game mẫu và có tag chung. Cả bốn phương pháp được chấm trên cùng truy vấn và tập ứng viên. [Mã thực nghiệm](experiment.py)

### 4.1. Precision@K

Gọi $L_K(q)=(i_1,\ldots,i_m)$ là danh sách của mô hình với $m\le K$. Một kết quả được tính là liên quan khi có ít nhất một tag chung. Vị trí chưa được lấp làm giảm Precision vì mẫu số luôn là $K$.

$$
\mathrm{Precision@}K(q)=
\dfrac{1}{K}\sum_{r=1}^{m}\mathbf{1}\{g(q,i_r)>0\}.
$$

### 4.2. NDCG@K

NDCG ưu tiên kết quả có độ liên quan cao xuất hiện ở đầu danh sách. Dự án dùng độ Jaccard làm độ liên quan phân cấp và chiết khấu điểm theo vị trí. [Järvelin và Kekäläinen, 2002](https://researchportal.tuni.fi/en/publications/cumulated-gain-based-evaluation-of-ir-techniques/)

$$
\mathrm{DCG@}K(q)=\sum_{r=1}^{m}\dfrac{g(q,i_r)}{\log_2(r+1)}, \qquad
\mathrm{NDCG@}K(q)=\dfrac{\mathrm{DCG@}K(q)}{\mathrm{IDCG@}K(q)}.
$$

$\mathrm{IDCG@}K$ tính từ danh sách lý tưởng, xếp ứng viên theo $g(q,i)$ giảm dần và giữ tối đa một bản ghi cho mỗi tên. Truy vấn có IDCG bằng 0 được bỏ qua. Precision và NDCG trong báo cáo là trung bình của các truy vấn hợp lệ.

### 4.3. Coverage@K

Độ phủ là tỷ lệ số tên khác nhau từng được gợi ý trong tất cả truy vấn trên tổng số tên đã chuẩn hóa trong catalog sau lọc. Gọi $H$ là tập tên của catalog và $H_K(q)$ là tập tên xuất hiện trong danh sách của truy vấn $q$.

$$
\mathrm{Coverage@}K=\dfrac{\left|\bigcup_{q\in Q}H_K(q)\right|}{|H|},
$$

trong đó $Q$ là tập truy vấn hợp lệ. Độ phủ phụ thuộc vào tập truy vấn và giá trị $K$.

## 5. Diễn giải kết quả và giới hạn

| Mô hình | Precision@10 | NDCG@10 | Coverage@10 |
| --- | ---: | ---: | ---: |
| Độ phổ biến | 0,8464 | 0,1430 | 0,00009 |
| Jaccard theo thể loại | 0,7390 | 0,2566 | 0,01446 |
| TF-IDF và cosine | 0,7400 | 0,2907 | **0,03680** |
| Lai theo trọng số | **0,9014** | **0,3269** | 0,02804 |

Trên 500 truy vấn, mô hình lai có Precision@10 và NDCG@10 cao nhất. TF-IDF và cosine có Coverage@10 cao nhất. Các con số lấy từ báo cáo thực nghiệm có lưu SHA-256 của tệp CSV đầu vào. [Bảng kết quả gốc](reports/metadata_experiment.csv)

Các chỉ số phản ánh mức độ khớp tag trên catalog. Thể loại và mô tả vẫn có thể chứa thông tin tương quan với tag. Tag thiếu hoặc quá chung làm thay đổi cách chấm. Để đánh giá mức độ hài lòng khi sử dụng thực tế, cần một nguồn phản hồi người chơi riêng.
