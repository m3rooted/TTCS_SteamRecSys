"""Đọc catalog Steam và xếp hạng game tương tự."""

import csv
from itertools import chain
from unicodedata import normalize

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MultiLabelBinarizer


FIELDS = ("appid", "name", "description", "genres", "categories", "tags", "price", "positive")
ALIASES = {"app id": "appid", "about the game": "description", "detailed description": "description"}

# Hai sách số được xác nhận trên trang Steam của từng AppID.
NON_GAME_APPIDS = {"104600", "233410"}
NON_GAME_GENRES = {
    "accounting", "animation & modeling", "audio production", "design & illustration",
    "photo editing", "software training", "utilities", "video production", "web publishing",
    "documentary", "movie", "360 video",
}


def title_key(name):
    """Chuẩn hóa Unicode, chữ hoa thường và khoảng trắng để so sánh tên game."""
    return " ".join(normalize("NFKC", name).casefold().split())


def split_labels(value):
    """Tách chuỗi thể loại hoặc tag thành danh sách nhãn viết thường và bỏ nhãn rỗng."""
    parts = value.casefold().replace(";", ",").split(",")
    cleaned = [part.strip(" []\"'") for part in parts]
    return [label for label in cleaned if label]


def load_games(path):
    """Đọc CSV Steam và trả về bảng game đã làm sạch.

    Sửa lỗi tiêu đề DiscountDLC count và kiểm tra các cột cần thiết.
    Lọc bản ghi không hợp lệ, trùng AppID hoặc thuộc nhóm ngoài game.
    Chuyển giá và số lượt đánh giá tích cực sang kiểu số.
    """
    csv.field_size_limit(max(csv.field_size_limit(), 1_000_000))
    with open(path, encoding="utf-8-sig", newline="") as file:
        rows = csv.reader(file, strict=True)
        headers = next(rows, [])
        first_game = next((row for row in rows if row), [])
        if "DiscountDLC count" in headers and len(first_game) == len(headers) + 1:
            index = headers.index("DiscountDLC count")
            headers[index:index + 1] = ["Discount", "DLC count"]
        if not first_game:
            raise ValueError("CSV không có bản ghi dữ liệu.")

        columns = {}
        for index, header in enumerate(headers):
            name = " ".join(header.lower().replace("_", " ").split())
            name = ALIASES.get(name, name)
            if name in FIELDS:
                columns.setdefault(name, index)
        if not {"appid", "name"}.issubset(columns):
            raise ValueError("CSV cần có cột AppID và Name.")

        records = []
        for row in chain([first_game], rows):
            if not row:
                continue
            if len(row) != len(headers):
                raise ValueError(f"CSV sai số cột tại dòng {rows.line_num}.")
            records.append([row[index] for index in columns.values()])

    games = pd.DataFrame(records, columns=list(columns)).reindex(columns=FIELDS, fill_value="")
    games["appid"] = games["appid"].str.strip()
    games["name"] = games["name"].str.strip()
    valid = games["appid"].str.fullmatch(r"[0-9]+") & games["name"].ne("")
    games = games.loc[valid].drop_duplicates("appid")
    auxiliary = games["name"].str.contains(r"\b(?:playtest|demo|soundtrack)\)?$", case=False)
    genres = games["genres"].map(lambda value: set(split_labels(value)))
    product = genres.map(lambda labels: bool(labels) and labels <= NON_GAME_GENRES)
    games = games.loc[~(auxiliary | product | games["appid"].isin(NON_GAME_APPIDS))]
    games = games.reset_index(drop=True)
    if games.empty:
        raise ValueError("CSV không có game hợp lệ sau khi lọc.")
    games["price"] = pd.to_numeric(games["price"], errors="coerce")
    positive = games["positive"].str.replace(",", "", regex=False)
    games["positive"] = pd.to_numeric(positive, errors="coerce").fillna(0)
    return games


def label_matrix(values):
    """Tạo ma trận thưa 0/1 cho biết mỗi game có những nhãn nào."""
    labels = [split_labels(value) for value in values]
    return MultiLabelBinarizer(sparse_output=True).fit_transform(labels).tocsr()


def jaccard(matrix, postings, sizes, query_index):
    """So sánh game mẫu với mọi game bằng tỷ lệ số nhãn chung trên tổng số nhãn phân biệt.

    Điểm bằng 0 khi cả hai tập nhãn đều rỗng.
    """
    intersection = (matrix[query_index] @ postings).toarray().ravel()
    union = sizes[query_index] + sizes - intersection
    return np.divide(intersection, union, out=np.zeros(len(sizes)), where=union > 0)


class Recommender:
    """Tính điểm và xếp hạng các game tương tự một game mẫu trên Steam."""

    def __init__(self, games, use_tags=True):
        """Chuẩn bị tên chuẩn hóa, ma trận thể loại, vector TF-IDF và điểm phổ biến.

        Đặt use_tags=False để bỏ tag khỏi vector TF-IDF khi thực nghiệm.
        """
        self.games = games
        self.titles = games["name"].map(title_key).to_numpy()
        self.genres = label_matrix(games["genres"])
        self.genre_postings = self.genres.T.tocsr()
        self.genre_counts = self.genres.getnnz(axis=1)

        text = games["name"] + " " + games["description"]
        text += " " + games["genres"] + " " + games["categories"]
        if use_tags:
            text += " " + games["tags"]

        # TF-IDF chuẩn hóa L2 nên tích vô hướng cho ra cosine similarity.
        vectorizer = TfidfVectorizer(
            max_features=50_000, token_pattern=r"(?u)\b\w+\b", dtype=np.float32,
        )
        if text.str.contains(r"\w").any():
            self.features = vectorizer.fit_transform(text)
        else:
            self.features = csr_matrix((len(games), 0), dtype=np.float32)
        self.feature_postings = self.features.T.tocsr()

        # Lấy log số lượt đánh giá tích cực rồi chuẩn hóa theo giá trị lớn nhất.
        positive = games["positive"].to_numpy(dtype=float)
        positive = np.where(np.isfinite(positive), positive, 0)
        popularity = np.log1p(positive.clip(min=0))
        self.popularity = popularity / (popularity.max() or 1)

    def find_game(self, query):
        """Tìm vị trí game theo AppID, tên khớp chính xác hoặc một phần tên khớp duy nhất."""
        query = title_key(query)
        if not query:
            raise ValueError("Hãy nhập tên hoặc AppID của game mẫu.")
        ids = np.flatnonzero(self.games["appid"].eq(query).to_numpy())
        if len(ids):
            return ids[0]
        names = np.flatnonzero(self.titles == query)
        if len(names):
            return names[np.argmax(self.popularity[names])]
        matches = [index for index, title in enumerate(self.titles) if query in title]
        if len(matches) == 1:
            return matches[0]
        if matches:
            options = ", ".join(self.games.iloc[matches[:5]]["name"])
            raise ValueError(f"Tên game chưa rõ. Một số kết quả: {options}")
        raise ValueError(f"Không tìm thấy game {query!r}. Hãy nhập tên đầy đủ hoặc AppID.")

    def candidates(self, query_index):
        """Trả về mảng đánh dấu các game có tên chuẩn hóa khác tên game mẫu."""
        return self.titles != self.titles[query_index]

    def rank(self, scores, candidates, top_k):
        """Lấy tối đa top_k ứng viên có điểm dương theo thứ tự điểm giảm dần.

        Chỉ giữ một bản ghi cho mỗi tên chuẩn hóa và giữ thứ tự CSV khi bằng điểm.
        """
        indices = np.flatnonzero(candidates & (scores > 0))
        order = np.argsort(-scores[indices], kind="stable")
        ranked, seen = [], set()
        for index in indices[order]:
            title = self.titles[index]
            if title not in seen:
                ranked.append(index)
                seen.add(title)
                if len(ranked) == top_k:
                    break
        return np.asarray(ranked, dtype=int)

    def scores(self, query_index):
        """Trả về điểm của cả bốn mô hình cho một game mẫu.

        basic dùng Jaccard theo thể loại, content dùng cosine giữa các vector TF-IDF.
        popularity dùng số lượt đánh giá tích cực. advanced kết hợp 85% điểm nội dung
        và 15% điểm phổ biến.
        """
        basic = jaccard(self.genres, self.genre_postings, self.genre_counts, query_index)
        content = (self.features[query_index] @ self.feature_postings).toarray().ravel()
        return {
            "popularity": self.popularity,
            "basic": basic,
            "content": content,
            "advanced": 0.85 * content + 0.15 * self.popularity,
        }

    def recommend(self, game, model="advanced", top_k=10):
        """Tìm game mẫu theo tên hoặc AppID rồi trả về tối đa top_k gợi ý kèm điểm."""
        if top_k < 1:
            raise ValueError("top-k phải lớn hơn 0.")
        query = self.find_game(game)
        scores = self.scores(query)[model]
        ranked = self.rank(scores, self.candidates(query), top_k)
        result = self.games.iloc[ranked][["appid", "name", "genres", "price"]].copy()
        result["score"] = scores[ranked]
        return result
