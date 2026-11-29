"""So sánh các mô hình bằng độ trùng tag giữa các game."""

import numpy as np
import pandas as pd

from recommender import Recommender, jaccard, label_matrix


def run_experiment(games, top_k=10, queries=500, seed=42):
    """Giữ Tags làm nhãn đánh giá và chỉ cho mô hình xem các cột khác."""
    if top_k < 1 or queries < 1:
        raise ValueError("top-k và queries phải lớn hơn 0.")

    tags = label_matrix(games["tags"])
    tag_counts = tags.getnnz(axis=1)
    tagged_games = np.flatnonzero(tag_counts > 0)
    if len(tagged_games) < 2:
        raise ValueError("Cần ít nhất hai game có Tags để chạy thực nghiệm.")

    rng = np.random.default_rng(seed)
    sample = rng.permutation(tagged_games)
    tag_postings = tags.T.tocsr()
    model = Recommender(games, use_tags=False)
    discounts = np.log2(np.arange(2, min(top_k, len(games)) + 2))

    model_names = ("popularity", "basic", "content", "advanced")
    precision = dict.fromkeys(model_names, 0.0)
    ndcg = dict.fromkeys(model_names, 0.0)
    recommended = {name: set() for name in model_names}
    evaluated_titles = set()

    for query_index in sample:
        title = model.titles[query_index]
        if title in evaluated_titles:
            continue
        candidates = model.candidates(query_index)
        gains = jaccard(tags, tag_postings, tag_counts, query_index)
        ideal = model.rank(gains, candidates, top_k)
        if len(ideal) == 0:
            continue
        ideal_dcg = np.sum(gains[ideal] / discounts[:len(ideal)])

        for name, scores in model.scores(query_index).items():
            ranked = model.rank(scores, candidates, top_k)
            actual = gains[ranked]
            dcg = np.sum(actual / discounts[:len(ranked)])

            precision[name] += np.count_nonzero(actual) / top_k
            ndcg[name] += np.clip(dcg / ideal_dcg, 0, 1)
            recommended[name].update(model.titles[ranked])

        evaluated_titles.add(title)
        if len(evaluated_titles) == queries:
            break

    evaluated = len(evaluated_titles)
    if evaluated == 0:
        raise ValueError("Các game được chọn không có ứng viên nào chung tag.")
    catalog_size = len(set(model.titles))

    return pd.DataFrame([
        {
            "model": name,
            "queries": evaluated,
            f"precision@{top_k}": precision[name] / evaluated,
            f"ndcg@{top_k}": ndcg[name] / evaluated,
            f"coverage@{top_k}": len(recommended[name]) / catalog_size,
        }
        for name in model_names
    ])
