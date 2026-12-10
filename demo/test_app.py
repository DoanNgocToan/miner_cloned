"""Self-check for the demo scoring logic. Run: python demo/test_app.py (or pytest demo)."""

from collections import Counter

import numpy as np
import pandas as pd

from app import build_features, category_scores, content_scores, diversify, rank, zscore

NEWS = pd.DataFrame({
    "news_id": ["N1", "N2", "N3", "N4", "N5", "N6"],
    "category": ["sports", "sports", "sports", "finance", "finance", "finance"],
    "subcategory": ["nfl", "nfl", "nba", "markets", "markets", "banking"],
    "title": [
        "quarterback throws touchdown in overtime win",
        "quarterback injured before playoff game",
        "basketball star scores career high",
        "stocks rally as markets cheer earnings",
        "markets slide as stocks fall on rate fears",
        "bank raises savings rates again",
    ],
    "abstract": [""] * 6,
})


def test_popularity_counts_clicks():
    _, popularity = build_features(NEWS, Counter({"N4": 3}))
    assert np.isclose(popularity[3], np.log1p(3))
    assert popularity[[0, 1, 2, 4, 5]].sum() == 0


def test_content_prefers_similar_articles():
    tfidf, _ = build_features(NEWS, Counter())
    scores = content_scores(tfidf, np.array([0]))
    scores[0] = -np.inf
    assert int(np.argmax(scores)) == 1


def test_category_follows_reading_history():
    _, popularity = build_features(NEWS, Counter())
    scores = category_scores(NEWS, np.array([0, 1]), popularity)
    assert scores[2] > scores[3]


def test_rank_excludes_history_and_sorts_descending():
    tfidf, popularity = build_features(NEWS, Counter({"N5": 2}))
    history = np.array([0, 1])
    scores = {"content": content_scores(tfidf, history),
              "category": category_scores(NEWS, history, popularity),
              "popularity": popularity}
    ranked = rank(scores, {"content": 0.5, "category": 0.3, "popularity": 0.2}, history, top_k=10)
    for items in ranked.values():
        ids = [i for i, _ in items]
        values = [v for _, v in items]
        assert len(ids) == 4 and not {0, 1} & set(ids)
        assert values == sorted(values, reverse=True)


def test_diversify_caps_one_subcategory_and_keeps_every_item():
    subcategory = np.array(["nfl", "nfl", "nfl", "nfl", "markets", "nba"])
    order = diversify(np.arange(6), subcategory, per_subcategory=2, head=6)
    assert order.tolist() == [0, 1, 4, 5, 2, 3]


def test_zscore_handles_constant_scores():
    assert np.array_equal(zscore(np.ones(4)), np.zeros(4))


if __name__ == "__main__":
    for name, check in list(globals().items()):
        if name.startswith("test_"):
            check()
    print("all demo checks passed")
