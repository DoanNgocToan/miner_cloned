"""Streamlit demo: a personalised news reader on the MIND-small dev catalog.

The deep models (MINER, NRMS, Fastformer) are not retrained yet, so the feed is ranked
by three transparent baselines blended with a z-score ensemble. Reading an article adds
it to the reading history, which immediately reshapes the "For you" feed.

Run from the repository root (the theme lives in .streamlit/config.toml):
    pip install -r demo/requirements.txt
    python -m streamlit run demo/app.py
"""

import csv
import html
import os
import random
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

DATA_DIR = Path(os.environ.get("MIND_DIR", Path(__file__).resolve().parent.parent / "data" / "valid"))
NEWS_COLUMNS = ["news_id", "category", "subcategory", "title", "abstract", "url", "title_entities", "abstract_entities"]
MAX_HISTORY = 50
PAGE_SIZE = 13  # one lead story plus four rows of three
SEEDS_PER_TOPIC = 2
DEFAULT_WEIGHTS = {"content": 0.5, "category": 0.3, "popularity": 0.2}
METHOD_LABELS = {"ensemble": "Ensemble", "content": "Nội dung (TF-IDF)", "category": "Thể loại", "popularity": "Phổ biến"}
FOR_YOU = "Dành cho bạn"
TRENDING = "Nổi bật"
CATEGORY_LABELS = {
    "news": "Thời sự", "sports": "Thể thao", "finance": "Tài chính", "foodanddrink": "Ẩm thực",
    "lifestyle": "Đời sống", "travel": "Du lịch", "health": "Sức khỏe", "weather": "Thời tiết",
    "autos": "Xe", "entertainment": "Giải trí", "movies": "Điện ảnh", "music": "Âm nhạc", "tv": "Truyền hình",
    "video": "Video", "kids": "Trẻ em", "middleeast": "Trung Đông", "northamerica": "Bắc Mỹ",
}
NAV_CATEGORIES = ["news", "sports", "finance", "entertainment", "lifestyle", "foodanddrink", "travel", "health"]
CATEGORY_BY_LABEL = {CATEGORY_LABELS[c]: c for c in NAV_CATEGORIES}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Source+Serif+4:opsz,wght@8..60,600;8..60,700&display=swap');
header[data-testid="stHeader"] { display: none; }
.block-container { max-width: 1160px; padding-top: 2rem; padding-bottom: 4rem; }
.nr-brand { font-family: 'Source Serif 4', Georgia, serif; font-size: 30px; font-weight: 700; letter-spacing: -0.02em; line-height: 1.1; }
.nr-brand span { color: #B4441F; }
.nr-heading { font-family: 'Source Serif 4', Georgia, serif; font-size: 24px; font-weight: 700; margin: 0.25rem 0 0; }
.nr-sub { color: #5B6270; font-size: 15px; margin: 2px 0 0.5rem; }
.nr-cat { font-size: 12px; font-weight: 700; letter-spacing: 0.07em; text-transform: uppercase; color: #9A3A1A; }
.nr-title { font-family: 'Source Serif 4', Georgia, serif; font-size: 19px; font-weight: 600; line-height: 1.3;
            color: #1B1F24; margin: 6px 0 6px; display: -webkit-box; -webkit-line-clamp: 3;
            -webkit-box-orient: vertical; overflow: hidden; }
.nr-abstract { color: #4A505B; font-size: 14.5px; line-height: 1.5; display: -webkit-box; -webkit-line-clamp: 3;
               -webkit-box-orient: vertical; overflow: hidden; }
.nr-lead .nr-title { font-size: 30px; line-height: 1.2; -webkit-line-clamp: 3; }
.nr-lead .nr-abstract { font-size: 16px; -webkit-line-clamp: 4; max-width: 760px; }
.nr-article-title { font-family: 'Source Serif 4', Georgia, serif; font-size: 28px; font-weight: 700; line-height: 1.2; margin: 6px 0 12px; }
.nr-article-body { font-size: 17px; line-height: 1.65; color: #2A2F37; margin-bottom: 1.25rem; }
.nr-muted { color: #5B6270; font-size: 14px; }
[class*="st-key-card-"] { background: #FFFFFF; border-radius: 12px; transition: box-shadow 0.15s ease; }
[class*="st-key-card-"]:hover { box-shadow: 0 6px 20px rgba(20, 24, 31, 0.08); }
[class*="st-key-onboarding"] { background: #FFFFFF; border-radius: 12px; }
</style>
"""


# ---------- data and scoring ----------

def load_news(path: Path) -> pd.DataFrame:
    # MIND titles contain raw quotes, so quoting must be disabled
    news = pd.read_csv(path, sep="\t", header=None, names=NEWS_COLUMNS, quoting=csv.QUOTE_NONE,
                       dtype=str, keep_default_na=False)
    return news[["news_id", "category", "subcategory", "title", "abstract"]].reset_index(drop=True)


def load_click_counts(path: Path) -> Counter:
    """Count clicks per news id, from reading histories and positive impressions."""
    counts = Counter()
    with open(path, encoding="utf-8") as f:
        for line in f:
            _, _, _, history, impressions = line.rstrip("\n").split("\t")
            counts.update(history.split())
            counts.update(item[:-2] for item in impressions.split() if item.endswith("-1"))
    return counts


def build_features(news: pd.DataFrame, click_counts: Counter):
    """Return an L2-normalised TF-IDF matrix (one row per article) and log click popularity."""
    tfidf = TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=2).fit_transform(
        news.title + " " + news.abstract)
    popularity = np.log1p(news.news_id.map(click_counts).fillna(0).to_numpy(dtype=float))
    return tfidf, popularity


def content_scores(tfidf, history_idx: np.ndarray) -> np.ndarray:
    # newer reads weigh more, mirroring the "latest clicks matter most" rule of the deep models
    weights = np.linspace(0.5, 1.0, num=len(history_idx))
    profile = normalize(sparse.csr_matrix(weights) @ tfidf[history_idx])
    return (tfidf @ profile.T).toarray().ravel()


def category_scores(news: pd.DataFrame, history_idx: np.ndarray, popularity: np.ndarray) -> np.ndarray:
    history = news.iloc[history_idx]
    category_share = news.category.map(history.category.value_counts(normalize=True)).fillna(0).to_numpy(dtype=float)
    subcategory_share = news.subcategory.map(
        history.subcategory.value_counts(normalize=True)).fillna(0).to_numpy(dtype=float)
    # popularity only breaks ties between articles of the same subcategory
    return 0.3 * category_share + 0.7 * subcategory_share + 1e-3 * popularity / max(popularity.max(), 1.0)


def zscore(values: np.ndarray) -> np.ndarray:
    std = values.std()
    return (values - values.mean()) / std if std > 0 else np.zeros_like(values, dtype=float)


def ensemble_scores(scores_by_method: dict, weights: dict) -> np.ndarray:
    total = sum(weights.values())
    if total <= 0:
        weights, total = {method: 1.0 for method in scores_by_method}, float(len(scores_by_method))
    return sum(weights[m] / total * zscore(scores_by_method[m]) for m in scores_by_method)


def rank(scores_by_method: dict, weights: dict, exclude_idx, top_k: int) -> dict:
    """Rank the catalog per method and for the weighted z-score ensemble, skipping read articles."""
    excluded = set(int(i) for i in exclude_idx)
    ranked = {}
    for method, scores in {"ensemble": ensemble_scores(scores_by_method, weights), **scores_by_method}.items():
        masked = np.asarray(scores, dtype=float).copy()
        masked[list(excluded)] = -np.inf
        top = np.argsort(-masked, kind="stable")[:min(top_k, len(masked) - len(excluded))]
        ranked[method] = [(int(i), float(masked[i])) for i in top]
    return ranked


def diversify(ordered_idx: np.ndarray, subcategory: np.ndarray, per_subcategory: int = 3,
              head: int = 300) -> np.ndarray:
    """Keep at most `per_subcategory` stories of one subcategory near the top; the rest move down."""
    # ponytail: greedy cap over the first `head` items only; use MMR if diversity needs tuning
    picked, deferred, seen = [], [], Counter()
    for i in ordered_idx[:head]:
        if seen[subcategory[i]] < per_subcategory:
            seen[subcategory[i]] += 1
            picked.append(i)
        else:
            deferred.append(i)
    return np.concatenate([np.asarray(picked + deferred, dtype=int), ordered_idx[head:]])


def method_scores(news, tfidf, popularity, history_idx: np.ndarray) -> dict:
    recent = history_idx[-MAX_HISTORY:]
    return {
        "content": content_scores(tfidf, recent),
        "category": category_scores(news, recent, popularity),
        "popularity": popularity,
    }


@st.cache_resource(show_spinner="Đang tải tin tức…")
def load_catalog(data_dir: str):
    news = load_news(Path(data_dir) / "news.tsv")
    tfidf, popularity = build_features(news, load_click_counts(Path(data_dir) / "behaviors.tsv"))
    index_of = {news_id: i for i, news_id in enumerate(news.news_id)}
    return news, tfidf, popularity, index_of


# ---------- state changes ----------

def read_article(news_id: str):
    history = st.session_state.history
    if news_id in history:
        history.remove(news_id)
    history.append(news_id)
    st.session_state.reading = news_id


def remove_from_history(news_id: str):
    st.session_state.history.remove(news_id)


def clear_history():
    st.session_state.history = []


def reset_page():
    st.session_state.limit = PAGE_SIZE


def show_more():
    st.session_state.limit += PAGE_SIZE - 1


def start_with_topics(news: pd.DataFrame, popularity: np.ndarray):
    # seed the reading history with the most-read stories of each chosen topic
    for label in st.session_state.get("topics") or []:
        pool = np.flatnonzero(news.category.to_numpy() == CATEGORY_BY_LABEL[label])
        for i in pool[np.argsort(-popularity[pool], kind="stable")][:SEEDS_PER_TOPIC]:
            st.session_state.history.append(news.news_id.iloc[i])
    reset_page()


# ---------- rendering ----------

def article_html(row, lead: bool = False) -> str:
    abstract = f'<div class="nr-abstract">{html.escape(row.abstract)}</div>' if row.abstract else ""
    return (f'<div class="{"nr-lead" if lead else ""}">'
            f'<div class="nr-cat">{html.escape(CATEGORY_LABELS.get(row.category, row.category))}</div>'
            f'<div class="nr-title">{html.escape(row.title)}</div>{abstract}</div>')


def render_card(row, lead: bool = False):
    with st.container(border=True, key=f"card-{row.news_id}", height="content" if lead else 248):
        st.markdown(article_html(row, lead), unsafe_allow_html=True)
        st.button("Đọc tiếp →", key=f"read-{row.news_id}", type="tertiary", on_click=read_article,
                  args=(row.news_id,))


def render_feed(news: pd.DataFrame, ordered_idx: np.ndarray):
    limit = st.session_state.limit
    shown = ordered_idx[:limit]
    if len(shown) == 0:
        st.info("Không tìm thấy bài viết phù hợp.")
        return
    render_card(news.iloc[shown[0]], lead=True)
    rest = shown[1:]
    for start in range(0, len(rest), 3):
        for col, i in zip(st.columns(3), rest[start:start + 3]):
            with col:
                render_card(news.iloc[i])
    if len(ordered_idx) > limit:
        st.button("Xem thêm", on_click=show_more, width="stretch")


@st.dialog("Đang đọc", width="large")
def show_article(news, tfidf, index_of, news_id: str):
    i = index_of[news_id]
    row = news.iloc[i]
    st.markdown(
        f'<div class="nr-cat">{html.escape(CATEGORY_LABELS.get(row.category, row.category))}</div>'
        f'<div class="nr-article-title">{html.escape(row.title)}</div>'
        f'<div class="nr-article-body">{html.escape(row.abstract or "Bài viết này không có tóm tắt.")}</div>',
        unsafe_allow_html=True)
    similar = content_scores(tfidf, np.array([i]))
    similar[i] = -np.inf
    related = np.argsort(-similar, kind="stable")[:3]
    st.markdown("**Bài liên quan**")
    for j in related:
        st.markdown(f"- {html.escape(news.title.iloc[j])}")
    st.caption("Bài này đã được lưu vào lịch sử đọc, mục Dành cho bạn sẽ cập nhật theo.")


def render_header(news: pd.DataFrame, index_of: dict) -> str:
    brand_col, search_col, actions_col = st.columns([3, 5, 3], vertical_alignment="center")
    brand_col.markdown('<div class="nr-brand">news<span>rec</span></div>', unsafe_allow_html=True)
    query = search_col.text_input("Tìm kiếm", placeholder="Tìm kiếm tin tức", label_visibility="collapsed",
                                  icon=":material/search:", on_change=reset_page)

    history = st.session_state.history
    # a horizontal container keeps both buttons on one row on phones, where columns stack
    actions = actions_col.container(horizontal=True, horizontal_alignment="right")
    with actions.popover(f"Đã đọc · {len(history)}", icon=":material/history:"):
        if not history:
            st.caption("Bạn chưa đọc bài nào.")
        for news_id in reversed(history[-20:]):
            title_col, remove_col = st.columns([8, 1], vertical_alignment="center")
            title_col.markdown(html.escape(news.title.iloc[index_of[news_id]]))
            remove_col.button(":material/close:", key=f"remove-{news_id}", type="tertiary",
                              on_click=remove_from_history, args=(news_id,), help="Xóa khỏi lịch sử")
        if history:
            st.button("Xóa toàn bộ lịch sử", on_click=clear_history, width="stretch")

    with actions.popover("", icon=":material/tune:", help="Tùy chọn"):
        st.toggle("So sánh thuật toán", key="compare", help="Hiện bảng xếp hạng riêng của từng thuật toán")
        st.caption("Đang dùng 3 thuật toán baseline (TF-IDF, thể loại, độ phổ biến) kết hợp bằng ensemble. "
                   "Sẽ thay bằng MINER, NRMS, Fastformer khi có model.")
    return query.strip()


def render_onboarding(news: pd.DataFrame, popularity: np.ndarray):
    with st.container(border=True, key="onboarding"):
        st.markdown('<div class="nr-heading">Chào bạn! Bạn quan tâm chủ đề nào?</div>'
                    '<div class="nr-sub">Chọn vài chủ đề để chúng tôi gợi ý tin phù hợp. '
                    'Bạn cũng có thể đọc bất kỳ bài nào bên dưới.</div>', unsafe_allow_html=True)
        st.pills("Chủ đề", [CATEGORY_LABELS[c] for c in NAV_CATEGORIES], selection_mode="multi", key="topics",
                 label_visibility="collapsed")
        st.button("Bắt đầu đọc", type="primary", on_click=start_with_topics, args=(news, popularity),
                  disabled=not st.session_state.get("topics"))


def render_comparison(news, scores_by_method: dict, history_idx: np.ndarray):
    ranked = rank(scores_by_method, DEFAULT_WEIGHTS, history_idx, top_k=5)
    with st.container(border=True, key="compare-panel"):
        st.markdown("**So sánh thuật toán** · top 5 của từng cách xếp hạng")
        for col, method in zip(st.columns(len(METHOD_LABELS)), METHOD_LABELS):
            col.markdown(f"**{METHOD_LABELS[method]}**")
            for position, (i, _) in enumerate(ranked[method], start=1):
                col.caption(f"{position}. {html.escape(news.title.iloc[i])}")


def main():
    st.set_page_config(page_title="newsrec", page_icon=":material/newspaper:", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    missing = [path.name for path in (DATA_DIR / "news.tsv", DATA_DIR / "behaviors.tsv") if not path.exists()]
    if missing:
        st.error(f"Không tìm thấy {', '.join(missing)} trong {DATA_DIR}. "
                 "Đặt MIND-small dev vào data/valid hoặc đặt biến môi trường MIND_DIR.")
        st.stop()

    news, tfidf, popularity, index_of = load_catalog(str(DATA_DIR))
    st.session_state.setdefault("history", [])
    st.session_state.setdefault("limit", PAGE_SIZE)

    query = render_header(news, index_of)
    history_idx = np.array([index_of[news_id] for news_id in st.session_state.history], dtype=int)
    scores_by_method = method_scores(news, tfidf, popularity, history_idx) if len(history_idx) else None
    personal = ensemble_scores(scores_by_method, DEFAULT_WEIGHTS) if scores_by_method else popularity

    mask = np.ones(len(news), dtype=bool)
    mask[history_idx] = False
    if query:
        mask &= news.title.str.contains(query, case=False, regex=False).to_numpy()
        st.markdown(f'<div class="nr-heading">Kết quả cho “{html.escape(query)}”</div>', unsafe_allow_html=True)
        order = personal
    else:
        view = st.pills("Chuyên mục", [FOR_YOU, TRENDING, *CATEGORY_BY_LABEL], default=FOR_YOU, key="view",
                        label_visibility="collapsed", on_change=reset_page) or FOR_YOU
        if view == TRENDING:
            order = popularity
        elif view == FOR_YOU:
            if scores_by_method is None:
                render_onboarding(news, popularity)
                st.markdown('<div class="nr-heading">Tin nổi bật</div>', unsafe_allow_html=True)
                order = popularity
            else:
                count = min(len(history_idx), MAX_HISTORY)
                st.markdown(f'<div class="nr-heading">Dành cho bạn</div>'
                            f'<div class="nr-sub">Dựa trên {count} bài bạn đã đọc gần đây</div>',
                            unsafe_allow_html=True)
                if st.session_state.get("compare"):
                    render_comparison(news, scores_by_method, history_idx)
                order = personal
        else:
            mask &= news.category.to_numpy() == CATEGORY_BY_LABEL[view]
            order = personal

    candidates = np.flatnonzero(mask)
    ordered = candidates[np.argsort(-order[candidates], kind="stable")]
    render_feed(news, diversify(ordered, news.subcategory.to_numpy()))

    reading = st.session_state.pop("reading", None)
    if reading:
        show_article(news, tfidf, index_of, reading)


if __name__ == "__main__":
    main()
