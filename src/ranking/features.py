import re
import numpy as np
import pandas as pd

from ranking.config import CATEGORICAL_COLS, GROUP_COL

_TOKEN_RE = re.compile(r"[0-9a-zа-яё]+", re.IGNORECASE)


def _calc_text_overlap(
    queries: pd.Series,
    titles: pd.Series,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    q_norm = queries.fillna("").astype(str).str.lower().str.strip()
    t_norm = titles.fillna("").astype(str).str.lower().str.strip()

    token_cache: dict[str, set[str]] = {}
    unique_texts = set(q_norm.unique()) | set(t_norm.unique())
    for text in unique_texts:
        token_cache[text] = set(_TOKEN_RE.findall(text)) if text else set()

    q_list = q_norm.tolist()
    t_list = t_norm.tolist()
    n = len(q_list)

    overlap = np.zeros(n, dtype=np.float32)
    jaccard = np.zeros(n, dtype=np.float32)
    exact_match = np.zeros(n, dtype=np.int8)

    for i in range(n):
        q = q_list[i]
        t = t_list[i]
        if not q:
            continue
        if q in t:
            exact_match[i] = 1
        qt = token_cache[q]
        tt = token_cache[t]
        if qt and tt:
            inter = len(qt & tt)
            if inter:
                overlap[i] = inter / len(qt)
                union = len(qt) + len(tt) - inter
                jaccard[i] = inter / union

    return overlap, jaccard, exact_match


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    out = df.copy()

    price = out["price"].astype(np.float64).clip(lower=0.0)
    age = out["item_age_days"].astype(np.float64).clip(lower=0.0)
    pctr = out["pctr"].astype(np.float64)
    eps = 1e-9

    out["log1p_price"] = np.log1p(price)
    out["log1p_age"] = np.log1p(age)
    out["pctr_x_log_price"] = pctr * out["log1p_price"]
    out["pctr_x_user_item_views"] = pctr * np.log1p(
        out["user_item_views_7d"].fillna(0.0).clip(lower=0.0)
    )

    out["has_item_view_history"] = out["user_item_hours_since_view"].notna().astype(np.int8)
    out["has_logcat_price_ratio"] = out["price_vs_user_logcat_median_7d"].notna().astype(np.int8)
    out["logcat_view_ratio"] = (
        out["user_logcat_views_7d"].astype(np.float64)
        / (out["user_views_7d"].astype(np.float64) + 1.0)
    )

    grp = out.groupby(GROUP_COL, sort=False)
    pctr_mean = grp["pctr"].transform("mean")
    pctr_std = grp["pctr"].transform("std").fillna(0.0)
    pctr_sum = grp["pctr"].transform("sum")
    pctr_max = grp["pctr"].transform("max")

    price_med = grp["price"].transform("median")
    log_price_med = out.groupby(GROUP_COL, sort=False)["log1p_price"].transform("median")
    age_med = grp["item_age_days"].transform("median")

    out["pctr_diff_search_mean"] = pctr - pctr_mean
    out["pctr_zscore_in_search"] = (pctr - pctr_mean) / (pctr_std + eps)
    out["pctr_share_in_search"] = pctr / (pctr_sum + eps)
    out["pctr_ratio_search_max"] = pctr / (pctr_max + eps)
    out["pctr_rank_in_search"] = grp["pctr"].rank(ascending=False, method="min")
    out["pctr_pct_rank_in_search"] = grp["pctr"].rank(ascending=False, pct=True)
    out["search_size"] = grp["item_id"].transform("count")

    out["price_vs_search_median"] = price / (price_med + 1.0)
    out["log_price_diff_search_median"] = out["log1p_price"] - log_price_med
    out["age_diff_search_median"] = age - age_med
    out["age_ratio_search_median"] = (age + 1.0) / (age_med + 1.0)

    q_str = out["query"].fillna("").astype(str)
    t_str = out["title"].fillna("").astype(str)
    out["query_len"] = q_str.str.len().astype(np.int32)
    out["title_len"] = t_str.str.len().astype(np.int32)
    out["title_to_query_len_ratio"] = (
        out["title_len"] / (out["query_len"] + 1.0)
    ).astype(np.float32)

    overlap, jaccard, exact_match = _calc_text_overlap(q_str, t_str)
    out["query_title_overlap"] = overlap
    out["query_title_jaccard"] = jaccard
    out["query_in_title"] = exact_match

    out["location_freq"] = (
        out.groupby("location_id")["item_id"].transform("count").astype(np.int32)
    )
    for col in CATEGORICAL_COLS:
        if col == "category":
            out[col] = out[col].astype("category")

    feature_cols = [
        "day",
        "pctr",
        "price",
        "item_age_days",
        "log1p_price",
        "log1p_age",
        "pctr_x_log_price",
        "pctr_x_user_item_views",
        "category",
        "location_freq",
        "user_known",
        "user_history_present",
        "user_views_7d",
        "user_item_views_7d",
        "user_logcat_views_7d",
        "user_item_hours_since_view",
        "user_logcat_view_share_7d",
        "user_logcat_hours_since_view",
        "user_logcat_median_view_price_7d",
        "price_vs_user_logcat_median_7d",
        "has_item_view_history",
        "has_logcat_price_ratio",
        "logcat_view_ratio",
        "pctr_diff_search_mean",
        "pctr_zscore_in_search",
        "pctr_share_in_search",
        "pctr_ratio_search_max",
        "pctr_rank_in_search",
        "pctr_pct_rank_in_search",
        "search_size",
        "price_vs_search_median",
        "log_price_diff_search_median",
        "age_diff_search_median",
        "age_ratio_search_median",
        "query_len",
        "title_len",
        "title_to_query_len_ratio",
        "query_title_overlap",
        "query_title_jaccard",
        "query_in_title",
    ]
    return out, feature_cols