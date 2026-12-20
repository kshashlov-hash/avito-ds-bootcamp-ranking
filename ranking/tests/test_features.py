import numpy as np
import pandas as pd

from ranking.features import build_features


def test_build_features_preserves_rows_and_keys():
    df = pd.DataFrame({
        "search_id": ["s1", "s1", "s2"],
        "item_id": ["i1", "i2", "i3"],
        "day": [0, 0, 1],
        "pctr": [0.2, 0.05, 0.4],
        "price": [1000, 0, 5000],
        "item_age_days": [1.0, 10.0, 0.5],
        "category": [10, 10, 20],
        "location_id": [100, 101, 100],
        "query": ["iphone", None, "велосипед"],
        "title": ["iPhone 15", "Чехол", None],
        "user_known": [1.0, 1.0, 0.0],
        "user_history_present": [1.0, 1.0, 0.0],
        "user_views_7d": [10.0, 10.0, 0.0],
        "user_item_views_7d": [1.0, 0.0, 0.0],
        "user_logcat_views_7d": [5.0, 5.0, 0.0],
        "user_item_hours_since_view": [2.0, np.nan, np.nan],
        "user_logcat_view_share_7d": [0.5, 0.5, np.nan],
        "user_logcat_hours_since_view": [3.0, 3.0, np.nan],
        "user_logcat_median_view_price_7d": [1200.0, 1200.0, np.nan],
        "price_vs_user_logcat_median_7d": [0.83, np.nan, np.nan],
    })

    feat_df, feature_cols = build_features(df)

    assert len(feat_df) == len(df)
    assert set(["search_id", "item_id"]).issubset(feat_df.columns)
    assert len(feature_cols) == len(set(feature_cols))

    numeric_cols = [
        c for c in feature_cols
        if pd.api.types.is_numeric_dtype(feat_df[c])
    ]
    arr = feat_df[numeric_cols].to_numpy(dtype=np.float64)
    assert np.isfinite(arr[~np.isnan(arr)]).all()