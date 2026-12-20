import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool

from ranking.config import CANDIDATE_KEY, GROUP_COL, TARGET_COL, VALIDATION_DAY
from ranking.data import load_train
from ranking.features import build_features
from ranking.metric import ndcg_at_10
from ranking.splits import split_by_day

LGBM_PATH = Path(
    r"D:\PythonProject1\DSbootcampClassicML\ranking\outputs\models"
    r"\lgbm_ranker_ndcg0.29116_20261220_191853_6c0c5b2\model.txt"
)
CB_PATH = Path(
    r"D:\PythonProject1\DSbootcampClassicML\ranking\outputs\models"
    r"\cb_ranker_ndcg0.29184_20261220_201200_6c0c5b2\model.cbm"
)


def zscore_group(s: pd.Series, group: pd.Series) -> pd.Series:
    g = s.groupby(group, sort=False)
    std = g.transform("std").replace(0, np.nan)
    return ((s - g.transform("mean")) / std).fillna(0.0)


def main() -> None:
    manifest = json.loads((CB_PATH.parent / "manifest.json").read_text(encoding="utf-8"))
    train_df = load_train()
    feat_df, default_features = build_features(train_df)
    features = [c for c in manifest.get("features", default_features) if c in feat_df.columns]

    _, va = split_by_day(feat_df, validation_day=VALIDATION_DAY)
    va = va.sort_values(GROUP_COL, kind="mergesort").reset_index(drop=True)

    booster = lgb.Booster(model_file=str(LGBM_PATH))
    cb = CatBoostRanker()
    cb.load_model(str(CB_PATH))

    X_cb = va[features].copy()
    cb_idx = set(cb.get_cat_feature_indices())
    cb_cats = [
        c for i, c in enumerate(features)
        if i in cb_idx or str(X_cb[c].dtype) in ("category", "object", "string")
    ]
    for c in cb_cats:
        X_cb[c] = X_cb[c].fillna("__MISSING__").astype(str)

    s_lgb = pd.Series(booster.predict(va[features]), index=va.index)
    s_cb = pd.Series(
        cb.predict(Pool(X_cb, group_id=va[GROUP_COL].to_numpy(), cat_features=cb_cats or None)),
        index=va.index,
    )

    zl = zscore_group(s_lgb, va[GROUP_COL])
    zc = zscore_group(s_cb, va[GROUP_COL])
    base = va[[*CANDIDATE_KEY, TARGET_COL]].copy()

    def report(name: str, scores: pd.Series) -> float:
        df = base.copy()
        df["score"] = scores.to_numpy()
        val = float(ndcg_at_10(df))
        print(f"{name:30s} -> {val:.6f}")
        return val

    base_score = report("baseline zscore 0.6/0.4", 0.6 * zl + 0.4 * zc)

    for clip in (2.0, 2.5, 3.0, 4.0):
        report(f"clip zscore [{-clip}, {clip}]", 0.6 * zl.clip(-clip, clip) + 0.4 * zc.clip(-clip, clip))

    for temp in (1.0, 1.5, 2.0, 3.0):
        report(f"tanh(z/{temp}) 0.6/0.4", 0.6 * np.tanh(zl / temp) + 0.4 * np.tanh(zc / temp))

    # Лёгкая нелинейная добавка из разницы моделей (ловит несогласие топов)
    for alpha in (0.05, 0.10, 0.15):
        diff = zscore_group((zc - zl).abs(), va[GROUP_COL])
        report(f"zscore - {alpha:.2f}*|zc-zl|", (0.6 * zl + 0.4 * zc) - alpha * diff)

    if "pctr" in va.columns:
        zp = zscore_group(va["pctr"].astype(float), va[GROUP_COL])
        for w_p in (0.03, 0.05, 0.10):
            report(f"blend + {w_p:.2f}*pctr", (1.0 - w_p) * (0.6 * zl + 0.4 * zc) + w_p * zp)

    print(f"Threshold to beat on day=4: {base_score + 0.0015:.6f}")


if __name__ == "__main__":
    main()