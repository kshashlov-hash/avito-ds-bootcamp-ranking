import argparse
import json
import subprocess
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool

from ranking.config import CANDIDATE_KEY, GROUP_COL, OUTPUTS_DIR, RAW_DATA_DIR, TARGET_COL, VALIDATION_DAY
from ranking.data import load_test, load_train
from ranking.features import build_features
from ranking.metric import ndcg_at_10
from ranking.splits import split_by_day


def norm_in_group(scores: pd.Series, group: pd.Series, mode: str = "zscore") -> pd.Series:
    if mode == "rank":
        return scores.groupby(group, sort=False).rank(pct=True, method="average")
    grouped = scores.groupby(group, sort=False)
    mean = grouped.transform("mean")
    std = grouped.transform("std").replace(0, np.nan)
    return ((scores - mean) / std).fillna(0.0)


def resolve_cat_features(cb: CatBoostRanker, df: pd.DataFrame, features: list[str], manifest: dict) -> list[str]:
    model_cat_idx = set(cb.get_cat_feature_indices())
    manifest_cats = set(manifest.get("cat_features", []))
    cat_cols: list[str] = []
    for idx, col in enumerate(features):
        dtype_name = str(df[col].dtype)
        if idx in model_cat_idx or col in manifest_cats or dtype_name in ("category", "object", "string"):
            cat_cols.append(col)
    return cat_cols


def align_lgbm_categoricals(df: pd.DataFrame, booster: lgb.Booster, features: list[str]) -> pd.DataFrame:
    out = df[features].copy()
    model_cats = booster.pandas_categorical
    if model_cats:
        cat_cols = [c for c in features if str(out[c].dtype) == "category"]
        for col, cats in zip(cat_cols, model_cats):
            out[col] = pd.Categorical(out[col].astype(str), categories=list(cats))
    return out


def build_cb_pool(
    cb: CatBoostRanker,
    df: pd.DataFrame,
    features: list[str],
    manifest: dict,
    with_target: bool = False,
) -> Pool:
    X = df[features].copy()
    cat_cols = resolve_cat_features(cb, X, features, manifest)
    for col in cat_cols:
        X[col] = X[col].fillna("__MISSING__").astype(str)

    group_id = df[GROUP_COL].to_numpy()
    if with_target and TARGET_COL in df.columns:
        return Pool(data=X, label=df[TARGET_COL].to_numpy(), group_id=group_id, cat_features=cat_cols or None)
    return Pool(data=X, group_id=group_id, cat_features=cat_cols or None)


def pack_submission_file(submission_csv: Path, test_file: Path, out_txt: Path) -> None:
    pack_script = Path(__file__).resolve().parents[1] / "pack_submission.py"
    if not pack_script.exists():
        raise FileNotFoundError(f"Не найден pack_submission.py по пути: {pack_script}")
    if out_txt.exists():
        out_txt.unlink()
    cmd = [
        sys.executable,
        str(pack_script),
        "--submission",
        str(submission_csv),
        "--test-file",
        str(test_file),
        "--output",
        str(out_txt),
    ]
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Blend LightGBM and CatBoost rankers with per-query normalization.")
    parser.add_argument("--lgbm-model", required=True, help="Путь к model.txt LightGBM")
    parser.add_argument("--cb-model", required=True, help="Путь к model.cbm CatBoost")
    parser.add_argument("--norm", choices=["zscore", "rank"], default="zscore")
    parser.add_argument("--weight-cb", type=float, default=None, help="Фиксированный вес CatBoost; если не задан, берётся лучший на val")
    parser.add_argument(
        "--weights",
        nargs="+",
        type=float,
        default=[0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0],
    )
    parser.add_argument("--out-val-scores", default=str(OUTPUTS_DIR / "blend_val_scores.csv"))
    parser.add_argument("--make-submission", action="store_true", help="Посчитать бленд на test и упаковать submission-top10.txt")
    parser.add_argument("--out-submission-csv", default=str(OUTPUTS_DIR / "submission.csv"))
    parser.add_argument("--out-submission", default=str(OUTPUTS_DIR / "submission-top10.txt"))
    args = parser.parse_args()

    lgbm_path = Path(args.lgbm_model)
    cb_path = Path(args.cb_model)
    manifest_path = cb_path.parent / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}

    train_df = load_train()
    feat_df, default_features = build_features(train_df)
    expected_features = manifest.get("features", default_features)
    missing = [c for c in expected_features if c not in feat_df.columns]
    if missing:
        raise ValueError(f"В признаках train/val не хватает колонок из манифеста: {missing}")
    features = [c for c in expected_features if c in feat_df.columns]

    _, va = split_by_day(feat_df, validation_day=VALIDATION_DAY)
    va = va.sort_values(GROUP_COL, kind="mergesort").reset_index(drop=True)

    booster = lgb.Booster(model_file=str(lgbm_path))
    cb = CatBoostRanker()
    cb.load_model(str(cb_path))

    X_val_lgb = align_lgbm_categoricals(va, booster, features)
    s_lgb_val = pd.Series(booster.predict(X_val_lgb), index=va.index)
    cb_val_pool = build_cb_pool(cb, va, features, manifest, with_target=False)
    s_cb_val = pd.Series(cb.predict(cb_val_pool), index=va.index)

    n_lgb_val = norm_in_group(s_lgb_val, va[GROUP_COL], args.norm)
    n_cb_val = norm_in_group(s_cb_val, va[GROUP_COL], args.norm)

    best_w = 0.0
    best_ndcg = -1.0
    for w in args.weights:
        cur = va[[*CANDIDATE_KEY, TARGET_COL]].copy()
        cur["score"] = ((1.0 - w) * n_lgb_val + w * n_cb_val).to_numpy()
        score = float(ndcg_at_10(cur))
        print(f"norm={args.norm} weight_cb={w:.2f} -> val NDCG@10={score:.6f}")
        if score > best_ndcg:
            best_ndcg = score
            best_w = w

    w_final = best_w if args.weight_cb is None else args.weight_cb
    out_val = va[[*CANDIDATE_KEY, TARGET_COL]].copy()
    out_val["score"] = ((1.0 - w_final) * n_lgb_val + w_final * n_cb_val).to_numpy()

    out_val_path = Path(args.out_val_scores)
    out_val_path.parent.mkdir(parents=True, exist_ok=True)
    out_val.to_csv(out_val_path, index=False)
    print(f"Best weight_cb={best_w:.2f} (NDCG@10={best_ndcg:.6f}), using w_final={w_final:.2f}, saved {out_val_path}")

    if args.make_submission:
        test_df = load_test()
        test_feat, _ = build_features(test_df)
        missing_test = [c for c in features if c not in test_feat.columns]
        if missing_test:
            raise ValueError(f"В признаках test не хватает колонок: {missing_test}")

        test_sorted = test_feat.sort_values(GROUP_COL, kind="mergesort").reset_index(drop=True)
        X_test_lgb = align_lgbm_categoricals(test_sorted, booster, features)
        s_lgb_test = pd.Series(booster.predict(X_test_lgb), index=test_sorted.index)

        cb_test_pool = build_cb_pool(cb, test_sorted, features, manifest, with_target=False)
        s_cb_test = pd.Series(cb.predict(cb_test_pool), index=test_sorted.index)

        n_lgb_test = norm_in_group(s_lgb_test, test_sorted[GROUP_COL], args.norm)
        n_cb_test = norm_in_group(s_cb_test, test_sorted[GROUP_COL], args.norm)

        preds = test_sorted[CANDIDATE_KEY].copy()
        preds["score"] = ((1.0 - w_final) * n_lgb_test + w_final * n_cb_test).to_numpy()

        sub_csv = Path(args.out_submission_csv)
        sub_csv.parent.mkdir(parents=True, exist_ok=True)
        preds.to_csv(sub_csv, index=False)
        print(f"Saved blended test scores: {sub_csv}")

        test_file = RAW_DATA_DIR / "test.csv.gz"
        out_txt = Path(args.out_submission)
        pack_submission_file(sub_csv, test_file, out_txt)
        print(f"Packed submission to {out_txt}")


if __name__ == "__main__":
    main()