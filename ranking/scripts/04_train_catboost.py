import argparse
import json
import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool

from ranking.config import (
    CANDIDATE_KEY,
    CATEGORICAL_COLS,
    GROUP_COL,
    METRICS_DIR,
    RANDOM_STATE,
    TARGET_COL,
    VALIDATION_DAY,
)
from ranking.data import load_train
from ranking.features import build_features
from ranking.metric import ndcg_at_10
from ranking.model import save_versioned_model
from ranking.splits import split_by_day


def _to_catboost_pool(df: pd.DataFrame, feature_cols: list[str], with_target: bool = True) -> Pool:
    X = df[feature_cols].copy()
    cat_cols = [c for c in CATEGORICAL_COLS if c in feature_cols]
    for col in cat_cols:
        # CatBoost ждёт строки или int для категориальных признаков; NaN приводим явно.
        X[col] = X[col].astype(str).fillna("__MISSING__")

    group_id = df[GROUP_COL].to_numpy()
    if not with_target:
        return Pool(data=X, group_id=group_id, cat_features=cat_cols)

    y = df[TARGET_COL].to_numpy(dtype=np.float32)
    return Pool(data=X, label=y, group_id=group_id, cat_features=cat_cols)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=1500)
    parser.add_argument("--learning-rate", type=float, default=0.04)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--update-latest", action="store_true")
    args = parser.parse_args()

    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    train_df = load_train()
    train_feat, feature_cols = build_features(train_df)

    tr, va = split_by_day(train_feat, validation_day=VALIDATION_DAY)
    # CatBoostRanker требует группировку по group_id (сортировка сохраняет порядок групп).
    tr = tr.sort_values(GROUP_COL, kind="mergesort").reset_index(drop=True)
    va = va.sort_values(GROUP_COL, kind="mergesort").reset_index(drop=True)

    pctr_val = va[[*CANDIDATE_KEY, TARGET_COL]].copy()
    pctr_val["score"] = va["pctr"].to_numpy()
    pctr_ndcg = float(ndcg_at_10(pctr_val))

    train_pool = _to_catboost_pool(tr, feature_cols, with_target=True)
    val_pool = _to_catboost_pool(va, feature_cols, with_target=True)

    model = CatBoostRanker(
        loss_function="YetiRank",
        eval_metric="NDCG:top=10",
        iterations=args.iterations,
        learning_rate=args.learning_rate,
        depth=args.depth,
        random_seed=RANDOM_STATE,
        thread_count=-1,
        verbose=200,
    )
    model.fit(train_pool, eval_set=val_pool, early_stopping_rounds=200, use_best_model=True)

    val_pred_pool = _to_catboost_pool(va, feature_cols, with_target=False)
    cb_val = va[[*CANDIDATE_KEY, TARGET_COL]].copy()
    cb_val["score"] = model.predict(val_pred_pool)
    cb_ndcg = float(ndcg_at_10(cb_val))

    best_iter = int(model.get_best_iteration() or args.iterations)
    metrics = {
        "model_type": "catboost",
        "validation_day": VALIDATION_DAY,
        "baseline_pctr_ndcg_at_10": pctr_ndcg,
        "catboost_ndcg_at_10": cb_ndcg,
        "best_iteration": best_iter,
        "n_features": len(feature_cols),
    }
    report_path = METRICS_DIR / "val_day4_catboost.json"
    report_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    saved_path = save_versioned_model(
        save_fn=lambda path: model.save_model(str(path)),
        outputs_dir=METRICS_DIR.parent,
        metric_value=cb_ndcg,
        feature_names=feature_cols,
        model_type="catboost",
        artifact_name="model.cbm",
        extra_meta={
            "val_day": VALIDATION_DAY,
            "iterations": args.iterations,
            "best_iteration": best_iter,
            "pctr_ndcg": pctr_ndcg,
        },
        tag="cb_ranker",
        update_latest=args.update_latest,
    )
    print(f"Saved model version: {saved_path}")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()