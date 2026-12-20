import argparse
import json
import lightgbm as lgb

from ranking.config import (
    CANDIDATE_KEY,
    GROUP_COL,
    METRICS_DIR,
    RANDOM_STATE,
    TARGET_COL,
    VALIDATION_DAY,
)
from ranking.data import load_train
from ranking.features import build_features
from ranking.metric import ndcg_at_10
from ranking.model import save_versioned_lgb_model
from ranking.splits import get_group_sizes, split_by_day


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-early-stopping", action="store_true")
    parser.add_argument("--n-estimators", type=int, default=1200)
    args = parser.parse_args()

    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    train_df = load_train()
    train_feat, feature_cols = build_features(train_df)

    tr, va = split_by_day(train_feat, validation_day=VALIDATION_DAY)
    tr = tr.sort_values(GROUP_COL, kind="mergesort").reset_index(drop=True)
    va = va.sort_values(GROUP_COL, kind="mergesort").reset_index(drop=True)

    pctr_val = va[[*CANDIDATE_KEY, TARGET_COL]].copy()
    pctr_val["score"] = va["pctr"].to_numpy()
    pctr_ndcg = float(ndcg_at_10(pctr_val))

    callbacks = [lgb.log_evaluation(period=100)]
    if not args.no_early_stopping:
        callbacks.append(lgb.early_stopping(stopping_rounds=180, verbose=True))

    ranker = lgb.LGBMRanker(
        objective="lambdarank",
        eval_at=[10],
        learning_rate=0.03,
        num_leaves=63,
        min_child_samples=200,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.75,
        reg_alpha=1.0,
        reg_lambda=5.0,
        n_estimators=args.n_estimators,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        force_col_wise=True,
    )
    ranker.fit(
        tr[feature_cols],
        tr[TARGET_COL].to_numpy(),
        group=get_group_sizes(tr),
        eval_set=[(va[feature_cols], va[TARGET_COL].to_numpy())],
        eval_group=[get_group_sizes(va)],
        callbacks=callbacks,
    )

    lgb_val = va[[*CANDIDATE_KEY, TARGET_COL]].copy()
    lgb_val["score"] = ranker.predict(va[feature_cols])
    lgb_ndcg = float(ndcg_at_10(lgb_val))
    best_iteration = int(ranker.best_iteration_ or args.n_estimators)

    metrics = {
        "validation_day": VALIDATION_DAY,
        "early_stopping_disabled": args.no_early_stopping,
        "baseline_pctr_ndcg_at_10": pctr_ndcg,
        "lgbm_lambdarank_ndcg_at_10": lgb_ndcg,
        "best_iteration": best_iteration,
        "n_features": len(feature_cols),
    }
    report_path = METRICS_DIR / "val_day4.json"
    report_path.write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    saved_path = save_versioned_lgb_model(
        booster=ranker.booster_,
        outputs_dir=METRICS_DIR.parent,
        metric_value=lgb_ndcg,
        feature_names=feature_cols,
        extra_meta={
            "val_day": VALIDATION_DAY,
            "n_estimators": args.n_estimators,
            "best_iteration": best_iteration,
            "pctr_ndcg": pctr_ndcg,
        },
        tag="lgbm_ranker",
    )
    print(f"Saved model version: {saved_path}")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()