from pathlib import Path
import subprocess
import sys
import lightgbm as lgb

from ranking.config import (
    CANDIDATE_KEY,
    GROUP_COL,
    OUTPUTS_DIR,
    RANDOM_STATE,
    RAW_DATA_DIR,
    TARGET_COL,
    VALIDATION_DAY,
)
from ranking.data import load_sample_submission, load_test, load_train
from ranking.features import build_features
from ranking.splits import get_group_sizes, split_by_day
from ranking.submission import save_submission, validate_and_align_submission


def main() -> None:
    train_df = load_train()
    test_df = load_test()
    sample_sub = load_sample_submission()

    train_feat, feature_cols = build_features(train_df)
    test_feat, _ = build_features(test_df)

    tr, va = split_by_day(train_feat, validation_day=VALIDATION_DAY)
    tr = tr.sort_values(GROUP_COL, kind="mergesort").reset_index(drop=True)
    va = va.sort_values(GROUP_COL, kind="mergesort").reset_index(drop=True)
    test_sorted = test_feat.sort_values(GROUP_COL, kind="mergesort").reset_index(drop=True)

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
        n_estimators=1200,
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
        callbacks=[
            lgb.early_stopping(stopping_rounds=180, verbose=True),
            lgb.log_evaluation(period=100),
        ],
    )

    preds = test_sorted[CANDIDATE_KEY].copy()
    preds["score"] = ranker.predict(test_sorted[feature_cols])

    aligned = validate_and_align_submission(preds, sample_sub)
    sub_path = OUTPUTS_DIR / "submission.csv"
    save_submission(aligned, sub_path)

    packed_path = OUTPUTS_DIR / "submission-top10.txt"
    if packed_path.exists():
        packed_path.unlink()

    pack_script = Path(__file__).resolve().parents[1] / "pack_submission.py"
    test_file = RAW_DATA_DIR / "test.csv.gz"

    subprocess.run(
        [
            sys.executable,
            str(pack_script),
            str(sub_path),
            "--candidates",
            str(test_file),
            "--output",
            str(packed_path),
        ],
        check=True,
    )


if __name__ == "__main__":
    main()