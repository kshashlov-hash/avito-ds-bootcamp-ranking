import argparse
import json
from pathlib import Path
import subprocess
import sys

import lightgbm as lgb
import pandas as pd

from ranking.config import (
    CANDIDATE_KEY,
    GROUP_COL,
    OUTPUTS_DIR,
    RAW_DATA_DIR,
)
from ranking.data import load_sample_submission, load_test
from ranking.features import build_features
from ranking.submission import save_submission, validate_and_align_submission


def _resolve_model_path(model_path: Path | None) -> Path:
    if model_path is not None:
        return model_path.resolve()
    latest_file = OUTPUTS_DIR / "models" / "LATEST.txt"
    if not latest_file.exists():
        raise FileNotFoundError(
            f"Не найден {latest_file}. Передай --model-path явно."
        )
    return Path(latest_file.read_text(encoding="utf-8").strip()).resolve()


def _align_categoricals(
    df: pd.DataFrame,
    feature_cols: list[str],
    manifest: dict,
) -> pd.DataFrame:
    out = df.copy()
    if "category" in feature_cols and "category" in out.columns:
        cat_dtype = manifest.get("category_dtype")
        if isinstance(cat_dtype, list) and cat_dtype:
            out["category"] = pd.Categorical(out["category"], categories=cat_dtype)
        else:
            out["category"] = out["category"].astype("category")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-path",
        type=Path,
        default=None,
        help="Путь к model.txt (по умолчанию берётся из outputs/models/LATEST.txt)",
    )
    args = parser.parse_args()

    model_path = _resolve_model_path(args.model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Файл модели не найден: {model_path}")

    manifest_path = model_path.parent / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Не найден manifest.json рядом с моделью: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_features: list[str] = manifest["features"]

    test_df = load_test()
    sample_sub = load_sample_submission()

    test_feat, built_features = build_features(test_df)
    if built_features != expected_features:
        missing = set(expected_features) - set(built_features)
        extra = set(built_features) - set(expected_features)
        raise ValueError(
            f"Несовпадение признаков с манифестом {manifest.get('version')}: "
            f"missing={sorted(missing)}, extra={sorted(extra)}"
        )

    test_sorted = test_feat.sort_values(GROUP_COL, kind="mergesort").reset_index(drop=True)
    test_sorted = _align_categoricals(test_sorted, expected_features, manifest)

    booster = lgb.Booster(model_file=str(model_path))

    preds = test_sorted[CANDIDATE_KEY].copy()
    preds["score"] = booster.predict(test_sorted[expected_features])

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

    print(
        f"Built submission from {manifest.get('version', model_path.parent.name)} "
        f"(val NDCG@10={manifest.get('ndcg_at_10')})"
    )


if __name__ == "__main__":
    main()