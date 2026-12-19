from pathlib import Path
import numpy as np
import pandas as pd

from ranking.config import CANDIDATE_KEY


def validate_and_align_submission(
    predictions: pd.DataFrame,
    sample_submission: pd.DataFrame,
) -> pd.DataFrame:
    expected_cols = [*CANDIDATE_KEY, "score"]
    if list(predictions.columns) != expected_cols:
        raise ValueError(f"Ожидаются колонки {expected_cols}, получено {list(predictions.columns)}")

    aligned = sample_submission[CANDIDATE_KEY].merge(
        predictions[expected_cols],
        on=CANDIDATE_KEY,
        how="left",
        sort=False,
        validate="one_to_one",
    )
    if len(aligned) != len(sample_submission):
        raise ValueError("Размер сабмита не совпадает с sample_submission")

    scores = pd.to_numeric(aligned["score"], errors="coerce").to_numpy(dtype=np.float64)
    if not np.isfinite(scores).all():
        raise ValueError("В колонке score есть NaN или inf")

    aligned["score"] = scores
    return aligned


def save_submission(df: pd.DataFrame, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return output_path