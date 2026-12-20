import pandas as pd

from ranking.config import (
    SAMPLE_SUBMISSION_FILE,
    TEXT_COLS,
    TEST_FILE,
    TRAIN_FILE,
)


def _normalize_keys_and_text(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in ("search_id", "item_id"):
        if col in out.columns:
            out[col] = out[col].astype("string")
    for col in TEXT_COLS:
        if col in out.columns:
            out[col] = out[col].fillna("").astype("string")
    return out


def load_train() -> pd.DataFrame:
    return _normalize_keys_and_text(pd.read_csv(TRAIN_FILE, low_memory=False))


def load_test() -> pd.DataFrame:
    return _normalize_keys_and_text(pd.read_csv(TEST_FILE, low_memory=False))


def load_sample_submission() -> pd.DataFrame:
    df = pd.read_csv(SAMPLE_SUBMISSION_FILE, low_memory=False)
    for col in ("search_id", "item_id"):
        df[col] = df[col].astype("string")
    return df