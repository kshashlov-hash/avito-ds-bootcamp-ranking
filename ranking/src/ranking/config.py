from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
METRICS_DIR = OUTPUTS_DIR / "metrics"
LOGS_DIR = OUTPUTS_DIR / "logs"

TRAIN_FILE = RAW_DATA_DIR / "train.csv.gz"
TEST_FILE = RAW_DATA_DIR / "test.csv.gz"
SAMPLE_SUBMISSION_FILE = RAW_DATA_DIR / "sample_submission.csv"

CANDIDATE_KEY = ["search_id", "item_id"]
TARGET_COL = "target"
GROUP_COL = "search_id"
CUTOFF = 10
VALIDATION_DAY = 4
RANDOM_STATE = 42

CATEGORICAL_COLS = ["category", "location_id"]
TEXT_COLS = ["query", "title"]

NUMERIC_RAW_COLS = [
    "day",
    "pctr",
    "price",
    "item_age_days",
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
]