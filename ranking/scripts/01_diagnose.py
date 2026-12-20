from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw"

TRAIN_PATH = DATA_DIR / "train.csv.gz"
TEST_PATH = DATA_DIR / "test.csv.gz"
SAMPLE_PATH = DATA_DIR / "sample_submission.csv"


def inspect_dataset(name, df):
    print(f"\n{'=' * 60}")
    print(f"{name}")
    print(f"{'=' * 60}")

    print(f"Shape: {df.shape}")

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nDtypes:")
    print(df.dtypes)

    print("\nMissing values:")
    print(df.isna().sum())

    print("\nDuplicates:")
    print("Full rows:", df.duplicated().sum())

    if {"search_id", "item_id"}.issubset(df.columns):
        print(
            "Duplicate search_id-item_id:",
            df.duplicated(["search_id", "item_id"]).sum()
        )

    if "search_id" in df.columns:
        group_sizes = df.groupby("search_id").size()

        print("\nSearch group sizes:")
        print(group_sizes.describe(percentiles=[0.5, 0.9, 0.95, 0.99]))

        print("Number of searches:", group_sizes.size)

    if "target" in df.columns:
        print("\nTarget distribution:")
        print(df["target"].value_counts(dropna=False).sort_index())

        print("\nTarget proportions:")
        print(df["target"].value_counts(normalize=True).sort_index())

        positive_groups = df.groupby("search_id")["target"].max().gt(0)

        print(
            "\nSearches with positive target:",
            positive_groups.sum(),
            "out of",
            len(positive_groups)
        )

    print("\nNumeric statistics:")
    print(df.describe(include="number").T)


def main():
    for path in [TRAIN_PATH, TEST_PATH, SAMPLE_PATH]:
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    sample = pd.read_csv(SAMPLE_PATH)
    inspect_ranking_structure(train, test)

    inspect_dataset("TRAIN", train)
    inspect_dataset("TEST", test)
    inspect_dataset("SAMPLE SUBMISSION", sample)

    print("\n" + "=" * 60)
    print("TRAIN / TEST COMPARISON")
    print("=" * 60)

    print("Train columns:", train.columns.tolist())
    print("Test columns:", test.columns.tolist())

    print(
        "\nTrain-only columns:",
        sorted(set(train.columns) - set(test.columns))
    )

    print(
        "Test-only columns:",
        sorted(set(test.columns) - set(train.columns))
    )

    train_searches = set(train["search_id"].unique())
    test_searches = set(test["search_id"].unique())

    print("\nSearch ID overlap:", len(train_searches & test_searches))
    print("Train unique searches:", len(train_searches))
    print("Test unique searches:", len(test_searches))

    print("\nSample columns:", sample.columns.tolist())
    print("Sample rows:", len(sample))
    print("Test rows:", len(test))

    print("\nDiagnosis completed.")


def inspect_ranking_structure(train, test):
    print("\n" + "=" * 60)
    print("RANKING STRUCTURE")
    print("=" * 60)

    # 1. Распределение дней
    for name, df in [("TRAIN", train), ("TEST", test)]:
        print(f"\n{name}: day distribution")
        print(df["day"].value_counts().sort_index())

        print(f"\n{name}: searches per day")
        print(
            df.groupby("day")["search_id"]
            .nunique()
            .sort_index()
        )

        print(f"\n{name}: days per search")
        print(
            df.groupby("search_id")["day"]
            .nunique()
            .value_counts()
            .sort_index()
        )

    # 2. Распределение target по дням
    print("\nTRAIN: target by day")

    print(
        train.groupby("day")["target"]
        .agg(["count", "mean", "sum"])
    )

    # 3. Проверяем категорию внутри выдачи
    print("\nCategories per search:")

    print(
        train.groupby("search_id")["category"]
        .nunique()
        .value_counts()
        .sort_index()
    )

    # 4. Связь pctr с целевой переменной
    print("\nPCTR statistics by target:")

    print(
        train.groupby("target")["pctr"]
        .agg(["count", "mean", "median", "min", "max"])
    )

    # 5. Текстовые признаки
    for name, df in [("TRAIN", train), ("TEST", test)]:
        print(f"\n{name}: text features")

        for col in ["query", "title"]:
            text = df[col].fillna("")

            print(f"\n{col}:")
            print("Unique values:", text.nunique())
            print("Empty values:", text.eq("").sum())
            print("Mean length:", text.str.len().mean())
            print("Median length:", text.str.len().median())



if __name__ == "__main__":

    main()