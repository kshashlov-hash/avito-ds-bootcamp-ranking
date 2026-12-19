
import numpy as np
import pandas as pd


def split_by_search_day(df, val_size=0.2, random_state=42):
    """
    Случайное разделение целых поисковых выдач.
    Сохраняет пропорции дней.
    """

    rng = np.random.default_rng(random_state)

    train_searches = []
    val_searches = []

    searches = df[["search_id", "day"]].drop_duplicates()

    for day, group in searches.groupby("day"):
        ids = group["search_id"].to_numpy().copy()

        rng.shuffle(ids)

        n_val = max(1, int(round(len(ids) * val_size)))

        val_searches.extend(ids[:n_val])
        train_searches.extend(ids[n_val:])

    train_df = df[df["search_id"].isin(train_searches)].copy()
    val_df = df[df["search_id"].isin(val_searches)].copy()

    train_df = train_df.sort_values(
        "search_id"
    ).reset_index(drop=True)

    val_df = val_df.sort_values(
        "search_id"
    ).reset_index(drop=True)

    return train_df, val_df


def split_by_day(df, validation_day=4):
    """
    Обучение на предыдущих днях,
    валидация на указанном дне.
    """

    train_df = df[df["day"] < validation_day].copy()
    val_df = df[df["day"] == validation_day].copy()

    train_df = train_df.sort_values(
        "search_id"
    ).reset_index(drop=True)

    val_df = val_df.sort_values(
        "search_id"
    ).reset_index(drop=True)

    return train_df, val_df


def get_group_sizes(df):
    """
    Получение размеров поисковых выдач.
    Данные должны быть отсортированы по search_id.
    """

    return (
        df.groupby("search_id", sort=False)
        .size()
        .to_numpy()
    )
