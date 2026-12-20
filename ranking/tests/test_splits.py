from ranking.splits import (
    split_by_search_day,
    split_by_day,
    get_group_sizes,
)


def test_random_split_has_no_search_overlap():
    import pandas as pd

    df = pd.DataFrame({
        "search_id": ["a", "a", "b", "b", "c", "c", "d", "d"],
        "day": [0, 0, 0, 0, 1, 1, 1, 1],
    })

    train_df, val_df = split_by_search_day(df, val_size=0.5)

    assert set(train_df["search_id"]).isdisjoint(
        set(val_df["search_id"])
    )


def test_day_split():
    import pandas as pd

    df = pd.DataFrame({
        "search_id": ["a", "a", "b", "b", "c", "c"],
        "day": [0, 0, 1, 1, 2, 2],
    })

    train_df, val_df = split_by_day(df, validation_day=2)

    assert set(train_df["day"]) == {0, 1}
    assert set(val_df["day"]) == {2}


def test_group_sizes():
    import pandas as pd

    df = pd.DataFrame({
        "search_id": ["a", "a", "b", "b", "b", "c"],
    })

    assert get_group_sizes(df).tolist() == [2, 3, 1]