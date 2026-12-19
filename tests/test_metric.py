
import pandas as pd

from ranking.metric import ndcg_at_10


def test_perfect_ranking():
    df = pd.DataFrame({
        "search_id": ["a", "a", "a"],
        "item_id": ["1", "2", "3"],
        "target": [3, 1, 0],
        "score": [0.9, 0.5, 0.1],
    })

    assert abs(ndcg_at_10(df) - 1.0) < 1e-10


def test_wrong_ranking():
    df = pd.DataFrame({
        "search_id": ["a", "a", "a"],
        "item_id": ["1", "2", "3"],
        "target": [3, 1, 0],
        "score": [0.1, 0.5, 0.9],
    })

    assert ndcg_at_10(df) < 1.0


def test_zero_target_groups_are_ignored():
    df = pd.DataFrame({
        "search_id": ["a", "a", "b", "b"],
        "item_id": ["1", "2", "3", "4"],
        "target": [3, 0, 0, 0],
        "score": [0.9, 0.1, 0.9, 0.1],
    })

    assert abs(ndcg_at_10(df) - 1.0) < 1e-10
