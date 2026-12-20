
import numpy as np
import pandas as pd


def ndcg_at_10(df):
    """
    Средний NDCG@10 по выдачам с target > 0.

    При равных score объявления сортируются
    по item_id в лексикографическом порядке.
    """
    cutoff = 10
    discounts = 1.0 / np.log2(np.arange(2, cutoff + 2))

    scores = []

    for _, group in df.groupby("search_id", sort=False):
        target = group["target"].to_numpy()
        prediction = group["score"].to_numpy()
        item_ids = group["item_id"].astype(str).to_numpy()

        if not np.any(target > 0):
            continue

        # Предсказанное ранжирование
        order = np.lexsort((item_ids, -prediction))
        ranked_target = target[order][:cutoff]

        # Идеальное ранжирование
        ideal_target = np.sort(target)[::-1][:cutoff]

        dcg = np.sum(ranked_target * discounts[:len(ranked_target)])
        idcg = np.sum(ideal_target * discounts[:len(ideal_target)])

        if idcg > 0:
            scores.append(dcg / idcg)

    if not scores:
        return 0.0

    return float(np.mean(scores))
