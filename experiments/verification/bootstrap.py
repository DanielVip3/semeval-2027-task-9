"""Recompute paired article intervals from a locked Subtask 1 predictions CSV."""

import numpy as np
import pandas as pd

from common import CLASSES, PARAGRAPH_KEYS, add_none_column


def article_draw_counts(n_articles, draws=10_000, seed=2027):
    """Count sampled articles in each draw using the archived xorshift32 generator."""
    state = seed
    counts = np.zeros((draws, n_articles), dtype=np.int64)
    for row in counts:
        for _ in range(n_articles):
            state ^= (state << 13) & 0xFFFFFFFF
            state ^= state >> 17
            state ^= (state << 5) & 0xFFFFFFFF
            row[(state * n_articles) >> 32] += 1
    return counts


def micro_f1(counts):
    tp, fp, fn = counts.T
    denominator = 2 * tp + fp + fn
    return np.divide(2 * tp, denominator, where=denominator > 0,
                     out=np.zeros_like(denominator, dtype=float))


def paired_intervals(predictions_csv, arm_columns, contrasts):
    """Return internal test intervals for linear contrasts of pooled Micro-F1."""
    predictions = pd.read_csv(predictions_csv)
    index = ["article_id", *PARAGRAPH_KEYS]
    group_keys = arm_columns[0] if len(arm_columns) == 1 else arm_columns
    point, draws = {}, {}
    gold_reference = None
    for arm, rows in predictions.groupby(group_keys, sort=False):
        wide = rows.pivot(index=index, columns="frame", values=["gold", "prediction"])
        gold = wide["gold"].reindex(columns=CLASSES)
        pred = wide["prediction"].reindex(columns=CLASSES)
        if not gold.isin([0, 1]).all().all() or not pred.isin([0, 1]).all().all():
            raise ValueError(f"Missing or non-binary frame entries for {arm}.")

        if gold_reference is None:
            gold_reference = gold
            n_articles = gold.index.get_level_values("article_id").nunique()
            if (n_articles, len(gold)) != (34, 312):
                raise ValueError("Expected 312 internal test paragraphs from 34 articles.")
            weights = article_draw_counts(n_articles)
        elif not gold_reference.equals(gold):
            raise ValueError(f"Gold labels or paragraph keys differ for {arm}.")

        y = add_none_column(gold.to_numpy(dtype=bool))
        p = add_none_column(pred.to_numpy(dtype=bool))
        pooled = pd.DataFrame({
            "tp": (y & p).sum(axis=1),
            "fp": (~y & p).sum(axis=1),
            "fn": (y & ~p).sum(axis=1),
        }, index=gold.index).groupby(level="article_id", sort=True).sum().to_numpy()
        point[arm] = micro_f1(pooled.sum(axis=0))
        draws[arm] = micro_f1(weights @ pooled)

    results = []
    for contrast, coefficients in contrasts.items():
        missing = coefficients.keys() - point.keys()
        if missing:
            raise ValueError(f"Missing prediction arms for {contrast}: {missing}")
        delta = sum(weight * point[arm] for arm, weight in coefficients.items())
        replicate = sum(weight * draws[arm] for arm, weight in coefficients.items())
        lower, upper = np.quantile(replicate, [.025, .975], method="linear")
        results.append((contrast, float(delta), lower, upper))
    return pd.DataFrame(results, columns=["Contrast", "Micro-F1 difference", "95% lower", "95% upper"])
