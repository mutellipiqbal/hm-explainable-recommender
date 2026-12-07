"""Ranking metrics used in every notebook (same definitions as the H&M Kaggle competition).

The notebooks define these functions inline so each one runs on its own on Kaggle; this module keeps a copy
that the unit tests in tests/ check.
"""
import math

K = 12


def apk(actual: set, predicted: list, k: int = K) -> float:
    """Average precision at k. A repeated prediction can only score once."""
    if not actual:
        return 0.0
    score, hits, seen = 0.0, 0, set()
    for i, p in enumerate(predicted[:k]):
        if p in actual and p not in seen:
            hits += 1
            score += hits / (i + 1)
        seen.add(p)
    return score / min(len(actual), k)


def mapk(actuals: list, predictions: list, k: int = K) -> float:
    """Mean of apk over customers."""
    return sum(apk(a, p, k) for a, p in zip(actuals, predictions)) / len(actuals) if actuals else 0.0


def ndcgk(actual: set, predicted: list, k: int = K) -> float:
    """Binary-relevance NDCG at k."""
    dcg = sum(1.0 / math.log2(i + 2) for i, p in enumerate(predicted[:k]) if p in actual)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(actual), k)))
    return dcg / idcg if idcg else 0.0
