"""Evaluation: rating accuracy and top-10 recommendation quality."""

from __future__ import annotations

import numpy as np

from .data import Ratings
from .models import mae, rmse


def rating_metrics(model, test: Ratings) -> dict[str, float]:
    """How close predicted ratings are to the real ones."""
    predicted = model.predict(test.users, test.items)
    return {"rmse": rmse(test.values, predicted), "mae": mae(test.values, predicted)}


def ranking_metrics(
    score_fn,
    train: Ratings,
    test: Ratings,
    k: int = 10,
    like_threshold: float = 4.0,
    min_item_ratings: int = 1,
) -> dict[str, float]:
    """Top-k quality: for each user, rank every movie they have not rated in
    training, and check how many of their held-out liked movies appear in the
    top k.

    score_fn(user_index, candidate_items) -> scores for those items.
    """
    seen: dict[int, set[int]] = {}
    for u, i in zip(train.users, train.items):
        seen.setdefault(int(u), set()).add(int(i))
    liked: dict[int, set[int]] = {}
    for u, i, r in zip(test.users, test.items, test.values):
        if r >= like_threshold:
            liked.setdefault(int(u), set()).add(int(i))

    counts = np.bincount(train.items, minlength=train.n_items)
    all_items = np.flatnonzero(counts >= min_item_ratings)
    discounts = 1.0 / np.log2(np.arange(2, k + 2))

    precisions, recalls, ndcgs = [], [], []
    for u, relevant in liked.items():
        candidates = all_items[~np.isin(all_items, list(seen.get(u, ())))]
        if len(candidates) == 0:
            continue
        scores = score_fn(u, candidates)
        top = candidates[np.argsort(-scores, kind="stable")[:k]]
        hits = np.array([i in relevant for i in top], dtype=float)
        precisions.append(hits.sum() / k)
        recalls.append(hits.sum() / len(relevant))
        ideal = discounts[: min(len(relevant), k)].sum()
        ndcgs.append(float((hits * discounts[: len(hits)]).sum() / ideal))

    return {
        f"precision@{k}": float(np.mean(precisions)) if precisions else 0.0,
        f"recall@{k}": float(np.mean(recalls)) if recalls else 0.0,
        f"ndcg@{k}": float(np.mean(ndcgs)) if ndcgs else 0.0,
        "users_evaluated": len(precisions),
    }


def popularity_scorer(train: Ratings):
    """Recommend the most-rated movies to everyone. Surprisingly hard to beat."""
    counts = np.bincount(train.items, minlength=train.n_items).astype(float)
    return lambda u, items: counts[items]


def model_scorer(model):
    return lambda u, items: model.predict(np.full(len(items), u, dtype=np.int32), items)


def blended_scorer(model, train: Ratings, popularity_weight: float):
    """Predicted rating plus a small boost for widely watched movies.

    Rating models rank by "how much would you like it if you watched it", but
    people mostly watch well-known movies, so a little popularity prior helps
    top-10 lists. The weight is chosen on validation data.
    """
    boost = popularity_weight * np.log1p(np.bincount(train.items, minlength=train.n_items))
    return lambda u, items: model.predict(np.full(len(items), u, dtype=np.int32), items) + boost[items]
