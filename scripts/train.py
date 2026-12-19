"""Train and evaluate every model, then save the model the API serves.

    python scripts/train.py            # uses data/ratings.csv and data/movies.csv

Writes:
    artifacts/results.json   metrics for every model
    artifacts/results.md     the same as a Markdown table
    artifacts/model.npz      the served model (trained on all ratings)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from recommender import (
    BiasBaseline,
    GlobalMean,
    MatrixFactorization,
    Recommender,
    load_movies,
    load_ratings,
    random_split,
    temporal_split,
)
from recommender.evaluate import blended_scorer, model_scorer, popularity_scorer, ranking_metrics, rating_metrics

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--factors", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--reg", type=float, default=0.1)  # chosen by scripts/tune.py
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True)

    ratings = load_ratings(args.data / "ratings.csv")
    movies = load_movies(args.data / "movies.csv")
    print(f"{len(ratings):,} ratings, {ratings.n_users:,} users, {ratings.n_items:,} movies")

    train, test = temporal_split(ratings, test_fraction=0.2)
    fit_set, valid = random_split(train, fraction=0.1, seed=1)
    print(f"train {len(train):,} / test {len(test):,} (each user's latest 20% held out)")

    # Ranking only considers movies with enough ratings to be recommendable,
    # the same rule the live API uses.
    min_item = 20
    results = []

    def record(name, rating, ranking, seconds):
        row = {"model": name, **rating, **ranking, "train_seconds": round(seconds, 1)}
        results.append(row)
        shown = {k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}
        print(f"  {shown}")

    print("Popularity")
    record("Most popular", {"rmse": None, "mae": None},
           ranking_metrics(popularity_scorer(train), train, test, min_item_ratings=min_item), 0)

    for model in (GlobalMean(), BiasBaseline()):
        print(model.name)
        start = time.time()
        model.fit(train)
        seconds = time.time() - start
        record(model.name, rating_metrics(model, test),
               ranking_metrics(model_scorer(model), train, test, min_item_ratings=min_item), seconds)

    print(f"Matrix factorization ({args.factors} factors)")
    start = time.time()
    mf = MatrixFactorization(factors=args.factors, lr=args.lr, reg=args.reg, epochs=args.epochs, verbose=True)
    mf.fit(fit_set, valid)
    seconds = time.time() - start
    best_epoch = min(mf.history, key=lambda h: h["valid_rmse"])["epoch"]
    record(mf.name, rating_metrics(mf, test),
           ranking_metrics(model_scorer(mf), train, test, min_item_ratings=min_item), seconds)

    # Choose the popularity weight on validation data: hold out the latest 10%
    # of each user's *training* ratings, so the test set stays untouched.
    print("Choosing the popularity weight on validation data")
    inner_train, rank_valid = temporal_split(train, test_fraction=0.1)
    inner = MatrixFactorization(factors=args.factors, lr=args.lr, reg=args.reg, epochs=best_epoch).fit(inner_train)
    weight_scores = {}
    for w in (0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0):
        m = ranking_metrics(blended_scorer(inner, inner_train, w), inner_train, rank_valid, min_item_ratings=min_item)
        weight_scores[w] = m["ndcg@10"]
        print(f"  weight {w}: validation ndcg@10 {m['ndcg@10']:.4f}")
    # Validation scores level off, so take the smallest weight within 5% of
    # the best: it keeps recommendations personal instead of a "most popular" list.
    best_score = max(weight_scores.values())
    pop_weight = min(w for w, v in weight_scores.items() if v >= 0.95 * best_score)
    print(f"  chosen weight: {pop_weight}")
    record("Matrix factorization + popularity prior", rating_metrics(mf, test),
           ranking_metrics(blended_scorer(mf, train, pop_weight), train, test, min_item_ratings=min_item), seconds)

    (args.out / "results.json").write_text(json.dumps(
        {"dataset": {"ratings": len(ratings), "users": ratings.n_users, "movies": ratings.n_items},
         "split": "per-user temporal, latest 20% held out",
         "matrix_factorization": {"factors": args.factors, "lr": args.lr, "reg": args.reg,
                                  "best_epoch": best_epoch, "popularity_weight": pop_weight,
                                  "popularity_weight_validation_ndcg": weight_scores, "history": mf.history},
         "results": results}, indent=2))
    (args.out / "results.md").write_text(to_markdown(results))

    # The served model learns from every rating, for the number of epochs
    # that early stopping picked.
    print(f"Training the served model on all ratings for {best_epoch} epochs")
    final = MatrixFactorization(factors=args.factors, lr=args.lr, reg=args.reg, epochs=best_epoch).fit(ratings)
    rec = Recommender.from_model(final, ratings, movies, popularity_weight=pop_weight)
    rec.save(args.out / "model.npz")
    size = (args.out / "model.npz").stat().st_size / 1e6
    print(f"Saved {args.out / 'model.npz'} ({size:.1f} MB)")


def to_markdown(results: list[dict]) -> str:
    fmt = lambda v: "n/a" if v is None else f"{v:.3f}"
    lines = ["| Model | RMSE ↓ | MAE ↓ | Precision@10 ↑ | Recall@10 ↑ | NDCG@10 ↑ |", "|---|---|---|---|---|---|"]
    for r in results:
        lines.append(f"| {r['model']} | {fmt(r['rmse'])} | {fmt(r['mae'])} | {fmt(r['precision@10'])} | "
                     f"{fmt(r['recall@10'])} | {fmt(r['ndcg@10'])} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    np.seterr(over="raise", invalid="raise")
    main()
