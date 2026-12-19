"""Hyperparameter search for matrix factorization.

Scores every setting on a validation set carved out of the training data, so
the test set is never used for choosing settings.

    python scripts/tune.py     # writes artifacts/tuning.json
"""

from __future__ import annotations

import itertools
import json
import time
from pathlib import Path

from recommender import MatrixFactorization, load_ratings, random_split, temporal_split

ROOT = Path(__file__).resolve().parent.parent

GRID = {
    "factors": [8, 32, 64],
    "reg": [0.05, 0.1, 0.2],
    "lr": [0.005, 0.01],
}


def main() -> None:
    ratings = load_ratings(ROOT / "data" / "ratings.csv")
    train, _test = temporal_split(ratings, test_fraction=0.2)
    fit_set, valid = random_split(train, fraction=0.1, seed=1)

    runs = []
    for factors, reg, lr in itertools.product(GRID["factors"], GRID["reg"], GRID["lr"]):
        start = time.time()
        mf = MatrixFactorization(factors=factors, reg=reg, lr=lr, epochs=80).fit(fit_set, valid)
        best = min(mf.history, key=lambda h: h["valid_rmse"])
        run = {"factors": factors, "reg": reg, "lr": lr, "valid_rmse": round(best["valid_rmse"], 4),
               "best_epoch": best["epoch"], "seconds": round(time.time() - start, 1)}
        runs.append(run)
        print(run, flush=True)

    runs.sort(key=lambda r: r["valid_rmse"])
    (ROOT / "artifacts").mkdir(exist_ok=True)
    (ROOT / "artifacts" / "tuning.json").write_text(json.dumps({"grid": GRID, "runs": runs}, indent=2))
    print("best:", runs[0])


if __name__ == "__main__":
    main()
