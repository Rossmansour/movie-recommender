"""Synthetic data with a known hidden structure.

Half the users love action and dislike romance, the other half the opposite.
A good model must discover these two tastes from ratings alone.
"""

import csv

import numpy as np
import pytest

N_USERS, N_MOVIES = 120, 60
ACTION = set(range(0, 30))  # movies 0-29 are "action", 30-59 "romance"


def make_rows(seed=0, density=0.5):
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(N_USERS):
        likes_action = u % 2 == 0
        watch_order = rng.permutation(N_MOVIES)  # each user watches in a random order
        for m in range(N_MOVIES):
            if rng.random() > density:
                continue
            liked = (m in ACTION) == likes_action
            rating = np.clip(rng.normal(4.4 if liked else 1.8, 0.4), 0.5, 5.0)
            rows.append((u + 1, m + 1, round(rating * 2) / 2, 1_000_000 + u * 1000 + int(watch_order[m])))
    return rows


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("data")
    with open(d / "ratings.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["userId", "movieId", "rating", "timestamp"])
        w.writerows(make_rows())
    with open(d / "movies.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["movieId", "title", "genres"])
        for m in range(N_MOVIES):
            genre = "Action" if m in ACTION else "Romance"
            w.writerow([m + 1, f"{genre} Movie {m + 1} (2000)", genre])
    return d
