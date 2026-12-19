"""Load MovieLens ratings and split them for training and evaluation."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Ratings:
    """Ratings as parallel arrays of dense indices.

    user_ids and movie_ids map dense indices back to the original MovieLens ids.
    """

    users: np.ndarray  # int32 dense user index per rating
    items: np.ndarray  # int32 dense item index per rating
    values: np.ndarray  # float32 rating (0.5 to 5.0)
    timestamps: np.ndarray  # int64 unix time
    user_ids: np.ndarray  # dense user index -> MovieLens userId
    movie_ids: np.ndarray  # dense item index -> MovieLens movieId

    @property
    def n_users(self) -> int:
        return len(self.user_ids)

    @property
    def n_items(self) -> int:
        return len(self.movie_ids)

    def __len__(self) -> int:
        return len(self.values)

    def subset(self, mask: np.ndarray) -> "Ratings":
        """Same id mappings, only the selected ratings."""
        return Ratings(
            self.users[mask],
            self.items[mask],
            self.values[mask],
            self.timestamps[mask],
            self.user_ids,
            self.movie_ids,
        )


def load_ratings(path: str | Path) -> Ratings:
    """Read a MovieLens ratings.csv (userId,movieId,rating,timestamp)."""
    raw_users, raw_items, values, times = [], [], [], []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            raw_users.append(int(row["userId"]))
            raw_items.append(int(row["movieId"]))
            values.append(float(row["rating"]))
            times.append(int(row["timestamp"]))
    if not values:
        raise ValueError(f"No ratings found in {path}")
    user_ids, users = np.unique(np.array(raw_users), return_inverse=True)
    movie_ids, items = np.unique(np.array(raw_items), return_inverse=True)
    return Ratings(
        users.astype(np.int32),
        items.astype(np.int32),
        np.array(values, dtype=np.float32),
        np.array(times, dtype=np.int64),
        user_ids,
        movie_ids,
    )


def load_movies(path: str | Path) -> dict[int, dict]:
    """Read movies.csv into {movieId: {"title", "genres"}}."""
    movies = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            genres = [] if row["genres"] == "(no genres listed)" else row["genres"].split("|")
            movies[int(row["movieId"])] = {"title": row["title"], "genres": genres}
    return movies


def temporal_split(ratings: Ratings, test_fraction: float = 0.2, min_train: int = 5) -> tuple[Ratings, Ratings]:
    """Hold out each user's most recent ratings as the test set.

    Splitting by time per user mirrors the real task (predict what someone
    watches next) and avoids leaking future ratings into training. Users keep
    at least `min_train` ratings in training.
    """
    test_mask = np.zeros(len(ratings), dtype=bool)
    order = np.lexsort((ratings.timestamps, ratings.users))
    sorted_users = ratings.users[order]
    boundaries = np.flatnonzero(np.diff(sorted_users)) + 1
    for group in np.split(order, boundaries):
        n_test = int(len(group) * test_fraction)
        n_test = min(n_test, max(0, len(group) - min_train))
        if n_test:
            test_mask[group[-n_test:]] = True
    return ratings.subset(~test_mask), ratings.subset(test_mask)


def random_split(ratings: Ratings, fraction: float, seed: int = 0) -> tuple[Ratings, Ratings]:
    """Random split, used to carve a validation set out of training data."""
    rng = np.random.default_rng(seed)
    mask = rng.random(len(ratings)) < fraction
    return ratings.subset(~mask), ratings.subset(mask)
