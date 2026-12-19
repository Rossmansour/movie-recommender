"""Serve recommendations from a trained model.

New visitors are not in the training data, so instead of retraining we "fold
them in": given a few of their ratings, solve a small ridge regression for
their taste vector against the movie vectors the model already learned. This
takes milliseconds, which is what makes a live API possible.

This module only needs NumPy so it runs inside AWS Lambda.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np


class Recommender:
    def __init__(self, mu, item_bias, item_factors, movie_ids, rating_counts, titles, genres, reg=0.1,
                 popularity_weight=0.0):
        self.mu = float(mu)
        self.bi = np.asarray(item_bias, dtype=np.float32)
        self.Q = np.asarray(item_factors, dtype=np.float32)
        self.movie_ids = np.asarray(movie_ids, dtype=np.int64)
        self.counts = np.asarray(rating_counts, dtype=np.int32)
        self.titles = list(titles)
        self.genres = list(genres)
        self.reg = reg
        self.popularity_weight = float(popularity_weight)
        self.index = {int(m): i for i, m in enumerate(self.movie_ids)}
        norms = np.linalg.norm(self.Q, axis=1, keepdims=True)
        self.Q_unit = self.Q / np.maximum(norms, 1e-8)
        self._search_titles = [_normalize(t) for t in self.titles]

    # ---------- building, saving, loading ----------

    @classmethod
    def from_model(cls, model, train, movies: dict[int, dict], popularity_weight: float = 0.0) -> "Recommender":
        movie_ids = train.movie_ids
        info = [movies.get(int(m), {"title": f"Movie {m}", "genres": []}) for m in movie_ids]
        return cls(
            model.mu,
            model.bi,
            model.Q,
            movie_ids,
            np.bincount(train.items, minlength=train.n_items),
            [m["title"] for m in info],
            ["|".join(m["genres"]) for m in info],
            reg=model.reg * 2,
            popularity_weight=popularity_weight,
        )

    def save(self, path: str | Path) -> None:
        np.savez_compressed(
            path,
            mu=self.mu,
            item_bias=self.bi,
            item_factors=self.Q.astype(np.float16),  # half precision halves the file size
            movie_ids=self.movie_ids,
            rating_counts=self.counts,
            titles=np.array(self.titles),
            genres=np.array(self.genres),
            reg=self.reg,
            popularity_weight=self.popularity_weight,
        )

    @classmethod
    def load(cls, path_or_file) -> "Recommender":
        with np.load(path_or_file, allow_pickle=False) as z:
            return cls(
                z["mu"],
                z["item_bias"],
                z["item_factors"].astype(np.float32),
                z["movie_ids"],
                z["rating_counts"],
                z["titles"].tolist(),
                z["genres"].tolist(),
                reg=float(z["reg"]),
                popularity_weight=float(z["popularity_weight"]) if "popularity_weight" in z else 0.0,
            )

    # ---------- queries ----------

    def movie(self, idx: int) -> dict:
        return {
            "movieId": int(self.movie_ids[idx]),
            "title": self.titles[idx],
            "genres": self.genres[idx].split("|") if self.genres[idx] else [],
            "ratings": int(self.counts[idx]),
        }

    def search(self, query: str, limit: int = 10) -> list[dict]:
        """Find movies by title, most-rated first."""
        q = _normalize(query)
        if len(q) < 2:
            return []
        matches = [i for i, t in enumerate(self._search_titles) if q in t]
        matches.sort(key=lambda i: (not self._search_titles[i].startswith(q), -self.counts[i]))
        return [self.movie(i) for i in matches[:limit]]

    def popular(self, limit: int = 20) -> list[dict]:
        """Well-known movies for new visitors to rate."""
        order = np.argsort(-self.counts, kind="stable")[:limit]
        return [self.movie(int(i)) for i in order]

    def user_vector(self, rated_idx: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, float]:
        """Fold in a new user: ridge regression for [taste vector, user bias].

        min sum_j (r_j - mu - b_j - b_u - p . q_j)^2 + reg * (|p|^2 + b_u^2)
        """
        X = np.hstack([self.Q[rated_idx], np.ones((len(rated_idx), 1), dtype=np.float32)])
        y = values - self.mu - self.bi[rated_idx]
        A = X.T @ X + self.reg * len(rated_idx) * np.eye(X.shape[1], dtype=np.float32)
        solution = np.linalg.solve(A, X.T @ y)
        return solution[:-1], float(solution[-1])

    def recommend(self, ratings: dict[int, float], limit: int = 10, min_ratings: int = 20) -> list[dict]:
        """Recommend movies for someone who rated a few movies.

        ratings: {movieId: rating 0.5-5}. Unknown movie ids are ignored.
        min_ratings skips obscure movies whose vectors are mostly noise.
        """
        pairs = [(self.index[int(m)], float(r)) for m, r in ratings.items() if int(m) in self.index]
        if not pairs:
            raise ValueError("Rate at least one movie from the catalog")
        rated_idx = np.array([p[0] for p in pairs])
        values = np.clip(np.array([p[1] for p in pairs], dtype=np.float32), 0.5, 5.0)

        p, bu = self.user_vector(rated_idx, values)
        predicted = self.mu + bu + self.bi + self.Q @ p
        # Rank by predicted rating plus a small popularity prior (tuned on validation data).
        scores = predicted + self.popularity_weight * np.log1p(self.counts)
        scores[self.counts < min_ratings] = -np.inf
        scores[rated_idx] = -np.inf

        top = np.argsort(-scores, kind="stable")[:limit]
        return [
            {**self.movie(int(i)), "predicted": round(float(np.clip(predicted[i], 0.5, 5.0)), 2)}
            for i in top
            if np.isfinite(scores[i])
        ]

    def similar(self, movie_id: int, limit: int = 10, min_ratings: int = 20) -> list[dict]:
        """Movies whose learned vectors point the same way (cosine similarity)."""
        idx = self.index.get(int(movie_id))
        if idx is None:
            raise KeyError(movie_id)
        sims = self.Q_unit @ self.Q_unit[idx]
        sims[self.counts < min_ratings] = -np.inf
        sims[idx] = -np.inf
        top = np.argsort(-sims, kind="stable")[:limit]
        return [{**self.movie(int(i)), "similarity": round(float(sims[i]), 3)} for i in top if np.isfinite(sims[i])]


def _normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", "", text.lower()).strip()
