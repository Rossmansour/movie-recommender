"""Rating prediction models, from simple baselines to matrix factorization.

Every model predicts a rating with predict(users, items) so they can be
compared on the same test set.
"""

from __future__ import annotations

import numpy as np

from .data import Ratings


class GlobalMean:
    """Predicts the average rating for everything. The floor to beat."""

    name = "Global mean"

    def fit(self, train: Ratings) -> "GlobalMean":
        self.mu = float(train.values.mean())
        return self

    def predict(self, users: np.ndarray, items: np.ndarray) -> np.ndarray:
        return np.full(len(users), self.mu, dtype=np.float32)


class BiasBaseline:
    """rating ~ mu + b_user + b_item.

    Captures "this user rates high" and "this movie is liked". Biases are
    regularized toward zero so a movie with two 5-star ratings is not treated
    as the best movie ever made. Fit with a few rounds of alternating
    closed-form updates.
    """

    name = "User + movie bias"

    def __init__(self, reg: float = 5.0, iterations: int = 10):
        self.reg = reg
        self.iterations = iterations

    def fit(self, train: Ratings) -> "BiasBaseline":
        self.mu = float(train.values.mean())
        self.bu = np.zeros(train.n_users, dtype=np.float32)
        self.bi = np.zeros(train.n_items, dtype=np.float32)
        u, i, r = train.users, train.items, train.values
        user_count = np.bincount(u, minlength=train.n_users)
        item_count = np.bincount(i, minlength=train.n_items)
        for _ in range(self.iterations):
            resid = r - self.mu - self.bu[u]
            self.bi = (np.bincount(i, resid, train.n_items) / (item_count + self.reg)).astype(np.float32)
            resid = r - self.mu - self.bi[i]
            self.bu = (np.bincount(u, resid, train.n_users) / (user_count + self.reg)).astype(np.float32)
        return self

    def predict(self, users: np.ndarray, items: np.ndarray) -> np.ndarray:
        return np.clip(self.mu + self.bu[users] + self.bi[items], 0.5, 5.0)


class MatrixFactorization:
    """Biased matrix factorization trained with stochastic gradient descent.

    rating ~ mu + b_user + b_item + p_user . q_item

    Each user and movie gets a vector of `factors` learned numbers. Movies that
    are liked by the same people end up with similar vectors, so the model
    learns taste dimensions (action vs. drama, mainstream vs. arthouse) from
    ratings alone, with no genre data. This is the "Funk SVD" approach from the
    Netflix Prize.
    """

    name = "Matrix factorization"

    def __init__(
        self,
        factors: int = 32,
        lr: float = 0.01,
        reg: float = 0.05,
        epochs: int = 60,
        patience: int = 4,
        seed: int = 0,
        verbose: bool = False,
    ):
        self.factors = factors
        self.lr = lr
        self.reg = reg
        self.epochs = epochs
        self.patience = patience
        self.seed = seed
        self.verbose = verbose
        self.history: list[dict] = []

    def fit(self, train: Ratings, valid: Ratings | None = None) -> "MatrixFactorization":
        rng = np.random.default_rng(self.seed)
        k = self.factors
        self.mu = float(train.values.mean())
        self.bu = np.zeros(train.n_users, dtype=np.float64)
        self.bi = np.zeros(train.n_items, dtype=np.float64)
        self.P = rng.normal(0, 0.1, (train.n_users, k))
        self.Q = rng.normal(0, 0.1, (train.n_items, k))

        users, items, values = train.users, train.items, train.values.astype(np.float64)
        best = (np.inf, None)
        bad_epochs = 0
        lr, reg = self.lr, self.reg

        for epoch in range(1, self.epochs + 1):
            order = rng.permutation(len(values))
            for idx in order:
                u, i = users[idx], items[idx]
                pu, qi = self.P[u], self.Q[i]
                err = values[idx] - (self.mu + self.bu[u] + self.bi[i] + pu @ qi)
                self.bu[u] += lr * (err - reg * self.bu[u])
                self.bi[i] += lr * (err - reg * self.bi[i])
                self.P[u] = pu + lr * (err * qi - reg * pu)
                self.Q[i] = qi + lr * (err * pu - reg * qi)

            record = {"epoch": epoch, "train_rmse": rmse(values, self.predict(users, items))}
            if valid is not None and len(valid):
                record["valid_rmse"] = rmse(valid.values, self.predict(valid.users, valid.items))
                # Early stopping: keep the best epoch, stop when it stops improving.
                if record["valid_rmse"] < best[0] - 1e-4:
                    best = (record["valid_rmse"], self._snapshot())
                    bad_epochs = 0
                else:
                    bad_epochs += 1
            self.history.append(record)
            if self.verbose:
                print("  " + "  ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in record.items()))
            if bad_epochs >= self.patience:
                break

        if best[1] is not None:
            self._restore(best[1])
        return self

    def _snapshot(self):
        return (self.bu.copy(), self.bi.copy(), self.P.copy(), self.Q.copy())

    def _restore(self, snap):
        self.bu, self.bi, self.P, self.Q = snap

    def predict(self, users: np.ndarray, items: np.ndarray) -> np.ndarray:
        raw = self.mu + self.bu[users] + self.bi[items] + np.einsum("ij,ij->i", self.P[users], self.Q[items])
        return np.clip(raw, 0.5, 5.0)


def rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(actual) - np.asarray(predicted)) ** 2)))


def mae(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(actual) - np.asarray(predicted))))
