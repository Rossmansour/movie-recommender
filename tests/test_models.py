import numpy as np
import pytest

from recommender import (
    Ratings,
    BiasBaseline,
    GlobalMean,
    MatrixFactorization,
    load_movies,
    load_ratings,
    random_split,
    temporal_split,
)
from recommender.evaluate import model_scorer, popularity_scorer, ranking_metrics, rating_metrics


@pytest.fixture(scope="module")
def ratings(data_dir):
    return load_ratings(data_dir / "ratings.csv")


def test_load_maps_ids_to_dense_indices(ratings, data_dir):
    assert ratings.n_users == 120
    assert ratings.n_items == 60
    assert ratings.users.max() == ratings.n_users - 1
    assert set(ratings.movie_ids.tolist()) == set(range(1, 61))
    movies = load_movies(data_dir / "movies.csv")
    assert movies[1]["genres"] == ["Action"]


def test_temporal_split_holds_out_each_users_latest_ratings(ratings):
    train, test = temporal_split(ratings, test_fraction=0.2)
    assert len(train) + len(test) == len(ratings)
    for u in range(ratings.n_users):
        tr = train.timestamps[train.users == u]
        te = test.timestamps[test.users == u]
        assert len(tr) >= 5
        if len(te):
            assert tr.max() <= te.min()  # no future ratings in training


def test_random_split_is_reproducible(ratings):
    a, _ = random_split(ratings, 0.1, seed=3)
    b, _ = random_split(ratings, 0.1, seed=3)
    assert np.array_equal(a.values, b.values)


def test_bias_baseline_learns_harsh_and_generous_raters():
    # 40 users rate 30 movies. Even users are harsh (-1), odd users generous (+1),
    # and movie quality rises with its id.
    rng = np.random.default_rng(0)
    users, items, values = [], [], []
    for u in range(40):
        for i in rng.choice(30, size=20, replace=False):
            users.append(u)
            items.append(i)
            values.append(3 + (1 if u % 2 else -1) + (i - 15) / 15 + rng.normal(0, 0.2))
    n = len(values)
    data = Ratings(np.array(users, np.int32), np.array(items, np.int32), np.array(values, np.float32),
                   np.arange(n), np.arange(40), np.arange(30))
    train, test = random_split(data, 0.2, seed=0)
    model = BiasBaseline(reg=1.0).fit(train)
    assert model.bu[1] - model.bu[0] > 1.5  # learned that user 1 rates higher than user 0
    assert model.bi[29] > model.bi[0]
    assert rating_metrics(model, test)["rmse"] < 0.5 * rating_metrics(GlobalMean().fit(train), test)["rmse"]


@pytest.fixture(scope="module")
def fitted(ratings):
    train, test = temporal_split(ratings)
    fit_set, valid = random_split(train, 0.1, seed=1)
    mf = MatrixFactorization(factors=4, lr=0.02, reg=0.02, epochs=80, seed=0).fit(fit_set, valid)
    return mf, train, test


def test_matrix_factorization_learns_hidden_tastes(fitted):
    mf, train, test = fitted
    bias = BiasBaseline().fit(train)
    mf_rmse = rating_metrics(mf, test)["rmse"]
    # Biases alone can't tell action fans from romance fans; MF can.
    assert mf_rmse < 0.75 * rating_metrics(bias, test)["rmse"]
    assert mf_rmse < 0.8


def test_early_stopping_keeps_history(fitted):
    mf = fitted[0]
    assert mf.history and "valid_rmse" in mf.history[0]
    assert len(mf.history) <= 80


def test_ranking_metrics_favor_the_model_over_popularity(fitted):
    mf, train, test = fitted
    model = ranking_metrics(model_scorer(mf), train, test, k=5)
    popular = ranking_metrics(popularity_scorer(train), train, test, k=5)
    assert model["precision@5"] > popular["precision@5"]
    assert 0 <= model["ndcg@5"] <= 1
    assert model["users_evaluated"] > 100
