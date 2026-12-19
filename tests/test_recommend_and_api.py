import json

import numpy as np
import pytest

from recommender import MatrixFactorization, Recommender, load_movies, load_ratings


@pytest.fixture(scope="module")
def model_path(data_dir, tmp_path_factory):
    ratings = load_ratings(data_dir / "ratings.csv")
    mf = MatrixFactorization(factors=4, lr=0.02, reg=0.02, epochs=40, seed=0).fit(ratings)
    rec = Recommender.from_model(mf, ratings, load_movies(data_dir / "movies.csv"))
    path = tmp_path_factory.mktemp("model") / "model.npz"
    rec.save(path)
    return path


@pytest.fixture(scope="module")
def rec(model_path):
    return Recommender.load(model_path)


def genre_of(movie):
    return movie["genres"][0]


def test_new_user_who_likes_action_gets_action(rec):
    picks = rec.recommend({1: 5, 2: 5, 3: 4.5, 31: 1}, limit=10, min_ratings=1)
    assert len(picks) == 10
    assert all(genre_of(m) == "Action" for m in picks)
    assert not {1, 2, 3, 31} & {m["movieId"] for m in picks}  # never recommends what you rated
    assert all(0.5 <= m["predicted"] <= 5 for m in picks)


def test_new_user_who_likes_romance_gets_romance(rec):
    picks = rec.recommend({31: 5, 32: 5, 1: 1}, limit=5, min_ratings=1)
    assert all(genre_of(m) == "Romance" for m in picks)


def test_similar_movies_share_taste(rec):
    sims = rec.similar(5, limit=8, min_ratings=1)
    assert all(genre_of(m) == "Action" for m in sims)
    assert 5 not in {m["movieId"] for m in sims}


def test_unknown_movies_are_handled(rec):
    with pytest.raises(ValueError):
        rec.recommend({999999: 5})
    with pytest.raises(KeyError):
        rec.similar(999999)


def test_search_and_popular(rec):
    found = rec.search("action movie 1")
    assert found and found[0]["title"].startswith("Action Movie 1")
    assert rec.search("x") == []  # too short
    assert len(rec.popular(5)) == 5


def test_saved_model_is_small_and_round_trips(model_path, rec):
    again = Recommender.load(model_path)
    assert np.allclose(again.Q, rec.Q)
    assert again.titles == rec.titles


# ---------- Lambda handler ----------

@pytest.fixture
def handler(model_path, monkeypatch):
    import app

    monkeypatch.setenv("MODEL_PATH", str(model_path))
    monkeypatch.delenv("MODEL_BUCKET", raising=False)
    monkeypatch.delenv("TABLE_NAME", raising=False)
    monkeypatch.setattr(app, "_model", None)
    return app.handler


def call(handler, method, path, body=None, query=None):
    event = {"requestContext": {"http": {"method": method}}, "rawPath": path,
             "queryStringParameters": query, "body": json.dumps(body) if body is not None else None}
    res = handler(event)
    is_json = res["headers"]["Content-Type"] == "application/json"
    return res["statusCode"], json.loads(res["body"]) if is_json else res["body"]


def test_api_serves_page_and_popular(handler):
    status, page = call(handler, "GET", "/")
    assert status == 200 and "<title>Movie Recommender</title>" in page
    status, body = call(handler, "GET", "/api/popular")
    assert status == 200 and len(body["movies"]) > 0


def test_api_recommend(handler):
    status, body = call(handler, "POST", "/api/recommend", {"ratings": {"1": 5, "2": 5, "31": 1}})
    assert status == 200
    assert body["sessionId"]
    assert body["movies"]
    assert [b["movie"]["movieId"] for b in body["because"]] == [1, 2]  # only movies rated 4+
    assert all(b["similar"] for b in body["because"])


def test_api_search_and_similar(handler):
    status, body = call(handler, "GET", "/api/search", query={"q": "romance"})
    assert status == 200 and all("Romance" in m["title"] for m in body["movies"])
    assert call(handler, "GET", "/api/movies/5/similar")[0] == 200
    assert call(handler, "GET", "/api/movies/999999/similar")[0] == 404


@pytest.mark.parametrize(
    "body, message",
    [
        ({}, "ratings"),
        ({"ratings": {"1": 9}}, "between 0.5 and 5"),
        ({"ratings": {"abc": 4}}, "numbers"),
        ({"ratings": {str(i): 4 for i in range(101)}}, "At most 100"),
    ],
)
def test_api_rejects_bad_input(handler, body, message):
    status, res = call(handler, "POST", "/api/recommend", body)
    assert status == 400 and message in res["error"]


def test_api_unknown_route(handler):
    assert call(handler, "GET", "/api/nope")[0] == 404
