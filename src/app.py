"""AWS Lambda handler for the recommender API (API Gateway HTTP API).

Routes
  GET  /                          the web page
  GET  /api/popular               well-known movies to rate
  GET  /api/search?q=matrix       find movies by title
  GET  /api/movies/{id}/similar   movies like this one
  POST /api/recommend             {"ratings": {"2571": 5, "1": 4}} -> recommendations

The model file lives in S3 and is loaded once per Lambda container, so only
the first request after a cold start pays for the download.
"""

from __future__ import annotations

import json
import os
import re
import time
import uuid
from decimal import Decimal
from pathlib import Path

from recommender.recommend import Recommender

HERE = Path(__file__).parent
MAX_RATINGS = 100

_model: Recommender | None = None
_table = None


def get_model() -> Recommender:
    global _model
    if _model is None:
        bucket = os.environ.get("MODEL_BUCKET")
        key = os.environ.get("MODEL_KEY", "model.npz")
        if bucket:
            import boto3  # available in the Lambda runtime

            local = Path("/tmp") / key.replace("/", "_")
            if not local.exists():
                boto3.client("s3").download_file(bucket, key, str(local))
            _model = Recommender.load(local)
        else:
            _model = Recommender.load(os.environ.get("MODEL_PATH", HERE.parent / "artifacts" / "model.npz"))
    return _model


def get_table():
    """DynamoDB table for logging sessions, or None when not configured."""
    global _table
    name = os.environ.get("TABLE_NAME")
    if name and _table is None:
        import boto3

        _table = boto3.resource("dynamodb").Table(name)
    return _table


def respond(status: int, body, content_type: str = "application/json") -> dict:
    return {
        "statusCode": status,
        "headers": {"Content-Type": content_type, "Cache-Control": "no-store"},
        "body": body if isinstance(body, str) else json.dumps(body),
    }


def log_session(session_id: str, ratings: dict, recs: list[dict]) -> None:
    table = get_table()
    if table is None:
        return
    try:
        table.put_item(
            Item={
                "sessionId": session_id,
                "createdAt": int(time.time()),
                "ratings": {str(k): Decimal(str(v)) for k, v in ratings.items()},
                "recommended": [r["movieId"] for r in recs],
                "expiresAt": int(time.time()) + 30 * 24 * 3600,  # DynamoDB TTL cleans up after 30 days
            }
        )
    except Exception as exc:  # logging must never break a recommendation
        print(f"session log failed: {exc}")


def parse_ratings(body: str | None) -> dict[int, float]:
    try:
        data = json.loads(body or "{}")
    except json.JSONDecodeError:
        raise ValueError("Body must be JSON")
    ratings = data.get("ratings") if isinstance(data, dict) else None
    if not isinstance(ratings, dict) or not ratings:
        raise ValueError('Send {"ratings": {"<movieId>": <0.5-5>}}')
    if len(ratings) > MAX_RATINGS:
        raise ValueError(f"At most {MAX_RATINGS} ratings")
    clean = {}
    for movie_id, value in ratings.items():
        try:
            movie_id, value = int(movie_id), float(value)
        except (TypeError, ValueError):
            raise ValueError("Movie ids must be numbers and ratings must be 0.5-5")
        if not 0.5 <= value <= 5:
            raise ValueError("Ratings must be between 0.5 and 5")
        clean[movie_id] = value
    return clean


def handler(event, context=None):
    method = event.get("requestContext", {}).get("http", {}).get("method", "GET")
    path = event.get("rawPath", "/")
    query = event.get("queryStringParameters") or {}

    try:
        if method == "GET" and path == "/":
            return respond(200, (HERE / "web" / "index.html").read_text(), "text/html; charset=utf-8")

        model = get_model()

        if method == "GET" and path == "/api/popular":
            return respond(200, {"movies": model.popular(int(query.get("limit", 24)))})

        if method == "GET" and path == "/api/search":
            return respond(200, {"movies": model.search(query.get("q", ""), limit=8)})

        match = re.fullmatch(r"/api/movies/(\d+)/similar", path)
        if method == "GET" and match:
            try:
                return respond(200, {"movies": model.similar(int(match.group(1)))})
            except KeyError:
                return respond(404, {"error": "Movie not found"})

        if method == "POST" and path == "/api/recommend":
            ratings = parse_ratings(event.get("body"))
            recs = model.recommend(ratings, limit=12)
            # "Because you liked X" rows for the visitor's favorite movies.
            favorites = sorted((m for m, r in ratings.items() if r >= 4 and m in model.index),
                               key=lambda m: -ratings[m])[:3]
            because = [{"movie": model.movie(model.index[m]), "similar": model.similar(m, limit=6)} for m in favorites]
            session_id = str(uuid.uuid4())
            log_session(session_id, ratings, recs)
            return respond(200, {"sessionId": session_id, "movies": recs, "because": because})

        return respond(404, {"error": "Not found"})
    except ValueError as exc:
        return respond(400, {"error": str(exc)})
    except Exception as exc:
        print(f"error: {exc!r}")
        return respond(500, {"error": "Something went wrong"})
