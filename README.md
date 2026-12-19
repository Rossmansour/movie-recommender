# movie-recommender

![tests](https://github.com/Rossmansour/movie-recommender/actions/workflows/tests.yml/badge.svg)

A movie recommendation engine built **from scratch in NumPy** and deployed **serverless on AWS**.

Rate a few movies, and a matrix factorization model works out your taste and recommends what to watch next. No ML libraries and no AI APIs: the training algorithm, evaluation and serving math are written by hand.

## How it works

**1. Learn taste from ratings.** The model learns a short list of numbers (a *vector*) for every user and every movie, so that

```
predicted rating = average + user bias + movie bias + (user vector · movie vector)
```

matches the real ratings. Training uses stochastic gradient descent with regularization and early stopping. Nobody tells it about genres: movies liked by the same people simply end up with similar vectors, so it discovers taste dimensions on its own. This is the "Funk SVD" approach from the Netflix Prize.

**2. Recommend for brand-new visitors in milliseconds.** A visitor who just rated five movies isn't in the training data. Instead of retraining, the API *folds them in*: it solves a small ridge regression for their taste vector against the movie vectors the model already learned, then scores every movie. This takes milliseconds, which is what makes a live API possible.

**3. "More like this."** Similar movies are the ones whose vectors point the same way (cosine similarity).

## Evaluation

The data is split **by time for each user**: each person's most recent 20% of ratings are held out as the test set. This mirrors the real task (predict what someone watches next) and avoids training on the future.

Four models are compared on the same test set:

| Model | Idea |
|---|---|
| Most popular | Recommend the most-rated movies to everyone |
| Global mean | Predict the average rating for everything |
| User + movie bias | Some people rate high, some movies are loved |
| **Matrix factorization** | Learned taste vectors for users and movies |

The metrics are **RMSE/MAE** (how close predicted ratings are to real ones) and **Precision, Recall and NDCG at 10** (how many of the movies a user went on to like appear in their top 10).

Reproduce with `python scripts/train.py`. Results are written to `artifacts/results.md`.

## Architecture on AWS

```
Browser ──► API Gateway (HTTP API) ──► Lambda (Python 3.12, NumPy)
                                          │
                                          ├── S3        trained model file (loaded once per container)
                                          └── DynamoDB  session log (ratings + recommendations, auto-expires after 30 days)
```

- Everything is defined as code in [`template.yaml`](template.yaml) (AWS SAM): bucket, table, function, API, permissions.
- **Least privilege:** the function can only read the model bucket and write to the sessions table.
- The model bucket is private and encrypted. API throttling limits abuse.
- It runs within the AWS free tier at demo traffic.

## Run it locally

```bash
git clone https://github.com/Rossmansour/movie-recommender.git
cd movie-recommender
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

python scripts/download_data.py    # MovieLens, ~1 MB (or follow its instructions to download by hand)
python scripts/train.py            # trains and evaluates every model, saves artifacts/model.npz
python scripts/serve_local.py      # open http://localhost:8000
pytest -q                          # 21 tests
```

## Deploy to AWS

Requires the [AWS SAM CLI](https://docs.aws.amazon.com/serverless-application-model/latest/developerguide/install-sam-cli.html) and AWS credentials.

```bash
sam build --use-container          # builds NumPy for Lambda's Linux/ARM runtime
sam deploy --guided                # first time; later just `sam deploy`

# Upload the trained model to the bucket the stack created
aws s3 cp artifacts/model.npz s3://<ModelBucketName>/model.npz
```

Open the `SiteUrl` from the deploy output.

## Project layout

```
src/
  recommender/
    data.py        loading MovieLens, per-user temporal split
    models.py      global mean, bias baseline, matrix factorization (SGD)
    evaluate.py    RMSE, MAE, precision/recall/NDCG@10, popularity baseline
    recommend.py   fold-in for new users, similar movies, search
  app.py           Lambda handler (API routes)
  web/index.html   the web page
scripts/           download data, train, serve locally
tests/             21 tests on synthetic data with a known hidden structure
template.yaml      AWS infrastructure (SAM)
```

The tests generate a dataset where half the users love action and hate romance and the other half the opposite, then check that the model discovers this from ratings alone, that biases are learned, that new users get the right recommendations, and that the API validates input.

## Data

[MovieLens](https://grouplens.org/datasets/movielens/) "latest small" dataset by GroupLens Research, University of Minnesota (F. Maxwell Harper and Joseph A. Konstan, 2015). Its license doesn't allow redistribution, so it is downloaded by a script instead of stored here.
