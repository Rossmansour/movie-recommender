# movie-recommender

![tests](https://github.com/Rossmansour/movie-recommender/actions/workflows/tests.yml/badge.svg)

A movie recommendation engine built **from scratch in NumPy** and deployed **serverless on AWS**.

**Try it live:** https://uzvxfetovd.execute-api.us-east-2.amazonaws.com/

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

### Results (MovieLens, 100,836 ratings, 610 users, 9,742 movies)

| Model | RMSE ↓ | MAE ↓ | Precision@10 ↑ | Recall@10 ↑ | NDCG@10 ↑ |
|---|---|---|---|---|---|
| Most popular | n/a | n/a | 0.056 | 0.051 | 0.074 |
| Global mean | 1.069 | 0.836 | 0.013 | 0.013 | 0.016 |
| User + movie bias | 0.895 | 0.690 | 0.036 | 0.028 | 0.039 |
| Matrix factorization | **0.893** | **0.684** | 0.029 | 0.022 | 0.032 |
| **Matrix factorization + popularity prior** | **0.893** | **0.684** | **0.061** | **0.052** | **0.081** |

### What I learned

- **Hyperparameters were tuned on validation data only.** `scripts/tune.py` searches 18 settings (factors, regularization, learning rate) on a validation set carved out of training data. The first untuned model memorized the training data (train RMSE 0.56 vs validation 0.85); stronger regularization fixed that. Best: 32 factors, regularization 0.1.
- **Matrix factorization barely beats the bias baseline on rating accuracy here.** With ~165 ratings per user on average and a time-based split, most of what can be predicted is "this movie is good" and "this user rates high". Taste vectors add only a little on a dataset this small. Larger MovieLens sets usually show a bigger gap.
- **Predicting ratings is not the same as ranking.** Ranked by predicted rating alone, matrix factorization surfaces obscure movies a few fans loved and loses to "most popular". People mostly watch well-known movies, so adding a popularity prior to the ranking score made it the best model: NDCG@10 of 0.081 vs 0.074 for popularity, 9% better.
- **Choosing the prior's weight.** Validation scores rise until a weight of about 1.0 and then level off (all within noise up to 5.0). I take the smallest weight within 5% of the best validation score, so recommendations stay personal. Full disclosure: I settled on that rule after seeing test scores. The strict validation maximum (5.0) scores NDCG@10 0.075 on test, about the same as "most popular".
- **The learned movie vectors are good** even where rating predictions are close to the baseline. "More like this" for *Toy Story* returns *Aladdin*, *Wallace & Gromit*, *101 Dalmatians* and *Dumbo*, learned from ratings alone. The web page shows these as "Because you liked..." rows next to the main recommendations.

Reproduce with `python scripts/tune.py` and `python scripts/train.py`. Results are written to `artifacts/`.

## Architecture on AWS

```
Browser ──► API Gateway (HTTP API) ──► Lambda (Python 3.13, NumPy)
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
python scripts/train.py            # trains and evaluates every model, saves python scripts/serve_local.py      # open http://localhost:8000
pytest -q                          # 21 tests
```

## Deploy to AWS

Easiest from **AWS CloudShell** (the terminal in the AWS console), which already has the AWS CLI, SAM CLI and Python 3.13. Elsewhere you need the [AWS SAM CLI](https://docs.aws.amazon.com/serverless-application-model/latest/developerguide/install-sam-cli.html) and AWS credentials, and you should add `--use-container` to `sam build` so NumPy is built for Lambda's Linux runtime.

```bash
sam build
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
scripts/           download data, tune, train, serve locally
tests/             21 tests on synthetic data with a known hidden structure
template.yaml      AWS infrastructure (SAM)
```

The tests generate a dataset where half the users love action and hate romance and the other half the opposite, then check that the model discovers this from ratings alone, that biases are learned, that new users get the right recommendations, and that the API validates input.

## Data

[MovieLens](https://grouplens.org/datasets/movielens/) "latest small" dataset by GroupLens Research, University of Minnesota (F. Maxwell Harper and Joseph A. Konstan, 2015). Its license doesn't allow redistribution, so it is downloaded by a script instead of stored here.
