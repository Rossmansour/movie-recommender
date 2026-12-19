"""Download the MovieLens "latest small" dataset (100k ratings) into data/.

The dataset is published by GroupLens Research at the University of Minnesota.
Its license does not allow redistribution, so it is downloaded rather than
stored in this repo. See https://grouplens.org/datasets/movielens/
"""

from __future__ import annotations

import hashlib
import io
import ssl
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
FILES = ("ratings.csv", "movies.csv")


def main() -> int:
    if all((DATA_DIR / f).exists() for f in FILES):
        print(f"Data already in {DATA_DIR}")
        return 0
    print(f"Downloading {URL} ...")
    try:
        with urllib.request.urlopen(URL, timeout=60) as response:
            payload = response.read()
    except (urllib.error.URLError, ssl.SSLError) as exc:
        print(
            f"Download failed: {exc}\n\n"
            "Download it in your browser instead:\n"
            f"  1. Open {URL}\n"
            f"  2. Unzip it and copy ratings.csv and movies.csv into {DATA_DIR}/",
            file=sys.stderr,
        )
        return 1

    print(f"  {len(payload) / 1e6:.1f} MB, sha256 {hashlib.sha256(payload).hexdigest()[:16]}...")
    DATA_DIR.mkdir(exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        for name in FILES:
            (DATA_DIR / name).write_bytes(archive.read(f"ml-latest-small/{name}"))
    print(f"Saved {', '.join(FILES)} to {DATA_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
