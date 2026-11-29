"""Loading Amazon Reviews 2023 interactions, cleaning them, and a synthetic sample."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = ["user_id", "item_id", "rating", "timestamp"]   # timestamp in milliseconds


def read_interactions(path: str | Path, chunksize: int = 2_000_000) -> pd.DataFrame:
    """Read (user, item, rating, timestamp) from either supported file type.

    * ``.csv`` / ``.csv.gz``  - the "rating_only" files: user_id, parent_asin, rating, timestamp
    * ``.jsonl`` / ``.jsonl.gz`` - raw reviews; only the four needed fields are kept

    ``parent_asin`` is used as the item id so colour and size variants of one
    product count as the same item. Files are read in chunks so the review
    text never has to fit in memory.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `make sample` for a synthetic sample, or download a "
            "category from https://amazon-reviews-2023.github.io/ (see README).")
    name = path.name.lower()
    parts = []
    if ".jsonl" in name:
        for chunk in pd.read_json(path, lines=True, chunksize=chunksize, convert_dates=False,
                                  dtype={"user_id": str, "parent_asin": str}):
            ts = "timestamp" if "timestamp" in chunk else "sort_timestamp"
            parts.append(chunk[["user_id", "parent_asin", "rating", ts]]
                         .rename(columns={"parent_asin": "item_id", ts: "timestamp"}))
    elif ".csv" in name:
        for chunk in pd.read_csv(path, chunksize=chunksize,
                                 usecols=["user_id", "parent_asin", "rating", "timestamp"],
                                 dtype={"user_id": str, "parent_asin": str, "rating": "float32",
                                        "timestamp": "int64"}):
            parts.append(chunk.rename(columns={"parent_asin": "item_id"}))
    else:
        raise ValueError("Expected a .csv, .csv.gz, .jsonl or .jsonl.gz file")
    df = pd.concat(parts, ignore_index=True)[COLUMNS]
    df["timestamp"] = df["timestamp"].astype("int64")
    if df["timestamp"].median() < 1e11:              # seconds -> milliseconds
        df["timestamp"] *= 1000
    return df


def prepare(df: pd.DataFrame, min_rating: float = 0.0, k_core: int = 5) -> pd.DataFrame:
    """Clean interactions into one row per (user, item), then apply a k-core.

    * drops rows with missing ids or ratings below ``min_rating``
    * keeps the earliest interaction of each (user, item) pair
    * repeatedly removes users and items with fewer than ``k_core`` interactions
      until none remain (removing one can push another below the limit)
    """
    df = df.dropna(subset=["user_id", "item_id", "timestamp"])
    df = df[df["rating"] >= min_rating]
    df = (df.sort_values("timestamp", kind="stable")
            .drop_duplicates(["user_id", "item_id"], keep="first"))
    while k_core > 1:
        users = df["user_id"].map(df["user_id"].value_counts())
        items = df["item_id"].map(df["item_id"].value_counts())
        keep = (users >= k_core) & (items >= k_core)
        if keep.all():
            break
        df = df[keep]
    return df.reset_index(drop=True)


def make_synthetic_reviews(n_users: int = 20_000, n_items: int = 3_000, seed: int = 42) -> pd.DataFrame:
    """Generate interactions in the "rating_only" layout.

    This exists ONLY to test that the code runs without the real file. Users
    buy mostly from one or two invented product clusters and items launch over
    time, so there is structure for the models to find, but ranking quality
    measured on it says nothing about real shoppers.
    """
    rng = np.random.default_rng(seed)
    n_clusters = 30
    start, end = 1_577_836_800_000, 1_640_995_200_000          # 2020-01-01 .. 2022-01-01, ms
    cluster = rng.integers(0, n_clusters, n_items)
    weight = 1.0 / np.arange(1, n_items + 1) ** 0.8            # long-tailed popularity
    rng.shuffle(weight)
    launch = np.full(n_items, start)
    late = rng.random(n_items) < 0.25
    launch[late] = rng.integers(start, end - (end - start) // 10, late.sum())
    by_cluster = [np.flatnonzero(cluster == c) for c in range(n_clusters)]

    users, items, stamps = [], [], []
    for u in range(n_users):
        n = 3 + rng.geometric(0.12)
        liked = rng.choice(n_clusters, size=rng.integers(1, 3), replace=False)
        t = np.sort(rng.integers(rng.integers(start, end - 1), end, n))
        for ts in t:
            pool = by_cluster[rng.choice(liked)] if rng.random() < 0.8 else np.arange(n_items)
            pool = pool[launch[pool] <= ts]
            if len(pool) == 0:
                continue
            w = weight[pool]
            users.append(u)
            items.append(int(rng.choice(pool, p=w / w.sum())))
            stamps.append(int(ts))
    return pd.DataFrame({
        "user_id": [f"U{u:07d}" for u in users],
        "parent_asin": [f"B{i:09d}" for i in items],
        "rating": rng.choice([1.0, 2.0, 3.0, 4.0, 5.0], size=len(users), p=[0.05, 0.05, 0.1, 0.2, 0.6]),
        "timestamp": stamps,
    })
