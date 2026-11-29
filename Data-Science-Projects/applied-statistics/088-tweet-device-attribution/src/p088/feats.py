"""Text clean-up and metadata features for tweet device attribution."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

URL = re.compile(r"https?://\S+")


def clean(text: str) -> str:
    """Remove URLs and HTML entities so text features cannot see links."""
    t = URL.sub(" ", text)
    t = t.replace("&amp;", "&")
    return re.sub(r"\s+", " ", t).strip()


def metadata(df: pd.DataFrame, tz: str = "America/New_York") -> pd.DataFrame:
    """Hour-of-day (local), weekday and surface features computed from raw text and timestamp."""
    t = pd.to_datetime(df["created_at"], utc=True).dt.tz_convert(tz)
    txt = df["text"].astype(str)
    out = pd.DataFrame(index=df.index)
    h = t.dt.hour + t.dt.minute / 60
    out["hour_sin"] = np.sin(2 * np.pi * h / 24)
    out["hour_cos"] = np.cos(2 * np.pi * h / 24)
    for b in range(0, 24, 3):
        out[f"h{b:02d}"] = ((t.dt.hour >= b) & (t.dt.hour < b + 3)).astype(int)
    out["weekend"] = (t.dt.weekday >= 5).astype(int)
    out["has_url"] = txt.str.contains(URL).astype(int)
    out["quote_start"] = txt.str.match(r'^\s*["“]').astype(int)
    out["at_start"] = txt.str.match(r"^\s*\.?@").astype(int)
    out["n_hashtag"] = txt.str.count(r"#\w+")
    out["n_mention"] = txt.str.count(r"@\w+")
    out["n_excl"] = txt.str.count("!")
    out["caps_word"] = txt.map(lambda s: int(bool(re.search(r"\b[A-Z]{4,}\b", URL.sub("", s)))))
    out["length"] = txt.map(lambda s: len(clean(s))) / 140
    return out


def auc_boot(y, s, B=1000, seed=0):
    """AUC with percentile bootstrap CI (resampling tweets)."""
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y)
    s = np.asarray(s)
    rng = np.random.default_rng(seed)
    est = roc_auc_score(y, s)
    bs = []
    n = len(y)
    for _ in range(B):
        i = rng.integers(0, n, n)
        if y[i].min() == y[i].max():
            continue
        bs.append(roc_auc_score(y[i], s[i]))
    return {"estimate": float(est), "ci_low": float(np.quantile(bs, 0.025)), "ci_high": float(np.quantile(bs, 0.975))}
