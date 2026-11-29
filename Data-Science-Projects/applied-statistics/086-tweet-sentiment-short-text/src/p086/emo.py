"""Emoticon detection and removal for tweets, and simple text normalisation."""
from __future__ import annotations

import re

import numpy as np

# Western emoticons with optional nose; repeated mouths (":)))", ":((") included.
POS = re.compile(r"(?:(?<![\d/])[:;=][-'^o]?(?:[)\]}]+|[DpP3]+(?!\w))|(?<![\w/])[8xX][-'^o]?[)\]}DpP]+(?!\w)|\([-'^o]?[:;=]|<3+|\^[_.-]?\^)")
NEG = re.compile(r"(?:(?<![\d/])[:;=][-'^o]?[(\[{/\\|]+(?![\w/])|[)\]][-'^o]?[:=](?!\d)|</3)")
_URL = re.compile(r"https?://\S+")
_USER = re.compile(r"@\w+")


def normalise(t: str) -> str:
    """Replace URLs and user mentions with placeholders; collapse whitespace."""
    t = _URL.sub(" URL ", t)
    t = _USER.sub(" USER ", t)
    return re.sub(r"\s+", " ", t).strip()


def has_pos(t: str) -> bool:
    return bool(POS.search(t))


def has_neg(t: str) -> bool:
    return bool(NEG.search(_URL.sub(" ", t)))


def strip(t: str) -> str:
    """Remove all positive and negative emoticons (URLs are protected from the negative pattern)."""
    urls = _URL.findall(t)
    t = _URL.sub(" \x00 ", t)
    t = NEG.sub(" ", POS.sub(" ", t))
    for u in urls:
        t = t.replace("\x00", u, 1)
    return re.sub(r"\s+", " ", t).strip()


def rule(texts) -> np.ndarray:
    """Emoticon rule: 1 if positive emoticon only, 0 if negative only, -1 (abstain) otherwise."""
    out = []
    for t in texts:
        p, n = has_pos(t), has_neg(t)
        out.append(1 if p and not n else 0 if n and not p else -1)
    return np.array(out)


def wilson(k: int, n: int, z: float = 1.96) -> dict:
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return {"estimate": p, "ci_low": c - h, "ci_high": c + h}
