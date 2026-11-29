"""Transparent readability measures: sentence splitting, syllables, Flesch-Kincaid, MATTR, broken-line change point."""
from __future__ import annotations

import re

import numpy as np

ABBR = ["Mr", "Mrs", "Ms", "Dr", "St", "Jr", "Sr", "Gen", "Hon", "Rev", "No", "vs", "etc", "U.S", "U.S.A", "i.e", "e.g"]
_WORD = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?")


def sentences(text: str, clauses: bool = False) -> list[str]:
    """Split on . ! ? followed by space and an upper-case letter or quote; optionally also on ; and :."""
    t = re.sub(r"\s+", " ", text)
    for a in ABBR:
        t = re.sub(r"\b" + re.escape(a) + r"\.", a.replace(".", "\x01") + "\x01", t)
    pat = r"(?<=[.!?])[\"'”’)]*\s+(?=[\"'“‘(]?[A-Z0-9])"
    if clauses:
        pat = r"(?<=[.!?;:])[\"'”’)]*\s+"
    out = [s.replace("\x01", ".").strip() for s in re.split(pat, t)]
    return [s for s in out if _WORD.search(s)]


def words(text: str) -> list[str]:
    return _WORD.findall(text)


def syllables(word: str) -> int:
    """Heuristic English syllable count (vowel groups, silent final e, -le endings); minimum 1."""
    w = word.lower().replace("’", "'")
    w = re.sub(r"'s?$", "", w)
    if len(w) <= 3:
        return 1
    w = re.sub(r"(?:[^laeiouy]es|ed|[^laeiouy]e)$", "", w)
    w = re.sub(r"^y", "", w)
    n = len(re.findall(r"[aeiouy]{1,2}", w))
    return max(1, n)


def flesch_kincaid(n_words: int, n_sents: int, n_syll: int) -> float:
    return 0.39 * n_words / n_sents + 11.8 * n_syll / n_words - 15.59


def mattr(tokens: list[str], window: int = 500) -> float:
    """Moving-average type-token ratio (Covington & McFall); plain TTR if text is shorter than window."""
    t = [x.lower() for x in tokens]
    if len(t) <= window:
        return len(set(t)) / len(t)
    from collections import Counter
    c = Counter(t[:window])
    vals = [len(c)]
    for i in range(window, len(t)):
        c[t[i]] += 1
        old = t[i - window]
        c[old] -= 1
        if c[old] == 0:
            del c[old]
        vals.append(len(c))
    return float(np.mean(vals) / window)


def broken_line(x: np.ndarray, y: np.ndarray, grid: np.ndarray):
    """Continuous piecewise-linear fit with one hinge; profile over grid.

    Returns dict with tau, slopes before/after, SSE profile, the linear-model SSE,
    and an approximate 95% profile-likelihood set for tau.
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    n = len(y)
    X0 = np.c_[np.ones(n), x]
    sse_lin = float(np.sum((y - X0 @ np.linalg.lstsq(X0, y, rcond=None)[0]) ** 2))
    prof, coefs = [], []
    for t in grid:
        X = np.c_[np.ones(n), x, np.maximum(x - t, 0)]
        b = np.linalg.lstsq(X, y, rcond=None)[0]
        prof.append(float(np.sum((y - X @ b) ** 2)))
        coefs.append(b)
    prof = np.array(prof)
    i = int(prof.argmin())
    b = coefs[i]
    lr = n * np.log(prof / prof[i])
    inside = grid[lr <= 3.84]
    return {"tau": float(grid[i]), "slope_before": float(b[1]), "slope_after": float(b[1] + b[2]),
            "sse": prof, "sse_lin": sse_lin, "sse_min": float(prof[i]),
            "tau_lo": float(inside.min()), "tau_hi": float(inside.max()), "coef": b}
