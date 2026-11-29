"""Lexical tokenisation, shared by the extractive provider, the attribution
checker and the offline judge.

Identifiers keep their internal hyphens, underscores and dots, so contract
references like `MSA-2024-0117` and version strings survive as single
high-information tokens. Splitting them is how a lexical matcher loses exactly
the terms that matter most in an enterprise corpus.
"""

from __future__ import annotations

import re

_TOKEN = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")

# Kept short on purpose: over-aggressive stopword removal destroys phrase
# queries. These are the terms with near-zero discriminative power in English.
DEFAULT_STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "to",
        "was",
        "were",
        "will",
        "with",
    ]
)


# Numbers written with thousands separators are collapsed BEFORE tokenising.
# Without this, "9,000,000" tokenises to ["000", "000"] (the leading "9" is
# below the minimum token length and is dropped) while "250,000" tokenises to
# ["250", "000"] -- so the two share a token and an invented figure passes a
# term-overlap check. That is precisely the failure the attribution checker
# exists to catch, so the normalisation is load-bearing, not cosmetic.
_THOUSANDS = re.compile(r"\b\d{1,3}(?:,\d{3})+\b")


def normalise_numbers(text: str) -> str:
    return _THOUSANDS.sub(lambda m: m.group(0).replace(",", ""), text)


def tokenize(text: str, min_len: int = 2, stopwords: frozenset[str] | None = None) -> list[str]:
    """Lowercase word tokens, keeping internal hyphens/underscores/dots.

    Keeping them is deliberate: `mx-4471-b`, `snake_case_name` and `v1.2.3` are
    single high-information tokens, and splitting them is how a lexical
    retriever loses the very queries it is supposed to win.
    """
    stopwords = DEFAULT_STOPWORDS if stopwords is None else stopwords
    return [
        token
        for token in _TOKEN.findall(normalise_numbers(text.lower()))
        if len(token) >= min_len and token not in stopwords
    ]
