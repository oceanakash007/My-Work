"""Deterministic offline embedder: signed feature hashing over word n-grams.

Why this exists at all: the quickstart, the test suite and CI must produce a
real graph with real retrieval and a real eval score without an API key. An
embedder that requires a network call makes all three impossible, and a
"random projection" placeholder makes them meaningless.

What it is: the hashing trick (Weinberger et al., 2009, "Feature Hashing for
Large Scale Multitask Learning"). Each feature is hashed to a bucket in
``dim`` dimensions and added with a sign derived from a second hash. The signed
sum is the key detail -- unsigned hashing makes every collision a systematic
positive bias, while signed hashing makes collisions zero-mean, so the
expected dot product between two vectors is an unbiased estimate of the true
sparse dot product.

What it is not: it has no semantics. "car" and "automobile" share no features
and are orthogonal. For a knowledge graph this matters less than it would for
pure vector RAG, because entity linking matches *names* and community matching
matches *summaries that reuse the corpus vocabulary* -- both lexical tasks.
But it is a real limitation and ARCHITECTURE.md states it plainly rather than
letting the eval numbers imply a semantic capability that is not there.

Features used, with deliberate weights:
  - stemmed unigrams (weight 1.0)
  - stemmed bigrams (weight 0.7) -- word order carries most of what
    distinguishes "Helion supplies Northwind" from "Northwind supplies Helion"
  - raw character 4-grams of the normalised text (weight 0.35) -- gives
    partial credit for morphology and for near-miss spellings of names, which
    is exactly where entity linking needs help
"""

from __future__ import annotations

import hashlib
import math
from itertools import pairwise

import numpy as np

from researchagent.embeddings.base import Vector, l2_normalise
from researchagent.textutils import char_ngrams, normalise_numbers, stems

_UNIGRAM_WEIGHT = 1.0
_BIGRAM_WEIGHT = 0.7
_CHARGRAM_WEIGHT = 0.35


def _bucket_and_sign(feature: str, dim: int) -> tuple[int, float]:
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    value = int.from_bytes(digest, "big")
    # Low bit for the sign, remaining bits for the bucket. Using the same hash
    # for both is fine here because the bit ranges are disjoint; using the
    # *same bits* for both would correlate sign with bucket and reintroduce the
    # bias that signing exists to remove.
    sign = 1.0 if (value & 1) else -1.0
    return (value >> 1) % dim, sign


class HashingEmbedder:
    """Signed feature hashing with sublinear term weighting."""

    def __init__(self, dim: int = 384) -> None:
        if dim < 32:
            raise ValueError("dim must be at least 32; below that collisions dominate")
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def fingerprint(self) -> str:
        return f"hashing-v2:{self._dim}"

    def _features(self, text: str) -> dict[str, float]:
        counts: dict[str, float] = {}
        tokens = stems(text)

        for token in tokens:
            counts[f"u:{token}"] = counts.get(f"u:{token}", 0.0) + _UNIGRAM_WEIGHT
        for left, right in pairwise(tokens):
            key = f"b:{left}_{right}"
            counts[key] = counts.get(key, 0.0) + _BIGRAM_WEIGHT
        for gram in char_ngrams(normalise_numbers(text.lower()), 4):
            key = f"c:{gram}"
            counts[key] = counts.get(key, 0.0) + _CHARGRAM_WEIGHT

        # Sublinear scaling. Raw counts let a repeated term dominate the
        # vector, which in this corpus means a company name mentioned eight
        # times in one article drowns out everything else the article says.
        return {feature: 1.0 + math.log(count) for feature, count in counts.items() if count > 0}

    def encode(self, texts: list[str]) -> Vector:
        out = np.zeros((len(texts), self._dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for feature, weight in self._features(text).items():
                bucket, sign = _bucket_and_sign(feature, self._dim)
                out[row, bucket] += sign * weight
        return l2_normalise(out)
