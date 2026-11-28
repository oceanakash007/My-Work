"""Deterministic offline embedding provider (the zero-dependency default).

Why this exists
---------------
A "production-grade" repo that cannot be run without an API key is a repo
nobody runs. This provider makes `docker compose up` produce a working,
citing, evaluable system with no keys and no model download, which is what
makes the README's 10-minute quickstart honest.

What it actually is
-------------------
Signed feature hashing (the "hashing trick", Weinberger et al. 2009) over word
unigrams, word bigrams and character 4-grams, with sublinear term frequency
weighting, projected into `dimensions` and L2-normalised.

    h(f)  -> bucket index in [0, d)
    s(f)  -> sign in {-1, +1}, from an independent hash
    v[h(f)] += s(f) * (1 + log(tf(f)))

The signed hash is the important detail: collisions between two features land
in the same bucket, but with independent random signs their cross-terms cancel
in expectation, so the inner product between two hashed vectors is an unbiased
estimator of the inner product of the true (unhashed) sparse vectors.

Honest limits
-------------
This is a *lexical* embedding with a bit of morphological generalisation from
the character n-grams. It will match "termination clause" to "clause of
termination" and to "terminating"; it will NOT match "car" to "automobile".
That is fine for a demo corpus and for deterministic tests, and it is exactly
why the hybrid retriever in this repo does not rely on dense scores alone --
but for real semantic recall, switch to `openai` or `sentence_transformers`.
The `/health` endpoint and the startup banner both state which provider is
live so nobody ships this one to production by accident.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter

import numpy as np

from ragplatform.embeddings.base import EmbeddingProvider

_TOKEN = re.compile(r"[a-z0-9]+")

# A small, deliberate stopword list. Stopwords still contribute through the
# character n-grams, they just do not get a full unigram weight.
_STOP = frozenset(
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
        "this",
        "these",
        "those",
        "but",
        "not",
        "can",
        "could",
        "should",
        "would",
        "may",
        "might",
        "do",
        "does",
        "did",
        "been",
        "being",
    ]
)


def _tokenise(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def _hash_pair(feature: str, seed: int) -> tuple[int, float]:
    """Return (bucket_seed, sign) for a feature. Blake2b is fast and stable
    across processes and Python versions, unlike the builtin hash()."""
    digest = hashlib.blake2b(
        feature.encode("utf-8"), digest_size=8, salt=seed.to_bytes(8, "little")
    ).digest()
    value = int.from_bytes(digest, "little")
    sign = 1.0 if (value >> 63) & 1 else -1.0
    return value, sign


class HashingEmbeddingProvider(EmbeddingProvider):
    name = "hashing"

    def __init__(
        self,
        model: str = "local-hashing-v1",
        dimensions: int = 512,
        batch_size: int = 256,
        char_ngram: int = 4,
        seed: int = 1729,
    ) -> None:
        super().__init__(model=model, dimensions=dimensions, batch_size=batch_size)
        self.char_ngram = char_ngram
        self.seed = seed

    @property
    def fingerprint(self) -> str:
        return f"{self.name}:{self.model}:{self.dimensions}:ng{self.char_ngram}:s{self.seed}"

    def _features(self, text: str) -> Counter[str]:
        tokens = _tokenise(text)
        features: Counter[str] = Counter()

        for token in tokens:
            if token not in _STOP:
                features[f"w:{token}"] += 1
            # Character n-grams give partial credit for morphological variants
            # and typos. Padded so prefixes/suffixes are distinguishable.
            padded = f"^{token}$"
            n = self.char_ngram
            if len(padded) <= n:
                features[f"c:{padded}"] += 1
            else:
                for i in range(len(padded) - n + 1):
                    features[f"c:{padded[i : i + n]}"] += 1

        for a, b in zip(tokens, tokens[1:], strict=False):
            features[f"b:{a}_{b}"] += 1

        return features

    def _embed_batch(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dimensions), dtype=np.float32)
        for row, text in enumerate(texts):
            for feature, tf in self._features(text).items():
                value, sign = _hash_pair(feature, self.seed)
                bucket = value % self.dimensions
                # Sublinear tf: a term appearing 50 times is not 50x as
                # important as one appearing once.
                out[row, bucket] += sign * (1.0 + math.log(tf))
        return out

    def health(self) -> tuple[bool, str]:
        return True, "hashing: ok (offline deterministic provider — not for production recall)"
