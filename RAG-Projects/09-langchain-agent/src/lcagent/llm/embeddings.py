"""Embeddings: a hashing stand-in by default, a real provider behind a flag.

`HashingEmbeddings` is a genuine `langchain_core.embeddings.Embeddings`
implementation, so Chroma, the ensemble retriever and everything downstream
treat it exactly like any other. It maps character n-grams into a fixed number
of buckets with a stable hash and L2-normalises the result.

It is not a semantic model and does not pretend to be: it matches on shared
substrings, so "retention" and "retained" land close together while "cost" and
"price" do not. That is precisely why the retriever is hybrid and reranked
rather than a single dense lookup — a pipeline whose quality rests on the
embedding model being good is a pipeline that has no answer when it is not.

What it buys: the test suite, the eval gate and the quickstart run with no key,
no network and no spend, and they return the same numbers on every machine.
`LCA_EMBEDDINGS__PROVIDER=openai` swaps in the real thing at one seam.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any

from langchain_core.embeddings import Embeddings

from lcagent.textutils import words


class HashingEmbeddings(Embeddings):
    """Deterministic, dependency-free, and stable across processes.

    Python's `hash()` is salted per process, so a vector store persisted in one
    run would be meaningless in the next. blake2b is used instead — the store
    on disk outlives the process that wrote it, which is the whole point of
    persisting it.
    """

    def __init__(self, dim: int = 384, ngram: int = 4) -> None:
        self.dim = dim
        self.ngram = ngram

    def _vector(self, text: str) -> list[float]:
        buckets = [0.0] * self.dim
        tokens = words(text)
        for token in tokens:
            self._add(buckets, f"w:{token}", 1.0)
            padded = f" {token} "
            for index in range(len(padded) - self.ngram + 1):
                self._add(buckets, f"g:{padded[index : index + self.ngram]}", 0.5)
        norm = math.sqrt(sum(value * value for value in buckets)) or 1.0
        return [value / norm for value in buckets]

    def _add(self, buckets: list[float], key: str, weight: float) -> None:
        digest = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
        index = int.from_bytes(digest[:4], "big") % self.dim
        # The sign comes from a different byte of the same digest, so colliding
        # features cancel as often as they reinforce. Without it, collisions
        # only ever add, and every long document drifts toward the same corner
        # of the space.
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        buckets[index] += sign * weight

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


def build_embeddings(settings: Any) -> Embeddings:
    """The one place that knows which embedding backend is in use."""
    if settings.embeddings.provider == "openai":
        try:
            from langchain_openai import OpenAIEmbeddings  # noqa: PLC0415
        except ImportError as exc:  # pragma: no cover - optional extra
            raise RuntimeError(
                "embeddings.provider=openai requires the 'openai' extra: pip install 'lcagent[openai]'"
            ) from exc
        key = settings.openai_api_key.get_secret_value() if settings.openai_api_key else None
        provider: Embeddings = OpenAIEmbeddings(model=settings.embeddings.model, api_key=key)
        return provider
    return HashingEmbeddings(dim=settings.embeddings.dim)
