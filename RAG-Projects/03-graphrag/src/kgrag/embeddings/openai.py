"""OpenAI embedding adapter.

Wrapped in the same resilience machinery as every other external call. The
batching is not cosmetic: embedding entity descriptions one at a time turns a
40k-entity graph build into 40k round trips, which at 80 ms each is just under
an hour of pure latency.
"""

from __future__ import annotations

import numpy as np

from kgrag.embeddings.base import Vector, l2_normalise
from kgrag.resilience import (
    CircuitBreaker,
    PermanentError,
    RetryPolicy,
    TransientError,
    call_with_resilience,
)

_BATCH = 128


class OpenAIEmbedder:
    def __init__(
        self,
        api_key: str,
        model: str = "text-embedding-3-small",
        dim: int = 1536,
        policy: RetryPolicy | None = None,
        breaker: CircuitBreaker | None = None,
        timeout: float = 30.0,
    ) -> None:
        try:
            from openai import OpenAI  # noqa: PLC0415 - optional extra
        except ImportError as exc:  # pragma: no cover - optional extra
            raise RuntimeError(
                "the openai extra is not installed: pip install 'kgrag[openai]'"
            ) from exc
        self._client = OpenAI(api_key=api_key, timeout=timeout)
        self._model = model
        self._dim = dim
        self._policy = policy or RetryPolicy()
        self._breaker = breaker or CircuitBreaker("openai-embeddings")

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def fingerprint(self) -> str:
        return f"openai:{self._model}:{self._dim}"

    def _encode_batch(self, batch: list[str]) -> list[list[float]]:
        def call() -> list[list[float]]:
            try:
                response = self._client.embeddings.create(
                    model=self._model, input=batch, dimensions=self._dim
                )
            except Exception as exc:  # pragma: no cover - network path
                status = getattr(exc, "status_code", None)
                # 4xx other than 429 cannot be fixed by trying again; 429 and
                # 5xx can. Classifying here rather than retrying everything is
                # what keeps a bad API key from costing three attempts and
                # three multiples of the timeout on every single request.
                if isinstance(status, int) and 400 <= status < 500 and status != 429:
                    raise PermanentError(str(exc)) from exc
                raise TransientError(str(exc)) from exc
            return [item.embedding for item in response.data]

        return call_with_resilience(
            call, service="openai-embeddings", policy=self._policy, breaker=self._breaker
        )

    def encode(self, texts: list[str]) -> Vector:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        rows: list[list[float]] = []
        for start in range(0, len(texts), _BATCH):
            # The API rejects an empty string; a single space is the standard
            # stand-in and keeps row alignment with the input list, which the
            # callers depend on.
            batch = [t if t.strip() else " " for t in texts[start : start + _BATCH]]
            rows.extend(self._encode_batch(batch))
        return l2_normalise(np.asarray(rows, dtype=np.float32))
