"""OpenAI and sentence-transformers embedding providers.

Both are wrapped in the same retry + circuit-breaker machinery as every other
external call in this repo. Neither is imported at module load time, so the
demo path never pays for a dependency it does not use.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ragscratch.embeddings.base import EmbeddingProvider
from ragscratch.logging_setup import get_logger
from ragscratch.resilience import (
    PermanentError,
    RetryPolicy,
    TransientError,
    call_with_resilience,
    get_breaker,
)

log = get_logger(__name__)

# Dimensions the OpenAI embedding models natively produce. text-embedding-3-*
# also support the `dimensions` parameter (Matryoshka truncation), so a smaller
# value is legal and we pass it through.
_OPENAI_NATIVE_DIMS = {
    "text-embedding-3-large": 3072,
    "text-embedding-3-small": 1536,
    "text-embedding-ada-002": 1536,
}

_RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}


class OpenAIEmbeddingProvider(EmbeddingProvider):
    name = "openai"

    def __init__(
        self,
        model: str = "text-embedding-3-large",
        dimensions: int = 1024,
        batch_size: int = 64,
        api_key: str | None = None,
        api_base: str = "https://api.openai.com/v1",
        timeout_s: float = 30.0,
        policy: RetryPolicy | None = None,
    ) -> None:
        super().__init__(model=model, dimensions=dimensions, batch_size=batch_size)
        if not api_key:
            raise PermanentError("RAG_OPENAI_API_KEY is required for the openai embedding provider")
        self.api_key = api_key
        self.api_base = api_base.rstrip("/")
        self.timeout_s = timeout_s
        self.policy = policy or RetryPolicy()
        self._breaker = get_breaker("openai-embeddings")
        self._client: Any = None

        native = _OPENAI_NATIVE_DIMS.get(model)
        if native and dimensions > native:
            raise PermanentError(
                f"{model} produces at most {native} dimensions; {dimensions} requested"
            )

    def _http(self) -> Any:
        if self._client is None:
            import httpx  # noqa: PLC0415

            self._client = httpx.Client(
                base_url=self.api_base,
                timeout=self.timeout_s,
                headers={"Authorization": f"Bearer {self.api_key}"},
            )
        return self._client

    def _embed_batch(self, texts: list[str]) -> np.ndarray:
        import httpx  # noqa: PLC0415

        payload: dict[str, Any] = {"model": self.model, "input": texts}
        if _OPENAI_NATIVE_DIMS.get(self.model, 0) != self.dimensions:
            payload["dimensions"] = self.dimensions

        def _once() -> np.ndarray:
            try:
                response = self._http().post("/embeddings", json=payload)
            except httpx.TimeoutException as exc:
                raise TransientError(f"openai embeddings timed out: {exc}") from exc
            except httpx.TransportError as exc:
                raise TransientError(f"openai embeddings transport error: {exc}") from exc

            if response.status_code in _RETRYABLE_STATUS:
                raise TransientError(f"openai embeddings HTTP {response.status_code}")
            if response.status_code >= 400:
                raise PermanentError(
                    f"openai embeddings HTTP {response.status_code}: {response.text[:300]}"
                )

            data = response.json()["data"]
            # The API does not guarantee ordering; it returns an index per item.
            ordered = sorted(data, key=lambda item: item["index"])
            return np.asarray([item["embedding"] for item in ordered], dtype=np.float32)

        return call_with_resilience(
            _once, service="openai-embeddings", policy=self.policy, breaker=self._breaker
        )


class SentenceTransformersProvider(EmbeddingProvider):
    """Local model. No network, no key -- but a model download on first use."""

    name = "sentence_transformers"

    def __init__(
        self,
        model: str = "sentence-transformers/all-MiniLM-L6-v2",
        dimensions: int | None = None,
        batch_size: int = 32,
        device: str | None = None,
    ) -> None:
        try:
            from sentence_transformers import SentenceTransformer  # noqa: PLC0415
        except ImportError as exc:
            raise PermanentError(
                "pip install '.[local]' to use the sentence_transformers provider"
            ) from exc

        self._model = SentenceTransformer(model, device=device)
        native = int(self._model.get_sentence_embedding_dimension())
        if dimensions and dimensions != native:
            log.warning(
                "embedding_dimension_override_ignored",
                requested=dimensions,
                native=native,
                model=model,
            )
        super().__init__(model=model, dimensions=native, batch_size=batch_size)

    def _embed_batch(self, texts: list[str]) -> np.ndarray:
        return np.asarray(
            self._model.encode(texts, batch_size=self.batch_size, show_progress_bar=False),
            dtype=np.float32,
        )
