"""Embedding providers."""

from __future__ import annotations

from ragplatform.embeddings.base import EmbeddingProvider, normalise
from ragplatform.embeddings.hashing import HashingEmbeddingProvider
from ragplatform.settings import Settings

__all__ = ["EmbeddingProvider", "HashingEmbeddingProvider", "build_embedding_provider", "normalise"]


def build_embedding_provider(settings: Settings) -> EmbeddingProvider:
    cfg = settings.embedding
    if cfg.provider == "hashing":
        return HashingEmbeddingProvider(
            model=cfg.model, dimensions=cfg.dimensions, batch_size=cfg.batch_size
        )
    if cfg.provider == "openai":
        from ragplatform.embeddings.openai import OpenAIEmbeddingProvider  # noqa: PLC0415

        return OpenAIEmbeddingProvider(
            model=cfg.model,
            dimensions=cfg.dimensions,
            batch_size=cfg.batch_size,
            api_key=settings.openai_api_key.get_secret_value() if settings.openai_api_key else None,
            api_base=cfg.api_base,
            timeout_s=cfg.timeout_s,
        )
    raise ValueError(f"unknown embedding provider: {cfg.provider}")
