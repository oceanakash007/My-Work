"""Embedder construction from settings."""

from __future__ import annotations

from kgrag.embeddings.base import Embedder, Vector, cosine, l2_normalise
from kgrag.embeddings.hashing import HashingEmbedder
from kgrag.settings import Settings

__all__ = ["Embedder", "HashingEmbedder", "Vector", "build_embedder", "cosine", "l2_normalise"]


def build_embedder(settings: Settings) -> Embedder:
    if settings.embedding_provider == "openai":
        if settings.openai_api_key is None:
            raise RuntimeError("embedding_provider=openai but RAG_OPENAI_API_KEY is unset")
        from kgrag.embeddings.openai import OpenAIEmbedder  # noqa: PLC0415 - optional extra

        return OpenAIEmbedder(
            api_key=settings.openai_api_key.get_secret_value(),
            model=settings.embedding_model,
            dim=settings.embedding_dim,
        )
    return HashingEmbedder(dim=settings.embedding_dim)
