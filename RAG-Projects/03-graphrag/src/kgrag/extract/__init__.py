"""Extractor selection."""

from __future__ import annotations

from typing import Protocol

from kgrag.extract.patterns import PatternExtractor
from kgrag.models import Chunk, ExtractionResult
from kgrag.settings import Settings

__all__ = ["Extractor", "PatternExtractor", "build_extractor"]


class Extractor(Protocol):
    @property
    def name(self) -> str: ...

    def extract_corpus(self, chunks: list[Chunk]) -> list[ExtractionResult]: ...


def build_extractor(settings: Settings, model: object | None = None) -> Extractor:
    """Choose an extractor.

    ``auto`` picks the LLM extractor when a chat model is available and the
    pattern extractor otherwise. The important property is that it never
    silently produces an empty graph: a configuration asking for ``llm`` with
    no model raises rather than falling back, because a quietly downgraded
    extractor is the kind of thing that is discovered three weeks later by an
    operator wondering why recall dropped.
    """
    mode = settings.extraction.extractor
    if mode == "pattern" or (mode == "auto" and model is None):
        return PatternExtractor(min_confidence=settings.extraction.min_confidence)
    if model is None:
        raise RuntimeError("extraction.extractor=llm but no chat model is configured")

    from kgrag.extract.llm import LLMExtractor  # noqa: PLC0415 - avoid import cycle

    return LLMExtractor(
        model=model,  # type: ignore[arg-type]
        max_triples_per_chunk=settings.extraction.max_triples_per_chunk,
        min_confidence=settings.extraction.min_confidence,
        gleaning_rounds=settings.extraction.gleaning_rounds,
    )
