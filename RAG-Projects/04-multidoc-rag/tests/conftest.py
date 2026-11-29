"""Shared fixtures.

The ingested service is session-scoped: ingesting the 13-document corpus into
an in-memory Qdrant costs about a third of a second and most tests read from
it without mutating. Tests that ingest, delete or migrate build their own
service from ``fresh_service`` and say so.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest

from docrag.ingest.loader import load_corpus
from docrag.models import Document
from docrag.service import DocRagService
from docrag.settings import Settings, build_settings


@pytest.fixture(scope="session")
def settings() -> Settings:
    return build_settings("test")


@pytest.fixture(scope="session")
def documents(settings: Settings) -> list[Document]:
    return load_corpus(settings.resolved_path(settings.corpus_dir))


@pytest.fixture(scope="session")
def service(settings: Settings, documents: list[Document]) -> DocRagService:
    svc = DocRagService.open(settings)
    svc.ingest(documents)
    return svc


@pytest.fixture
def fresh_service(settings: Settings, tmp_path) -> Callable[..., DocRagService]:  # type: ignore[no-untyped-def]
    """A factory for an isolated in-memory service with its own manifest path."""

    def make(**overrides: object) -> DocRagService:
        local = settings.model_copy(update={"manifest_path": str(tmp_path / "manifest.json"), **overrides})
        return DocRagService.open(local)

    return make
