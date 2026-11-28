"""Shared fixtures. Everything here runs offline and deterministically."""

from __future__ import annotations

import os
import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest

os.environ.setdefault("RAG_ENV", "test")

from ragscratch.models import SourceDocument, SourceKind
from ragscratch.resilience import reset_all_breakers
from ragscratch.service import RagService
from ragscratch.settings import REPO_ROOT, Settings, build_settings

DATA_DIR = REPO_ROOT / "data"


@pytest.fixture(autouse=True)
def _clean_breakers() -> Iterator[None]:
    reset_all_breakers()
    yield
    reset_all_breakers()


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    """Test settings with an index directory isolated per test."""
    return build_settings("test", index={"dir": str(tmp_path / "index")})


@pytest.fixture
def service(settings: Settings) -> Iterator[RagService]:
    svc = RagService(settings)
    try:
        yield svc
    finally:
        svc.close()


@pytest.fixture
def ingested_service(service: RagService) -> Iterator[RagService]:
    """A service with the full demo corpus indexed."""
    service.ingest_path(DATA_DIR)
    yield service


@pytest.fixture
def corpus_dir(tmp_path: Path) -> Path:
    """A private copy of the demo corpus, safe to mutate."""
    target = tmp_path / "corpus"
    shutil.copytree(DATA_DIR, target)
    return target


@pytest.fixture
def sample_doc() -> SourceDocument:
    text = (
        "# Title\n\n"
        "The quick brown fox jumps over the lazy dog. It was a warm afternoon.\n\n"
        "## Section two\n\n"
        "Retrieval augmented generation combines a retriever with a generator. "
        "The retriever finds passages. The generator writes an answer.\n\n"
        "## Section three\n\n"
        "Part number MX-4471-B has an accuracy of 1.2 percent.\n"
    )
    return SourceDocument(
        doc_id="sample.md", path="/tmp/sample.md", kind=SourceKind.MARKDOWN, text=text
    )
