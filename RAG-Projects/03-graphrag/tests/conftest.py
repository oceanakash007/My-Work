"""Shared fixtures.

The built graph is session-scoped because building it costs about 80 ms and
forty tests use it; rebuilding per test would add three seconds to every run
for no isolation benefit, since nothing here mutates the shared graph. Tests
that DO mutate build their own, and say so.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from kgrag.build import BuildResult, build_graph
from kgrag.embeddings import HashingEmbedder
from kgrag.graph.memory import MemoryGraphStore
from kgrag.models import Chunk
from kgrag.retrieval.vector import ChunkIndex
from kgrag.service import GraphRagService
from kgrag.settings import REPO_ROOT, Settings, build_settings

CORPUS = REPO_ROOT / "data" / "corpus"


@pytest.fixture(scope="session")
def settings() -> Settings:
    return build_settings("test")


@pytest.fixture(scope="session")
def built(settings: Settings) -> tuple[MemoryGraphStore, BuildResult]:
    return build_graph(settings)


@pytest.fixture(scope="session")
def store(built: tuple[MemoryGraphStore, BuildResult]) -> MemoryGraphStore:
    return built[0]


@pytest.fixture(scope="session")
def result(built: tuple[MemoryGraphStore, BuildResult]) -> BuildResult:
    return built[1]


@pytest.fixture(scope="session")
def embedder(settings: Settings) -> HashingEmbedder:
    return HashingEmbedder(settings.embedding_dim)


@pytest.fixture(scope="session")
def index(result: BuildResult, embedder: HashingEmbedder) -> ChunkIndex:
    built_index = ChunkIndex(embedder)
    built_index.add(result.chunks)
    return built_index


@pytest.fixture(scope="session")
def service(
    settings: Settings, store: MemoryGraphStore, index: ChunkIndex, embedder: HashingEmbedder
) -> GraphRagService:
    return GraphRagService(settings, store, index, embedder, model=None)


@pytest.fixture
def fresh_service(settings: Settings) -> Iterator[GraphRagService]:
    """A service with its own graph, for tests that mutate it."""
    service, _ = GraphRagService.build(settings)
    yield service


@pytest.fixture(scope="session")
def chunks_by_id(result: BuildResult) -> dict[str, Chunk]:
    return result.chunks_by_id


@pytest.fixture
def corpus_dir() -> Path:
    return CORPUS
