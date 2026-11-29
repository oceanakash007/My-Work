"""Configuration precedence, packaging, the synthetic corpus and the load test."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from docrag.bench.loadtest import Percentiles, run
from docrag.corpus.generator import (
    CHILDREN_PER_CONTRACT,
    CHILDREN_PER_POLICY,
    CHILDREN_PER_REPORT,
    SynthPlan,
    generate,
    plan_for_chunks,
)
from docrag.ingest.chunker import chunk_document
from docrag.ingest.loader import load_corpus
from docrag.service import DocRagService
from docrag.settings import REPO_ROOT, Settings, StoreSettings, _find_repo_root, build_settings
from docrag.store.qdrant_store import QdrantStore

# -- settings ----------------------------------------------------------------- #


def test_environment_overrides_yaml(monkeypatch: pytest.MonkeyPatch) -> None:
    """embedding_dim is set in base.yaml; the environment must still win.
    It did not, until the YAML became a settings *source* rather than init
    kwargs -- pydantic-settings ranks kwargs above the environment."""
    assert build_settings("test").embedding_dim == 256
    monkeypatch.setenv("RAG_EMBEDDING_DIM", "512")
    monkeypatch.setenv("RAG_STORE__BACKEND", "server")
    monkeypatch.setenv("RAG_RETRIEVAL__TOP_K", "5")
    s = build_settings("test")
    assert (s.embedding_dim, s.store.backend, s.retrieval.top_k) == (512, "server", 5)


def test_explicit_overrides_beat_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_EMBEDDING_DIM", "512")
    assert build_settings("test", embedding_dim=64).embedding_dim == 64


def test_env_layer_applies(settings: Settings) -> None:
    assert settings.env == "test" and settings.store.path == ":memory:"


def test_prod_refuses_development_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RAG_JWT_SECRET", raising=False)
    with pytest.raises(RuntimeError, match="development secrets"):
        build_settings("prod")


def test_prod_refuses_a_short_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_JWT_SECRET", "hunter2")
    monkeypatch.setenv("RAG_QDRANT_API_KEY", "k" * 40)
    with pytest.raises(RuntimeError, match="at least 32"):
        build_settings("prod")


def test_prod_accepts_proper_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_JWT_SECRET", "s" * 48)
    monkeypatch.setenv("RAG_QDRANT_API_KEY", "k" * 40)
    assert build_settings("prod").env == "prod"


def test_unknown_keys_in_sections_are_rejected() -> None:
    with pytest.raises(Exception, match="extra"):
        build_settings("test", retrieval={"top_kk": 3})


# -- packaging ---------------------------------------------------------------- #


def test_repo_root_is_found_by_marker_not_parent_count() -> None:
    assert (REPO_ROOT / "configs" / "base.yaml").is_file()
    assert "site-packages" not in str(REPO_ROOT)


def test_repo_root_can_be_overridden(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_REPO_ROOT", str(tmp_path))
    assert _find_repo_root() == tmp_path.resolve()


# -- synthetic corpus --------------------------------------------------------- #


def test_synthetic_corpus_is_deterministic_and_has_repeated_boilerplate(tmp_path: Path) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    generate(a, SynthPlan(contracts=6, policies=2, reports=2), seed=3)
    generate(b, SynthPlan(contracts=6, policies=2, reports=2), seed=3)
    assert [p.read_text() for p in sorted(a.iterdir())] == [p.read_text() for p in sorted(b.iterdir())]
    docs = load_corpus(a)
    assert len(docs) == 10
    liability = [
        d.text.split("## 12. Limitation of Liability")[1].split("EACH PARTY")[0]
        for d in docs
        if "## 12." in d.text
    ]
    assert len(set(liability)) == 1, "the liability boilerplate is byte-identical across contracts"
    fees = {d.text.split("monthly fee of")[1].split(" ")[1] for d in docs if "monthly fee of" in d.text}
    assert len(fees) > 1, "material terms vary"


def test_children_per_document_constants_are_measured(tmp_path: Path) -> None:
    generate(tmp_path, SynthPlan(contracts=3, policies=2, reports=2), seed=1)
    settings = build_settings("test")
    counts: dict[str, list[int]] = {}
    for d in load_corpus(tmp_path):
        _, kids = chunk_document(d.doc_id, d.text, settings.chunk)
        counts.setdefault(d.meta.doc_type.value, []).append(len(kids))
    assert min(counts["contract"]) >= CHILDREN_PER_CONTRACT
    assert min(counts["policy"]) >= CHILDREN_PER_POLICY
    assert min(counts["report"]) >= CHILDREN_PER_REPORT


def test_plan_for_chunks_meets_the_target() -> None:
    plan = plan_for_chunks(50_000)
    assert plan.estimated_children >= 50_000
    assert plan.contracts > plan.policies > 0


def test_synthetic_corpus_ingests_and_answers(tmp_path: Path, fresh_service) -> None:  # type: ignore[no-untyped-def]
    generate(tmp_path, SynthPlan(contracts=12, policies=2, reports=2), seed=5)
    svc: DocRagService = fresh_service()
    report = svc.ingest(load_corpus(tmp_path))
    assert report.summary.startswith("16 added")
    assert svc.pipeline.dedup.stats.largest_family == 12, "every contract's boilerplate is one family"
    answer = svc.answer("Which contracts allow termination for convenience?")
    assert answer.decomposition.decomposed and len(answer.cited_documents) >= 2


# -- load test ---------------------------------------------------------------- #


def test_percentiles() -> None:
    p = Percentiles.of([float(i) for i in range(1, 101)])
    assert (p.p50_ms, p.p95_ms, p.p99_ms, p.max_ms) == (50.0, 95.0, 99.0, 100.0)
    assert Percentiles.of([]).n == 0


def test_loadtest_runs_and_reports(service: DocRagService) -> None:
    report = run(service, requests_per_level=12, worker_levels=(1, 2), warmup=1)
    assert [r.workers for r in report.rows] == [1, 2]
    assert all(r.errors == 0 for r in report.rows)
    assert report.single_query["single_document"].n > 0
    assert "| workers |" in report.markdown_table()
    assert report.points == 158


def test_the_store_path_resolves_against_the_repo_root_not_the_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every configured path resolves against the repository root. The store's
    did not, so running `dr` from any other directory opened a different,
    empty store while still reading the repository's manifest: 13 documents,
    0 points, no error, every query empty."""
    from docrag.settings import REPO_ROOT
    from docrag.store.qdrant_store import QdrantStore

    monkeypatch.chdir(tmp_path)
    store = QdrantStore(StoreSettings(backend="local", path="var/probe-store"))
    del store  # the client creates the directory on construction
    assert (REPO_ROOT / "var" / "probe-store").exists()
    assert not (tmp_path / "var" / "probe-store").exists()
    shutil.rmtree(REPO_ROOT / "var" / "probe-store", ignore_errors=True)


def test_a_manifest_describing_an_empty_collection_is_reset(tmp_path: Path, settings: Settings) -> None:
    """Distinct from an orphaned manifest, where the collection is missing: here
    it exists and is empty, so the name check passes and every document would be
    reported 'unchanged' against a collection that stays empty for good."""
    from docrag.ingest.pipeline import Manifest
    from docrag.service import DocRagService

    manifest_path = tmp_path / "m.json"
    store = QdrantStore(StoreSettings(backend="local", path=":memory:", collection_alias="docrag"))
    store.create_collection("docrag_v1", settings.embedding_dim, "hashing-v2:256")
    store.point_alias("docrag_v1")
    Manifest(
        documents={
            "ghost": {"content_hash": "x", "title": "", "meta": {}, "parent_ids": [], "child_ids": []}
        },
        collection="docrag_v1",
    ).save(manifest_path)

    service = DocRagService.open(
        settings.model_copy(update={"manifest_path": str(manifest_path)}), store=store
    )
    assert service.manifest.documents == {}
