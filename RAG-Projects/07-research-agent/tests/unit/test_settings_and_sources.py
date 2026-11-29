"""Configuration layering, the production guard, and the source connectors."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from researchagent.library.loader import LibraryError, load_library, parse_entry
from researchagent.models import SourceKind, SourceRef
from researchagent.settings import REPO_ROOT, build_settings
from researchagent.sources import Bm25Index, SourceRegistry, build_connectors

# -- settings --------------------------------------------------------------------- #


def test_the_environment_file_layers_over_the_base_file() -> None:
    assert build_settings("test").search.per_host_delay_seconds == 0.0
    assert build_settings("dev").search.per_host_delay_seconds > 0.0


def test_an_environment_variable_outranks_the_yaml(monkeypatch: pytest.MonkeyPatch) -> None:
    """The YAML is the LOWEST-priority source. Passed as init kwargs it would
    outrank the environment, and every key in base.yaml would become
    impossible to override."""
    monkeypatch.setenv("RA_CRITIC__MIN_SOURCES", "9")
    assert build_settings("test").critic.min_sources == 9


def test_the_requested_environment_outranks_the_environment_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    """`build_settings("staging")` under a shell with RA_ENV=test loaded
    staging.yaml but reported env="test", so the production guard never fired
    and a deployment could start with the development JWT secret."""
    monkeypatch.setenv("RA_ENV", "test")
    assert build_settings("staging").env == "staging"


def test_production_refuses_to_start_with_development_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RA_JWT_SECRET", raising=False)
    with pytest.raises(RuntimeError, match="refusing to start in prod"):
        build_settings("prod")


def test_production_starts_with_a_real_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RA_JWT_SECRET", "k" * 48)
    settings = build_settings("prod")
    assert settings.env == "prod"
    assert settings.plan.require_approval, "a production run must be signed off before it spends the budget"


def test_insecure_defaults_name_the_variable_and_never_the_value() -> None:
    problems = build_settings("test").insecure_defaults()
    assert any("RA_JWT_SECRET" in problem for problem in problems)
    assert not any("dev-only-insecure" in problem for problem in problems)


def test_paths_resolve_against_the_repository_root_not_the_working_directory() -> None:
    settings = build_settings("test")
    assert settings.resolved_path("data/library") == REPO_ROOT / "data" / "library"
    assert settings.resolved_path("/tmp/x") == Path("/tmp/x")


# -- the library ------------------------------------------------------------------- #


def test_every_committed_source_parses() -> None:
    entries = load_library(REPO_ROOT / "data" / "library")
    assert len(entries) >= 15
    assert {e.kind for e in entries} >= {SourceKind.ACADEMIC, SourceKind.WEB, SourceKind.INTERNAL}


def test_a_source_without_frontmatter_is_a_loud_failure() -> None:
    with pytest.raises(LibraryError, match="frontmatter"):
        parse_entry("# Just a heading\n\nSome text.\n")


def test_a_source_with_an_unknown_kind_is_a_loud_failure() -> None:
    with pytest.raises(LibraryError, match="kind"):
        parse_entry("---\nid: x\nkind: newspaper\ntitle: t\n---\nbody text\n")


def test_a_missing_library_says_what_to_set() -> None:
    with pytest.raises(LibraryError, match="RA_REPO_ROOT"):
        load_library(Path("/nonexistent/library"))


def test_the_corpus_still_contains_the_evidence_the_eval_depends_on() -> None:
    """The golden set asserts a conflict, a corroboration and a gap. If the
    corpus loses them the eval passes vacuously, so the corpus is tested too."""
    bodies = {e.key: e.body for e in load_library(REPO_ROOT / "data" / "library")}
    assert "0.90 recall" in bodies["S-vendor-eval"]
    assert "0.70 chain completion" in bodies["S-practitioner-recall"]
    assert "150 human annotations" in bodies["S-ares"]
    assert "200 human annotations" in bodies["S-human-eval"]
    assert "no widely adopted metric captures the cost" in bodies["S-survey"]


# -- ranking and connectors --------------------------------------------------------- #


def test_bm25_ranks_the_matching_document_first() -> None:
    index = Bm25Index({"a": "retrieval recall production threshold", "b": "human annotation budget calibration"})
    assert index.rank("what recall threshold for production", 2)[0][0] == "a"


def test_bm25_ties_are_broken_deterministically() -> None:
    index = Bm25Index({"b": "recall recall", "a": "recall recall"})
    assert [key for key, _ in index.rank("recall", 2)] == ["a", "b"]


def test_search_returns_snippets_and_fetch_returns_the_document() -> None:
    settings = build_settings("test")
    connector = build_connectors(settings)[SourceKind.ACADEMIC]
    hit = connector.search("multi-hop retrieval chain completion", 1)[0]
    document = connector.fetch(hit.source)
    assert document is not None
    assert len(document.text) > len(hit.snippet) * 2, "fetch returned no more than the search snippet"


def test_each_source_kind_uses_a_different_connector() -> None:
    connectors = build_connectors(build_settings("test"))
    assert set(connectors) >= {SourceKind.ACADEMIC, SourceKind.WEB, SourceKind.INTERNAL}
    assert connectors[SourceKind.INTERNAL].name == "internal"


def test_internal_sources_never_get_a_public_url() -> None:
    connector = build_connectors(build_settings("test"))[SourceKind.INTERNAL]
    for hit in connector.search("evaluation policy", 3):
        assert hit.source.url.startswith("internal://")


def test_the_registry_gives_one_label_per_source() -> None:
    registry = SourceRegistry()
    first = registry.label(SourceRef(source_id="raw", key="S-x", kind=SourceKind.WEB, title="t"))
    again = registry.label(SourceRef(source_id="other", key="S-x", kind=SourceKind.WEB, title="t"))
    assert first.source_id == "S1"
    assert again.source_id == "S1", "the same source was given two citation labels"
    assert len(registry) == 1


def test_the_registry_numbers_in_discovery_order() -> None:
    registry = SourceRegistry()
    labels = [
        registry.label(SourceRef(source_id="x", key=f"k{i}", kind=SourceKind.WEB, title="t")).source_id
        for i in range(3)
    ]
    assert labels == ["S1", "S2", "S3"]


def test_the_repo_root_override_is_honoured() -> None:
    assert os.environ.get("RA_REPO_ROOT") is None or Path(os.environ["RA_REPO_ROOT"]).resolve() == REPO_ROOT
