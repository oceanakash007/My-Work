"""Configuration layering and the production guard."""

from __future__ import annotations

from pathlib import Path

import pytest

from multirag.settings import REPO_ROOT, build_settings


def test_the_environment_file_layers_over_the_base_file() -> None:
    assert build_settings("test").ingest.cache_dir == "var/cache-test"
    assert build_settings("dev").ingest.cache_dir == "var/cache"


def test_an_environment_variable_outranks_the_yaml(monkeypatch: pytest.MonkeyPatch) -> None:
    """The YAML is the LOWEST-priority source. Passed as init kwargs it would
    outrank the environment and every key in base.yaml would become impossible
    to override."""
    monkeypatch.setenv("MM_RETRIEVAL__TOP_K", "3")
    assert build_settings("test").retrieval.top_k == 3


def test_the_requested_environment_outranks_the_environment_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MM_ENV", "test")
    assert build_settings("staging").env == "staging"


def test_production_refuses_to_start_with_development_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MM_JWT_SECRET", raising=False)
    with pytest.raises(RuntimeError, match="refusing to start in prod"):
        build_settings("prod")


def test_production_refuses_the_naive_parser(monkeypatch: pytest.MonkeyPatch) -> None:
    """Naive extraction scrambles every multi-column page and drops every
    figure. It is a development convenience, not a deployment option."""
    monkeypatch.setenv("MM_JWT_SECRET", "k" * 48)
    monkeypatch.setenv("MM_INGEST__PARSER", "linear")
    with pytest.raises(RuntimeError, match="scrambles"):
        build_settings("prod")


def test_production_starts_with_real_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MM_JWT_SECRET", "k" * 48)
    settings = build_settings("prod")
    assert settings.env == "prod"
    assert settings.ingest.parser == "layout"


def test_insecure_defaults_name_the_variable_and_never_the_value() -> None:
    problems = build_settings("test").insecure_defaults()
    assert any("MM_JWT_SECRET" in problem for problem in problems)
    assert not any("dev-only-insecure" in problem for problem in problems)


def test_paths_resolve_against_the_repository_root() -> None:
    settings = build_settings("test")
    assert settings.resolved_path("data/corpus") == REPO_ROOT / "data" / "corpus"
    assert settings.resolved_path("/tmp/x") == Path("/tmp/x")
