"""Configuration: layering, precedence, and refusing to start unsafely."""

from __future__ import annotations

import pytest

from agentrag.settings import MIN_SECRET_BYTES, build_settings


def test_environment_layers_over_base(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_JWT_SECRET", "s" * MIN_SECRET_BYTES)
    assert build_settings("prod").auth.require_auth is True
    assert build_settings("dev").auth.require_auth is False


def test_an_environment_variable_beats_the_yaml(monkeypatch: pytest.MonkeyPatch) -> None:
    """The precedence bug that cost a day on the previous system in this
    playbook: passing the YAML as init kwargs ranks it ABOVE the environment in
    pydantic-settings, so every key present in base.yaml becomes impossible to
    override. The YAML is a custom lowest-priority source for this reason, and
    this test is what stops someone "simplifying" it back."""
    monkeypatch.setenv("RAG_BUDGET__MAX_STEPS", "7")
    assert build_settings("dev").budget.max_steps == 7


def test_nested_environment_overrides_use_the_documented_delimiter(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_RETRIEVAL__TOP_K", "11")
    monkeypatch.setenv("RAG_REFLECTION__RELEVANCE_THRESHOLD", "0.42")
    settings = build_settings("dev")
    assert settings.retrieval.top_k == 11
    assert settings.reflection.relevance_threshold == 0.42


def test_an_unknown_key_in_a_config_section_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    """`extra="forbid"` on every section: a typo in a YAML key is otherwise
    silently ignored and the setting keeps its default for ever."""
    monkeypatch.setenv("RAG_BUDGET__MAX_STEP", "7")  # note the missing 's'
    with pytest.raises(ValueError, match="max_step"):
        build_settings("dev")


def test_prod_refuses_to_start_with_the_development_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RAG_JWT_SECRET", raising=False)
    with pytest.raises(RuntimeError, match="development secrets"):
        build_settings("prod")


def test_prod_refuses_a_short_hmac_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_JWT_SECRET", "x" * (MIN_SECRET_BYTES - 1))
    with pytest.raises(RuntimeError, match="at least"):
        build_settings("prod")


def test_prod_starts_with_a_real_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_JWT_SECRET", "s" * MIN_SECRET_BYTES)
    settings = build_settings("prod")
    assert settings.env == "prod"
    assert settings.insecure_defaults() == []
    # And the budget is tighter in prod than in dev, deliberately.
    assert settings.budget.max_seconds <= build_settings("dev").budget.max_seconds


def test_a_secret_is_never_rendered(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_JWT_SECRET", "hunter2-hunter2-hunter2-hunter2-hunter2")
    settings = build_settings("dev")
    assert "hunter2" not in repr(settings)
    assert "hunter2" not in str(settings.model_dump())


def test_warnings_name_the_variable_and_not_its_value(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_JWT_SECRET", "short")
    problems = build_settings("dev").insecure_defaults()
    assert problems and all("short" not in p for p in problems)


def test_a_configured_provider_without_its_key_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_TOOLS__WEB_PROVIDER", "tavily")
    monkeypatch.delenv("RAG_TAVILY_API_KEY", raising=False)
    assert any("TAVILY" in p for p in build_settings("dev").insecure_defaults())


def test_relative_paths_resolve_against_the_repository_not_the_cwd(tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """Found by running the installed CLI from another directory: the store
    path resolved against the cwd while every other path resolved against the
    repository, so the agent reported an empty corpus and no error."""
    settings = build_settings("dev")
    monkeypatch.chdir(tmp_path)
    assert settings.resolved_path(settings.corpus_dir).is_dir()
    assert settings.resolved_path(settings.tools.sql_path).is_file()
