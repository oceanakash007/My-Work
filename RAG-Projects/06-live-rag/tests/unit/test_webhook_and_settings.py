"""The webhook's trust boundary, and configuration.

A webhook is an unauthenticated write into the search index unless you make it
otherwise, and in a *live* system a forged write is worse than in a static one:
it arrives with a fresh timestamp, so freshness ranking promotes it above the
truth.
"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime, timedelta

import pytest

from liverag.ingest.sources.webhook import WebhookError, sign, to_document, verify
from liverag.models import SourceKind, now
from liverag.settings import MIN_SECRET_BYTES, build_settings

SECRET = "a" * 48


def timestamp(offset: float = 0.0) -> str:
    return f"{(now() + timedelta(seconds=offset)).timestamp():.0f}"


# -- signing -------------------------------------------------------------------- #


def test_a_correctly_signed_delivery_is_accepted() -> None:
    body = b'{"text":"something happened"}'
    ts = timestamp()
    verify(SECRET, ts, body, sign(SECRET, ts, body), 300)


def test_a_tampered_body_is_rejected() -> None:
    ts = timestamp()
    signature = sign(SECRET, ts, b'{"text":"something happened"}')
    with pytest.raises(WebhookError, match="signature"):
        verify(SECRET, ts, b'{"text":"something ELSE happened"}', signature, 300)


def test_a_signature_from_another_secret_is_rejected() -> None:
    body = b'{"text":"x"}'
    ts = timestamp()
    with pytest.raises(WebhookError, match="signature"):
        verify(SECRET, ts, body, sign("b" * 48, ts, body), 300)


def test_the_timestamp_is_inside_the_signed_material() -> None:
    """Signing only the body lets an attacker replay a valid body with a fresh
    timestamp header, which in this system re-asserts old content as new."""
    body = b'{"text":"x"}'
    assert sign(SECRET, "1000", body) != sign(SECRET, "2000", body)


def test_an_old_delivery_is_refused_even_with_a_valid_signature() -> None:
    body = b'{"text":"x"}'
    stale = timestamp(-3600)
    with pytest.raises(WebhookError, match="window"):
        verify(SECRET, stale, body, sign(SECRET, stale, body), max_skew_seconds=300)


def test_a_delivery_from_the_future_is_refused() -> None:
    body = b'{"text":"x"}'
    ahead = timestamp(3600)
    with pytest.raises(WebhookError, match="window"):
        verify(SECRET, ahead, body, sign(SECRET, ahead, body), max_skew_seconds=300)


def test_an_unsigned_delivery_is_refused_when_no_secret_is_configured() -> None:
    """Failing closed: with no secret, the endpoint refuses everything rather
    than accepting everything."""
    with pytest.raises(WebhookError, match="not configured"):
        verify("", timestamp(), b"{}", "whatever", 300)


@pytest.mark.parametrize("bad", ["", "not-a-number", "NaN"])
def test_a_malformed_timestamp_is_refused(bad: str) -> None:
    with pytest.raises(WebhookError):
        verify(SECRET, bad, b"{}", "v1=deadbeef", 300)


def test_signature_comparison_is_constant_time() -> None:
    """Asserted by inspection of the implementation rather than by timing —
    a timing assertion in CI is a flaky test. The point is that the module
    imports and uses `hmac.compare_digest`."""
    import inspect

    from liverag.ingest.sources import webhook

    assert "compare_digest" in inspect.getsource(webhook.verify)


# -- payload handling -------------------------------------------------------------- #


def test_a_delivery_without_an_id_is_content_addressed() -> None:
    """So a redelivery of the same item updates rather than duplicating."""
    first = to_document({"text": "The rollout resumed.", "title": "Resumed"})
    second = to_document({"text": "The rollout resumed.", "title": "Resumed"})
    assert first.doc_id == second.doc_id
    third = to_document({"text": "The rollout resumed.", "title": "Different headline"})
    assert third.doc_id != first.doc_id


def test_a_missing_published_at_defaults_to_now_not_to_epoch_zero() -> None:
    """Epoch zero would make every unlabelled event maximally stale and
    invisible."""
    document = to_document({"text": "An event with no timestamp."})
    assert (now() - document.published_at).total_seconds() < 5


def test_a_future_timestamp_is_clamped() -> None:
    """A publisher with a wrong clock — or a hostile one — would otherwise pin
    itself to the top of every ranking for as long as its claimed timestamp
    stays ahead."""
    far_future = (now() + timedelta(days=365)).isoformat()
    document = to_document({"text": "An event from next year.", "published_at": far_future})
    assert document.published_at <= now() + timedelta(minutes=3)


def test_ordinary_clock_skew_is_not_punished() -> None:
    slightly_ahead = (now() + timedelta(seconds=30)).isoformat()
    document = to_document({"text": "An event from a slightly fast clock.", "published_at": slightly_ahead})
    assert document.published_at > now()


def test_an_epoch_timestamp_is_accepted() -> None:
    document = to_document({"text": "x y z", "published_at": time.time() - 3600})
    assert (now() - document.published_at).total_seconds() == pytest.approx(3600, abs=30)


def test_an_unparseable_timestamp_is_an_error_not_a_silent_default() -> None:
    with pytest.raises(WebhookError, match="published_at"):
        to_document({"text": "x y z", "published_at": "last Tuesday"})


def test_an_empty_body_is_refused() -> None:
    with pytest.raises(WebhookError, match="no text"):
        to_document({"title": "A headline with no body"})


def test_the_kind_drives_which_half_life_applies() -> None:
    assert to_document({"text": "x y z", "kind": "events"}).kind is SourceKind.EVENTS
    assert to_document({"text": "x y z"}).kind is SourceKind.NEWS


def test_a_delivery_round_trips_through_json() -> None:
    document = to_document({"text": "The rollout resumed.", "entities": ["Helios"], "kind": "news"})
    from liverag.models import Document

    assert Document.model_validate(json.loads(json.dumps(document.dump()))).doc_id == document.doc_id


# -- settings --------------------------------------------------------------------- #


def test_an_environment_variable_beats_the_yaml(monkeypatch: pytest.MonkeyPatch) -> None:
    """Passing the YAML as init kwargs ranks it ABOVE the environment in
    pydantic-settings, so every key in base.yaml becomes impossible to
    override. The YAML is a custom lowest-priority source for this reason."""
    monkeypatch.setenv("LIVE_RETRIEVAL__TOP_K", "11")
    assert build_settings("dev").retrieval.top_k == 11


def test_a_half_life_can_be_retuned_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LIVE_FRESHNESS__HALF_LIFE_HOURS", '{"news": 1.0, "events": 0.5, "wiki": 48, "reference": 720}')
    assert build_settings("dev").freshness.half_life_hours["news"] == 1.0


def test_a_typo_in_a_config_key_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LIVE_RETRIEVAL__TOP_KK", "11")
    with pytest.raises(ValueError, match="top_kk"):
        build_settings("dev")


def test_an_explicit_env_argument_beats_the_ambient_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    """`build_settings("prod")` under a shell with LIVE_ENV=test used to load
    configs/prod.yaml and report env="test" — so the production guard never
    fired and a deployment could start with the development secret and an
    unsigned webhook. The explicit argument is the caller's decision."""
    monkeypatch.setenv("LIVE_ENV", "test")
    monkeypatch.setenv("LIVE_JWT_SECRET", SECRET)
    monkeypatch.setenv("LIVE_AUTH__WEBHOOK_SECRET", SECRET)
    assert build_settings("prod").env == "prod"
    assert build_settings("dev").env == "dev"
    # ...and with no argument, the variable is still the default.
    assert build_settings().env == "test"


def test_prod_refuses_the_development_jwt_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LIVE_JWT_SECRET", raising=False)
    monkeypatch.setenv("LIVE_AUTH__WEBHOOK_SECRET", SECRET)
    with pytest.raises(RuntimeError, match="development settings"):
        build_settings("prod")


def test_prod_refuses_an_unsigned_webhook(monkeypatch: pytest.MonkeyPatch) -> None:
    """An unsigned webhook in production is a write endpoint on the search
    index with no authentication at all."""
    monkeypatch.setenv("LIVE_JWT_SECRET", SECRET)
    monkeypatch.setenv("LIVE_AUTH__WEBHOOK_SECRET", "")
    with pytest.raises(RuntimeError, match="webhook_secret"):
        build_settings("prod")


def test_prod_refuses_an_in_memory_bus_or_store(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LIVE_JWT_SECRET", SECRET)
    monkeypatch.setenv("LIVE_AUTH__WEBHOOK_SECRET", SECRET)
    monkeypatch.setenv("LIVE_STORE__PROVIDER", "memory")
    with pytest.raises(RuntimeError, match="does not survive a restart"):
        build_settings("prod")


def test_prod_starts_with_real_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LIVE_JWT_SECRET", SECRET)
    monkeypatch.setenv("LIVE_AUTH__WEBHOOK_SECRET", SECRET)
    settings = build_settings("prod")
    assert settings.insecure_defaults() == []
    assert settings.bus.provider == "redis"
    assert settings.store.provider == "qdrant"


def test_a_short_secret_is_reported_by_length_never_by_value(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LIVE_JWT_SECRET", "hunter2")
    problems = build_settings("dev").insecure_defaults()
    assert problems
    assert all("hunter2" not in p for p in problems)
    assert any(str(MIN_SECRET_BYTES) in p for p in problems)


def test_relative_paths_resolve_against_the_repository_not_the_cwd(tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    settings = build_settings("dev")
    monkeypatch.chdir(tmp_path)
    assert settings.resolved_path(settings.seed_dir).is_dir()


def test_utc_is_used_throughout() -> None:
    """Mixing naive and aware datetimes in a system whose ranking is a function
    of time is a bug that appears twice a year."""
    document = to_document({"text": "x y z"})
    assert document.published_at.tzinfo is not None
    assert document.published_at.utcoffset() == datetime.now(UTC).utcoffset()
