"""Serving, materialisation, skew and the HTTP surface, against the real dataset.

These run the assembled system — the real registry, the real parquet sources, a
real SQLite store and the real app. A mocked version of any of them would be
testing the mock, and the properties under test here are precisely the ones that
live in the seams between the parts.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import jwt
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from fstore.api.app import create_app
from fstore.online.store import OnlineStoreUnavailableError
from fstore.service import FeatureStore
from fstore.settings import build_settings

pytestmark = pytest.mark.slow

MATERIALISED_AT = datetime(2026, 3, 15, 12, 0, tzinfo=UTC)


@pytest.fixture
def store(tmp_path: Path) -> FeatureStore:
    """A store with its own SQLite file, so tests cannot see each other's writes."""
    settings = build_settings("test")
    settings.online.sqlite_path = str(tmp_path / "online.sqlite")
    built = FeatureStore(settings)
    built.store.clear()
    built.materialise(as_of=MATERIALISED_AT)
    return built


@pytest.fixture
def client(store: FeatureStore) -> Iterator[TestClient]:
    with TestClient(create_app(store)) as test_client:
        yield test_client


def token(store: FeatureStore, scopes: str, subject: str = "a.caller") -> str:
    settings = store.settings
    claims: dict[str, Any] = {
        "sub": subject,
        "scope": scopes,
        "aud": settings.auth.jwt_audience,
        "iss": settings.auth.jwt_issuer,
        "exp": int(time.time()) + 300,
    }
    return str(jwt.encode(claims, settings.auth.jwt_secret, algorithm=settings.auth.jwt_algorithm))


def auth(store: FeatureStore, scopes: str = "features:read") -> dict[str, str]:
    return {"Authorization": f"Bearer {token(store, scopes)}"}


# -- 1. materialisation publishes what was knowable, and only that ------------------- #


def test_materialisation_publishes_the_latest_knowable_value(store: FeatureStore) -> None:
    """Three days of latency, respected.

    At midday on the 15th the newest risk row that has *arrived* describes the 12th.
    A materialisation that took the newest row by event_time would publish the
    15th's own score, and serving would then disagree with every training set.
    """
    served = store.serve("merchant", ["m03"], ["merchant_risk:risk_score"], as_of=MATERIALISED_AT)[0].values[
        "merchant_risk:risk_score"
    ]
    assert served.event_time == datetime(2026, 3, 12, tzinfo=UTC)


def test_a_key_with_nothing_knowable_is_not_published_as_a_null(store: FeatureStore) -> None:
    """Overwriting a good value with a null is indistinguishable from a new entity.

    m02's pipeline is forty days behind, so at this instant there is nothing to
    publish for it — and the row is skipped rather than written empty.
    """
    vector = store.serve("merchant", ["m02"], ["merchant_risk:risk_score"], as_of=MATERIALISED_AT)[0]
    assert vector.missing == ["merchant_risk:risk_score"]


def test_a_backfill_does_not_overwrite_a_newer_value(store: FeatureStore) -> None:
    """The guard that makes a late backfill safe.

    Re-materialising at an *earlier* instant carries an older created_time. Without
    the `created_time >= stored` condition it would undo the newer value and
    serving would silently regress by days.
    """
    before = store.serve("merchant", ["m03"], ["merchant_risk:risk_score"], as_of=MATERIALISED_AT)[0]
    report = store.materialise("merchant_risk", datetime(2026, 3, 9, 12, 0, tzinfo=UTC))[0]
    after = store.serve("merchant", ["m03"], ["merchant_risk:risk_score"], as_of=MATERIALISED_AT)[0]

    assert report["skipped_older"] > 0, "the backfill's rows should have been refused"
    assert after.values["merchant_risk:risk_score"].value == before.values["merchant_risk:risk_score"].value


def test_clearing_a_view_is_what_makes_an_earlier_instant_answerable(store: FeatureStore) -> None:
    """The escape hatch, and why it exists.

    Because a backfill cannot move a value backwards, asking "what would serving
    have held on the 9th" requires starting from an empty view. The evaluation
    harness relies on this; production never does.
    """
    store.store.clear_view("merchant_risk")
    store.materialise("merchant_risk", datetime(2026, 3, 9, 12, 0, tzinfo=UTC))
    served = store.serve("merchant", ["m03"], ["merchant_risk:risk_score"], as_of=MATERIALISED_AT)[0]
    assert served.values["merchant_risk:risk_score"].event_time == datetime(2026, 3, 6, tzinfo=UTC)


# -- 2. freshness --------------------------------------------------------------------- #


def test_freshness_is_per_view(store: FeatureStore) -> None:
    """One global window cannot serve two pipelines.

    The same 84-hour-old value is fresh for `merchant_risk` (four-day SLA, which is
    what its pipeline can achieve) and the profile view's four-day-old row is stale
    against its one-hour SLA. Under a single number one of the two is always wrong.
    """
    risk = store.serve("merchant", ["m03"], ["merchant_risk:risk_score"], as_of=MATERIALISED_AT)[0]
    assert risk.values["merchant_risk:risk_score"].freshness.value == "fresh"

    profile = store.serve(
        "customer",
        ["c001"],
        ["customer_profile:plan"],
        as_of=MATERIALISED_AT,
    )[0]
    assert profile.values["customer_profile:plan"].freshness.value == "stale"


def test_age_is_measured_from_the_event_not_the_write(store: FeatureStore) -> None:
    """Otherwise a pipeline rewriting the same number looks permanently healthy."""
    store.materialise("merchant_risk", MATERIALISED_AT)  # rewrite, same values
    served = store.serve("merchant", ["m03"], ["merchant_risk:risk_score"], as_of=MATERIALISED_AT)[0]
    age = served.values["merchant_risk:risk_score"].age_seconds
    assert age is not None
    assert age == pytest.approx(3.5 * 86400, abs=1), "a rewrite must not reset the age"


def test_stale_can_be_withheld_instead_of_flagged(store: FeatureStore) -> None:
    """`serve_stale: false` fails closed — and still says *stale*, not missing.

    A caller has to be able to tell "the pipeline is late" from "this entity is
    unknown", because only one of them is worth paging someone about.
    """
    store.settings.online.serve_stale = False
    served = store.serve("customer", ["c001"], ["customer_profile:plan"], as_of=MATERIALISED_AT)[0].values[
        "customer_profile:plan"
    ]
    assert served.value is None
    assert served.freshness.value == "stale"


# -- 3. degradation and the breaker --------------------------------------------------- #


def test_an_unavailable_online_store_falls_back_and_says_so(store: FeatureStore) -> None:
    """Slower, correct, and recorded.

    A response that does not say it came from the fallback is a response that
    quietly changes its own freshness characteristics mid-incident.
    """
    store.store.fail_next(99)
    vector = store.serve("merchant", ["m03"], ["merchant_risk:risk_score"], as_of=MATERIALISED_AT)[0]
    assert vector.degraded
    assert vector.source == "offline_fallback"
    assert "online store unavailable" in vector.degraded_reason
    # And the answer is the same one the online path would have given.
    assert vector.values["merchant_risk:risk_score"].event_time == datetime(2026, 3, 12, tzinfo=UTC)


def test_the_breaker_opens_and_then_recovers(store: FeatureStore) -> None:
    store.settings.serving.offline_fallback = False
    store.store.fail_next(99)
    for _ in range(store.settings.online.breaker_failures + 1):
        with pytest.raises(OnlineStoreUnavailableError):
            store.serve("merchant", ["m03"], ["merchant_risk:risk_score"], as_of=MATERIALISED_AT)
    assert store.store.breaker.open

    store.store.breaker.reset_seconds = 0.01
    time.sleep(0.02)
    store.store.fail_next(0)
    served = store.serve("merchant", ["m03"], ["merchant_risk:risk_score"], as_of=MATERIALISED_AT)[0]
    assert served.values["merchant_risk:risk_score"].value is not None
    assert not store.store.breaker.open


def test_fallback_can_be_refused(store: FeatureStore) -> None:
    """For a caller that would rather fail than serve at offline latency."""
    store.settings.serving.offline_fallback = False
    store.store.fail_next(99)
    with pytest.raises(OnlineStoreUnavailableError):
        store.serve("merchant", ["m03"], ["merchant_risk:risk_score"], as_of=MATERIALISED_AT)


# -- 4. PII scoping ------------------------------------------------------------------- #


def test_a_pii_feature_is_withheld_and_listed_rather_than_blanked(store: FeatureStore) -> None:
    """A zero looks like data. An absence with a reason does not."""
    without = store.serve("customer", ["c001"], ["customer_profile:*"], as_of=MATERIALISED_AT)[0]
    assert "customer_profile:home_region" not in without.values
    assert "withheld for scope" in without.degraded_reason
    assert "customer_profile:plan" in without.values, "only the PII-derived feature is withheld"

    with_scope = store.serve(
        "customer",
        ["c001"],
        ["customer_profile:*"],
        as_of=MATERIALISED_AT,
        scopes=frozenset({"features:pii"}),
    )[0]
    assert with_scope.values["customer_profile:home_region"].value == "EMEA"


# -- 5. skew -------------------------------------------------------------------------- #


def test_the_two_paths_agree_for_every_view(store: FeatureStore) -> None:
    for view in ("customer_profile", "customer_txn_7d", "merchant_risk"):
        report = store.skew(view, as_of=MATERIALISED_AT)
        assert report.checked > 0, f"{view} checked nothing"
        assert report.ok, f"{view}: {report.mismatches[:2]}"


def test_skew_notices_a_value_the_online_store_has_not_got(store: FeatureStore) -> None:
    """The check has to be able to fail, or it is decoration."""
    store.store.clear_view("merchant_risk")
    report = store.skew("merchant_risk", as_of=MATERIALISED_AT)
    assert not report.ok
    assert report.missing_online
    assert "materialisation that has not run" in report.missing_online[0]["detail"]


def test_skew_notices_a_wrong_published_value(store: FeatureStore) -> None:
    """A materialisation that published the wrong number, simulated directly."""
    store.store.write(
        "merchant_risk",
        "merchant_risk@tampered",
        [
            {
                "entity_key": "m03",
                "feature": "risk_score",
                "value": 0.999,
                "event_time": datetime(2026, 3, 13, tzinfo=UTC),
                "created_time": datetime(2026, 3, 16, 4, 0, tzinfo=UTC),
            }
        ],
        as_of=MATERIALISED_AT,
    )
    report = store.skew("merchant_risk", as_of=MATERIALISED_AT)
    assert not report.ok
    assert any(item["key"] == "m03" for item in report.mismatches)


# -- 6. the HTTP surface -------------------------------------------------------------- #


def test_features_endpoint_serves_with_freshness(client: TestClient, store: FeatureStore) -> None:
    response = client.post(
        "/features",
        json={
            "entity": "merchant",
            "keys": ["m01", "m03"],
            "features": ["merchant_risk:risk_score"],
            "as_of": MATERIALISED_AT.isoformat(),
        },
        headers=auth(store),
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert len(payload["vectors"]) == 2
    by_key = {vector["entity_key"]: vector for vector in payload["vectors"]}

    # m03's pipeline is on its usual three-day lag: 84 hours against a four-day SLA.
    fresh = by_key["m03"]["values"]["merchant_risk:risk_score"]
    assert fresh["freshness"] == "fresh"
    assert fresh["age_seconds"] > 0

    # m01's stalled after the 8th, so its newest knowable value is seven days old
    # and *correctly* reads stale. Both keys are in one request on purpose: the two
    # answers have to be able to differ within a single response.
    assert by_key["m01"]["values"]["merchant_risk:risk_score"]["freshness"] == "stale"
    assert by_key["m01"]["stale"] == ["merchant_risk:risk_score"]


def test_a_request_without_a_token_is_refused(client: TestClient) -> None:
    response = client.post(
        "/features",
        json={"entity": "merchant", "keys": ["m01"], "features": ["merchant_risk:risk_score"]},
    )
    assert response.status_code == 401


def test_a_token_with_no_expiry_is_refused(client: TestClient, store: FeatureStore) -> None:
    """`exp` is required, not merely verified when present."""
    settings = store.settings
    forged = jwt.encode(
        {
            "sub": "a.caller",
            "scope": "features:read",
            "aud": settings.auth.jwt_audience,
            "iss": settings.auth.jwt_issuer,
        },
        settings.auth.jwt_secret,
        algorithm=settings.auth.jwt_algorithm,
    )
    response = client.post(
        "/features",
        json={"entity": "merchant", "keys": ["m01"], "features": ["merchant_risk:risk_score"]},
        headers={"Authorization": f"Bearer {forged}"},
    )
    assert response.status_code == 401


def test_a_token_for_another_audience_is_refused(client: TestClient, store: FeatureStore) -> None:
    settings = store.settings
    forged = jwt.encode(
        {
            "sub": "a.caller",
            "scope": "features:read",
            "aud": "someone-else",
            "iss": settings.auth.jwt_issuer,
            "exp": int(time.time()) + 300,
        },
        settings.auth.jwt_secret,
        algorithm=settings.auth.jwt_algorithm,
    )
    response = client.post(
        "/features",
        json={"entity": "merchant", "keys": ["m01"], "features": ["merchant_risk:risk_score"]},
        headers={"Authorization": f"Bearer {forged}"},
    )
    assert response.status_code == 401


def test_an_unsigned_token_is_refused(client: TestClient, store: FeatureStore) -> None:
    """The algorithm comes from configuration; the token's own header is not trusted.

    A verifier that reads `alg` from the token accepts `none`, which is a complete
    bypass that looks like working code.
    """
    settings = store.settings
    forged = jwt.encode(
        {
            "sub": "a.caller",
            "scope": "features:read features:admin",
            "aud": settings.auth.jwt_audience,
            "iss": settings.auth.jwt_issuer,
            "exp": int(time.time()) + 300,
        },
        key="",
        algorithm="none",
    )
    response = client.post(
        "/features",
        json={"entity": "merchant", "keys": ["m01"], "features": ["merchant_risk:risk_score"]},
        headers={"Authorization": f"Bearer {forged}"},
    )
    assert response.status_code == 401


def test_the_skew_endpoint_needs_its_own_scope(client: TestClient, store: FeatureStore) -> None:
    """A skew report quotes values for many entities, including PII-derived ones."""
    assert client.post("/skew/merchant_risk", headers=auth(store, "features:read")).status_code == 403
    assert client.post("/skew/merchant_risk", headers=auth(store, "features:admin")).status_code == 200


def test_an_unknown_view_is_a_client_error_not_a_server_error(
    client: TestClient, store: FeatureStore
) -> None:
    """A 500 sends the wrong team to investigate."""
    response = client.post(
        "/features",
        json={"entity": "merchant", "keys": ["m01"], "features": ["no_such_view:some_feature"]},
        headers=auth(store),
    )
    assert response.status_code == 400
    assert "unknown feature view" in response.text


def test_a_view_for_another_entity_is_refused(client: TestClient, store: FeatureStore) -> None:
    response = client.post(
        "/features",
        json={"entity": "merchant", "keys": ["m01"], "features": ["customer_profile:plan"]},
        headers=auth(store),
    )
    assert response.status_code == 400
    assert "keyed by customer" in response.text


def test_health_is_unauthenticated_and_reports_freshness_per_view(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["online_reachable"] is True
    assert set(payload["views"]) == {"customer_profile", "customer_txn_7d", "merchant_risk"}
    for entry in payload["views"].values():
        assert entry["sla_seconds"] > 0


def test_metrics_are_exposed(client: TestClient) -> None:
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "fstore_features_served" in response.text


def test_the_request_size_limit_is_enforced(store: FeatureStore) -> None:
    """The limit exists so a runaway caller fails before an incident, not during one."""
    store.settings.serving.max_entities_per_request = 2
    with pytest.raises(ValueError, match="limit is 2"):
        store.serve("merchant", ["m01", "m02", "m03"], ["merchant_risk:risk_score"], as_of=MATERIALISED_AT)


def test_a_naive_as_of_is_refused(store: FeatureStore) -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        store.serve(
            "merchant",
            ["m01"],
            ["merchant_risk:risk_score"],
            as_of=datetime(2026, 3, 15, 12, 0),  # noqa: DTZ001 - the point of the test
        )


# -- 7. training sets ----------------------------------------------------------------- #


def test_a_training_set_records_the_versions_it_used(store: FeatureStore) -> None:
    """The question asked when a model misbehaves, and it cannot be answered later."""
    spine = pd.read_parquet(store.settings.data_root / "labels.parquet")
    _, metadata = store.training_set(spine, ["merchant_risk:risk_score", "customer_txn_7d:*"])
    assert metadata.feature_versions["merchant_risk"] == store.registry.view("merchant_risk").version
    assert metadata.spine_hash
    assert metadata.rows == len(spine)


def test_the_spine_hash_ignores_columns_that_are_not_the_question(store: FeatureStore) -> None:
    """A spine carrying a scratch column is the same set of questions."""
    spine = pd.read_parquet(store.settings.data_root / "labels.parquet")
    _, first = store.training_set(spine, ["merchant_risk:risk_score"])
    annotated = spine.copy()
    annotated["a_note"] = "added by someone"
    _, second = store.training_set(annotated, ["merchant_risk:risk_score"])
    assert first.spine_hash == second.spine_hash


def test_a_spine_without_an_as_of_column_is_refused(store: FeatureStore) -> None:
    """There is no default. `now` would leak everything, and it would look fine."""
    spine = pd.read_parquet(store.settings.data_root / "labels.parquet").drop(columns=["as_of"])
    with pytest.raises(ValueError, match=r"no .as_of. column|no default"):
        store.training_set(spine, ["merchant_risk:risk_score"])


def test_an_oversized_spine_is_refused(store: FeatureStore) -> None:
    store.settings.offline.max_spine_rows = 10
    spine = pd.read_parquet(store.settings.data_root / "labels.parquet")
    with pytest.raises(ValueError, match="max_spine_rows"):
        store.training_set(spine, ["merchant_risk:risk_score"])


def test_explain_agrees_with_the_join(store: FeatureStore) -> None:
    """The cross-check that replaced a second copy of the selection rule.

    `explain` lists candidates with verdicts *and* takes its value from the join.
    This asserts the two halves agree — which is what the duplicate implementation
    was silently failing to do, undetected by all thirty-three golden cases.
    """
    for key, at in (
        ("m01", "2026-03-17T03:00:00Z"),
        ("m01", "2026-03-17T12:00:00Z"),
        ("m03", "2026-03-15T12:00:00Z"),
    ):
        result = store.explain("merchant_risk:risk_score", key, at)
        eligible = [item for item in result["candidates"] if item["verdict"] == "eligible"]
        if result["value"] is None:
            assert not eligible or result["chosen"] is None
        else:
            assert result["chosen"] is not None
            assert result["chosen"]["value"] == result["value"]
            assert eligible, "a value was returned but no candidate was marked eligible"
            assert eligible[-1]["value"] == result["value"], (
                "the candidate listing and the join disagree, which is the bug this test exists for"
            )


def test_the_naive_join_is_labelled_as_not_point_in_time(store: FeatureStore) -> None:
    """So that a leaking training set cannot be mistaken for a correct one later."""
    spine = pd.read_parquet(store.settings.data_root / "labels.parquet")
    store.settings.offline.refuse_leakage = False
    _, metadata = store.training_set(spine, ["merchant_risk:risk_score"], naive=True)
    assert "NAIVE-JOIN-NOT-POINT-IN-TIME" in metadata.feature_versions["merchant_risk"]


def test_a_stale_prepared_source_is_not_reused_across_builders(store: FeatureStore) -> None:
    """The per-view cache is per builder, deliberately.

    A long-lived process holding a prepared frame would serve yesterday's source
    after tonight's refresh, and the training set it produced could not be
    reproduced from the files on disk.
    """
    first = store.builder.prepared(store.registry.view("merchant_risk"))
    second = FeatureStore(store.settings).builder.prepared(store.registry.view("merchant_risk"))
    assert first is not second


def test_online_stats_report_what_was_skipped(store: FeatureStore) -> None:
    stats = store.store.stats()
    assert stats["merchant_risk"]["keys"] == 11, "m02 has nothing knowable at this instant"
    assert "last_materialised" in stats["merchant_risk"]


def test_health_flags_a_view_outside_its_sla(store: FeatureStore) -> None:
    """`fsctl health` exits non-zero on this, so it has to be reachable."""
    report = store.health()
    # The dataset's instants are in the past relative to `now`, so every view is
    # outside its SLA -- which is the honest answer and the case worth asserting:
    # a health check that cannot report a breach is a health check that never does.
    assert any(entry["within_sla"] is False for entry in report["views"].values())


def test_stale_after_falls_back_to_the_global_setting(store: FeatureStore) -> None:
    view = store.registry.view("merchant_risk")
    store.registry.views["merchant_risk"] = view.model_copy(update={"freshness_sla": None})
    assert store.server.stale_after("merchant_risk") == store.settings.online.stale_after
    store.registry.views["merchant_risk"] = view
    assert store.server.stale_after("merchant_risk") == timedelta(days=4)
