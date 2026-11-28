"""The assembled gateway and its HTTP surface.

The properties tested here live in the seams between routing, shadowing and deciding,
which is exactly where a unit test of any one part cannot see them.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Iterator
from contextlib import suppress
from typing import Any

import jwt
import pytest
from fastapi.testclient import TestClient

from mgate.api.app import create_app
from mgate.gateway import Gateway, ShadowLeakError, shadows_disabled
from mgate.models import Deployment, Reason, Role, Variant, Verdict
from mgate.registry import Registry, RegistryError
from mgate.service import GatewayService
from mgate.settings import build_settings

pytestmark = pytest.mark.slow


@pytest.fixture
def service() -> GatewayService:
    return GatewayService(build_settings("test"))


@pytest.fixture
def client(service: GatewayService) -> Iterator[TestClient]:
    with TestClient(create_app(service)) as test_client:
        yield test_client


def token(service: GatewayService, scopes: str) -> str:
    settings = service.settings.auth
    return str(
        jwt.encode(
            {
                "sub": "a.caller",
                "scope": scopes,
                "aud": settings.jwt_audience,
                "iss": settings.jwt_issuer,
                "exp": int(time.time()) + 300,
            },
            settings.jwt_secret,
            algorithm=settings.jwt_algorithm,
        )
    )


def auth(service: GatewayService, scopes: str = "predict") -> dict[str, str]:
    return {"Authorization": f"Bearer {token(service, scopes)}"}


def features(index: int) -> dict[str, Any]:
    return {"amount": 100.0 + index * 13, "velocity_24h": index % 6, "is_new_device": index % 2}


# -- 1. shadow isolation --------------------------------------------------------------- #


def test_a_failing_shadow_never_fails_a_request(service: GatewayService) -> None:
    service.gateway.deploy(
        Deployment(
            variants=(
                Variant(reference="fraud:v1", role=Role.BASELINE, weight=1.0),
                Variant(reference="fraud:v3-flaky", role=Role.SHADOW, weight=0.0),
            )
        )
    )
    for index in range(50):
        result = service.predict(features(index), f"iso-{index}")
        assert result.reference == "fraud:v1"

    shadow_failures = [
        item for item in service.gateway.observations if item.role is Role.SHADOW and not item.ok
    ]
    assert shadow_failures, "the flaky shadow should have failed some requests"
    assert all(item.ok for item in service.gateway.observations if item.role is Role.BASELINE)


def test_a_slow_shadow_never_slows_a_request(service: GatewayService) -> None:
    """The subtlest of the three isolation properties, and the one that gets lost.

    Timed around the whole call, because the served model's own latency excludes the
    shadow by construction — which is how an `await shadow(...)` in the request path
    passes every other isolation check.
    """
    service.gateway.deploy(
        Deployment(
            variants=(
                Variant(reference="fraud:v1", role=Role.BASELINE, weight=1.0),
                Variant(reference="fraud:v3-slow", role=Role.SHADOW, weight=0.0),
            )
        )
    )
    worst = 0.0
    for index in range(20):
        started = time.perf_counter()
        service.predict(features(index), f"slow-{index}")
        worst = max(worst, (time.perf_counter() - started) * 1000)
    assert worst < 30.0, f"the caller waited {worst:.0f}ms for a 120ms shadow"


async def test_the_async_path_also_isolates_a_slow_shadow(service: GatewayService) -> None:
    service.gateway.deploy(
        Deployment(
            variants=(
                Variant(reference="fraud:v1", role=Role.BASELINE, weight=1.0),
                Variant(reference="fraud:v3-slow", role=Role.SHADOW, weight=0.0),
            )
        )
    )
    started = time.perf_counter()
    for index in range(10):
        await service.apredict(features(index), f"async-{index}")
    elapsed = (time.perf_counter() - started) * 1000
    assert elapsed < 200.0, f"ten requests took {elapsed:.0f}ms with a 120ms shadow each"
    await service.gateway.drain_shadows()
    assert any(item.role is Role.SHADOW for item in service.gateway.observations)


async def test_shadow_tasks_are_kept_so_they_are_not_collected(service: GatewayService) -> None:
    """A bare `create_task` with no reference can be collected mid-flight.

    The shadow then silently sees a fraction of the traffic it reports seeing, which is
    a measurement error nothing else would surface.
    """
    service.gateway.deploy(
        Deployment(
            variants=(
                Variant(reference="fraud:v1", role=Role.BASELINE, weight=1.0),
                Variant(reference="fraud:v2", role=Role.SHADOW, weight=0.0),
            )
        )
    )
    for index in range(20):
        await service.apredict(features(index), f"keep-{index}")
    await service.gateway.drain_shadows()
    shadow_observations = [item for item in service.gateway.observations if item.role is Role.SHADOW]
    assert len(shadow_observations) == 20


def test_a_weighted_shadow_is_refused() -> None:
    """A weighted shadow is a canary nobody declared."""
    with pytest.raises(ValueError, match="canary nobody declared"):
        Deployment(
            variants=(
                Variant(reference="fraud:v1", role=Role.BASELINE, weight=0.9),
                Variant(reference="fraud:v2", role=Role.SHADOW, weight=0.1),
            )
        )


def test_returning_a_shadow_is_refused_loudly(service: GatewayService) -> None:
    service.gateway.deploy(
        Deployment(
            variants=(
                Variant(reference="fraud:v1", role=Role.BASELINE, weight=1.0),
                Variant(reference="fraud:v2", role=Role.SHADOW, weight=0.0),
            )
        )
    )
    with pytest.raises(ShadowLeakError, match="about to be returned"):
        service.gateway.assert_no_shadow_leak("fraud:v2")


def test_shadows_can_be_turned_off_for_load_shedding(service: GatewayService) -> None:
    service.gateway.deploy(
        Deployment(
            variants=(
                Variant(reference="fraud:v1", role=Role.BASELINE, weight=1.0),
                Variant(reference="fraud:v3-slow", role=Role.SHADOW, weight=0.0),
            )
        )
    )
    with shadows_disabled(service.gateway):
        result = service.predict(features(1), "shed-1")
    assert result.shadows_dispatched == 0
    assert service.settings.shadow.enabled, "the context manager must restore the setting"


# -- 2. routing ------------------------------------------------------------------------ #


def test_assignment_is_reproducible_across_services(service: GatewayService) -> None:
    """`hash()` is salted per process, which breaks stickiness only in production."""
    other = GatewayService(service.settings, service.registry)
    service.deploy_canary("fraud:v2", 0.5)
    other.deploy_canary("fraud:v2", 0.5)
    for index in range(200):
        assert (
            service.explain_routing(f"r-{index}")["chosen"] == other.explain_routing(f"r-{index}")["chosen"]
        )


def test_sticky_assignment_keeps_one_entity_on_one_variant(service: GatewayService) -> None:
    service.settings.routing.assignment = "sticky"
    service.deploy_canary("fraud:v2", 0.5)
    for entity in ("e-1", "e-2", "e-3"):
        chosen = {
            service.explain_routing(f"request-{index}", {"entity_id": entity})["chosen"]
            for index in range(20)
        }
        assert len(chosen) == 1, f"{entity} was served by {chosen}"


def test_a_missing_sticky_key_falls_back_per_request_rather_than_to_one_variant(
    service: GatewayService,
) -> None:
    """`features.get(key, "")` would put every anonymous request in one cohort."""
    service.settings.routing.assignment = "sticky"
    service.deploy_canary("fraud:v2", 0.5)
    chosen = {service.explain_routing(f"anon-{index}", {})["chosen"] for index in range(50)}
    assert len(chosen) == 2, "anonymous traffic must still be split"


def test_the_salt_changes_the_assignment(service: GatewayService) -> None:
    """Without it, one unlucky cohort absorbs every canary a team ever runs."""
    service.deploy_canary("fraud:v2", 0.5)
    first = [service.explain_routing(f"k-{index}")["chosen"] for index in range(200)]
    service.settings.routing.salt = "another-experiment"
    second = [service.explain_routing(f"k-{index}")["chosen"] for index in range(200)]
    assert first != second


def test_weights_that_do_not_sum_to_one_are_refused_not_normalised() -> None:
    """Normalising means a typo in one weight silently changes every other share."""
    with pytest.raises(ValueError, match=r"must sum to 1\.0"):
        Deployment(
            variants=(
                Variant(reference="fraud:v1", role=Role.BASELINE, weight=0.7),
                Variant(reference="fraud:v2", role=Role.CANARY, weight=0.5),
            )
        )


# -- 3. decisions and rollback --------------------------------------------------------- #


def test_a_broken_canary_is_rolled_back_without_the_registry(service: GatewayService) -> None:
    service.gateway.deploy(
        Deployment(variants=(Variant(reference="fraud:v1", role=Role.BASELINE, weight=1.0),))
    )
    service.deploy_canary("fraud:v3-flaky", 0.5)
    for index in range(200):
        with suppress(Exception):  # a failing canary is the fixture
            service.predict(features(index), f"canary-{index}")
    service.evaluate()

    assert service.gateway.rollbacks, "the guardrail should have fired"
    record = service.gateway.rollbacks[-1]
    assert record.used_registry is False
    assert record.reason is Reason.GUARDRAIL_ERRORS
    assert service.gateway.deployment.baseline.reference == "fraud:v1"
    assert not service.gateway.deployment.canaries


def test_the_last_known_good_is_not_a_deployment_under_judgement(service: GatewayService) -> None:
    """Otherwise a rollback returns to the thing that was breaking."""
    good = Deployment(variants=(Variant(reference="fraud:v1", role=Role.BASELINE, weight=1.0),))
    service.gateway.deploy(good)
    service.deploy_canary("fraud:v2", 0.5)
    assert service.gateway.last_known_good.describe() == good.describe()

    # A second canary deployment while one is already under judgement must not promote
    # the in-flight deployment to "known good".
    service.deploy_canary("fraud:v2-retrain", 0.3)
    assert service.gateway.last_known_good.describe() == good.describe()


def test_promotion_drops_the_old_baseline_rather_than_demoting_it(service: GatewayService) -> None:
    """Demoting it would start a new comparison, and the gateway would oscillate."""
    service.deploy_canary("fraud:v2", 0.5)
    promoted = service.promote("fraud:v2")
    assert promoted.baseline.reference == "fraud:v2"
    assert promoted.baseline.weight == 1.0
    assert not promoted.canaries
    assert "fraud:v1" not in promoted.describe()


def test_promoting_something_that_is_not_a_canary_is_refused(service: GatewayService) -> None:
    with pytest.raises(RegistryError, match="not a canary"):
        service.promote("fraud:v2-retrain")


def test_evaluation_happens_on_a_cadence_not_every_request(service: GatewayService) -> None:
    """Each evaluation is a look, and looks are what the correction is for."""
    service.deploy_canary("fraud:v2", 0.5)
    for index in range(service.settings.decision.evaluate_every - 1):
        service.predict(features(index), f"cadence-{index}")
    assert not service.gateway.decisions
    service.predict(features(999), "cadence-last")
    assert len(service.gateway.decisions) == 1


def test_a_canary_with_no_traffic_is_reported_rather_than_ignored(service: GatewayService) -> None:
    """A canary at 50% that has served nothing is a routing bug, not a quiet success."""
    service.deploy_canary("fraud:v2", 0.5)
    decision = service.evaluate()
    assert decision is not None
    assert decision.verdict is Verdict.HOLD
    assert decision.reason is Reason.GUARDRAIL_NO_TRAFFIC


# -- 4. replay ------------------------------------------------------------------------- #


def test_replaying_the_serving_version_reproduces_it_exactly(service: GatewayService) -> None:
    for index in range(40):
        service.predict(features(index), f"replay-{index}")
    result = service.replay(service.gateway.deployment.baseline.reference)
    assert result.agreement == 1.0
    assert result.mean_absolute_difference == 0.0


def test_replay_catches_a_drifted_model_that_every_guardrail_passes(service: GatewayService) -> None:
    """The comparison has to be against the *same architecture*, or it measures nothing.

    fraud:v4-drifted is fraud:v2 with every score shifted by 0.25, so replaying it
    against traffic logged by fraud:v2 isolates the drift. Replaying it against traffic
    logged by the rules baseline would also disagree -- but it would disagree because a
    threshold rule and a logistic model are different models, which is not drift and
    would make this test pass for the wrong reason.
    """
    service.deploy_canary("fraud:v2", 0.5)
    service.promote("fraud:v2")
    for index in range(40):
        service.predict(features(index), f"drift-{index}")
    clean = service.replay("fraud:v2")
    assert clean.agreement == 1.0, "the logged traffic must be reproducible before drift means anything"

    result = service.replay("fraud:v4-drifted")
    assert result.agreement < 0.05
    assert 0.15 < result.mean_absolute_difference <= 0.25, (
        "the shift is 0.25, and clipping at 1.0 can only pull the mean down, never above it"
    )
    assert not result.errors, "the drifted model never errors, which is what makes it dangerous"


def test_replay_collects_errors_rather_than_stopping(service: GatewayService) -> None:
    for index in range(40):
        service.predict(features(index), f"errors-{index}")
    result = service.replay("fraud:v3-flaky")
    assert result.errors
    assert result.requests == 40, "a replay that aborts on request seven reports nothing useful"


# -- 5. the registry ------------------------------------------------------------------- #


def test_an_implementation_not_on_the_allow_list_is_refused() -> None:
    """A registry that imports what a version names is a remote shell."""
    with pytest.raises(RegistryError, match="not on the allow-list"):
        Registry.from_dict(
            {
                "models": [
                    {"name": "x", "version": "v1", "implementation": "os.system"},
                ],
                "deployment": {"variants": [{"reference": "x:v1", "role": "baseline", "weight": 1.0}]},
            }
        )


def test_a_deployment_naming_an_unregistered_version_is_refused() -> None:
    with pytest.raises(RegistryError, match="unregistered versions"):
        Registry.from_dict(
            {
                "models": [{"name": "x", "version": "v1", "implementation": "rules"}],
                "deployment": {"variants": [{"reference": "x:v2", "role": "baseline", "weight": 1.0}]},
            }
        )


def test_identical_parameters_produce_one_fingerprint(service: GatewayService) -> None:
    """Which is what makes an A/A test constructible on purpose."""
    assert service.registry.identical_to("fraud:v2") == ["fraud:v2-copy"]
    assert service.registry.identical_to("fraud:v2-retrain") == []


# -- 6. the HTTP surface --------------------------------------------------------------- #


def test_predict_returns_the_serving_variant(client: TestClient, service: GatewayService) -> None:
    response = client.post("/predict", json={"features": features(1)}, headers=auth(service))
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["served_by"] == "fraud:v1"
    assert payload["role"] == "baseline"


def test_a_caller_supplied_request_id_decides_the_assignment(
    client: TestClient, service: GatewayService
) -> None:
    """So a caller can reproduce which variant served a request from its own trace."""
    service.deploy_canary("fraud:v2", 0.5)
    first = client.post(
        "/predict", json={"features": features(1), "request_id": "trace-abc"}, headers=auth(service)
    ).json()
    second = client.post(
        "/predict", json={"features": features(2), "request_id": "trace-abc"}, headers=auth(service)
    ).json()
    assert first["served_by"] == second["served_by"]
    assert service.explain_routing("trace-abc")["chosen"] == first["served_by"]


def test_predicting_needs_a_different_scope_from_deploying(
    client: TestClient, service: GatewayService
) -> None:
    """Anything that can score a transaction should not be able to promote a model."""
    predict_only = auth(service, "predict")
    assert client.post("/predict", json={"features": features(1)}, headers=predict_only).status_code == 200
    assert (
        client.post(
            "/deploy/canary", json={"reference": "fraud:v2", "weight": 0.1}, headers=predict_only
        ).status_code
        == 403
    )
    assert (
        client.post(
            "/deploy/canary",
            json={"reference": "fraud:v2", "weight": 0.1},
            headers=auth(service, "deploy"),
        ).status_code
        == 200
    )


def test_replay_needs_the_admin_scope(client: TestClient, service: GatewayService) -> None:
    """A replay report quotes the features of logged production requests."""
    assert (
        client.post("/replay", json={"reference": "fraud:v2"}, headers=auth(service, "deploy")).status_code
        == 403
    )
    assert (
        client.post("/replay", json={"reference": "fraud:v2"}, headers=auth(service, "admin")).status_code
        == 200
    )


def test_a_canary_at_full_weight_is_refused(client: TestClient, service: GatewayService) -> None:
    """A canary at 100% is a deployment; conflating them lets a typo promote instantly."""
    response = client.post(
        "/deploy/canary", json={"reference": "fraud:v2", "weight": 1.0}, headers=auth(service, "deploy")
    )
    assert response.status_code == 422


def test_an_unknown_version_is_a_client_error(client: TestClient, service: GatewayService) -> None:
    response = client.post(
        "/deploy/canary", json={"reference": "fraud:v9", "weight": 0.1}, headers=auth(service, "deploy")
    )
    assert response.status_code == 400
    assert "unknown model version" in response.text


def test_a_failing_serving_model_is_a_bad_gateway_not_a_server_error(
    client: TestClient, service: GatewayService
) -> None:
    """The gateway is working and the model it routed to is not."""
    service.gateway.deploy(
        Deployment(variants=(Variant(reference="fraud:v3-flaky", role=Role.BASELINE, weight=1.0),))
    )
    codes = {
        client.post(
            "/predict",
            json={"features": features(index), "request_id": f"fail-{index}"},
            headers=auth(service),
        ).status_code
        for index in range(30)
    }
    assert 502 in codes, codes


def test_a_token_with_no_expiry_is_refused(client: TestClient, service: GatewayService) -> None:
    settings = service.settings.auth
    forged = jwt.encode(
        {"sub": "x", "scope": "predict", "aud": settings.jwt_audience, "iss": settings.jwt_issuer},
        settings.jwt_secret,
        algorithm=settings.jwt_algorithm,
    )
    response = client.post(
        "/predict", json={"features": features(1)}, headers={"Authorization": f"Bearer {forged}"}
    )
    assert response.status_code == 401


def test_an_unsigned_token_is_refused(client: TestClient, service: GatewayService) -> None:
    """The algorithm comes from configuration; a token's own header is not trusted."""
    settings = service.settings.auth
    forged = jwt.encode(
        {
            "sub": "x",
            "scope": "predict deploy admin",
            "aud": settings.jwt_audience,
            "iss": settings.jwt_issuer,
            "exp": int(time.time()) + 300,
        },
        key="",
        algorithm="none",
    )
    response = client.post(
        "/predict", json={"features": features(1)}, headers={"Authorization": f"Bearer {forged}"}
    )
    assert response.status_code == 401


def test_health_is_unauthenticated_and_carries_no_predictions(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert "deployment" in payload
    assert "score" not in response.text


def test_metrics_are_exposed(client: TestClient) -> None:
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "mgate_requests" in response.text


def test_status_reports_the_boundary_actually_applied(client: TestClient, service: GatewayService) -> None:
    """A gateway that tests at 0.05 twenty times should not be able to hide it."""
    payload = client.get("/status", headers=auth(service, "admin")).json()
    decision = payload["decision"]
    assert decision["per_look_boundary"] < decision["alpha"]


def test_the_request_log_is_bounded(service: GatewayService) -> None:
    """An unbounded request log is an out-of-memory incident with a delay fuse."""
    assert service.gateway.request_log.maxlen is not None
    assert isinstance(service.gateway, Gateway)


async def test_a_request_returns_before_its_shadow_finishes(service: GatewayService) -> None:
    """`drain_shadows` exists for tests and for shutdown. A *request* that waits is the bug.

    Asserted by observation rather than by reading the docstring: the slow shadow takes
    120ms, so if the caller's await returned only after it had finished, the shadow's
    observation would already be recorded when the await returns.
    """
    service.deploy_shadow("fraud:v3-slow")
    shadows = len(service.gateway.deployment.shadows)
    assert shadows >= 1
    before = len(service.gateway.observations)
    await service.apredict(features(7), "async-shadow")
    assert len(service.gateway.observations) - before == 1, (
        "one observation at return: the served variant's. The shadows are still running."
    )
    await service.gateway.drain_shadows()
    assert len(service.gateway.observations) - before == 1 + shadows, "and they are recorded once drained"
    assert any(
        observation.reference == "fraud:v3-slow" and observation.role is Role.SHADOW
        for observation in service.gateway.observations
    )
    await asyncio.sleep(0)
