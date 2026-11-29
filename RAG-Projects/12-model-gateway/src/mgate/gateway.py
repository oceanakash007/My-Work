"""The gateway: serve, shadow, observe, decide, roll back.

Three properties this file exists to guarantee, each of which is easy to lose in a
refactor and invisible when lost.

**A shadow cannot affect the response.** Its result is discarded, its exception is
caught, and its latency is not in the caller's. That last one is the part that gets
lost: an `await shadow(...)` in the request path is a shadow that has silently become
a dependency, and it will be discovered during the first incident where the shadow is
the slow thing.

**A rollback does not depend on what broke.** The last known good deployment is held
in memory, so rolling back needs no registry read, no file, and no network. "We
couldn't roll back because the bad deploy had taken down the control plane" is a real
outage shape, and the fix is this one field.

**An observation is attributed, never pooled.** A shadow sees every request and a
canary sees a slice, so pooling their outcomes compares two different populations.
Every observation carries its role, and the decision engine filters on it.
"""

from __future__ import annotations

import asyncio
import contextlib
import threading
import time
import uuid
from collections import deque
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

from mgate.decide import DecisionEngine, summarise
from mgate.logging_setup import get_logger
from mgate.models import (
    Decision,
    Deployment,
    Observation,
    Prediction,
    Reason,
    ReplayResult,
    Role,
    RollbackRecord,
    Variant,
    Verdict,
)
from mgate.registry import Registry, RegistryError
from mgate.router import Router
from mgate.settings import Settings
from mgate.telemetry import (
    DECISIONS,
    PREDICT_LATENCY,
    REQUESTS,
    ROLLBACKS,
    SHADOW_DROPPED,
    SHADOW_ERRORS,
    SHADOW_LEAKS,
)

log = get_logger(__name__)

EXACT_MATCH_TOLERANCE = 1e-9
"""Two scores this close are the same score. A replay compares floats, and `==` on a
float is a comparison that fails for reasons that have nothing to do with the model."""

MAX_RECORDED_DIFFERENCES = 20
"""How many differing requests a replay keeps. A drifted model differs on all of them,
and a result object holding fifty thousand of those is a memory incident, not a report."""


class ShadowLeakError(RuntimeError):
    """A shadow's result reached a caller, or its failure failed a request.

    Raised rather than logged. If this can ever happen the gateway's central safety
    property is gone, and a counter nobody reads is not a way to find out.
    """


class PredictionResult:
    """What the caller gets: one variant's prediction and how it was served."""

    __slots__ = ("latency_ms", "prediction", "reference", "request_id", "role", "shadows_dispatched")

    def __init__(
        self,
        request_id: str,
        reference: str,
        role: Role,
        prediction: Prediction,
        latency_ms: float,
        shadows_dispatched: int,
    ) -> None:
        self.request_id = request_id
        self.reference = reference
        self.role = role
        self.prediction = prediction
        self.latency_ms = latency_ms
        self.shadows_dispatched = shadows_dispatched

    def dump(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "served_by": self.reference,
            "role": self.role.value,
            "score": self.prediction.score,
            "label": self.prediction.label,
            "latency_ms": round(self.latency_ms, 3),
            "shadows_dispatched": self.shadows_dispatched,
        }


class Gateway:
    """Routing, shadowing and automatic promotion in one object."""

    def __init__(self, settings: Settings, registry: Registry) -> None:
        self.settings = settings
        self.registry = registry
        self.router = Router(settings.routing)
        self.engine = DecisionEngine(settings.decision)

        self.deployment = registry.deployment
        self.last_known_good: Deployment = registry.deployment
        """Held in memory so a rollback needs nothing else. See the module docstring."""

        self.observations: deque[Observation] = deque(maxlen=200_000)
        self.requests_since_evaluation = 0
        self.decisions: list[Decision] = []
        self.rollbacks: list[RollbackRecord] = []
        self.request_log: deque[dict[str, Any]] = deque(maxlen=50_000)
        """Requests and their served outputs, for replay. Bounded, because an
        unbounded request log is an out-of-memory incident with a delay fuse."""

        self._shadow_slots = asyncio.Semaphore(settings.shadow.max_concurrency)
        self._shadow_tasks: set[asyncio.Task[None]] = set()
        self._shadow_threads: list[threading.Thread] = []
        """Per *instance*.

        This was a class attribute, which meant every Gateway in the process shared one
        list: the concurrency limit was enforced across unrelated gateways, so a harness
        that builds a service per case had shadows silently dropped by a neighbour's
        in-flight threads -- reported as `mgate_shadow_dropped`, which nobody reads, and
        invisible to a test that builds one gateway."""

    # -- serving ------------------------------------------------------------------ #

    def predict(self, features: dict[str, Any], request_id: str | None = None) -> PredictionResult:
        """The synchronous path. Shadows are dispatched in a thread and not awaited."""
        request_id = request_id or uuid.uuid4().hex
        variant = self.router.choose(self.deployment, request_id, features)
        result = self._serve(variant, features, request_id)
        dispatched = self._dispatch_shadows_sync(features, request_id)
        return PredictionResult(
            request_id=request_id,
            reference=variant.reference,
            role=variant.role,
            prediction=result[0],
            latency_ms=result[1],
            shadows_dispatched=dispatched,
        )

    async def apredict(self, features: dict[str, Any], request_id: str | None = None) -> PredictionResult:
        """The async path. Shadows become tasks that are never awaited.

        Never awaited, and the tasks are *kept* in a set — a bare
        `asyncio.create_task(...)` with no reference can be garbage-collected
        mid-flight, which loses the shadow's observation and produces a shadow that
        silently sees a fraction of the traffic it reports seeing.
        """
        request_id = request_id or uuid.uuid4().hex
        variant = self.router.choose(self.deployment, request_id, features)
        prediction, latency = self._serve(variant, features, request_id)

        dispatched = 0
        for shadow in self.router.shadows(self.deployment, request_id, self.settings.shadow.sample_rate):
            if not self.settings.shadow.enabled:
                break
            if self._shadow_slots.locked():
                # Dropped rather than queued. A queue in front of a shadow turns a
                # slow shadow into unbounded memory growth, and the shadow's whole
                # licence is that it cannot hurt the request path.
                SHADOW_DROPPED.labels(reference=shadow.reference).inc()
                continue
            task = asyncio.create_task(self._run_shadow(shadow, features, request_id))
            self._shadow_tasks.add(task)
            task.add_done_callback(self._shadow_tasks.discard)
            dispatched += 1

        return PredictionResult(
            request_id=request_id,
            reference=variant.reference,
            role=variant.role,
            prediction=prediction,
            latency_ms=latency,
            shadows_dispatched=dispatched,
        )

    def _serve(self, variant: Variant, features: dict[str, Any], request_id: str) -> tuple[Prediction, float]:
        """Run one variant and record the outcome. Errors are observed, then raised."""
        _, predictor = self.registry.resolve(variant.reference)
        payload = {**features, "_request_key": request_id}
        started = time.perf_counter()
        try:
            prediction = predictor(payload, self.registry.version(variant.reference).params)
        except Exception as exc:
            latency = (time.perf_counter() - started) * 1000
            self._observe(request_id, variant, ok=False, latency_ms=latency, error=str(exc)[:200])
            REQUESTS.labels(reference=variant.reference, outcome="error").inc()
            raise
        latency = (time.perf_counter() - started) * 1000
        self._observe(request_id, variant, ok=True, latency_ms=latency, score=prediction.score)
        REQUESTS.labels(reference=variant.reference, outcome="ok").inc()
        PREDICT_LATENCY.labels(reference=variant.reference).observe(latency / 1000)
        self.request_log.append(
            {
                "request_id": request_id,
                "features": dict(features),
                "served_by": variant.reference,
                "score": prediction.score,
                "label": prediction.label,
                "at": datetime.now(tz=UTC).isoformat(),
            }
        )
        return prediction, latency

    def _dispatch_shadows_sync(self, features: dict[str, Any], request_id: str) -> int:
        """Shadows on the synchronous path, in a worker thread.

        A thread rather than an inline call, because inline is exactly the failure
        this whole file is about: it adds the shadow's latency to the caller's, and
        it does so without anybody changing the word "shadow".
        """
        if not self.settings.shadow.enabled:
            return 0
        shadows = self.router.shadows(self.deployment, request_id, self.settings.shadow.sample_rate)
        dispatched = 0
        for shadow in shadows:
            if not self._run_shadow_in_thread(shadow, features, request_id):
                SHADOW_DROPPED.labels(reference=shadow.reference).inc()
                continue
            dispatched += 1
        return dispatched

    def _run_shadow_in_thread(self, shadow: Variant, features: dict[str, Any], request_id: str) -> bool:
        if len(self._active_shadow_threads()) >= self.settings.shadow.max_concurrency:
            return False
        thread = threading.Thread(
            target=self._shadow_body,
            args=(shadow, features, request_id),
            name=f"shadow-{shadow.reference}",
            daemon=True,
        )
        self._shadow_threads.append(thread)
        thread.start()
        return True

    def _active_shadow_threads(self) -> list[threading.Thread]:
        self._shadow_threads = [thread for thread in self._shadow_threads if thread.is_alive()]
        return self._shadow_threads

    def _shadow_body(self, shadow: Variant, features: dict[str, Any], request_id: str) -> None:
        """A shadow's execution. Every exception stops here.

        The bare `except Exception` is deliberate and is the point of the function: a
        shadow whose failure can escape is a shadow that can fail a request. It is
        counted and logged, never re-raised.
        """
        _, predictor = self.registry.resolve(shadow.reference)
        payload = {**features, "_request_key": request_id}
        started = time.perf_counter()
        try:
            prediction = predictor(payload, self.registry.version(shadow.reference).params)
        except Exception as exc:
            latency = (time.perf_counter() - started) * 1000
            SHADOW_ERRORS.labels(reference=shadow.reference).inc()
            self._observe(request_id, shadow, ok=False, latency_ms=latency, error=str(exc)[:200])
            log.info("shadow_failed", reference=shadow.reference, error=str(exc)[:160])
            return
        latency = (time.perf_counter() - started) * 1000
        self._observe(request_id, shadow, ok=True, latency_ms=latency, score=prediction.score)
        REQUESTS.labels(reference=shadow.reference, outcome="shadow").inc()

    async def _run_shadow(self, shadow: Variant, features: dict[str, Any], request_id: str) -> None:
        async with self._shadow_slots:
            try:
                await asyncio.wait_for(
                    asyncio.to_thread(self._shadow_body, shadow, features, request_id),
                    timeout=self.settings.shadow.timeout_ms / 1000,
                )
            except TimeoutError:
                SHADOW_ERRORS.labels(reference=shadow.reference).inc()
                self._observe(
                    request_id,
                    shadow,
                    ok=False,
                    latency_ms=self.settings.shadow.timeout_ms,
                    error="shadow timed out",
                )

    async def drain_shadows(self, timeout: float = 5.0) -> None:
        """Wait for in-flight shadows. For tests and for a clean shutdown only.

        Never called from the request path — a request that waits for a shadow is the
        bug this module is written to prevent.
        """
        if self._shadow_tasks:
            await asyncio.wait(set(self._shadow_tasks), timeout=timeout)
        deadline = time.monotonic() + timeout
        while self._active_shadow_threads() and time.monotonic() < deadline:
            await asyncio.sleep(0.005)

    def _observe(
        self,
        request_id: str,
        variant: Variant,
        *,
        ok: bool,
        latency_ms: float,
        error: str = "",
        score: float | None = None,
    ) -> None:
        self.observations.append(
            Observation(
                request_id=request_id,
                reference=variant.reference,
                role=variant.role,
                ok=ok,
                latency_ms=round(latency_ms, 4),
                error=error,
                score=score,
            )
        )
        if variant.role is not Role.SHADOW:
            self.requests_since_evaluation += 1

    # -- deciding ------------------------------------------------------------------ #

    def maybe_evaluate(self) -> Decision | None:
        """Evaluate every `evaluate_every` live requests, and not more often.

        Not on every request. Each evaluation is a *look*, the alpha is spread across
        a planned number of looks, and a gateway that looks after every request has
        either spent its whole alpha or is using a boundary so conservative it will
        never conclude anything.
        """
        if self.requests_since_evaluation < self.settings.decision.evaluate_every:
            return None
        self.requests_since_evaluation = 0
        return self.evaluate()

    def evaluate(self) -> Decision | None:
        """Judge the first canary, if there is one, and act on the verdict."""
        canaries = self.deployment.canaries
        if not canaries:
            return None
        candidate = canaries[0]
        baseline = self.deployment.baseline

        stats = summarise(candidate.reference, list(self.observations))
        if stats.requests == 0:
            decision = Decision(
                verdict=Verdict.HOLD,
                reason=Reason.GUARDRAIL_NO_TRAFFIC,
                detail=(
                    f"{candidate.reference} has a weight of {candidate.weight:.0%} and has served "
                    "nothing. Either the router is not reaching it or the deployment was just made."
                ),
            )
        else:
            decision = self.engine.decide(baseline.reference, candidate.reference, list(self.observations))

        self.decisions.append(decision)
        DECISIONS.labels(verdict=decision.verdict.value, reason=decision.reason.value).inc()
        log.info(
            "decision",
            verdict=decision.verdict.value,
            reason=decision.reason.value,
            candidate=candidate.reference,
            detail=decision.detail[:200],
        )

        if decision.verdict is Verdict.PROMOTE:
            self.promote(candidate.reference, decision)
        elif decision.verdict is Verdict.ROLLBACK:
            self.rollback(decision.reason, decision.detail)
        return decision

    def promote(self, reference: str, decision: Decision | None = None) -> Deployment:
        """Make a canary the baseline, at full weight.

        The old baseline is dropped rather than demoted to a canary: keeping it as a
        canary would start a *new* comparison, with the old baseline as the
        candidate, and the gateway would then oscillate between two versions forever
        while every individual decision looked reasonable.
        """
        if reference not in {variant.reference for variant in self.deployment.canaries}:
            raise RegistryError(f"{reference} is not a canary in the current deployment")
        shadows = self.deployment.shadows
        promoted = Deployment(
            variants=(
                Variant(reference=reference, role=Role.BASELINE, weight=1.0),
                *shadows,
            ),
            note=f"promoted from canary: {'' if decision is None else decision.detail[:160]}",
        )
        self.deployment = promoted
        self.last_known_good = promoted
        self.engine.reset()
        self.observations.clear()
        self.requests_since_evaluation = 0
        log.info("promoted", reference=reference, deployment=promoted.describe())
        return promoted

    def rollback(self, reason: Reason, detail: str) -> RollbackRecord:
        """Return to the last known good deployment, using nothing but memory."""
        previous = self.deployment
        target = self.last_known_good
        if target.describe() == previous.describe():
            # Already there: keep the record, because "we tried to roll back and
            # there was nowhere to go" is worth seeing in a timeline.
            target = Deployment(
                variants=(Variant(reference=previous.baseline.reference, role=Role.BASELINE, weight=1.0),),
                note="rollback with no distinct last-known-good: canaries removed",
            )
        self.deployment = target
        self.engine.reset()
        self.observations.clear()
        self.requests_since_evaluation = 0
        record = RollbackRecord(
            from_deployment=previous.describe(),
            to_deployment=target.describe(),
            reason=reason,
            detail=detail,
            used_registry=False,
        )
        self.rollbacks.append(record)
        ROLLBACKS.labels(reason=reason.value).inc()
        log.warning("rolled_back", **{key: str(value)[:200] for key, value in record.model_dump().items()})
        return record

    def deploy(self, deployment: Deployment) -> Deployment:
        """Apply a new deployment, remembering the current one as good.

        `last_known_good` is only updated when the *current* deployment has no
        canary: a deployment under judgement is by definition not yet known to be
        good, and recording it as the rollback target would mean rolling back to the
        thing that was breaking.
        """
        if not self.deployment.canaries:
            self.last_known_good = self.deployment
        self.deployment = deployment
        self.engine.reset()
        self.observations.clear()
        self.requests_since_evaluation = 0
        log.info(
            "deployed",
            deployment=deployment.describe(),
            last_known_good=self.last_known_good.describe(),
        )
        return deployment

    # -- replay ------------------------------------------------------------------ #

    def replay(self, reference: str, entries: Sequence[dict[str, Any]] | None = None) -> ReplayResult:
        """Run logged requests through a version and compare the outputs.

        The only check that catches a model which is *wrong* rather than broken: a
        drifted model never errors, is never slow, and passes every guardrail, so
        nothing in the live path notices. Replay runs before it serves any traffic.
        """
        log_entries = list(entries if entries is not None else self.request_log)
        _, predictor = self.registry.resolve(reference)
        params = self.registry.version(reference).params
        result = ReplayResult()
        differences: list[float] = []
        for entry in log_entries:
            result.requests += 1
            payload = {**entry["features"], "_request_key": entry["request_id"]}
            try:
                prediction = predictor(payload, params)
            except Exception as exc:
                result.errors.append({"request_id": entry["request_id"], "error": str(exc)[:200]})
                continue
            difference = abs(float(prediction.score) - float(entry["score"]))
            differences.append(difference)
            if difference < EXACT_MATCH_TOLERANCE:
                result.matched += 1
            elif len(result.differed) < MAX_RECORDED_DIFFERENCES:
                result.differed.append(
                    {
                        "request_id": entry["request_id"],
                        "logged": entry["score"],
                        "replayed": prediction.score,
                        "difference": round(difference, 9),
                    }
                )
        result.mean_absolute_difference = (
            0.0 if not differences else round(sum(differences) / len(differences), 9)
        )
        log.info(
            "replayed",
            reference=reference,
            requests=result.requests,
            agreement=round(result.agreement, 4),
            mean_absolute_difference=result.mean_absolute_difference,
        )
        return result

    # -- introspection ------------------------------------------------------------ #

    def stats(self) -> dict[str, Any]:
        live = [item for item in self.observations if item.role is not Role.SHADOW]
        return {
            "deployment": self.deployment.describe(),
            "last_known_good": self.last_known_good.describe(),
            "variants": {
                variant.reference: summarise(
                    variant.reference,
                    list(self.observations) if variant.role is Role.SHADOW else live,
                ).model_dump()
                for variant in self.deployment.variants
            },
            "observations": len(self.observations),
            "requests_since_evaluation": self.requests_since_evaluation,
            "looks_taken": dict(self.engine.looks),
            "decisions": len(self.decisions),
            "rollbacks": len(self.rollbacks),
            "logged_requests": len(self.request_log),
        }

    def assert_no_shadow_leak(self, served_reference: str) -> None:
        """A served reference must never be a shadow. Checked, not assumed.

        Cheap, and it turns the gateway's central safety property from a claim in a
        docstring into something that fails loudly the moment a refactor breaks it.
        """
        if any(
            variant.reference == served_reference and variant.role is Role.SHADOW
            for variant in self.deployment.variants
        ):
            SHADOW_LEAKS.inc()
            raise ShadowLeakError(
                f"{served_reference} is a shadow and its result was about to be returned to a caller"
            )


@contextlib.contextmanager
def shadows_disabled(gateway: Gateway) -> Any:
    """Turn shadowing off for a block. For load shedding, and for tests."""
    previous = gateway.settings.shadow.enabled
    gateway.settings.shadow.enabled = False
    try:
        yield gateway
    finally:
        gateway.settings.shadow.enabled = previous
