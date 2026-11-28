"""One object that wires the parts together, so nothing else has to.

Every entry point — the CLI, the HTTP API, the eval harness, the tests — builds this
and nothing else. That is not tidiness: it is what makes the eval harness measure the
gateway rather than a reassembled approximation of it. A harness that constructs its
own router and its own decision engine is a harness that can pass while the served
path is broken.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import mgate.predictors  # noqa: F401 - importing registers the allow-listed implementations
from mgate.gateway import Gateway, PredictionResult
from mgate.logging_setup import configure_logging, get_logger
from mgate.models import Decision, Deployment, ReplayResult, Role, Variant
from mgate.registry import Registry
from mgate.router import balance
from mgate.settings import Settings, build_settings
from mgate.telemetry import configure_tracing

log = get_logger(__name__)


class GatewayService:
    """The whole system, assembled."""

    def __init__(self, settings: Settings | None = None, registry: Registry | None = None) -> None:
        self.settings = settings or build_settings()
        configure_logging(self.settings.observability.log_level, self.settings.observability.log_json)
        configure_tracing(self.settings)
        self.registry = registry or Registry.load(self.settings.resolved_path(self.settings.registry.path))
        self.gateway = Gateway(self.settings, self.registry)

    # -- serving ------------------------------------------------------------------ #

    def predict(self, features: dict[str, Any], request_id: str | None = None) -> PredictionResult:
        result = self.gateway.predict(features, request_id)
        # Cheap, and it turns the central safety property from a docstring claim into
        # something that fails loudly the moment a refactor breaks it.
        self.gateway.assert_no_shadow_leak(result.reference)
        self.gateway.maybe_evaluate()
        return result

    async def apredict(self, features: dict[str, Any], request_id: str | None = None) -> PredictionResult:
        result = await self.gateway.apredict(features, request_id)
        self.gateway.assert_no_shadow_leak(result.reference)
        self.gateway.maybe_evaluate()
        return result

    def explain_routing(self, request_id: str, features: dict[str, Any] | None = None) -> dict[str, Any]:
        return self.gateway.router.explain(self.gateway.deployment, request_id, features or {})

    # -- deployments ------------------------------------------------------------------ #

    def deploy_canary(self, reference: str, weight: float) -> Deployment:
        """Put a candidate alongside the current baseline at the given weight.

        A reference that is currently *shadowed* stops being a shadow: shadow first,
        then canary, is the intended progression, and a gateway that refused the second
        step because the first one had happened would force the operator to tear the
        shadow down by hand at exactly the moment they are changing live traffic.
        """
        self.registry.version(reference)
        baseline = self.gateway.deployment.baseline
        if reference == baseline.reference:
            raise ValueError(
                f"{reference} is already the baseline: canarying a version against itself is an A/A "
                "test, which is worth running -- but it needs a second registry entry (see fraud:v2-copy) "
                "so the two arms can be told apart in the statistics."
            )
        deployment = Deployment(
            variants=(
                Variant(reference=baseline.reference, role=Role.BASELINE, weight=round(1.0 - weight, 9)),
                Variant(reference=reference, role=Role.CANARY, weight=weight),
                *(variant for variant in self.gateway.deployment.shadows if variant.reference != reference),
            ),
            note=f"canary {reference} at {weight:.0%}",
        )
        return self.gateway.deploy(deployment)

    def deploy_shadow(self, reference: str) -> Deployment:
        self.registry.version(reference)
        live = {variant.reference for variant in self.gateway.deployment.live()}
        if reference in live:
            raise ValueError(
                f"{reference} is already taking live traffic: it cannot also be shadowed. Shadowing a "
                "version that is serving would double-count its outcomes in the statistics."
            )
        existing = tuple(
            variant for variant in self.gateway.deployment.shadows if variant.reference != reference
        )
        deployment = Deployment(
            variants=(
                *(variant for variant in self.gateway.deployment.variants if variant.role is not Role.SHADOW),
                *existing,
                Variant(reference=reference, role=Role.SHADOW, weight=0.0),
            ),
            note=f"shadow {reference}",
        )
        return self.gateway.deploy(deployment)

    def evaluate(self) -> Decision | None:
        return self.gateway.evaluate()

    def promote(self, reference: str) -> Deployment:
        return self.gateway.promote(reference)

    def replay(self, reference: str, path: Path | None = None) -> ReplayResult:
        entries = None
        if path is not None:
            entries = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
        return self.gateway.replay(reference, entries)

    # -- operations ------------------------------------------------------------------ #

    def status(self) -> dict[str, Any]:
        return {
            "env": self.settings.env,
            "deployment": self.gateway.deployment.describe(),
            "last_known_good": self.gateway.last_known_good.describe(),
            "decision": {
                "alpha": self.settings.decision.alpha,
                "margin": self.settings.decision.margin,
                "max_looks": self.settings.decision.max_looks,
                "per_look_boundary": round(self.gateway.engine.boundary(), 6),
                "evaluate_every": self.settings.decision.evaluate_every,
            },
            "routing": {
                "assignment": self.settings.routing.assignment,
                "sticky_key": self.settings.routing.sticky_key,
            },
            "shadow": {
                "enabled": self.settings.shadow.enabled,
                "sample_rate": self.settings.shadow.sample_rate,
                "max_concurrency": self.settings.shadow.max_concurrency,
            },
            "registry": {
                "versions": sorted(self.registry.versions),
                "fingerprints": self.registry.fingerprints(),
            },
            **self.gateway.stats(),
        }

    def health(self) -> dict[str, Any]:
        stats = self.gateway.stats()
        canaries = self.gateway.deployment.canaries
        return {
            "env": self.settings.env,
            "deployment": self.gateway.deployment.describe(),
            "canary_under_judgement": [variant.reference for variant in canaries],
            "rollbacks": len(self.gateway.rollbacks),
            "last_rollback": (
                None
                if not self.gateway.rollbacks
                else {
                    "at": self.gateway.rollbacks[-1].at.isoformat(),
                    "reason": self.gateway.rollbacks[-1].reason.value,
                    "used_registry": self.gateway.rollbacks[-1].used_registry,
                }
            ),
            "observations": stats["observations"],
        }

    def balance(self, samples: int = 20_000) -> dict[str, float]:
        return balance(self.gateway.deployment, self.settings.routing, samples)
