"""The data contracts. `Decision` and `Observation` are the ones that matter.

A model gateway's job is to move traffic between versions of a model without
anybody having to watch it, and the hard part is not the routing. It is deciding
whether the new version is actually better.

That decision is a hypothesis test, and it is almost always implemented as an
inequality: promote when the canary's error rate is below the baseline's. With
thirty requests each and identical models, that inequality is true about half the
time — so a gateway using it promotes noise, rolls back noise, and produces a
deployment history that looks like activity and contains no information.

So the types here separate three things that get conflated:

* an **Observation** is one request's outcome, attributed to the variant that
  served it;
* a **Guardrail** breach is an absolute fact (a quarter of requests are failing)
  that needs no statistics and no waiting;
* a **Decision** is the output of a test with a stated error rate, a stated
  minimum effect, and a stated number of looks.

Keeping them apart is what lets the gateway react in seconds to a broken
deployment and still take hours to conclude that a working one is an improvement.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

WEIGHT_TOLERANCE = 1e-9
"""Traffic weights are floats, so 0.7 + 0.3 is not 1.0. This is the slack allowed on the
sum -- wide enough for float arithmetic, far too narrow to hide a typo."""


class Role(StrEnum):
    """What a variant is for, which decides how its traffic is handled."""

    BASELINE = "baseline"
    """The version currently serving. The comparison's control."""

    CANARY = "canary"
    """Serving a slice of real traffic, under judgement."""

    SHADOW = "shadow"
    """Receiving copies of traffic; its responses are discarded.

    Never returned to a caller, never able to fail a request, never counted in a
    caller's latency. A shadow that can do any of those three is not a shadow —
    it is an undeclared canary.
    """


class Verdict(StrEnum):
    HOLD = "hold"
    """Not enough evidence yet. The default, and the one a naive gateway never
    returns."""

    PROMOTE = "promote"
    ROLLBACK = "rollback"


class Reason(StrEnum):
    """Why a decision was reached. Recorded, because "rollback" alone is useless.

    An operator woken at 3am needs to know whether the model started erroring,
    got slower, or merely lost a statistical test — those are three different
    investigations.
    """

    GUARDRAIL_ERRORS = "guardrail_errors"
    GUARDRAIL_LATENCY = "guardrail_latency"
    GUARDRAIL_NO_TRAFFIC = "guardrail_no_traffic"
    INSUFFICIENT_SAMPLE = "insufficient_sample"
    INSUFFICIENT_EVENTS = "insufficient_events"
    """Enough requests, not enough *errors*.

    Distinct from `INSUFFICIENT_SAMPLE` because the remedies differ: more traffic
    fixes one, and the other means the thing being measured is too rare to measure
    this way at all."""
    NON_INFERIOR = "non_inferior"
    INFERIOR = "inferior"
    NOT_SEPARATED = "not_separated"


class ModelVersion(BaseModel):
    """One deployable artefact and everything needed to reproduce its behaviour."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    version: str
    implementation: str
    """A dotted path to the callable. Resolved through an allow-list, never by
    importing whatever a request names -- see `registry.load`."""

    params: dict[str, Any] = Field(default_factory=dict)
    description: str = ""
    created_at: datetime = Field(default_factory=lambda: datetime.now(tz=UTC))
    tags: tuple[str, ...] = ()

    @field_validator("name", "version")
    @classmethod
    def _shape(cls, value: str) -> str:
        if not value or any(character in value for character in " \t/\\"):
            raise ValueError(f"a name and version must be non-empty and path-safe: got {value!r}")
        return value

    @property
    def reference(self) -> str:
        return f"{self.name}:{self.version}"

    def fingerprint(self) -> str:
        """A hash over what changes the model's *behaviour*.

        The implementation and the parameters; not the description, not the tags,
        not `created_at`. Two registry entries with the same fingerprint are the
        same model, which is what makes an A/A test constructible on purpose —
        and an A/A test is the only way to find out whether a decision rule is
        measuring anything.
        """
        payload = {"implementation": self.implementation, "params": self.params}
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]


class Variant(BaseModel):
    """A model version, its role, and its share of traffic."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    reference: str
    role: Role
    weight: float = Field(default=0.0, ge=0.0, le=1.0)
    """Share of live traffic. Zero for a shadow, which gets a *copy* of every
    request rather than a share of them."""

    @model_validator(mode="after")
    def _sane(self) -> Variant:
        if self.role is Role.SHADOW and self.weight != 0.0:
            raise ValueError(
                f"{self.reference} is a shadow with weight {self.weight}: a shadow receives copies "
                "of traffic, never a share of it. A weighted shadow is a canary nobody declared."
            )
        if self.role is not Role.SHADOW and self.weight <= 0.0:
            raise ValueError(f"{self.reference} is a {self.role} with no traffic")
        return self


class Deployment(BaseModel):
    """The whole routing state: who serves, who is judged, who is shadowed."""

    model_config = ConfigDict(frozen=True)

    variants: tuple[Variant, ...]
    updated_at: datetime = Field(default_factory=lambda: datetime.now(tz=UTC))
    note: str = ""

    @model_validator(mode="after")
    def _sane(self) -> Deployment:
        live = [variant for variant in self.variants if variant.role is not Role.SHADOW]
        if not live:
            raise ValueError("a deployment must have at least one live variant")
        baselines = [variant for variant in self.variants if variant.role is Role.BASELINE]
        if len(baselines) != 1:
            raise ValueError(f"exactly one baseline is required, got {len(baselines)}")
        total = sum(variant.weight for variant in live)
        if abs(total - 1.0) > WEIGHT_TOLERANCE:
            # Refused rather than normalised. Normalising means a typo in one
            # weight silently changes every other variant's share, and the
            # deployment that gets audited afterwards is not the one that was
            # written.
            raise ValueError(f"live weights must sum to 1.0, got {total:.6f}")
        references = [variant.reference for variant in self.variants]
        if len(set(references)) != len(references):
            raise ValueError("a model version appears twice in one deployment")
        return self

    @property
    def baseline(self) -> Variant:
        return next(variant for variant in self.variants if variant.role is Role.BASELINE)

    @property
    def canaries(self) -> tuple[Variant, ...]:
        return tuple(variant for variant in self.variants if variant.role is Role.CANARY)

    @property
    def shadows(self) -> tuple[Variant, ...]:
        return tuple(variant for variant in self.variants if variant.role is Role.SHADOW)

    def live(self) -> tuple[Variant, ...]:
        return tuple(variant for variant in self.variants if variant.role is not Role.SHADOW)

    def describe(self) -> str:
        parts = [
            f"{variant.reference} {variant.role.value}"
            + ("" if variant.role is Role.SHADOW else f" {variant.weight:.0%}")
            for variant in self.variants
        ]
        return ", ".join(parts)


class Prediction(BaseModel):
    """What a model returned, and which one returned it."""

    model_config = ConfigDict(frozen=True)

    score: float
    label: str = ""
    extra: dict[str, Any] = Field(default_factory=dict)


class Observation(BaseModel):
    """One request's outcome, attributed to the variant that served it.

    `shadow` is on the observation rather than inferred later, because a shadow's
    outcomes must never enter the live comparison: a shadow sees every request
    while a canary sees a slice, so pooling them compares two different
    populations and does it invisibly.
    """

    model_config = ConfigDict(frozen=True)

    request_id: str
    reference: str
    role: Role
    ok: bool
    latency_ms: float
    at: datetime = Field(default_factory=lambda: datetime.now(tz=UTC))
    error: str = ""
    score: float | None = None

    @property
    def shadow(self) -> bool:
        return self.role is Role.SHADOW


class VariantStats(BaseModel):
    """The summary a decision is made from."""

    model_config = ConfigDict(frozen=True)

    reference: str
    requests: int = 0
    errors: int = 0
    latency_p50_ms: float = 0.0
    latency_p99_ms: float = 0.0
    mean_score: float | None = None
    slow_requests: int = 0
    """Requests over the configured latency limit.

    Counted rather than inferred from the p99, because a nearest-rank p99 over twenty
    samples *is* the maximum -- so one slow request would otherwise trip an absolute
    latency guardrail."""

    @property
    def error_rate(self) -> float:
        return 0.0 if self.requests == 0 else self.errors / self.requests


class Decision(BaseModel):
    """A verdict, the reason, and the arithmetic behind it.

    The statistics are recorded on the decision rather than logged separately,
    because the question asked afterwards is always "on what evidence?" and a
    p-value in yesterday's log lines is not an answer.
    """

    verdict: Verdict
    reason: Reason
    detail: str = ""
    baseline: VariantStats | None = None
    candidate: VariantStats | None = None
    looks_taken: int = 0
    required_sample: int = 0
    p_value: float | None = None
    boundary: float | None = None
    """The significance boundary *actually applied* at this look.

    Not the nominal alpha. A gateway that tests after every request and compares
    against 0.05 has a false-positive rate of roughly one, and recording the
    boundary is what makes the difference visible in a decision log.
    """

    at: datetime = Field(default_factory=lambda: datetime.now(tz=UTC))

    def dump(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict.value,
            "reason": self.reason.value,
            "detail": self.detail,
            "looks_taken": self.looks_taken,
            "required_sample": self.required_sample,
            "p_value": None if self.p_value is None else round(self.p_value, 6),
            "boundary": None if self.boundary is None else round(self.boundary, 6),
            "baseline": None if self.baseline is None else self.baseline.model_dump(),
            "candidate": None if self.candidate is None else self.candidate.model_dump(),
        }


class RollbackRecord(BaseModel):
    """What the gateway rolled back to, and whether it needed anything to do it."""

    model_config = ConfigDict(frozen=True)

    from_deployment: str
    to_deployment: str
    reason: Reason
    detail: str
    at: datetime = Field(default_factory=lambda: datetime.now(tz=UTC))
    used_registry: bool = False
    """False is the interesting value.

    A rollback that has to read the registry cannot run when the registry is what
    is broken, and "we could not roll back because the thing we were rolling back
    from had taken down the control plane" is a real outage shape. The last known
    good deployment is therefore held in memory.
    """


class ReplayResult(BaseModel):
    """Comparing a version against logged traffic, before it serves any."""

    requests: int = 0
    matched: int = 0
    differed: list[dict[str, Any]] = Field(default_factory=list)
    errors: list[dict[str, Any]] = Field(default_factory=list)
    mean_absolute_difference: float = 0.0

    @property
    def agreement(self) -> float:
        return 1.0 if self.requests == 0 else self.matched / self.requests


Assignment = Literal["per_request", "sticky"]
