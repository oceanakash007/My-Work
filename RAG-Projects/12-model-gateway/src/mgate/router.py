"""Assigning a request to a variant, reproducibly.

Two properties, and they pull against each other.

**Reproducible.** The assignment must be recomputable from the request alone, not
drawn from a random number generator. A gateway whose assignments exist only in its
own logs cannot answer "which version served this?" after a log rotation, cannot be
replayed, and cannot be tested — because a test that cannot predict the assignment
can only assert statistics about it.

**Balanced.** Over many requests the shares must match the configured weights, and
the arms must see statistically identical populations. Hashing achieves this; the
subtlety is *what* is hashed.

    per_request   hash(request_id)   the arms see identical populations
    sticky        hash(entity_id)    one entity always gets the same variant

`sticky` is needed when a user seeing two model versions would be visibly
inconsistent. It also means the comparison is between two *different sets of
users* — which is fine with a hundred thousand entities and a serious confound with
two hundred. The default is `per_request` because it is the statistically honest
one, and choosing `sticky` should be a decision somebody made rather than a default
they inherited.

The salt matters more than it looks. Without it, the same entity lands in the same
bucket for every experiment forever, so one unlucky cohort absorbs every canary a
team ever runs — and their experience becomes systematically worse than the
average the gateway reports.
"""

from __future__ import annotations

import hashlib
from typing import Any

from mgate.logging_setup import get_logger
from mgate.models import Deployment, Role, Variant
from mgate.settings import RoutingSettings

log = get_logger(__name__)


def bucket(key: str, salt: str) -> float:
    """A stable value in [0, 1) for a key.

    SHA-256 rather than Python's `hash()`: `hash()` is salted per process, so the
    same request would be assigned differently after a restart — which breaks
    stickiness, breaks replay, and does so only in production, where processes
    restart.
    """
    digest = hashlib.sha256(f"{salt}|{key}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


class Router:
    """Picks the live variant for a request, and lists the shadows."""

    def __init__(self, settings: RoutingSettings) -> None:
        self.settings = settings

    def assignment_key(self, request_id: str, features: dict[str, Any]) -> str:
        """Which field decides the assignment, and what happens when it is missing.

        A sticky deployment with a missing entity id falls back to the request id and
        *says so*, rather than assigning everything with a missing key to one
        variant — which is what `features.get(key, "")` would do, quietly turning
        every anonymous request into a single cohort.
        """
        if self.settings.assignment == "per_request":
            return request_id
        value = features.get(self.settings.sticky_key)
        if value in (None, ""):
            log.warning(
                "sticky_key_missing",
                key=self.settings.sticky_key,
                detail="falling back to per-request assignment for this request; assigning every "
                "missing key to one variant would make anonymous traffic a single cohort",
            )
            return request_id
        return str(value)

    def choose(self, deployment: Deployment, request_id: str, features: dict[str, Any]) -> Variant:
        key = self.assignment_key(request_id, features)
        position = bucket(key, self.settings.salt)
        cumulative = 0.0
        live = deployment.live()
        for variant in live:
            cumulative += variant.weight
            if position < cumulative:
                return variant
        # Floating-point accumulation can leave `position` just past the last
        # boundary. Returning the final variant is correct and is not a fallback for
        # a malformed deployment -- `Deployment` already refuses weights that do not
        # sum to one.
        return live[-1]

    def shadows(self, deployment: Deployment, request_id: str, sample_rate: float) -> tuple[Variant, ...]:
        """Which shadows get a copy of this request.

        Sampled by hash rather than at random so that a shadow's observations
        correspond to a reproducible subset of traffic: comparing a shadow against
        the baseline on *different* requests is a comparison of two populations, and
        the whole point of a shadow is that it sees the same ones.
        """
        if sample_rate >= 1.0:
            return deployment.shadows
        if sample_rate <= 0.0:
            return ()
        if bucket(f"shadow|{request_id}", self.settings.salt) < sample_rate:
            return deployment.shadows
        return ()

    def explain(self, deployment: Deployment, request_id: str, features: dict[str, Any]) -> dict[str, Any]:
        key = self.assignment_key(request_id, features)
        chosen = self.choose(deployment, request_id, features)
        boundaries: list[dict[str, Any]] = []
        cumulative = 0.0
        for variant in deployment.live():
            start = cumulative
            cumulative += variant.weight
            boundaries.append(
                {
                    "reference": variant.reference,
                    "role": variant.role.value,
                    "range": [round(start, 6), round(cumulative, 6)],
                }
            )
        return {
            "request_id": request_id,
            "assignment": self.settings.assignment,
            "key": key,
            "salt": self.settings.salt,
            "position": round(bucket(key, self.settings.salt), 9),
            "chosen": chosen.reference,
            "buckets": boundaries,
            "shadows": [variant.reference for variant in deployment.shadows],
        }


def balance(deployment: Deployment, settings: RoutingSettings, samples: int = 20_000) -> dict[str, float]:
    """The realised share per variant over synthetic keys.

    Used by the gate. A router whose shares are off by a few points produces a
    comparison between arms of different sizes, which is not wrong so much as
    weaker than it claims to be -- and it would never be noticed by a test that only
    checks that assignment is deterministic.
    """
    router = Router(settings)
    counts: dict[str, int] = {variant.reference: 0 for variant in deployment.live()}
    for index in range(samples):
        request_id = f"synthetic-{index}"
        features = {settings.sticky_key: f"entity-{index}"}
        counts[router.choose(deployment, request_id, features).reference] += 1
    return {reference: count / samples for reference, count in counts.items()}


def role_of(deployment: Deployment, reference: str) -> Role:
    return next(variant.role for variant in deployment.variants if variant.reference == reference)
