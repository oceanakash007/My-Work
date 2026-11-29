"""Time-decay ranking: the function that makes this system *live*.

The problem, stated precisely. Vector similarity is a statement about meaning
and says nothing about time. Ask "what is the status of the Helios rollout?"
and a six-month-old announcement that used the same words scores as well as
this morning's update — better, often, because the old one has had its
vocabulary copied into every summary since. A live system must be able to
prefer a *slightly less similar but much newer* chunk, and must do it in a way
an operator can tune and explain.

The function
------------
Exponential decay, the same form as radioactive decay, parameterised by a
half-life:

    recency_weight(age) = floor + (1 - floor) * 2 ** (-age / half_life)

Three properties make this the right shape rather than a linear or a step
function:

* **Scale-free.** The weight halves every half-life, whatever the age already
  is. A linear decay needs a maximum age and behaves badly on either side of
  it; a step function ("anything under 24h is fresh") makes a document's rank
  jump discontinuously at 00:00, which looks like a bug to everyone who sees
  it.
* **One parameter, and it is one an operator already understands.** "How long
  until this is half as interesting?" is a question a domain expert can answer
  about news, or about a wiki. `docs/OPERATIONS.md` derives it from observed
  change frequency.
* **A floor.** Without one, old-but-still-true content decays to zero and the
  system cannot answer any question whose answer has not changed recently —
  "what is our support email?" would become unanswerable because the wiki page
  is two years old. The floor is what keeps decay a *ranking* signal rather
  than a retention policy.

Per-source half-lives
---------------------
The half-life is a property of the content, so it is configured per source
kind. The defaults, and why:

| kind | half-life | reasoning |
|---|---|---|
| news | 6 hours | a breaking story is substantially superseded within a working day; at 24h its weight is ~0.06 |
| events | 2 hours | internal alerts describe a *current* state; a two-hour-old deploy status is usually wrong |
| wiki | 14 days | edited when something changes, not on a schedule; still authoritative for weeks |
| reference | 180 days | policies and contracts; effectively timeless, the floor does most of the work |

Combining
---------
    final = similarity * recency_weight * reliability

Multiplicative rather than a weighted sum, and this is a real decision.
A sum lets a very fresh but irrelevant chunk outrank a relevant one — set the
recency term high enough and today's cafeteria menu wins every query. A
product cannot: a chunk that is not about the question scores near zero on
similarity and no amount of freshness rescues it. Freshness is a *tiebreaker
between plausible answers*, which is exactly what it should be.

`reliability` is a per-source multiplier for the case where two sources cover
the same ground with different trustworthiness — a moderated wiki against an
unverified alerts feed.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from datetime import datetime, timedelta

from liverag.models import Chunk, SourceKind, now

SECONDS_PER_HOUR = 3600.0

# Sensible starting points, overridden per deployment in configs/base.yaml.
# These are hours; the table in this module's docstring explains each one.
DEFAULT_HALF_LIVES: Mapping[SourceKind, float] = {
    SourceKind.NEWS: 6.0,
    SourceKind.EVENTS: 2.0,
    SourceKind.WIKI: 336.0,  # 14 days
    SourceKind.REFERENCE: 4320.0,  # 180 days
}


def recency_weight(age_seconds: float, half_life_hours: float, floor: float = 0.05) -> float:
    """Exponential decay in [floor, 1.0].

    >>> round(recency_weight(0, 6), 3)
    1.0
    >>> round(recency_weight(6 * 3600, 6), 3)      # one half-life
    0.525
    >>> round(recency_weight(24 * 3600, 6), 3)     # four half-lives
    0.109

    Note that the value at one half-life is 0.525 and not 0.5: the floor
    compresses the range into [floor, 1], so the *decayable part* halves. That
    is deliberate and is why the floor is a documented parameter rather than a
    hidden epsilon — an operator reading 0.525 should be able to find out why.

    A negative age (a source clock running ahead of ours, which happens) is
    clamped to zero rather than producing a weight above 1.0, which would let a
    misconfigured publisher outrank everything by claiming the future.
    """
    if half_life_hours <= 0:
        raise ValueError("half_life_hours must be positive")
    if not 0.0 <= floor < 1.0:
        raise ValueError("floor must be in [0, 1)")
    age = max(0.0, age_seconds)
    decayed: float = 2.0 ** (-age / (half_life_hours * SECONDS_PER_HOUR))
    return floor + (1.0 - floor) * decayed


def half_life_from_change_interval(median_interval_hours: float) -> float:
    """A starting half-life derived from how often a source actually changes.

    The rule of thumb, and it is a rule of thumb: set the half-life to about
    half the median interval between changes, so a document is worth roughly
    half its original rank by the time a replacement is typically available.
    `docs/OPERATIONS.md` explains how to measure the interval and when to
    override the result.
    """
    if median_interval_hours <= 0:
        raise ValueError("median_interval_hours must be positive")
    return max(0.25, median_interval_hours / 2.0)


def age_seconds_of(chunk: Chunk, at: datetime | None = None) -> float:
    return max(0.0, ((at or now()) - chunk.published_at).total_seconds())


def time_to_weight(weight: float, half_life_hours: float, floor: float = 0.05) -> timedelta:
    """Inverse of `recency_weight`: how old is a chunk at this weight?

    Used by the dashboard to label the freshness histogram's buckets in the
    units an operator thinks in ("weight 0.5 ≈ 6 hours for news"), and by
    `lr freshness` to explain a configured half-life without making anyone
    do the arithmetic.
    """
    if not floor < weight <= 1.0:
        raise ValueError(f"weight must be in ({floor}, 1.0]")
    decayed = (weight - floor) / (1.0 - floor)
    return timedelta(hours=-math.log2(decayed) * half_life_hours)


class FreshnessPolicy:
    """Per-source-kind decay, plus the staleness thresholds the answer reports."""

    def __init__(
        self,
        half_lives: Mapping[SourceKind, float] | Mapping[str, float] | None = None,
        floor: float = 0.05,
        reliability: Mapping[str, float] | None = None,
        stale_after_hours: Mapping[SourceKind, float] | Mapping[str, float] | None = None,
    ) -> None:
        self._half_lives = {SourceKind(k): float(v) for k, v in (half_lives or DEFAULT_HALF_LIVES).items()}
        self._floor = floor
        self._reliability = dict(reliability or {})
        self._stale_after = {SourceKind(k): float(v) for k, v in (stale_after_hours or {}).items()}

    def half_life(self, kind: SourceKind) -> float:
        return self._half_lives.get(kind, DEFAULT_HALF_LIVES[kind])

    def reliability(self, source: str) -> float:
        return self._reliability.get(source, 1.0)

    def weight(self, chunk: Chunk, at: datetime | None = None) -> float:
        return recency_weight(age_seconds_of(chunk, at), self.half_life(chunk.kind), self._floor)

    def score(self, chunk: Chunk, similarity: float, at: datetime | None = None) -> tuple[float, float, float]:
        """Return (final, recency_weight, reliability) — the parts, not just the product.

        The caller stores all three on the `Passage`. A single blended number
        makes "why is this first?" unanswerable, and that question is asked
        about this system more than any other.
        """
        recency = self.weight(chunk, at)
        reliability = self.reliability(chunk.source)
        return similarity * recency * reliability, recency, reliability

    def is_stale(self, kind: SourceKind, age_seconds: float) -> bool:
        """Whether content of this kind, at this age, should be flagged to the user.

        Separate from the decay curve on purpose. Decay answers "which of these
        should rank higher"; staleness answers "should we warn that this may
        have changed". A deployment can rank aggressively on recency while
        warning conservatively, or the reverse.
        """
        threshold = self._stale_after.get(kind)
        if threshold is None:
            # Default: four half-lives, where the decayed part is 1/16 of its
            # original value and the chunk is being carried by the floor.
            threshold = self.half_life(kind) * 4
        return age_seconds > threshold * SECONDS_PER_HOUR

    def describe(self) -> list[tuple[str, float, str, str]]:
        """(kind, half-life hours, time to weight 0.5, time to weight 0.1)."""
        rows = []
        for kind in SourceKind:
            half_life = self.half_life(kind)
            rows.append(
                (
                    kind.value,
                    half_life,
                    _humanise(time_to_weight(0.5, half_life, self._floor)),
                    _humanise(time_to_weight(0.1, half_life, self._floor)),
                )
            )
        return rows


def _humanise(delta: timedelta) -> str:
    hours = delta.total_seconds() / SECONDS_PER_HOUR
    if hours < 1:
        return f"{hours * 60:.0f}m"
    if hours < 48:
        return f"{hours:.1f}h"
    return f"{hours / 24:.1f}d"
