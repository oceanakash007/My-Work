"""Data contracts for a corpus that is never finished.

Every model here carries **time**, because in this system time is not metadata
— it is part of the ranking function, part of the cache key's validity, and
part of the answer. Three timestamps are tracked separately and they mean
different things:

* ``published_at`` — when the *source* says the fact became true. This is what
  the recency decay reads, because a news item published an hour ago is fresh
  even if it reached us a minute ago.
* ``ingested_at`` — when we made it queryable. The difference between these two
  is the ingestion lag, the metric that says whether the pipeline is keeping up.
* ``observed_at`` — when the connector last confirmed the source still says
  this. A wiki page nobody has changed in a month is not stale data; a wiki
  page we have not successfully polled in a month is.

Conflating any two of them produces a system that looks healthy while serving
yesterday's answers, which is the failure this repository is about.
"""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, computed_field, model_validator


def now() -> datetime:
    return datetime.now(UTC)


def stable_id(prefix: str, *parts: str) -> str:
    digest = hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()[:16]
    return f"{prefix}_{digest}"


def content_hash(text: str) -> str:
    """Hash of the *content*, used for change detection.

    Normalised on whitespace first: a wiki that re-wraps a paragraph has not
    changed, and re-embedding it would burn the ingestion budget and reset the
    document's freshness to now — which would make a stale page look current.
    """
    return hashlib.sha256(" ".join(text.split()).encode("utf-8")).hexdigest()


class RoundTrips(BaseModel):
    """Serialises to JSON that can be read back, at any nesting depth."""

    @model_validator(mode="before")
    @classmethod
    def _drop_computed(cls, data: Any) -> Any:
        computed = cls.model_computed_fields
        if computed and isinstance(data, dict):
            return {k: v for k, v in data.items() if k not in computed}
        return data

    def dump(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class Frozen(RoundTrips):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Mutable(RoundTrips):
    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------------- #
# sources
# --------------------------------------------------------------------------- #


class SourceKind(StrEnum):
    """What kind of thing a source is, which decides how fast it goes stale.

    The half-life is configured per kind rather than per source, because it is
    a property of the *content*: breaking news is superseded in hours, a wiki
    page in weeks, a contract in years. A new source of a known kind inherits a
    half-life that has already been tuned.
    """

    NEWS = "news"
    EVENTS = "events"
    WIKI = "wiki"
    REFERENCE = "reference"


class SourceHealth(StrEnum):
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    STALE = "stale"
    UNAVAILABLE = "unavailable"


class SourceStatus(Mutable):
    """What we currently believe about one live source."""

    name: str
    kind: SourceKind
    health: SourceHealth = SourceHealth.HEALTHY
    last_success_at: datetime | None = None
    last_attempt_at: datetime | None = None
    last_error: str = ""
    consecutive_failures: int = 0
    items_ingested: int = 0

    def age_seconds(self, at: datetime | None = None) -> float | None:
        if self.last_success_at is None:
            return None
        return ((at or now()) - self.last_success_at).total_seconds()


# --------------------------------------------------------------------------- #
# documents and chunks
# --------------------------------------------------------------------------- #


class Document(Frozen):
    """One item from a live source, as received."""

    doc_id: str = Field(min_length=1)
    source: str = Field(min_length=1)
    kind: SourceKind
    title: str = ""
    text: str = Field(min_length=1)
    url: str = ""
    published_at: datetime
    observed_at: datetime = Field(default_factory=now)
    # Set by the connector from the source's own signal (ETag, Last-Modified)
    # or computed from the body. Change detection compares this, not the text.
    revision: str = ""
    entities: tuple[str, ...] = ()
    metadata: dict[str, str] = Field(default_factory=dict)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def fingerprint(self) -> str:
        return self.revision or content_hash(self.text)


class Chunk(Frozen):
    """An embedded unit, carrying its document's time with it.

    The timestamps are denormalised onto the chunk deliberately. Ranking reads
    them on every candidate, and a join to fetch "when was this published"
    during scoring is a per-query cost paid for data that never changes after
    the chunk is written.
    """

    chunk_id: str = Field(min_length=1)
    doc_id: str = Field(min_length=1)
    source: str = ""
    kind: SourceKind = SourceKind.REFERENCE
    title: str = ""
    heading: str = ""
    text: str = Field(min_length=1)
    ordinal: int = Field(default=0, ge=0)
    url: str = ""
    published_at: datetime = Field(default_factory=now)
    ingested_at: datetime = Field(default_factory=now)
    revision: str = ""
    entities: tuple[str, ...] = ()

    @computed_field  # type: ignore[prop-decorator]
    @property
    def locator(self) -> str:
        return f"{self.doc_id}#{self.ordinal}" if self.heading == "" else f"{self.doc_id} § {self.heading}"

    def age(self, at: datetime | None = None) -> timedelta:
        return (at or now()) - self.published_at

    @staticmethod
    def make(document: Document, heading: str, text: str, ordinal: int, ingested_at: datetime | None = None) -> Chunk:
        return Chunk(
            chunk_id=stable_id("c", document.doc_id, str(ordinal)),
            doc_id=document.doc_id,
            source=document.source,
            kind=document.kind,
            title=document.title,
            heading=heading,
            text=text,
            ordinal=ordinal,
            url=document.url,
            published_at=document.published_at,
            ingested_at=ingested_at or now(),
            revision=document.fingerprint,
            entities=document.entities,
        )


class Passage(Mutable):
    """A retrieved chunk with the parts of its score kept separate.

    `similarity`, `recency_weight` and `final_score` are all stored rather than
    just the product, because "why did this rank first?" is the question an
    operator asks about a freshness-ranked system, and a single number cannot
    answer it. The dashboard's freshness panel reads `age_seconds` from here.
    """

    chunk: Chunk
    similarity: float = 0.0
    recency_weight: float = 1.0
    reliability: float = 1.0
    final_score: float = 0.0
    superseded_by: str = ""

    @computed_field  # type: ignore[prop-decorator]
    @property
    def locator(self) -> str:
        return self.chunk.locator

    @computed_field  # type: ignore[prop-decorator]
    @property
    def age_seconds(self) -> float:
        return max(0.0, (now() - self.chunk.published_at).total_seconds())


# --------------------------------------------------------------------------- #
# ingestion
# --------------------------------------------------------------------------- #


class IngestEvent(Mutable):
    """One unit of work on the bus.

    `event_time` is the source's own timestamp and is the start of the
    ingestion-latency measurement. It is carried through every retry and every
    dead-letter round trip, so a replayed event still reports the lag the user
    actually experienced rather than the lag since the replay.
    """

    event_id: str = Field(default_factory=lambda: stable_id("e", now().isoformat()))
    document: Document
    event_time: datetime = Field(default_factory=now)
    attempts: int = Field(default=0, ge=0)
    last_error: str = ""

    def lag_seconds(self, at: datetime | None = None) -> float:
        return max(0.0, ((at or now()) - self.event_time).total_seconds())


class IngestOutcome(StrEnum):
    INDEXED = "indexed"
    UPDATED = "updated"
    UNCHANGED = "unchanged"
    RETRIED = "retried"
    DEAD_LETTERED = "dead_lettered"


class IngestResult(Mutable):
    outcome: IngestOutcome
    doc_id: str
    chunks: int = 0
    lag_seconds: float = 0.0
    detail: str = ""


# --------------------------------------------------------------------------- #
# answers
# --------------------------------------------------------------------------- #


class Claim(Frozen):
    text: str
    locators: list[str] = Field(default_factory=list)
    published_at: datetime | None = None


class Contradiction(Frozen):
    """Two chunks about the same subject that disagree, with the newer named.

    Surfaced rather than silently resolved. Picking the newer one and saying
    nothing is right most of the time and indistinguishable from a bug the rest
    of the time.
    """

    subject: str
    newer: str
    older: str
    newer_published_at: datetime
    older_published_at: datetime
    detail: str = ""

    @computed_field  # type: ignore[prop-decorator]
    @property
    def gap_seconds(self) -> float:
        return (self.newer_published_at - self.older_published_at).total_seconds()


class Answer(Mutable):
    question: str
    answer: str = ""
    claims: list[Claim] = Field(default_factory=list)
    contradictions: list[Contradiction] = Field(default_factory=list)
    abstained: bool = False
    from_cache: bool = False
    degraded: bool = False
    degraded_reason: str = ""
    stale_sources: list[str] = Field(default_factory=list)
    newest_evidence_at: datetime | None = None
    oldest_evidence_at: datetime | None = None
    latency_ms: float = 0.0
    model: str = ""
    answered_at: datetime = Field(default_factory=now)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def cited_documents(self) -> list[str]:
        return sorted({loc.split(" § ")[0].split("#")[0] for c in self.claims for loc in c.locators})

    @computed_field  # type: ignore[prop-decorator]
    @property
    def evidence_age_seconds(self) -> float | None:
        if self.newest_evidence_at is None:
            return None
        return max(0.0, (self.answered_at - self.newest_evidence_at).total_seconds())


class CachedAnswer(Mutable):
    """A cached answer, with exactly what would invalidate it.

    The revisions are the point. Keying on the chunk ids alone caches an answer
    that survives the underlying text changing, which is the specific bug this
    whole cache design exists to avoid.
    """

    key: str
    answer: Answer
    chunk_ids: tuple[str, ...]
    doc_ids: tuple[str, ...] = ()
    revisions: dict[str, str]
    created_at: datetime = Field(default_factory=now)
    hits: int = 0


CacheOutcome = Literal["hit", "miss", "invalidated", "expired"]
