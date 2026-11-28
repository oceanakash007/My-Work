"""The data contracts. `AsOf` and the two timestamps are the ones that matter.

A feature store has one hard job: answer "what was the value of this feature at
this instant" in a way that a model trained on the answer will still be right
when it meets production. Everything here exists to make that answerable, and
almost all of it comes down to a distinction that is easy to state and easy to
lose:

**Event time** is when the thing happened. **Created time** is when this system
could first have known it happened.

They are not the same, and the gap between them is not an edge case — it is the
normal state of any feature computed by a batch job. A merchant's risk score for
the first of the month is *about* the first of the month, but the job that
computes it runs on the fourth. A model trained on rows joined by event time
alone has been shown, for every example dated the first, a number that did not
exist until the fourth. It will score beautifully offline and fail in
production, and the failure will look like a modelling problem rather than a
join.

So every feature row carries both timestamps, and every read is bounded by
both. That is the whole design.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

NAME = re.compile(r"^[a-z][a-z0-9_]{1,62}$")


def _valid_name(value: str, what: str) -> str:
    if not NAME.match(value):
        raise ValueError(f"{what} must be lowercase snake_case, 2-63 characters: got {value!r}")
    return value


class ValueType(StrEnum):
    """The types a feature may have.

    Deliberately small. A feature store that accepts arbitrary Python objects
    cannot compare an offline value with an online one, and comparing them is
    how skew is detected — so the type system is narrow enough that equality
    means the same thing on both sides.
    """

    INT = "int"
    FLOAT = "float"
    BOOL = "bool"
    STRING = "string"

    def coerce(self, value: Any) -> Any:  # noqa: PLR0911 - one return per type is the clearest form
        """Read a value as this type, or fail loudly.

        Coercion happens once, at the boundary, and the same function runs for
        the offline and the online path. Two coercion sites is two rounding
        conventions, and a float that is 0.1 offline and 0.09999999 online is a
        skew alert nobody can explain.
        """
        if value is None:
            return None
        if self is ValueType.INT:
            if isinstance(value, bool):
                raise TypeError("a bool is not an int here; declare the feature as bool")
            return int(value)
        if self is ValueType.FLOAT:
            return round(float(value), 9)
        if self is ValueType.BOOL:
            if isinstance(value, str):
                lowered = value.strip().lower()
                if lowered in {"true", "1", "yes"}:
                    return True
                if lowered in {"false", "0", "no"}:
                    return False
                raise ValueError(f"{value!r} is not a boolean")
            return bool(value)
        return str(value)


class Entity(BaseModel):
    """What a feature is about: a customer, a merchant, a device.

    The join key, and the unit the online store is keyed by.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    join_key: str
    description: str = ""
    """Written for whoever inherits this. An entity with no description is an
    entity two teams will define twice, differently."""

    @field_validator("name", "join_key")
    @classmethod
    def _check(cls, value: str) -> str:
        return _valid_name(value, "an entity name and join key")


class Feature(BaseModel):
    """One column, its type, and whether it is derived from personal data."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    dtype: ValueType
    description: str = ""
    pii_derived: bool = False
    """True when the value is computed from personal data.

    Not a value judgement — a routing decision. A PII-derived feature is
    redacted from exports and from any response the caller lacks the scope for.
    It is declared per feature rather than inferred, because inferring it wrongly
    in the permissive direction is a breach and inferring it wrongly in the
    strict direction is a column nobody can use.
    """
    default: Any = None
    """What a *missing* value becomes, if anything.

    Usually nothing. A default silently converts "we have never seen this
    customer" into "this customer has zero transactions", and those are
    different facts: the model can learn from the second and is misled by the
    first. Set it only where the absence genuinely means the value.
    """

    @field_validator("name")
    @classmethod
    def _check(cls, value: str) -> str:
        return _valid_name(value, "a feature name")


class FeatureView(BaseModel):
    """A group of features from one source, keyed by one entity, in time.

    The unit of definition, of versioning and of materialisation.
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    entity: str
    features: tuple[Feature, ...]
    source: str
    """A path, relative to the data root. Parquet or CSV."""

    event_time_column: str = "event_time"
    created_time_column: str = "created_at"
    """The column saying when this row became *knowable*.

    Optional in the file, and that is the dangerous default: a source without it
    is treated as "known the instant it happened", which is true for a
    stream-computed feature and false for every batch job. `strict_bitemporal`
    in the settings turns the omission into an error rather than an assumption.
    """

    ttl: timedelta | None = None
    """How long a value stays valid.

    A feature older than its TTL reads as *missing*, not as stale-but-usable.
    The alternative — serving the last known value forever — means a customer
    who transacted once in 2023 has a 7-day transaction count in 2026, and
    nothing in the data says so.
    """

    online: bool = True
    """Whether this view is materialised for serving."""

    freshness_sla: timedelta | None = None
    """How old a *served* value may be before it is flagged stale.

    Per view, falling back to `online.stale_after`, because one global number
    cannot be right for two views with different pipelines. `customer_profile` is
    written in-stream and anything over an hour old is suspicious;
    `merchant_risk` is *inherently* three days behind, so a global twelve-hour
    window would mark every correctly-served risk score stale and train everyone
    to ignore the flag.

    Deliberately not part of `definition_hash`: it changes what serving *reports*
    about a value, not which value the join returns, so it must not invalidate a
    training set. The distinction is worth keeping — a version that churns on an
    SLA tweak is a version people stop reading.
    """

    owner: str = ""
    tags: tuple[str, ...] = ()
    description: str = ""

    @field_validator("name", "entity")
    @classmethod
    def _check(cls, value: str) -> str:
        return _valid_name(value, "a feature view name and entity")

    @model_validator(mode="after")
    def _sane(self) -> FeatureView:
        if not self.features:
            raise ValueError(f"feature view {self.name} declares no features")
        names = [feature.name for feature in self.features]
        if len(set(names)) != len(names):
            raise ValueError(f"feature view {self.name} declares a feature name twice")
        reserved = {self.event_time_column, self.created_time_column}
        clash = reserved.intersection(names)
        if clash:
            raise ValueError(
                f"feature view {self.name} uses a timestamp column as a feature: {sorted(clash)}"
            )
        if self.ttl is not None and self.ttl.total_seconds() <= 0:
            raise ValueError(f"feature view {self.name} has a non-positive ttl")
        return self

    @property
    def feature_names(self) -> tuple[str, ...]:
        return tuple(feature.name for feature in self.features)

    def feature(self, name: str) -> Feature | None:
        return next((item for item in self.features if item.name == name), None)

    def reference(self, name: str) -> str:
        return f"{self.name}:{name}"

    @property
    def references(self) -> tuple[str, ...]:
        return tuple(self.reference(name) for name in self.feature_names)

    def definition_hash(self) -> str:
        """A hash over everything that changes the *meaning* of the columns.

        Not the owner, not the description, not the tags — a feature's meaning
        does not change when someone fixes a typo in its docstring, and a version
        that churns on prose is a version nobody trusts. The TTL *is* included:
        changing it changes which rows come back.
        """
        payload = {
            "name": self.name,
            "entity": self.entity,
            "source": self.source,
            "event_time_column": self.event_time_column,
            "created_time_column": self.created_time_column,
            "ttl_seconds": None if self.ttl is None else int(self.ttl.total_seconds()),
            "features": [
                {"name": item.name, "dtype": item.dtype.value, "default": item.default}
                for item in self.features
            ],
        }
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]

    @property
    def version(self) -> str:
        return f"{self.name}@{self.definition_hash()}"


class FeatureRef(BaseModel):
    """A `view:feature` reference, parsed once."""

    model_config = ConfigDict(frozen=True)

    view: str
    feature: str

    @staticmethod
    def parse(text: str) -> FeatureRef:
        if text.count(":") != 1:
            raise ValueError(f"a feature reference is 'view:feature', got {text!r}")
        view, feature = text.split(":")
        return FeatureRef(
            view=_valid_name(view, "a view name"), feature=_valid_name(feature, "a feature name")
        )

    def __str__(self) -> str:
        return f"{self.view}:{self.feature}"


class Freshness(StrEnum):
    """How old the value served was, relative to its TTL.

    Three states rather than a boolean, because "stale" and "missing" provoke
    different actions: a stale value may still be worth serving with a warning,
    an absent one never is.
    """

    FRESH = "fresh"
    STALE = "stale"
    MISSING = "missing"


class ServedValue(BaseModel):
    """One served feature: the value, and how much to trust its age."""

    model_config = ConfigDict(frozen=True)

    reference: str
    value: Any = None
    event_time: datetime | None = None
    created_time: datetime | None = None
    freshness: Freshness = Freshness.MISSING
    age_seconds: float | None = None

    @property
    def usable(self) -> bool:
        return self.freshness is not Freshness.MISSING


class FeatureVector(BaseModel):
    """Everything served for one entity in one request.

    Carries `degraded` because a serving path that silently falls back is a
    serving path that lies: a caller comparing today's predictions with
    yesterday's needs to know the features came from somewhere else.
    """

    entity: str
    entity_key: str
    as_of: datetime
    values: dict[str, ServedValue] = Field(default_factory=dict)
    degraded: bool = False
    degraded_reason: str = ""
    source: Literal["online", "offline_fallback"] = "online"

    def plain(self) -> dict[str, Any]:
        return {name: item.value for name, item in self.values.items()}

    @property
    def stale(self) -> list[str]:
        return sorted(name for name, item in self.values.items() if item.freshness is Freshness.STALE)

    @property
    def missing(self) -> list[str]:
        return sorted(name for name, item in self.values.items() if item.freshness is Freshness.MISSING)


class LeakageError(RuntimeError):
    """A join would have used a row that was not knowable at the as-of instant.

    Raised, not warned. A warning in a training pipeline is a line in a log
    nobody reads, and the artefact it produces — a model with an impossible
    feature — outlives the log by months.
    """


class TrainingSet(BaseModel):
    """A point-in-time correct training set, and the provenance to defend it.

    The metadata is not decoration. "Which version of which feature view, over
    which window, with what null rate" is the question asked when a model
    misbehaves in production, and it cannot be answered retrospectively.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    rows: int
    entity: str
    feature_versions: dict[str, str]
    """view name -> `view@hash`, as used for *this* build."""

    as_of_min: datetime
    as_of_max: datetime
    null_rate: dict[str, float]
    expired_rate: dict[str, float]
    """Fraction of rows where the newest arrived value was older than the TTL.

    Separate from the null rate on purpose. All three of these are nulls in the
    training set and they mean different things to different people:

    * **absent** — the entity has no rows at all. It is new. Nothing to fix.
    * **expired** — rows exist and arrived, but the newest is older than the TTL.
      Either the TTL is too tight or the job's *cadence* has slipped.
    * **unknowable** — a row that would be in range exists but had not arrived
      yet. The job's *latency* is the problem.

    Rolling them into one null rate loses the diagnosis, and the diagnosis is the
    only actionable part.
    """

    unknowable_rate: dict[str, float] = Field(default_factory=dict)
    """Fraction of rows whose value existed but had not arrived yet.

    Where the two conditions overlap — a row in range that has not arrived, and an
    arrived row that has expired — the row counts as **unknowable**, not expired.
    Both descriptions are true; latency is the cause and the pipeline is the
    remedy, so that is what the number points at. The rule is stated here because
    the alternative is that it gets decided by the order of two `if`s.
    """

    built_at: datetime = Field(default_factory=lambda: datetime.now(tz=UTC))
    fstore_version: str = "0.1.0"
    spine_hash: str = ""

    def summary(self) -> dict[str, Any]:
        return {
            "rows": self.rows,
            "entity": self.entity,
            "window": [self.as_of_min.isoformat(), self.as_of_max.isoformat()],
            "feature_versions": self.feature_versions,
            "null_rate": {key: round(value, 4) for key, value in self.null_rate.items()},
            "expired_rate": {key: round(value, 4) for key, value in self.expired_rate.items()},
            "unknowable_rate": {key: round(value, 4) for key, value in self.unknowable_rate.items()},
            "spine_hash": self.spine_hash,
        }


class SkewReport(BaseModel):
    """The offline value and the online value for the same instant, compared.

    The comparison is the point of the whole repository: two code paths that are
    *supposed* to agree, checked rather than assumed.
    """

    checked: int = 0
    mismatches: list[dict[str, Any]] = Field(default_factory=list)
    missing_online: list[dict[str, Any]] = Field(default_factory=list)

    @property
    def rate(self) -> float:
        return 0.0 if self.checked == 0 else len(self.mismatches) / self.checked

    @property
    def ok(self) -> bool:
        return not self.mismatches and not self.missing_online
