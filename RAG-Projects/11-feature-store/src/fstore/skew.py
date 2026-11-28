"""Training/serving skew: compute both sides for the same instant and compare.

This is the check that would have caught most of the incidents this kind of system
produces, and it is worth being precise about what it can and cannot see.

**What it catches.** Anything that makes the two *paths* differ: a materialisation
that published the wrong column, a type coerced in one path and not the other, a
float rounded differently, a null replaced by a default on one side, a view
version that changed offline but was never re-materialised, a value overwritten by
a late backfill.

**What it cannot catch.** A wrong point-in-time query. Both paths call the same
join — deliberately, because that is what keeps them equal — so a bug in the join
produces two identical wrong answers and a clean skew report. Nothing about
comparing two callers of one function can validate the function; that is what the
golden set in `fstore/eval` is for, with expected values computed by hand.

Saying so in the module rather than in a design document matters, because a clean
skew report is exactly the artefact someone will point at to argue the store is
correct.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd

from fstore.logging_setup import get_logger
from fstore.models import SkewReport, ValueType
from fstore.offline.asof import asof_join
from fstore.offline.training import TrainingBuilder
from fstore.registry import Registry
from fstore.serving import FeatureServer
from fstore.settings import Settings
from fstore.telemetry import SKEW

log = get_logger(__name__)

# Floats are compared with a tolerance, and the tolerance is *tight*: the two
# paths coerce through the same `ValueType.coerce`, so anything beyond float
# repr noise is a real difference. A generous tolerance here is how a genuine
# unit mismatch -- pence against pounds -- passes a skew check.
FLOAT_TOLERANCE = 1e-9


def compare(
    settings: Settings,
    registry: Registry,
    builder: TrainingBuilder,
    server: FeatureServer,
    *,
    view_name: str,
    keys: list[str] | None = None,
    as_of: datetime | None = None,
    limit: int = 200,
) -> SkewReport:
    """Offline against online, for one view, at one instant."""
    view = registry.view(view_name)
    entity = registry.entity(view.entity)
    instant = pd.Timestamp(as_of or pd.Timestamp.now(tz="UTC"))
    if instant.tzinfo is None:
        instant = instant.tz_localize("UTC")

    features = builder.prepared(view)
    if keys is None:
        keys = sorted({str(key) for key in features[entity.join_key].unique()})[:limit]

    spine = pd.DataFrame({entity.join_key: keys, "as_of": [instant] * len(keys)})
    offline = asof_join(
        spine,
        features,
        view,
        entity.join_key,
        as_of_column="as_of",
        refuse_leakage=settings.offline.refuse_leakage,
    ).frame

    vectors = {
        vector.entity_key: vector
        for vector in server.get(
            view.entity,
            keys,
            list(view.references),
            as_of=instant.to_pydatetime(),
            # The comparison needs every column, including the PII-derived ones:
            # a skew check that cannot see a column cannot check it, and "we do
            # not verify the sensitive features" is not a position to hold by
            # accident.
            scopes=frozenset({settings.redaction.pii_scope}),
        )
    }

    report = SkewReport()
    for position in range(len(offline)):
        row = offline.iloc[position]
        key = str(row[entity.join_key])
        vector = vectors.get(key)
        for name in view.feature_names:
            reference = view.reference(name)
            feature = view.feature(name)
            expected = row[reference]
            expected = None if pd.isna(expected) else expected
            offline_missing = pd.isna(row["__event_time"])

            served = None if vector is None else vector.values.get(reference)
            if served is None or not served.usable:
                if not offline_missing and expected is not None:
                    report.missing_online.append(
                        {
                            "key": key,
                            "reference": reference,
                            "offline": _plain(expected),
                            "detail": "offline has a knowable value and the online store does not; "
                            "usually a materialisation that has not run since the source landed",
                        }
                    )
                report.checked += 1
                continue

            report.checked += 1
            if not _equal(expected, served.value, None if feature is None else feature.dtype):
                report.mismatches.append(
                    {
                        "key": key,
                        "reference": reference,
                        "offline": _plain(expected),
                        "online": _plain(served.value),
                        "online_event_time": None
                        if served.event_time is None
                        else served.event_time.isoformat(),
                        "offline_event_time": None
                        if offline_missing
                        else pd.Timestamp(row["__event_time"]).isoformat(),
                    }
                )
                SKEW.labels(view=view.name).inc()

    log.info(
        "skew_checked",
        view=view.name,
        as_of=instant.isoformat(),
        checked=report.checked,
        mismatches=len(report.mismatches),
        missing_online=len(report.missing_online),
    )
    return report


def _equal(offline: Any, online: Any, dtype: ValueType | None) -> bool:
    if offline is None and online is None:
        return True
    if offline is None or online is None:
        return False
    if dtype is ValueType.FLOAT:
        return abs(float(offline) - float(online)) <= FLOAT_TOLERANCE
    if dtype is ValueType.INT:
        return int(offline) == int(online)
    if dtype is ValueType.BOOL:
        return bool(offline) is bool(online)
    return str(offline) == str(online)


def _plain(value: Any) -> Any:
    """JSON-safe, and *lossless* for the values this store holds.

    `str()` on a numpy float loses nothing visible and everything comparable, so a
    skew report rendered through it would show `0.66` against `0.66` for two
    different numbers.
    """
    if value is None:
        return None
    if hasattr(value, "item"):
        return value.item()
    return value
