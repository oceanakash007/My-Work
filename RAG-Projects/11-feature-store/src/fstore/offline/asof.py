"""The point-in-time join. Everything else in this repository serves this file.

The question is: for entity *E* at instant *T*, what was the value of feature
*F*? And the answer has to satisfy three conditions at once, any one of which is
easy to get right alone:

1.  **The event had happened.** `event_time <= T`. Obvious, and the only one most
    implementations get.
2.  **We could have known it.** `created_time <= T`. A row describing last Monday
    that arrived on Thursday did not exist on Tuesday, and a training example
    dated Tuesday that contains it has been shown the future. This is the
    condition that turns a good offline metric into a production failure.
3.  **It had not expired.** `T - event_time <= ttl`. A 7-day transaction count
    from eleven months ago is not a stale 7-day count, it is not a 7-day count at
    all.

Among the rows that satisfy all three, the answer is the one with the greatest
`event_time`, and among those the greatest `created_time` — the most recent
statement about the most recent moment. The second half of that tie-break is the
restatement rule: if a value was corrected, a read after the correction sees the
correction and a read before it sees the original, and both are right.

Why not `pandas.merge_asof`: it joins on *one* ordered key. The condition above
is a filter on two timestamps followed by an ordered pick, and expressing it as
a single `merge_asof` requires pre-filtering the feature frame per spine row —
which is the loop `merge_asof` was supposed to avoid. What this module does
instead is sort once, then use `searchsorted` per spine row over the entity's
slice: O(n log n) to sort and O(log n) per lookup, no Python loop over feature
rows, and — the part that matters — a condition you can read.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

from fstore.logging_setup import get_logger
from fstore.models import FeatureView, LeakageError

log = get_logger(__name__)

# Sentinel for "this source has no created_time column". Kept as a constant so
# the three places that care about it cannot disagree.
NO_CREATED_TIME = "__event_time_is_creation__"


@dataclass(frozen=True)
class AsOfResult:
    """The joined values, plus why each one is missing where it is.

    `expired` and `unknowable` are counted separately from plain absence because
    they mean different things to different people: a high `expired` count is a
    TTL or a pipeline-cadence problem, a high `unknowable` count is a pipeline
    *latency* problem, and a high `absent` count means the entity is new. Rolling
    them into one null rate loses the diagnosis.
    """

    frame: pd.DataFrame
    absent: dict[str, int]
    expired: dict[str, int]
    unknowable: dict[str, int]
    rows: int

    def rate(self, counts: dict[str, int]) -> dict[str, float]:
        return {key: (0.0 if self.rows == 0 else value / self.rows) for key, value in counts.items()}


def _naive_utc_array(series: pd.Series) -> np.ndarray:
    """A tz-aware UTC series as `datetime64[ns]`, converted once and explicitly.

    numpy's `datetime64` carries no timezone, so handing it a tz-aware value is
    at best a warning and at worst a silent shift. Every comparison in this file
    happens between arrays produced here, so the conversion is done in one place,
    after `_require_utc` has already established that both sides *are* UTC —
    which is what makes dropping the marker safe rather than convenient.
    """
    out: np.ndarray = series.dt.tz_convert("UTC").dt.tz_localize(None).to_numpy(dtype="datetime64[ns]")
    return out


def _require_utc(series: pd.Series, what: str) -> pd.Series:
    """Every timestamp is tz-aware UTC, or the comparison is a coin toss.

    A naive timestamp compared with an aware one raises in pandas; worse, two
    naive timestamps from different sources compare *successfully* and wrongly
    when one was written in local time. Since the whole file is about which of
    two instants came first, an ambiguous instant is not something to normalise
    quietly.
    """
    converted = pd.to_datetime(series, utc=False, errors="raise")
    if not isinstance(converted.dtype, pd.DatetimeTZDtype):
        raise ValueError(
            f"{what} has no timezone. Every timestamp in a feature store is UTC and tz-aware: "
            "a naive timestamp silently compares wrongly against an aware one, and this file "
            "does nothing but compare instants."
        )
    return converted.dt.tz_convert("UTC")


def prepare_features(
    frame: pd.DataFrame,
    view: FeatureView,
    join_key: str,
    *,
    strict_bitemporal: bool = True,
) -> pd.DataFrame:
    """Normalise a source frame into the shape the join needs.

    Sorted by (key, event_time, created_time) once, here, so the join can rely on
    the order and `searchsorted` is valid. Sorting inside the per-row lookup is
    how an O(n log n) join becomes O(n² log n) without anybody noticing until the
    spine has a million rows.
    """
    if join_key not in frame.columns:
        raise ValueError(f"{view.name}: source has no join key column {join_key!r}")
    if view.event_time_column not in frame.columns:
        raise ValueError(f"{view.name}: source has no event time column {view.event_time_column!r}")

    out = frame.copy()
    out[view.event_time_column] = _require_utc(
        out[view.event_time_column], f"{view.name}.{view.event_time_column}"
    )

    if view.created_time_column in out.columns:
        out[view.created_time_column] = _require_utc(
            out[view.created_time_column], f"{view.name}.{view.created_time_column}"
        )
        late = out[view.created_time_column] < out[view.event_time_column]
        if late.any():
            # Not fatal, but never silent: a row that "arrived" before it
            # happened means one of the two columns is being written wrongly, and
            # every point-in-time read of this view is suspect until it is fixed.
            log.warning(
                "created_before_event",
                view=view.name,
                rows=int(late.sum()),
                detail="created_time precedes event_time; one of the two columns is wrong",
            )
    elif strict_bitemporal:
        raise ValueError(
            f"{view.name}: source has no {view.created_time_column!r} column. Without it this store "
            "would have to assume every value was knowable the instant it happened, which is true "
            "of a streaming feature and false of every batch job. Add the column, or set "
            "`offline.strict_bitemporal: false` and accept that assumption knowingly."
        )
    else:
        log.warning(
            "assuming_zero_latency",
            view=view.name,
            detail="no created_time column; treating event_time as the creation time",
        )
        out[view.created_time_column] = out[view.event_time_column]

    keep = [join_key, view.event_time_column, view.created_time_column, *view.feature_names]
    unknown = [name for name in view.feature_names if name not in out.columns]
    if unknown:
        raise ValueError(f"{view.name}: source is missing declared feature columns {unknown}")
    out = out.loc[:, keep]

    # Two rows that agree on the key and on *both* timestamps are two statements
    # about one moment, made at one moment. If they also agree on every value they
    # are a harmless duplicate and one of them is dropped. If they disagree, the
    # source cannot say which is later and there is no honest way to choose:
    #
    #   * picking by file order means a compaction job that rewrites a partition
    #     changes a training set, silently, with nothing in the data different;
    #   * picking the larger value invents a rule the data does not contain.
    #
    # So it is refused, by analogy with every other contradiction in this
    # repository: say what disagrees and stop. This was found by a test asserting
    # the join was deterministic under row reordering — it was not, and the fix is
    # not a tie-break but a refusal.
    keys = [join_key, view.event_time_column, view.created_time_column]
    before = len(out)
    out = out.drop_duplicates()
    if before != len(out):
        log.info("dropped_exact_duplicates", view=view.name, rows=before - len(out))
    ambiguous = out[out.duplicated(subset=keys, keep=False)]
    if not ambiguous.empty:
        example = ambiguous.iloc[0]
        raise ValueError(
            f"{view.name}: {len(ambiguous)} row(s) share an entity, an event time and a creation time "
            f"while disagreeing on a value — e.g. {join_key}={example[join_key]!r} at "
            f"{example[view.event_time_column]}. The source cannot say which of them is later, so "
            "there is no reproducible answer: picking by file order means a compaction job changes a "
            "training set. Deduplicate at the source, or give the rows distinct creation times."
        )

    out["__row"] = np.arange(len(out), dtype=np.int64)
    out = out.sort_values([join_key, view.event_time_column, view.created_time_column, "__row"])
    return out.reset_index(drop=True)


def asof_join(
    spine: pd.DataFrame,
    features: pd.DataFrame,
    view: FeatureView,
    join_key: str,
    *,
    as_of_column: str = "as_of",
    ttl: timedelta | None = None,
    refuse_leakage: bool = True,
) -> AsOfResult:
    """Attach `view`'s features to `spine` as they stood at each row's `as_of`.

    `spine` needs the join key and the as-of instant; anything else it carries
    (labels, ids, other features) is passed through untouched.

    `refuse_leakage=True` re-checks the result rather than trusting the
    implementation: for every attached value, the row it came from must satisfy
    all three conditions. That looks redundant — the query just applied them —
    and it is exactly the redundancy worth paying for. The failure mode being
    guarded against is not "the conditions are wrong", it is "someone changed the
    index arithmetic and every test still passed because every test used
    well-behaved data". The check is over the *output*, so it cannot share a bug
    with the query.
    """
    if join_key not in spine.columns:
        raise ValueError(f"spine has no join key column {join_key!r}")
    if as_of_column not in spine.columns:
        raise ValueError(f"spine has no as-of column {as_of_column!r}")

    ttl = view.ttl if ttl is None else ttl
    event_column, created_column = view.event_time_column, view.created_time_column
    names = view.feature_names

    result = spine.copy().reset_index(drop=True)
    result[as_of_column] = _require_utc(result[as_of_column], f"spine.{as_of_column}")

    absent = dict.fromkeys(names, 0)
    expired = dict.fromkeys(names, 0)
    unknowable = dict.fromkeys(names, 0)

    # Per-entity slices, so a lookup searches one entity's history rather than
    # the whole table.
    slices: dict[Any, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for key, group in features.groupby(join_key, sort=False):
        slices[key] = (
            _naive_utc_array(group[event_column]),
            _naive_utc_array(group[created_column]),
            group.index.to_numpy(),
        )

    chosen: list[int] = []
    reasons: list[str] = []
    as_of_values = _naive_utc_array(result[as_of_column])
    for key, as_of in zip(result[join_key].to_numpy(), as_of_values, strict=True):
        found, reason = _pick(slices.get(key), as_of, ttl)
        chosen.append(found)
        reasons.append(reason)

    taken = np.asarray(chosen, dtype=np.int64)
    for name in names:
        feature = view.feature(name)
        values = features[name].to_numpy()
        column: list[Any] = []
        for position, reason in zip(taken, reasons, strict=True):
            if position < 0:
                if reason == "expired":
                    expired[name] += 1
                elif reason == "unknowable":
                    unknowable[name] += 1
                else:
                    absent[name] += 1
                column.append(None if feature is None else feature.default)
            else:
                column.append(values[position])
        result[view.reference(name)] = pd.Series(column, dtype="object").map(
            lambda value, dtype=None if feature is None else feature.dtype: (
                value if dtype is None or value is None else dtype.coerce(value)
            )
        )

    # Kept for the leakage audit below and for `di`-style explanations; dropped
    # before the frame is handed out.
    result["__event_time"] = [
        pd.NaT if position < 0 else features[event_column].iloc[position] for position in taken
    ]
    result["__created_time"] = [
        pd.NaT if position < 0 else features[created_column].iloc[position] for position in taken
    ]

    if refuse_leakage:
        _audit(result, as_of_column, ttl, view.name)

    log.info(
        "asof_joined",
        view=view.name,
        rows=len(result),
        matched=int((taken >= 0).sum()),
        absent=sum(absent.values()) // max(len(names), 1),
        expired=sum(expired.values()) // max(len(names), 1),
        unknowable=sum(unknowable.values()) // max(len(names), 1),
    )
    return AsOfResult(frame=result, absent=absent, expired=expired, unknowable=unknowable, rows=len(result))


def _pick(
    entity_slice: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
    as_of: np.datetime64,
    ttl: timedelta | None,
) -> tuple[int, str]:
    """The row to use for one (entity, instant), or -1 and the reason why not.

    The reason matters as much as the answer. "No value" and "a value that was
    not knowable yet" and "a value that had expired" send three different people
    to three different dashboards.
    """
    if entity_slice is None:
        return -1, "absent"
    events, createds, positions = entity_slice

    # Condition 1, vectorised: the slice is sorted by event_time, so everything
    # left of the insertion point has happened.
    end = int(np.searchsorted(events, as_of, side="right"))
    if end == 0:
        return -1, "absent"

    # Conditions 2 and 3 over the candidates, walking back from the most recent
    # event. The walk is bounded in practice -- it stops at the first row that was
    # knowable -- and it is the only way to express "most recent event that was
    # also knowable" without materialising a mask per spine row.
    horizon = None if ttl is None else as_of - np.timedelta64(int(ttl.total_seconds()), "s")
    saw_unknowable = False
    index = end - 1
    while index >= 0:
        event = events[index]
        if horizon is not None and event < horizon:
            # Sorted by event_time, so everything further back is older still.
            #
            # `saw_unknowable` wins when both apply -- a row inside the TTL window
            # exists but has not arrived, *and* the newest arrived row has expired.
            # Both descriptions are true; latency is the cause and the pipeline is
            # the remedy, so that is what the count points at. Stated here and in
            # `TrainingSet.unknowable_rate` because otherwise it is decided by the
            # order of two `if`s and nobody knows it was decided at all.
            return -1, ("unknowable" if saw_unknowable else "expired")
        # Among rows sharing this event_time, take the latest one that was
        # knowable: that is the restatement rule.
        start = index
        while start > 0 and events[start - 1] == event:
            start -= 1
        best = -1
        for candidate in range(index, start - 1, -1):
            if createds[candidate] <= as_of:
                best = candidate
                break
        if best >= 0:
            return int(positions[best]), "ok"
        saw_unknowable = True
        index = start - 1
    return -1, ("unknowable" if saw_unknowable else "absent")


def _audit(frame: pd.DataFrame, as_of_column: str, ttl: timedelta | None, view: str) -> None:
    """Re-check the output against the three conditions. Raise, never warn.

    This is deliberately written against the *result* rather than sharing any
    code with the query above, so a bug in the index arithmetic cannot satisfy
    both. It is cheap, it is vectorised, and it is the difference between a
    repository that claims point-in-time correctness and one that demonstrates it
    on every build.
    """
    matched = frame["__event_time"].notna()
    if not matched.any():
        return
    as_of = frame.loc[matched, as_of_column]
    events = frame.loc[matched, "__event_time"]
    createds = frame.loc[matched, "__created_time"]

    future_event = events > as_of
    if future_event.any():
        first = frame.loc[matched][future_event].iloc[0]
        raise LeakageError(
            f"{view}: {int(future_event.sum())} row(s) used a feature whose event_time is after the "
            f"as-of instant (e.g. event {first['__event_time']} for as-of {first[as_of_column]})"
        )
    future_knowledge = createds > as_of
    if future_knowledge.any():
        first = frame.loc[matched][future_knowledge].iloc[0]
        raise LeakageError(
            f"{view}: {int(future_knowledge.sum())} row(s) used a feature that had not arrived yet — "
            f"created {first['__created_time']} but read as of {first[as_of_column]}. This is the "
            "failure that makes an offline metric better than production."
        )
    if ttl is not None:
        age = (as_of - events).dt.total_seconds()
        too_old = age > ttl.total_seconds()
        if too_old.any():
            first = frame.loc[matched][too_old].iloc[0]
            raise LeakageError(
                f"{view}: {int(too_old.sum())} row(s) used a value older than the {ttl} TTL "
                f"(event {first['__event_time']} read as of {first[as_of_column]})"
            )


def naive_join(
    spine: pd.DataFrame,
    features: pd.DataFrame,
    view: FeatureView,
    join_key: str,
    *,
    as_of_column: str = "as_of",
) -> pd.DataFrame:
    """The join everybody writes first: latest row by event_time, and nothing else.

    Kept, exercised and documented **because it is wrong**. It is here for
    `scripts/leakage_demo.py`, which trains on both and shows that this one
    produces the better offline metric — the reason this mistake survives review.
    Never call it from the library path; `refuse_leakage` exists to catch it if
    anyone tries.
    """
    event_column = view.event_time_column
    result = spine.copy().reset_index(drop=True)
    result[as_of_column] = _require_utc(result[as_of_column], f"spine.{as_of_column}")
    slices = {
        key: (_naive_utc_array(group[event_column]), group.index.to_numpy())
        for key, group in features.groupby(join_key, sort=False)
    }
    taken: list[int] = []
    for key, as_of in zip(result[join_key].to_numpy(), _naive_utc_array(result[as_of_column]), strict=True):
        entity_slice = slices.get(key)
        if entity_slice is None:
            taken.append(-1)
            continue
        events, positions = entity_slice
        end = int(np.searchsorted(events, as_of, side="right"))
        taken.append(-1 if end == 0 else int(positions[end - 1]))
    for name in view.feature_names:
        values = features[name].to_numpy()
        result[view.reference(name)] = [None if position < 0 else values[position] for position in taken]
    return result


def as_of_now() -> datetime:
    """The current instant, tz-aware, in one place.

    `datetime.now()` without a timezone is the naive-timestamp bug in another
    costume, and a module that imports it is a module that will eventually
    compare it with a feature's `event_time`.
    """
    return pd.Timestamp.now(tz="UTC").to_pydatetime()
