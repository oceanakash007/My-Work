"""Building a training set: many views, one spine, one provenance record.

The spine is the list of decisions: one row per (entity, instant) that a model
will be asked about, plus whatever label goes with it. Features are attached to
it — never the other way round. Starting from the feature tables and joining
labels on is how a row appears for an instant at which no decision was made, and
those rows are pure noise that the model will happily fit.

Two views keyed by *different* entities in one training set (a customer feature
and a merchant feature on the same transaction) is the normal case and is handled
by joining each view on its own key against the same as-of column. What is not
handled, deliberately, is a spine with no as-of column: `now()` as a default
would produce a training set whose rows all leak everything, and it would do so
silently.
"""

from __future__ import annotations

import hashlib
from datetime import timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from fstore.logging_setup import get_logger
from fstore.models import FeatureView, LeakageError, TrainingSet
from fstore.offline.asof import asof_join, naive_join, prepare_features
from fstore.registry import Registry
from fstore.settings import Settings
from fstore.telemetry import LEAKAGE_REFUSED, TRAINING_ROWS

log = get_logger(__name__)


def _plain(value: Any) -> Any:
    """A numpy scalar as a Python one.

    `numpy.float64(0.0215)` printed in a terminal reads as `np.float64(0.0215)`,
    and serialised to JSON it raises. Converting at the boundary is cheaper than
    every consumer remembering to.
    """
    if value is None:
        return None
    if hasattr(value, "item"):
        return value.item()
    return value


def _compact(value: timedelta) -> str:
    """`8d` rather than `8 days, 0:00:00` — the form the registry uses."""
    seconds = int(value.total_seconds())
    for unit, size in (("d", 86400), ("h", 3600), ("m", 60)):
        if seconds % size == 0 and seconds >= size:
            return f"{seconds // size}{unit}"
    return f"{seconds}s"


def read_source(root: Path, source: str) -> pd.DataFrame:
    """Read a source by extension. Parquet or CSV, and nothing clever.

    A CSV read without explicit parsing turns a timestamp into a string, and a
    string compared with a timestamp is either an exception or -- worse -- a
    lexicographic comparison that happens to work for ISO dates and fails for
    everything else. So CSV timestamps are parsed here, once.
    """
    path = root / source
    if not path.exists():
        raise FileNotFoundError(f"source {source} not found under {root}")
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if path.suffix in {".csv", ".tsv"}:
        separator = "," if path.suffix == ".csv" else "\t"
        frame = pd.read_csv(path, sep=separator)
        for column in frame.columns:
            if column.endswith(("_time", "_at", "time", "as_of")):
                frame[column] = pd.to_datetime(frame[column], utc=True, errors="raise")
        return frame
    raise ValueError(f"unsupported source type {path.suffix!r}; use .parquet or .csv")


def spine_hash(spine: pd.DataFrame, keys: list[str], as_of_column: str) -> str:
    """A hash of *what was asked*, not of the whole frame.

    Only the keys and the instants: a spine carrying an extra scratch column is
    the same set of questions, and a provenance record that changes when someone
    adds a comment column is a record nobody compares.
    """
    columns = [column for column in [*keys, as_of_column] if column in spine.columns]
    canonical = spine.loc[:, columns].sort_values(columns).to_csv(index=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


class TrainingBuilder:
    """Attach point-in-time correct features to a spine."""

    def __init__(self, settings: Settings, registry: Registry) -> None:
        self.settings = settings
        self.registry = registry
        self._cache: dict[str, pd.DataFrame] = {}

    def prepared(self, view: FeatureView) -> pd.DataFrame:
        """A source, normalised and sorted — cached per view for one build.

        The cache is per builder, not global. A long-lived process holding a
        prepared frame would serve yesterday's source file after tonight's
        refresh, which is the sort of staleness that produces a training set
        nobody can reproduce.
        """
        if view.name not in self._cache:
            entity = self.registry.entity(view.entity)
            frame = read_source(self.settings.data_root, view.source)
            self._cache[view.name] = prepare_features(
                frame,
                view,
                entity.join_key,
                strict_bitemporal=self.settings.offline.strict_bitemporal,
            )
        return self._cache[view.name]

    def build(
        self,
        spine: pd.DataFrame,
        references: list[str],
        *,
        as_of_column: str = "as_of",
        naive: bool = False,
    ) -> tuple[pd.DataFrame, TrainingSet]:
        """The training set, and the provenance to defend it.

        `naive=True` builds the *wrong* thing on purpose — the join that ignores
        `created_at` — for the demonstration in `scripts/leakage_demo.py`. It is a
        parameter rather than a separate code path so that the comparison is
        between two joins over one pipeline, and not between two pipelines.
        """
        if len(spine) > self.settings.offline.max_spine_rows:
            raise ValueError(
                f"spine has {len(spine)} rows, above max_spine_rows="
                f"{self.settings.offline.max_spine_rows}. Raise the limit knowingly: this join holds "
                "every source in memory."
            )
        if as_of_column not in spine.columns:
            raise ValueError(
                f"the spine has no {as_of_column!r} column. There is no default: 'now' would produce "
                "a training set in which every row sees everything, and it would look fine."
            )

        expanded = self.registry.expand(references)
        grouped = self.registry.resolve(expanded)

        frame = spine.copy().reset_index(drop=True)
        versions: dict[str, str] = {}
        null_rate: dict[str, float] = {}
        expired_rate: dict[str, float] = {}
        unknowable_rate: dict[str, float] = {}
        entities_seen: list[str] = []

        for view_name, refs in grouped.items():
            view = self.registry.view(view_name)
            entity = self.registry.entity(view.entity)
            entities_seen.append(view.entity)
            features = self.prepared(view)
            wanted = [reference.feature for reference in refs]

            if naive:
                joined = naive_join(frame, features, view, entity.join_key, as_of_column=as_of_column)
                keep = [view.reference(name) for name in wanted]
                frame = joined.loc[:, [*frame.columns, *keep]]
                versions[view.name] = f"{view.name}@NAIVE-JOIN-NOT-POINT-IN-TIME"
                for name in wanted:
                    column = frame[view.reference(name)]
                    null_rate[view.reference(name)] = float(column.isna().mean())
                    expired_rate[view.reference(name)] = 0.0
                    unknowable_rate[view.reference(name)] = 0.0
                continue

            try:
                result = asof_join(
                    frame,
                    features,
                    view,
                    entity.join_key,
                    as_of_column=as_of_column,
                    refuse_leakage=self.settings.offline.refuse_leakage,
                )
            except LeakageError:
                LEAKAGE_REFUSED.labels(view=view.name).inc()
                raise

            keep = [view.reference(name) for name in wanted]
            frame = result.frame.loc[:, [*frame.columns, *keep]]
            versions[view.name] = view.version
            rows = max(result.rows, 1)
            for name in wanted:
                reference = view.reference(name)
                null_rate[reference] = (
                    result.absent[name] + result.expired[name] + result.unknowable[name]
                ) / rows
                expired_rate[reference] = result.expired[name] / rows
                unknowable_rate[reference] = result.unknowable[name] / rows

        as_of = pd.to_datetime(frame[as_of_column], utc=True)
        metadata = TrainingSet(
            rows=len(frame),
            entity="+".join(sorted(set(entities_seen))),
            feature_versions=versions,
            as_of_min=as_of.min().to_pydatetime(),
            as_of_max=as_of.max().to_pydatetime(),
            null_rate=null_rate,
            expired_rate=expired_rate,
            unknowable_rate=unknowable_rate,
            spine_hash=spine_hash(
                spine,
                [self.registry.entity(name).join_key for name in sorted(set(entities_seen))],
                as_of_column,
            ),
        )
        TRAINING_ROWS.inc(len(frame))
        log.info(
            "training_set_built",
            rows=len(frame),
            views=sorted(versions),
            naive=naive,
            worst_null_rate=round(max(null_rate.values(), default=0.0), 4),
        )
        return frame, metadata

    def explain(
        self,
        reference: str,
        key: str,
        as_of: pd.Timestamp,
    ) -> dict[str, Any]:
        """Why one value is what it is: the row chosen, and the ones rejected.

        The question asked when a feature looks wrong, and the answer is almost
        never "the join is broken" -- it is "the row you expected arrived four
        hours later than you think". Showing the rejected candidates *with their
        rejection reason* answers that in one command instead of an afternoon.

        **The value comes from the join, not from the listing below.** The first
        version of this method worked out the answer itself -- filter the
        candidates, take the last eligible one -- which read as the obvious
        implementation and was a second copy of the selection rule. It cost
        nothing until the evaluation harness began reading `explain` for its
        point-in-time cases, at which point the gate was measuring this method and
        not the join that builds training sets. Removing the tie-break from the
        join left all thirty-three cases passing.

        So the value is obtained by running the real join over a one-row spine.
        The candidate list stays, because listing the *rejected* rows with their
        reasons is this method's actual job, and a cross-check between the two is
        a test (`test_explain_agrees_with_the_join`) rather than a duplicate rule.
        """
        parsed = self.registry.resolve([reference])
        view = self.registry.view(next(iter(parsed)))
        entity = self.registry.entity(view.entity)
        feature = reference.split(":")[1]
        features = self.prepared(view)
        as_of = pd.Timestamp(as_of).tz_convert("UTC") if as_of.tzinfo else pd.Timestamp(as_of, tz="UTC")

        history = features[features[entity.join_key] == key]
        candidates: list[dict[str, Any]] = []
        boundary = 0  # index of the first candidate after the as-of instant
        for row in history.itertuples():
            event = pd.Timestamp(getattr(row, view.event_time_column))
            created = pd.Timestamp(getattr(row, view.created_time_column))
            if event > as_of:
                verdict = "rejected: had not happened yet"
            elif created > as_of:
                verdict = "rejected: had not arrived yet"
            elif view.ttl is not None and (as_of - event) > view.ttl:
                verdict = f"rejected: older than the {_compact(view.ttl)} ttl"
            else:
                verdict = "eligible"
            candidates.append(
                {
                    "event_time": event.isoformat(),
                    "created_time": created.isoformat(),
                    "value": _plain(getattr(row, feature)),
                    "verdict": verdict,
                }
            )
            if event <= as_of:
                boundary = len(candidates)

        # The answer, from the join itself.
        joined = asof_join(
            pd.DataFrame({entity.join_key: [key], "as_of": [as_of]}),
            features,
            view,
            entity.join_key,
            as_of_column="as_of",
            refuse_leakage=self.settings.offline.refuse_leakage,
        ).frame
        value = joined[reference].iloc[0]
        value = None if pd.isna(value) else _plain(value)
        chosen_event = joined["__event_time"].iloc[0]
        chosen = None
        if not pd.isna(chosen_event):
            chosen = {
                "event_time": pd.Timestamp(chosen_event).isoformat(),
                "created_time": pd.Timestamp(joined["__created_time"].iloc[0]).isoformat(),
                "value": value,
                "verdict": "chosen",
            }

        eligible = [item for item in candidates if item["verdict"] == "eligible"]
        return {
            "reference": reference,
            "entity": view.entity,
            "key": key,
            "as_of": as_of.isoformat(),
            "ttl": None if view.ttl is None else _compact(view.ttl),
            "chosen": chosen,
            "value": value,
            "eligible_candidates": len(eligible),
            # The rows *around* the instant, not the last twelve in the file. The
            # first version sliced `candidates[-12:]`, which for a source that
            # extends past the as-of instant showed twelve rows all rejected as
            # "had not happened yet" -- every one of them useless, and none of them
            # the row actually chosen. What a reader needs is the recent history
            # plus the first row or two just out of reach, because "the value you
            # expected arrives four hours from now" is the usual answer.
            "candidates": candidates[max(boundary - 10, 0) : boundary + 2],
            "rejected_as_unknowable": sum(
                1 for item in candidates if item["verdict"] == "rejected: had not arrived yet"
            ),
        }
