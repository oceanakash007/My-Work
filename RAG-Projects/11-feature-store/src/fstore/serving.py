"""Serving: online reads, staleness policy, PII scoping, graceful degradation.

Three decisions live here, and each one is the sort that gets made implicitly and
then cannot be found later.

**A stale value is served with a flag, not silently.** `online.serve_stale` picks
between serving it and withholding it, and either is defensible — but the flag is
not optional. A caller that cannot tell a fresh feature from a two-day-old one
cannot decide whether to trust the prediction, and "the model degraded last
Tuesday" then has no explanation.

**Falling back to the offline source is recorded.** When the online store is
unavailable the offline path can answer the same question, slowly. That is much
better than failing — and a response that does not say it came from the fallback
is a response that quietly changes its own latency and freshness characteristics
mid-incident.

**A PII-derived feature is withheld unless the caller has the scope.** Not
hashed, not blanked to zero: absent, with the reference listed in `withheld` so
the caller knows a feature was suppressed rather than missing. A zero looks like
data.
"""

from __future__ import annotations

import time
from datetime import UTC, datetime, timedelta
from typing import Any

import pandas as pd

from fstore.logging_setup import get_logger
from fstore.models import FeatureVector, Freshness, ServedValue
from fstore.offline.training import TrainingBuilder
from fstore.online.store import OnlineStore, OnlineStoreUnavailableError
from fstore.registry import Registry
from fstore.settings import Settings
from fstore.telemetry import DEGRADED, SERVE_LATENCY, SERVED

log = get_logger(__name__)


class FeatureServer:
    """Reads features for serving, with the policies above applied in one place."""

    def __init__(
        self,
        settings: Settings,
        registry: Registry,
        store: OnlineStore,
        builder: TrainingBuilder,
    ) -> None:
        self.settings = settings
        self.registry = registry
        self.store = store
        self.builder = builder

    def stale_after(self, view_name: str) -> timedelta:
        view = self.registry.view(view_name)
        return view.freshness_sla or self.settings.online.stale_after

    def get(
        self,
        entity: str,
        keys: list[str],
        references: list[str],
        *,
        as_of: datetime | None = None,
        scopes: frozenset[str] = frozenset(),
    ) -> list[FeatureVector]:
        """Feature vectors for several keys.

        `as_of` exists for tests and for replaying a past decision; production
        leaves it unset and gets `now`. It is *not* a general time-travel read:
        the online store keeps no history, so asking for last Tuesday returns
        today's values labelled with last Tuesday's ages. The offline path is what
        answers historical questions, and `explain` says so.
        """
        started = time.perf_counter()
        instant = as_of or datetime.now(tz=UTC)
        if instant.tzinfo is None:
            raise ValueError("as_of must be timezone-aware; a naive instant compares wrongly")
        if len(keys) > self.settings.serving.max_entities_per_request:
            raise ValueError(
                f"{len(keys)} entities requested, limit is "
                f"{self.settings.serving.max_entities_per_request}. The limit exists because one "
                "request holding ten thousand keys is how a serving tier runs out of memory during "
                "an incident rather than before one."
            )
        entity_definition = self.registry.entity(entity)
        grouped = self.registry.resolve(self.registry.expand(references))
        for view_name in grouped:
            view = self.registry.view(view_name)
            if view.entity != entity:
                raise ValueError(
                    f"{view_name} is keyed by {view.entity}, not {entity}; one request serves one entity"
                )

        vectors = {key: FeatureVector(entity=entity, entity_key=key, as_of=instant) for key in keys}
        pii = self.registry.pii_references()
        withheld: dict[str, list[str]] = {key: [] for key in keys}

        degraded_reason = ""
        for view_name, refs in grouped.items():
            reason = self._serve_one_view(
                view_name,
                [reference.feature for reference in refs],
                keys,
                instant,
                entity_definition.join_key,
                vectors=vectors,
                pii=pii,
                scopes=scopes,
                withheld=withheld,
            )
            degraded_reason = degraded_reason or reason

        for key, vector in vectors.items():
            if degraded_reason:
                vector.degraded = True
                vector.degraded_reason = degraded_reason
                vector.source = "offline_fallback"
            if withheld[key]:
                # Recorded on the vector, not dropped in silence. A caller that
                # cannot see that a feature was suppressed will read its absence
                # as an absence of data.
                vector.values.pop("__withheld__", None)
                vector.degraded_reason = (
                    vector.degraded_reason
                    + ("; " if vector.degraded_reason else "")
                    + f"withheld for scope: {', '.join(sorted(withheld[key]))}"
                ).strip("; ")

        SERVE_LATENCY.observe(time.perf_counter() - started)
        return [vectors[key] for key in keys]

    def _serve_one_view(
        self,
        view_name: str,
        names: list[str],
        keys: list[str],
        instant: datetime,
        join_key: str,
        *,
        vectors: dict[str, FeatureVector],
        pii: set[str],
        scopes: frozenset[str],
        withheld: dict[str, list[str]],
    ) -> str:
        """One view's values onto the vectors. Returns a degradation reason, or "".

        Extracted from `get` because that method had grown to fifteen branches
        doing three separate things — validating the request, reading each view, and
        assembling the response. The three policies that matter (fallback, staleness,
        PII) all live in this one, which is where a reader looking for them will go.
        """
        view = self.registry.view(view_name)
        dtypes = {name: feature.dtype for name in names if (feature := view.feature(name)) is not None}
        degraded_reason = ""
        try:
            read = self.store.read(
                view.name,
                keys,
                names,
                as_of=instant,
                stale_after=self.stale_after(view.name),
                dtypes=dtypes,
            )
        except OnlineStoreUnavailableError as exc:
            if not self.settings.serving.offline_fallback:
                raise
            degraded_reason = f"online store unavailable ({exc}); read from the offline source"
            DEGRADED.labels(reason="online_unavailable").inc()
            log.warning("serving_degraded", view=view.name, reason=str(exc)[:160])
            read = self._offline_read(view.name, join_key, keys, names, instant)

        for key in keys:
            values = read.get(key, {})
            for name in names:
                reference = view.reference(name)
                redacting = reference in pii and self.settings.redaction.redact_pii_features
                if redacting and self.settings.redaction.pii_scope not in scopes:
                    withheld[key].append(reference)
                    continue
                served = values.get(name)
                if served is None:
                    served = ServedValue(reference=reference, freshness=Freshness.MISSING)
                elif served.freshness is Freshness.STALE and not self.settings.online.serve_stale:
                    # Withheld, and *labelled* stale rather than missing: the caller
                    # should be able to tell "the pipeline is late" from "this entity
                    # is unknown", because only one of them is worth paging for.
                    served = served.model_copy(update={"value": None})
                vectors[key].values[reference] = served
                SERVED.labels(view=view.name, freshness=served.freshness.value).inc()
        return degraded_reason

    def _offline_read(
        self,
        view_name: str,
        join_key: str,
        keys: list[str],
        names: list[str],
        instant: datetime,
    ) -> dict[str, dict[str, ServedValue]]:
        """The fallback: the same point-in-time query, straight off the source.

        Slower by orders of magnitude and exactly as correct — which is the whole
        argument for having it. It reuses the join rather than reimplementing a
        "close enough" lookup, because a fallback that answers differently from the
        primary path turns an outage into a data incident.
        """
        view = self.registry.view(view_name)
        spine = pd.DataFrame({join_key: keys, "as_of": [pd.Timestamp(instant)] * len(keys)})
        from fstore.offline.asof import asof_join  # noqa: PLC0415 - avoids a cycle at import time

        result = asof_join(
            spine,
            self.builder.prepared(view),
            view,
            join_key,
            as_of_column="as_of",
            refuse_leakage=self.settings.offline.refuse_leakage,
        )
        window = self.stale_after(view_name)
        out: dict[str, dict[str, ServedValue]] = {key: {} for key in keys}
        frame = result.frame
        for position in range(len(frame)):
            key = str(frame.iloc[position][join_key])
            event_time = frame.iloc[position]["__event_time"]
            if pd.isna(event_time):
                continue
            created_time = frame.iloc[position]["__created_time"]
            age = (pd.Timestamp(instant) - pd.Timestamp(event_time)).total_seconds()
            for name in names:
                value = frame.iloc[position][view.reference(name)]
                out[key][name] = ServedValue(
                    reference=view.reference(name),
                    value=None if pd.isna(value) else value,
                    event_time=pd.Timestamp(event_time).to_pydatetime(),
                    created_time=pd.Timestamp(created_time).to_pydatetime(),
                    freshness=Freshness.FRESH if age <= window.total_seconds() else Freshness.STALE,
                    age_seconds=round(age, 3),
                )
        return out

    def health(self) -> dict[str, Any]:
        """What an operator needs before deciding whether serving is trustworthy."""
        try:
            stats = self.store.stats()
            reachable = True
        except OnlineStoreUnavailableError as exc:
            stats, reachable = {"error": str(exc)}, False
        now = datetime.now(tz=UTC)
        sla: dict[str, Any] = {}
        for name, view in self.registry.views.items():
            if not view.online:
                continue
            entry = stats.get(name, {}) if reachable else {}
            newest = entry.get("newest_event_time")
            age = None if newest is None else (now - datetime.fromisoformat(str(newest))).total_seconds()
            window = self.stale_after(name)
            sla[name] = {
                "newest_event_time": newest,
                "age_seconds": None if age is None else round(age, 1),
                "sla_seconds": int(window.total_seconds()),
                "within_sla": None if age is None else age <= window.total_seconds(),
            }
        return {
            "env": self.settings.env,
            "online_reachable": reachable,
            "breaker_open": self.store.breaker.open,
            "offline_fallback": self.settings.serving.offline_fallback,
            "serve_stale": self.settings.online.serve_stale,
            "views": sla,
        }
