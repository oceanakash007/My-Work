"""Offline → online: the latest *knowable* value per entity, as of an instant.

This is where training/serving skew is either prevented or created, and it is
prevented by one decision: materialisation runs the **same point-in-time query**
the training path runs, with `as_of` set to the materialisation instant.

The tempting alternative is a `GROUP BY entity ORDER BY event_time DESC LIMIT 1`
straight against the source, which is shorter, faster and wrong in a way that
takes months to find. It ignores `created_time`, so a row that arrives later than
its event date gets published to serving as soon as it lands — which is correct
for serving *now*, and means the online value for a given instant differs from
what the training join produced for that same instant. The model was trained on
one distribution and is served another, and the only symptom is that it performs
slightly worse than the offline metric promised.

So: one query, two callers. If the query is wrong, both are wrong together, and
the skew check in `fstore.skew` compares them and finds nothing. That is the
honest position — a skew check cannot validate the query itself, which is what the
golden set is for.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd

from fstore.logging_setup import get_logger
from fstore.models import FeatureView
from fstore.offline.asof import asof_join
from fstore.offline.training import TrainingBuilder
from fstore.registry import Registry
from fstore.settings import Settings

log = get_logger(__name__)


class Materialiser:
    def __init__(self, settings: Settings, registry: Registry, builder: TrainingBuilder, store: Any) -> None:
        self.settings = settings
        self.registry = registry
        self.builder = builder
        self.store = store

    def entity_keys(self, view: FeatureView) -> list[str]:
        """Every key the source has ever mentioned.

        Every key, not only recently active ones. A store that materialises only
        the active tail serves nulls for a returning customer, and a null that
        means "we chose not to publish this" is indistinguishable downstream from
        a null that means "this customer is new".
        """
        entity = self.registry.entity(view.entity)
        frame = self.builder.prepared(view)
        return sorted({str(key) for key in frame[entity.join_key].unique()})

    def run(self, view_name: str, as_of: datetime | None = None) -> dict[str, Any]:
        """Publish one view's latest knowable values.

        Implemented as a point-in-time join over a spine of (every key, as_of) --
        the *same* function the training path calls. See the module docstring for
        why a shorter query would be wrong.
        """
        view = self.registry.view(view_name)
        if not view.online:
            raise ValueError(f"{view.name} is declared offline-only (online: false); nothing to materialise")
        entity = self.registry.entity(view.entity)
        instant = pd.Timestamp(as_of or pd.Timestamp.now(tz="UTC"))
        if instant.tzinfo is None:
            instant = instant.tz_localize("UTC")

        keys = self.entity_keys(view)
        spine = pd.DataFrame({entity.join_key: keys, "as_of": [instant] * len(keys)})
        features = self.builder.prepared(view)
        result = asof_join(
            spine,
            features,
            view,
            entity.join_key,
            as_of_column="as_of",
            refuse_leakage=self.settings.offline.refuse_leakage,
        )

        frame = result.frame
        # Column access rather than `itertuples`, deliberately: a reference like
        # `merchant_risk:risk_score` is not a valid Python identifier, so
        # `itertuples` silently renames it to a positional `_3` and every
        # attribute lookup by name comes back as the default. That is a
        # materialisation that writes nulls and reports success.
        usable = frame["__event_time"].notna()
        keys_column = frame.loc[usable, entity.join_key].astype(str).tolist()
        events = frame.loc[usable, "__event_time"].tolist()
        createds = frame.loc[usable, "__created_time"].tolist()

        rows: list[dict[str, Any]] = []
        for name in view.feature_names:
            values = frame.loc[usable, view.reference(name)].tolist()
            for key, value, event_time, created_time in zip(
                keys_column, values, events, createds, strict=True
            ):
                rows.append(
                    {
                        "entity_key": key,
                        "feature": name,
                        # A null here is a feature that is genuinely absent for a
                        # key that *does* have a knowable row -- worth publishing,
                        # unlike the rows skipped above, where nothing was
                        # knowable at all and overwriting a good value with a null
                        # would be indistinguishable downstream from a new entity.
                        "value": None if pd.isna(value) else value,
                        "event_time": event_time,
                        "created_time": created_time,
                    }
                )

        written = self.store.write(view.name, view.version, rows, as_of=instant.to_pydatetime())
        log.info(
            "materialised",
            view=view.name,
            as_of=instant.isoformat(),
            keys=len(keys),
            values=len(rows),
            written=written["written"],
            skipped_older=written["skipped_older"],
            no_knowable_value=int((result.frame["__event_time"].isna()).sum()),
        )
        return {
            "view": view.name,
            "version": view.version,
            "as_of": instant.isoformat(),
            "keys": len(keys),
            "values": len(rows),
            **written,
            "no_knowable_value": int((result.frame["__event_time"].isna()).sum()),
        }

    def run_all(self, as_of: datetime | None = None) -> list[dict[str, Any]]:
        return [self.run(name, as_of) for name, view in sorted(self.registry.views.items()) if view.online]
