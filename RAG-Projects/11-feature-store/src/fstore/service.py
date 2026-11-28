"""One object that wires the parts together, so nothing else has to.

Every entry point — the CLI, the HTTP API, the eval harness, the tests — builds
this and nothing else. That is not tidiness: it is what makes the eval harness
measure the system rather than a reassembled approximation of it. A harness that
constructs its own store and its own join is a harness that can pass while the
served path is broken.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from fstore.logging_setup import configure_logging, get_logger
from fstore.models import FeatureVector, SkewReport, TrainingSet
from fstore.offline.training import TrainingBuilder
from fstore.online.materialise import Materialiser
from fstore.online.store import OnlineStore
from fstore.registry import Registry
from fstore.serving import FeatureServer
from fstore.settings import Settings, build_settings
from fstore.skew import compare
from fstore.telemetry import configure_tracing

log = get_logger(__name__)

REGISTRY_FILE = Path(__file__).resolve().parent / "features.yaml"


class FeatureStore:
    """The whole system, assembled."""

    def __init__(self, settings: Settings | None = None, registry: Registry | None = None) -> None:
        self.settings = settings or build_settings()
        configure_logging(self.settings.observability.log_level, self.settings.observability.log_json)
        configure_tracing(self.settings)
        self.registry = registry or Registry.load(REGISTRY_FILE)
        self.builder = TrainingBuilder(self.settings, self.registry)
        self.store = OnlineStore(self.settings)
        self.server = FeatureServer(self.settings, self.registry, self.store, self.builder)
        self.materialiser = Materialiser(self.settings, self.registry, self.builder, self.store)

    # -- offline ------------------------------------------------------------------ #

    def training_set(
        self,
        spine: pd.DataFrame,
        references: list[str],
        *,
        as_of_column: str = "as_of",
        naive: bool = False,
    ) -> tuple[pd.DataFrame, TrainingSet]:
        return self.builder.build(spine, references, as_of_column=as_of_column, naive=naive)

    def load_spine(self, path: Path | str) -> pd.DataFrame:
        from fstore.offline.training import read_source  # noqa: PLC0415

        resolved = Path(path)
        if resolved.is_absolute() or resolved.exists():
            return read_source(resolved.parent, resolved.name)
        return read_source(self.settings.data_root, str(path))

    def explain(self, reference: str, key: str, as_of: datetime | str) -> dict[str, Any]:
        stamp = pd.Timestamp(as_of)
        if stamp.tzinfo is None:
            stamp = stamp.tz_localize("UTC")
        return self.builder.explain(reference, key, stamp)

    # -- online ------------------------------------------------------------------ #

    def materialise(self, view: str | None = None, as_of: datetime | None = None) -> list[dict[str, Any]]:
        if view:
            return [self.materialiser.run(view, as_of)]
        return self.materialiser.run_all(as_of)

    def serve(
        self,
        entity: str,
        keys: list[str],
        references: list[str],
        *,
        as_of: datetime | None = None,
        scopes: frozenset[str] = frozenset(),
    ) -> list[FeatureVector]:
        return self.server.get(entity, keys, references, as_of=as_of, scopes=scopes)

    def skew(
        self,
        view: str,
        *,
        as_of: datetime | None = None,
        keys: list[str] | None = None,
    ) -> SkewReport:
        return compare(
            self.settings,
            self.registry,
            self.builder,
            self.server,
            view_name=view,
            keys=keys,
            as_of=as_of,
        )

    # -- operations ------------------------------------------------------------------ #

    def health(self) -> dict[str, Any]:
        return self.server.health()

    def status(self) -> dict[str, Any]:
        return {
            "env": self.settings.env,
            "data_root": str(self.settings.data_root),
            "entities": sorted(self.registry.entities),
            "views": self.registry.versions(),
            "pii_features": sorted(self.registry.pii_references()),
            "strict_bitemporal": self.settings.offline.strict_bitemporal,
            "refuse_leakage": self.settings.offline.refuse_leakage,
            "online": self.store.stats(),
        }
