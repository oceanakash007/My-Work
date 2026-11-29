"""The registry: entities, feature views, versions and lineage.

Definitions live in YAML rather than in Python decorators, and that is a
deliberate trade. Decorators put the definition next to the transformation,
which reads nicely; they also mean the registry cannot be inspected without
importing every module that defines a feature, which means a broken import in one
team's feature file breaks everyone's `fsctl describe`. A data file can be read,
diffed, reviewed and served by a process that has never imported the code.

What the registry is *for*, beyond storage:

* **Versioning by definition hash.** A feature view's version is derived from
  what changes its meaning — its source, its columns, its types, its TTL — and
  not from its prose. So a version bump cannot be forgotten, and cannot be
  triggered by a docstring fix.
* **Refusing the definitions that produce silent wrongness.** Two views claiming
  the same feature name for one entity; a view whose entity does not exist; a
  feature declared as a timestamp column. Each is caught here, at load, rather
  than as a confusing join result later.
* **Lineage.** Which source a feature came from, who owns it, what depends on it.
  The question asked when a source is about to be deleted.
"""

from __future__ import annotations

import re
from datetime import timedelta
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict

from fstore.logging_setup import get_logger
from fstore.models import Entity, Feature, FeatureRef, FeatureView, ValueType

log = get_logger(__name__)

DURATION = re.compile(
    r"^(?:(?P<days>\d+)d)?(?:(?P<hours>\d+)h)?(?:(?P<minutes>\d+)m)?(?:(?P<seconds>\d+)s)?$",
)


def parse_duration(value: str | int | float | timedelta | None) -> timedelta | None:
    """Read `7d`, `36h`, `90m` or a number of seconds.

    Narrow on purpose, and it refuses what it cannot read rather than guessing.
    A TTL misread by a factor of sixty is a feature that looks fresh for two
    months, and nothing downstream would notice.
    """
    if value is None:
        return None
    if isinstance(value, timedelta):
        return value
    if isinstance(value, int | float):
        return timedelta(seconds=float(value))
    text = str(value).strip().lower()
    if not text:
        return None
    match = DURATION.match(text)
    if not match or not any(match.groupdict().values()):
        raise ValueError(f"cannot read {value!r} as a duration; use forms like '7d', '36h', '90m', '30s'")
    parts = {key: int(item) for key, item in match.groupdict().items() if item}
    return timedelta(**parts)


class RegistryError(ValueError):
    """A definition that would produce a silently wrong join."""


class Lineage(BaseModel):
    model_config = ConfigDict(frozen=True)

    reference: str
    view: str
    version: str
    entity: str
    source: str
    owner: str
    dtype: ValueType
    pii_derived: bool
    ttl_seconds: int | None
    freshness_sla_seconds: int | None
    online: bool


class Registry(BaseModel):
    """Every definition, validated together.

    Together matters: most of the mistakes worth catching are relationships
    between definitions, not properties of one.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    entities: dict[str, Entity]
    views: dict[str, FeatureView]

    @staticmethod
    def load(path: Path) -> Registry:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        return Registry.from_dict(raw)

    @staticmethod
    def from_dict(raw: dict[str, Any]) -> Registry:
        entities: dict[str, Entity] = {}
        for item in raw.get("entities", []):
            entity = Entity(**item)
            if entity.name in entities:
                raise RegistryError(f"entity {entity.name} is defined twice")
            entities[entity.name] = entity

        views: dict[str, FeatureView] = {}
        for item in raw.get("feature_views", []):
            payload = dict(item)
            payload["ttl"] = parse_duration(payload.get("ttl"))
            payload["freshness_sla"] = parse_duration(payload.get("freshness_sla"))
            features = tuple(
                Feature(
                    name=feature["name"],
                    dtype=ValueType(feature["dtype"]),
                    description=feature.get("description", ""),
                    pii_derived=bool(feature.get("pii_derived", False)),
                    default=feature.get("default"),
                )
                for feature in payload.pop("features", [])
            )
            payload["features"] = features
            payload["tags"] = tuple(payload.get("tags", ()))
            view = FeatureView(**payload)
            if view.name in views:
                raise RegistryError(f"feature view {view.name} is defined twice")
            views[view.name] = view

        registry = Registry(entities=entities, views=views)
        registry.validate_definitions()
        return registry

    def validate_definitions(self) -> None:
        """Every check here exists because its absence produces a wrong answer.

        Not a wrong *error* — a wrong answer, in a column, in a training set that
        somebody ships.
        """
        problems: list[str] = []
        for view in self.views.values():
            if view.entity not in self.entities:
                problems.append(f"{view.name} is keyed by unknown entity {view.entity!r}")

        # The same feature name, for the same entity, in two views. The join
        # prefixes references with the view name so nothing collides
        # *mechanically* -- and that is precisely why this is worth refusing: two
        # `risk_score` columns for one entity, computed differently, will be used
        # interchangeably by whoever inherits the project.
        by_entity: dict[str, dict[str, list[str]]] = {}
        for view in self.views.values():
            names = by_entity.setdefault(view.entity, {})
            for feature in view.features:
                names.setdefault(feature.name, []).append(view.name)
        for entity, names in by_entity.items():
            for name, owners in names.items():
                if len(owners) > 1:
                    problems.append(
                        f"entity {entity} has feature {name!r} defined in {sorted(owners)}; two views "
                        "claiming one name for one entity will be used interchangeably by whoever "
                        "inherits this, and they are not interchangeable"
                    )

        for view in self.views.values():
            if view.online and view.ttl is None:
                # Not an error: a genuinely static attribute has no TTL. But an
                # online view with no TTL serves its last known value forever,
                # and that is worth saying out loud once per load.
                log.warning(
                    "online_view_without_ttl",
                    view=view.name,
                    detail="will serve its last known value indefinitely; set a ttl unless the "
                    "attribute is genuinely static",
                )
        if problems:
            raise RegistryError("; ".join(problems))

    # -- lookups ------------------------------------------------------------------ #

    def view(self, name: str) -> FeatureView:
        try:
            return self.views[name]
        except KeyError:
            known = ", ".join(sorted(self.views)) or "none"
            raise RegistryError(f"unknown feature view {name!r}; defined: {known}") from None

    def entity(self, name: str) -> Entity:
        try:
            return self.entities[name]
        except KeyError:
            known = ", ".join(sorted(self.entities)) or "none"
            raise RegistryError(f"unknown entity {name!r}; defined: {known}") from None

    def resolve(self, references: list[str]) -> dict[str, list[FeatureRef]]:
        """Group `view:feature` references by view, refusing unknown ones.

        Unknown by name, and unknown by *feature*: `customer_txn_7d:txn_count_30d`
        names a real view and a column that does not exist, and a store that
        answers that request with a null has invented a feature.
        """
        grouped: dict[str, list[FeatureRef]] = {}
        for text in references:
            reference = FeatureRef.parse(text)
            view = self.view(reference.view)
            if view.feature(reference.feature) is None:
                available = ", ".join(view.feature_names)
                raise RegistryError(
                    f"{text}: view {view.name} has no feature {reference.feature!r}; it has: {available}"
                )
            grouped.setdefault(reference.view, []).append(reference)
        return grouped

    def expand(self, references: list[str]) -> list[str]:
        """Turn `view:*` into every feature of that view, keeping order."""
        out: list[str] = []
        for text in references:
            if text.endswith(":*"):
                view = self.view(text[:-2])
                out.extend(view.references)
            else:
                out.append(text)
        return out

    def views_for_entity(self, entity: str) -> list[FeatureView]:
        self.entity(entity)
        return [view for view in self.views.values() if view.entity == entity]

    def lineage(self) -> list[Lineage]:
        out: list[Lineage] = []
        for view in self.views.values():
            for feature in view.features:
                out.append(
                    Lineage(
                        reference=view.reference(feature.name),
                        view=view.name,
                        version=view.version,
                        entity=view.entity,
                        source=view.source,
                        owner=view.owner,
                        dtype=feature.dtype,
                        pii_derived=feature.pii_derived,
                        ttl_seconds=None if view.ttl is None else int(view.ttl.total_seconds()),
                        freshness_sla_seconds=(
                            None if view.freshness_sla is None else int(view.freshness_sla.total_seconds())
                        ),
                        online=view.online,
                    )
                )
        return sorted(out, key=lambda item: item.reference)

    def versions(self) -> dict[str, str]:
        return {name: view.version for name, view in sorted(self.views.items())}

    def pii_references(self) -> set[str]:
        return {
            view.reference(feature.name)
            for view in self.views.values()
            for feature in view.features
            if feature.pii_derived
        }
