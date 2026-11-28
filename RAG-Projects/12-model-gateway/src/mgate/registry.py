"""The model registry, and the allow-list that keeps it from being a shell.

A registry entry names an implementation. The obvious way to load one is
`importlib.import_module(path)` — and that turns a registry write into arbitrary
code execution in the serving process. Anyone who can add a model can run anything,
which makes the registry's write path as sensitive as a deploy pipeline while
looking like a configuration change.

So implementations are resolved through an explicit allow-list of callables
registered in code (`predictors.py`). Adding a model type is a code change with a
review; adding a *model* is a configuration change. That is the boundary worth
having, and it is the one a "just import it" registry erases.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict

from mgate.logging_setup import get_logger
from mgate.models import Deployment, ModelVersion, Prediction, Role, Variant

log = get_logger(__name__)

Predictor = Callable[[dict[str, Any], dict[str, Any]], Prediction]
"""(features, params) -> Prediction. Pure, and deterministic for a given pair."""

_ALLOWED: dict[str, Predictor] = {}


def predictor(name: str) -> Callable[[Predictor], Predictor]:
    """Register an implementation under a name the registry may reference."""

    def register(function: Predictor) -> Predictor:
        if name in _ALLOWED and _ALLOWED[name] is not function:
            raise RegistryError(f"two implementations registered as {name!r}")
        _ALLOWED[name] = function
        return function

    return register


def allowed_implementations() -> list[str]:
    return sorted(_ALLOWED)


class RegistryError(ValueError):
    """A registry state that would serve the wrong thing, or nothing."""


class Registry(BaseModel):
    """Model versions and the current deployment, loaded together and validated."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    versions: dict[str, ModelVersion]
    deployment: Deployment

    @staticmethod
    def load(path: Path) -> Registry:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        return Registry.from_dict(raw)

    @staticmethod
    def from_dict(raw: dict[str, Any]) -> Registry:
        versions: dict[str, ModelVersion] = {}
        for item in raw.get("models", []):
            version = ModelVersion(
                name=item["name"],
                version=item["version"],
                implementation=item["implementation"],
                params=dict(item.get("params", {})),
                description=item.get("description", ""),
                tags=tuple(item.get("tags", ())),
                created_at=item.get("created_at") or datetime.now(tz=UTC),
            )
            if version.reference in versions:
                raise RegistryError(f"{version.reference} is registered twice")
            if version.implementation not in _ALLOWED:
                raise RegistryError(
                    f"{version.reference} names implementation {version.implementation!r}, which is "
                    f"not on the allow-list. Registered: {', '.join(allowed_implementations())}. "
                    "A registry that imports whatever a version names turns a configuration write "
                    "into code execution in the serving process."
                )
            versions[version.reference] = version

        deployment = Deployment(
            variants=tuple(
                Variant(reference=item["reference"], role=Role(item["role"]), weight=item.get("weight", 0.0))
                for item in raw.get("deployment", {}).get("variants", [])
            ),
            note=raw.get("deployment", {}).get("note", ""),
        )
        registry = Registry(versions=versions, deployment=deployment)
        registry.validate_state()
        return registry

    def validate_state(self) -> None:
        unknown = [
            variant.reference
            for variant in self.deployment.variants
            if variant.reference not in self.versions
        ]
        if unknown:
            raise RegistryError(f"the deployment references unregistered versions: {sorted(unknown)}")

    # -- lookups ------------------------------------------------------------------ #

    def version(self, reference: str) -> ModelVersion:
        try:
            return self.versions[reference]
        except KeyError:
            known = ", ".join(sorted(self.versions)) or "none"
            raise RegistryError(f"unknown model version {reference!r}; registered: {known}") from None

    def resolve(self, reference: str) -> tuple[ModelVersion, Predictor]:
        version = self.version(reference)
        try:
            return version, _ALLOWED[version.implementation]
        except KeyError:
            raise RegistryError(
                f"{reference} names implementation {version.implementation!r}, which is not on the allow-list"
            ) from None

    def fingerprints(self) -> dict[str, str]:
        return {reference: version.fingerprint() for reference, version in sorted(self.versions.items())}

    def identical_to(self, reference: str) -> list[str]:
        """Other versions with the same behavioural fingerprint.

        Used to construct an A/A test on purpose. An A/A test is the only way to
        find out whether a decision rule is measuring anything, so being able to
        ask this question is worth a method.
        """
        target = self.version(reference).fingerprint()
        return sorted(
            other
            for other, version in self.versions.items()
            if other != reference and version.fingerprint() == target
        )

    def with_deployment(self, deployment: Deployment) -> Registry:
        updated = Registry(versions=self.versions, deployment=deployment)
        updated.validate_state()
        return updated
