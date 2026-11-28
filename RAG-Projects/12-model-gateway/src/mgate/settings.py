"""Layered configuration: `base.yaml` → `<env>.yaml` → `MG_*` environment.

The environment wins. pydantic-settings treats constructor keyword arguments as
its *highest* priority source, so the natural-looking `Settings(**yaml_dict)`
silently beats every environment variable — a deployment where
`MG_DECISION__ALPHA=0.01` does nothing and no error says so. The YAML is therefore
registered as a real settings source at the bottom of the chain.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, model_validator
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]
ENVS = ("dev", "test", "staging", "prod")

WIDEST_DEFENSIBLE_MARGIN = 0.2
"""A non-inferiority margin at or above this promotes almost anything, which is the same
as having no test. `prod` refuses it rather than trusting a reviewer to notice."""

HIGHEST_DEFENSIBLE_ALPHA = 0.2
"""An alpha above this is not a false-positive rate any more. It happens to equal the
margin limit above; they are separate numbers that answer separate questions, and
collapsing them into one constant is how a later edit to one silently moves the other."""

MOST_LOOKS_WORTH_PLANNING = 200
"""The alpha is spread across the planned looks, so a number above this makes every look
so conservative that a real regression takes days to reach the boundary."""


def _config_dir() -> Path:
    """Where the YAML lives, in a checkout *and* in an installed wheel."""
    packaged = Path(__file__).resolve().parent / "_configs"
    if packaged.is_dir():
        return packaged
    return REPO_ROOT / "configs"


class DecisionSettings(BaseModel):
    """Every number the decision rule depends on, named and in one place.

    Named because each one is a choice with a cost, and a rule whose constants are
    buried in the code is a rule nobody can argue with.
    """

    model_config = {"extra": "forbid"}

    alpha: float = Field(default=0.05, gt=0.0, lt=0.5)
    """The overall false-positive rate, across *all* looks -- not per look.

    A gateway that tests at 0.05 after every request has a false-positive rate near
    one. This is the number the sequential boundary is derived from."""

    power: float = Field(default=0.80, gt=0.5, lt=1.0)
    margin: float = Field(default=0.02, gt=0.0, lt=0.5)
    """The non-inferiority margin: how much worse the candidate may be and still be
    promoted.

    Not zero. Zero is a statement that no regression however small is acceptable,
    which means never promoting anything, which means the test gets switched off.
    Two points of error rate is a number somebody can defend; pick yours."""

    max_looks: int = Field(default=20, ge=1, le=500)
    """How many times the hypothesis will be tested. The alpha is spread across
    these, so setting it high is not free -- it makes every look more conservative
    and a real regression slower to catch."""

    min_sample: int = Field(default=100, ge=1)

    min_events: int = Field(default=5, ge=0)
    """Errors required per arm before the comparison runs at all.

    The normal approximation behind the test needs a handful of events to mean
    anything, and a zero-error baseline also shrinks the required sample -- so without
    this floor the rule reaches its most confident conclusions from its least
    informative data. That is not hypothetical: it was the cause of a 12% false
    rollback rate against a nominal 5%."""

    guardrail_min_sample: int = Field(default=20, ge=1)

    guardrail_min_breaches: int = Field(default=3, ge=1)
    """Requests over the latency limit before the latency guardrail fires.

    A nearest-rank p99 over twenty samples is the maximum of twenty, so without a
    floor here one slow request rolls back a deployment."""
    """Deliberately small. A quarter of requests failing is visible in twenty, and
    waiting for a statistically comfortable sample while a deployment burns traffic
    is the wrong trade."""

    max_error_rate: float = Field(default=0.10, gt=0.0, le=1.0)
    max_p99_ms: float = Field(default=750.0, gt=0.0)
    evaluate_every: int = Field(default=50, ge=1)
    """Requests between evaluations. Not every request: each evaluation is a look,
    and looks are the thing being corrected for."""


class RoutingSettings(BaseModel):
    model_config = {"extra": "forbid"}

    assignment: Literal["per_request", "sticky"] = "per_request"
    """How a request is assigned to a variant.

    `per_request` hashes the request id: the two arms see statistically identical
    populations, which is what makes the comparison valid.

    `sticky` hashes an entity id, so one user always gets the same variant. Needed
    when a user seeing two different model versions would be visibly inconsistent —
    and it makes the comparison a comparison of two *different sets of users*. With
    few enough entities that is a real confound, and `docs/ARCHITECTURE.md` §4 says
    what to do about it. The default is the statistically honest one."""

    sticky_key: str = "entity_id"
    salt: str = "mgate"
    """Mixed into the hash so two deployments do not assign identically.

    Without it, a user unlucky in one experiment is unlucky in every subsequent
    one, and correlated assignment across experiments is how a small group of users
    ends up absorbing every canary in a quarter."""


class ShadowSettings(BaseModel):
    model_config = {"extra": "forbid"}

    enabled: bool = True
    max_concurrency: int = Field(default=8, ge=1)
    """A bound, because an unbounded shadow is a self-inflicted load test that
    arrives exactly when live traffic peaks."""

    timeout_ms: float = Field(default=200.0, gt=0.0)
    sample_rate: float = Field(default=1.0, ge=0.0, le=1.0)


class RegistrySettings(BaseModel):
    model_config = {"extra": "forbid"}

    path: str = "registry/models.yaml"
    state_path: str = "var/state.json"


class AuthSettings(BaseModel):
    model_config = {"extra": "forbid"}

    require_auth: bool = True
    jwt_secret: str = "dev-only-not-a-secret-000000000000"  # noqa: S105
    jwt_algorithm: str = "HS256"
    jwt_audience: str = "mgate"
    jwt_issuer: str = "mgate-dev"
    rate_limit_per_minute: int = Field(default=1200, ge=1)


class EvalSettings(BaseModel):
    model_config = {"extra": "forbid"}

    golden_path: str = "eval/golden/golden_set.yaml"
    baseline_path: str = "eval_baseline.json"
    regression_tolerance: float = Field(default=0.0, ge=0.0, le=1.0)
    min_decision_accuracy: float = Field(default=1.0, ge=0.0, le=1.0)
    max_false_rollback_rate: float = Field(default=0.10, ge=0.0, le=1.0)
    """How often the rule may roll back when the two arms are identical.

    Rollbacks only, and the alternative was tried and measured. Counting *any* verdict
    looked more demanding and was simply wrong: given enough traffic on identical arms,
    the confidence interval on the difference shrinks inside the margin and promotion
    becomes the *correct* answer -- the candidate genuinely is non-inferior. The metric
    then reported 80-100% and was complaining that the rule worked.

    So the false verdict on identical arms is a rollback: a regression reported where
    none exists. What that leaves uncovered is worth knowing: a missing sequential
    correction is *not* visible here, because a non-zero margin already makes false
    rollbacks vanishingly rare. The correction protects the promote side, and the case
    that detects its absence is a candidate just beyond the margin -- see
    `a_candidate_just_beyond_the_margin_is_not_promoted` in the golden set."""
    min_shadow_isolation: float = Field(default=1.0, ge=0.0, le=1.0)
    min_assignment_balance: float = Field(default=0.95, ge=0.0, le=1.0)
    min_rollback_integrity: float = Field(default=1.0, ge=0.0, le=1.0)
    min_replay_fidelity: float = Field(default=1.0, ge=0.0, le=1.0)


class ObservabilitySettings(BaseModel):
    model_config = {"extra": "forbid"}

    log_level: str = "INFO"
    log_json: bool = False
    tracing: Literal["none", "console", "otlp"] = "none"
    otlp_endpoint: str = ""
    service_name: str = "mgate"


class YamlSource(PydanticBaseSettingsSource):
    """The YAML layer, at the *lowest* priority. See the module docstring."""

    def __init__(self, settings_cls: type[BaseSettings], env: str) -> None:
        super().__init__(settings_cls)
        self._data: dict[str, Any] = {}
        directory = _config_dir()
        for name in ("base.yaml", f"{env}.yaml"):
            path = directory / name
            if path.is_file():
                loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
                self._data = _merge(self._data, loaded)

    def get_field_value(self, field: Any, field_name: str) -> tuple[Any, str, bool]:  # noqa: ARG002
        return self._data.get(field_name), field_name, False

    def __call__(self) -> dict[str, Any]:
        return self._data


def _merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="MG_", env_nested_delimiter="__", extra="ignore", validate_default=True
    )

    env: str = "dev"
    decision: DecisionSettings = Field(default_factory=DecisionSettings)
    routing: RoutingSettings = Field(default_factory=RoutingSettings)
    shadow: ShadowSettings = Field(default_factory=ShadowSettings)
    registry: RegistrySettings = Field(default_factory=RegistrySettings)
    auth: AuthSettings = Field(default_factory=AuthSettings)
    eval: EvalSettings = Field(default_factory=EvalSettings)
    observability: ObservabilitySettings = Field(default_factory=ObservabilitySettings)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            file_secret_settings,
            YamlSource(settings_cls, _env_name()),
        )

    def resolved_path(self, value: str) -> Path:
        """Resolve a configured relative path in a checkout *and* in an installed wheel.

        The two layouts differ. A checkout keeps `registry/models.yaml` beside the source
        tree; the wheel carries the same file inside the package, at
        `mgate/_registry/models.yaml`, because a data file outside the package is not
        installed anywhere a running process can find it. A resolver that knew only the
        checkout layout would work for everyone who had cloned the repository and fail —
        at import, on `mg status` — for everyone who had merely installed it. That is the
        failure this project's packaging test exists to catch, so the resolution has to
        know about both layouts rather than the test being weakened to match one.

        The checkout wins when both exist, so an operator editing `registry/models.yaml`
        in a working tree is not silently served the copy baked into the wheel.
        """
        path = Path(value)
        if path.is_absolute():
            return path
        in_checkout = REPO_ROOT / path
        if in_checkout.exists() or len(path.parts) == 1:
            # A single-component path is an output (the eval baseline), not shipped data:
            # it belongs next to the checkout even when it does not exist yet.
            return in_checkout
        packaged = Path(__file__).resolve().parent / f"_{path.parts[0]}" / Path(*path.parts[1:])
        return packaged if packaged.exists() else in_checkout

    @model_validator(mode="after")
    def _guard_prod(self) -> Settings:
        """`prod` refuses the settings that make the decision rule meaningless."""
        if self.env != "prod":
            return self
        problems: list[str] = []
        if self.auth.require_auth and self.auth.jwt_secret.startswith("dev-only-not-a-secret"):
            problems.append("auth.jwt_secret is still the development value")
        if self.decision.margin >= WIDEST_DEFENSIBLE_MARGIN:
            problems.append(
                f"decision.margin is {self.decision.margin:.0%}: a margin that wide promotes "
                "almost any candidate, which is the same as having no test"
            )
        if self.decision.max_looks > MOST_LOOKS_WORTH_PLANNING:
            problems.append(
                f"decision.max_looks is {self.decision.max_looks}: the alpha is spread across "
                "these, so a number this high makes every look so conservative that a real "
                "regression would take days to catch"
            )
        if self.decision.alpha > HIGHEST_DEFENSIBLE_ALPHA:
            problems.append(f"decision.alpha is {self.decision.alpha}, which is not a false-positive rate")
        if problems:
            raise ValueError("refusing to start in prod: " + "; ".join(problems))
        return self


def _env_name() -> str:
    import os  # noqa: PLC0415

    return os.environ.get("MG_ENV", "dev")


def build_settings(env: str | None = None) -> Settings:
    import os  # noqa: PLC0415

    if env is not None:
        if env not in ENVS:
            raise ValueError(f"unknown env {env!r}; expected one of {ENVS}")
        os.environ["MG_ENV"] = env
    return Settings(env=os.environ.get("MG_ENV", "dev"))
