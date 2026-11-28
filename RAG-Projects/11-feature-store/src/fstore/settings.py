"""Layered configuration: `base.yaml` → `<env>.yaml` → `FS_*` environment.

The environment wins, and that ordering is not the obvious one to implement.
pydantic-settings treats constructor keyword arguments as its *highest* priority
source, so the natural-looking `Settings(**yaml_dict)` silently beats every
environment variable — a deployment where `FS_ONLINE__STALE_AFTER=60` does
nothing and no error says so. The YAML is therefore registered as a real
settings source at the bottom of the chain instead.
"""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, model_validator
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]
ENVS = ("dev", "test", "staging", "prod")


def _config_dir() -> Path:
    """Where the YAML lives, in a checkout *and* in an installed wheel.

    The packaged copy is under `fstore/_configs` (see `pyproject.toml`'s
    force-include). Without this, `fsctl` works in a checkout and fails on a
    machine that installed the wheel — which is every machine that matters.
    """
    packaged = Path(__file__).resolve().parent / "_configs"
    if packaged.is_dir():
        return packaged
    return REPO_ROOT / "configs"


class OfflineSettings(BaseModel):
    model_config = {"extra": "forbid"}

    data_root: str = "data"
    strict_bitemporal: bool = True
    """Refuse a source with no `created_at` column.

    On by default. Off is a knowing decision that every feature in that source is
    computed in-stream, and it is the single setting most likely to be flipped by
    someone who just wants the pipeline to run."""

    refuse_leakage: bool = True
    """Audit every join's output and raise on a violation. Off is for measuring
    a known-bad join in a demonstration, and nothing else."""

    max_spine_rows: int = Field(default=2_000_000, ge=1)
    default_ttl_days: int | None = None


class OnlineSettings(BaseModel):
    model_config = {"extra": "forbid"}

    sqlite_path: str = "var/online.sqlite"
    stale_after: timedelta = timedelta(hours=26)
    """When a materialised value stops counting as fresh.

    26 hours rather than 24: a nightly job that runs at 02:00 has not failed at
    02:00 the next day, and an SLA set to exactly the cadence alerts every night
    at the moment the job starts."""

    serve_stale: bool = True
    """Serve a stale value with a flag, or refuse it.

    True for a system where a slightly old feature beats no prediction; false
    where a wrong prediction costs more than an abstention. Either is defensible;
    the default is stated rather than implied."""

    refresh_seconds: int = Field(default=900, ge=1)
    breaker_failures: int = Field(default=5, ge=1)
    breaker_reset_seconds: float = Field(default=20.0, gt=0)
    retry_attempts: int = Field(default=3, ge=1, le=10)
    retry_base_seconds: float = Field(default=0.02, gt=0)


class ServingSettings(BaseModel):
    model_config = {"extra": "forbid"}

    offline_fallback: bool = True
    """When the online store is unavailable, read the offline source instead.

    Slower by orders of magnitude, and correct. The fallback is recorded on the
    response as `degraded`, because a caller comparing today's predictions with
    yesterday's needs to know they came from somewhere else."""

    max_entities_per_request: int = Field(default=500, ge=1)


class AuthSettings(BaseModel):
    model_config = {"extra": "forbid"}

    require_auth: bool = True

    jwt_secret: str = "dev-only-not-a-secret-000000000000"  # noqa: S105 - see below
    """The development signing key. Padded to 32 bytes on purpose.

    HS256 with a key shorter than its digest is weaker than it looks, and PyJWT
    warns about it -- so a 21-byte placeholder both trains everyone to ignore a
    real warning and sets the example that a short secret is acceptable. `prod`
    refuses to start while this value is still in place, by prefix, so padding it
    cannot accidentally get past the guard."""
    jwt_algorithm: str = "HS256"
    jwt_audience: str = "fstore"
    jwt_issuer: str = "fstore-dev"
    rate_limit_per_minute: int = Field(default=600, ge=1)


class RedactionSettings(BaseModel):
    model_config = {"extra": "forbid"}

    redact_pii_features: bool = True
    """Withhold PII-derived features from callers without the `features:pii`
    scope, and from every export."""

    pii_scope: str = "features:pii"


class EvalSettings(BaseModel):
    model_config = {"extra": "forbid"}

    golden_path: str = "eval/golden/golden_set.yaml"
    baseline_path: str = "eval_baseline.json"
    regression_tolerance: float = Field(default=0.0, ge=0.0, le=1.0)
    min_point_in_time_correctness: float = Field(default=1.0, ge=0.0, le=1.0)
    max_leakage_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    max_skew_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    min_freshness_accuracy: float = Field(default=1.0, ge=0.0, le=1.0)
    min_null_accounting: float = Field(default=1.0, ge=0.0, le=1.0)


class ObservabilitySettings(BaseModel):
    model_config = {"extra": "forbid"}

    log_level: str = "INFO"
    log_json: bool = False
    tracing: Literal["none", "console", "otlp"] = "none"
    otlp_endpoint: str = ""
    service_name: str = "fstore"


class YamlSource(PydanticBaseSettingsSource):
    """The YAML layer, as a real settings source at the *lowest* priority.

    Registered in `settings_customise_sources` rather than splatted into the
    constructor. Constructor keywords are pydantic-settings' highest-priority
    source, so `Settings(**yaml)` would make the file beat the environment — and
    an operator's `FS_*` override doing nothing, with no error, is the kind of
    bug that gets diagnosed at three in the morning.
    """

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
    """Everything configurable, in one object, with the env name on it."""

    model_config = SettingsConfigDict(
        env_prefix="FS_",
        env_nested_delimiter="__",
        extra="ignore",
        validate_default=True,
    )

    env: str = "dev"
    offline: OfflineSettings = Field(default_factory=OfflineSettings)
    online: OnlineSettings = Field(default_factory=OnlineSettings)
    serving: ServingSettings = Field(default_factory=ServingSettings)
    auth: AuthSettings = Field(default_factory=AuthSettings)
    redaction: RedactionSettings = Field(default_factory=RedactionSettings)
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
        env = _env_name()
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            file_secret_settings,
            YamlSource(settings_cls, env),
        )

    def resolved_path(self, value: str) -> Path:
        path = Path(value)
        return path if path.is_absolute() else REPO_ROOT / path

    @property
    def data_root(self) -> Path:
        return self.resolved_path(self.offline.data_root)

    @model_validator(mode="after")
    def _guard_prod(self) -> Settings:
        """`prod` refuses the configuration that makes the guarantees hollow.

        Each of these is a setting somebody turns off to make a pipeline run, and
        each of them silently removes the property this store exists to provide.
        Refusing at start-up is the only moment anyone is paying attention.
        """
        if self.env != "prod":
            return self
        problems: list[str] = []
        if self.auth.require_auth and self.auth.jwt_secret.startswith("dev-only-not-a-secret"):
            problems.append("auth.jwt_secret is still the development value")
        if not self.offline.strict_bitemporal:
            problems.append(
                "offline.strict_bitemporal is off, so a source with no created_at column would be "
                "read as if every value were knowable the instant it happened"
            )
        if not self.offline.refuse_leakage:
            problems.append("offline.refuse_leakage is off, so a leaking join would not be caught")
        if not self.redaction.redact_pii_features:
            problems.append("redaction.redact_pii_features is off")
        if problems:
            raise ValueError("refusing to start in prod: " + "; ".join(problems))
        return self


def _env_name() -> str:
    import os  # noqa: PLC0415

    return os.environ.get("FS_ENV", "dev")


def build_settings(env: str | None = None) -> Settings:
    """The one way to construct settings.

    `env` is passed through the environment rather than as a keyword so the YAML
    source can see it before the model is built -- and so there is exactly one
    precedence chain rather than one per call site.
    """
    import os  # noqa: PLC0415

    if env is not None:
        if env not in ENVS:
            raise ValueError(f"unknown env {env!r}; expected one of {ENVS}")
        os.environ["FS_ENV"] = env
    return Settings(env=os.environ.get("FS_ENV", "dev"))
