"""Environment-layered configuration."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, SecretStr
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict

MIN_SECRET_BYTES = 32


def _find_repo_root() -> Path:
    """Walk up to the directory holding ``configs/``; fall back to the cwd.

    ``Path(__file__).parents[2]`` is right for an editable install and wrong
    for every other kind, which is how a container ships with every relative
    path resolving inside the virtualenv and reports an empty corpus.
    """
    override = os.environ.get("LIVE_REPO_ROOT")
    if override:
        return Path(override).resolve()
    for candidate in Path(__file__).resolve().parents:
        if (candidate / "configs" / "base.yaml").is_file():
            return candidate
    return Path.cwd()


REPO_ROOT = _find_repo_root()
CONFIG_DIR = REPO_ROOT / "configs"


class BusSettings(BaseModel):
    """The ingestion bus. `memory` is a real implementation, not a stub.

    It is what the tests, the offline demo and a single-process deployment use,
    and it obeys the same protocol including the dead-letter queue — so the
    DLQ-replay path is exercised without standing up a broker.
    """

    model_config = {"extra": "forbid"}

    provider: Literal["memory", "redis"] = "memory"
    url: str = "redis://localhost:6379/0"
    stream: str = "liverag.ingest"
    dead_letter_stream: str = "liverag.dlq"
    group: str = "liverag-workers"
    consumer: str = "worker-1"
    # How long a claimed-but-unacknowledged message waits before another
    # consumer may take it. Too low and a slow embedding call gets processed
    # twice; too high and a crashed worker's backlog sits idle.
    claim_idle_seconds: float = Field(default=60.0, gt=0)
    batch_size: int = Field(default=32, ge=1, le=1000)
    block_ms: int = Field(default=1000, ge=0)
    max_attempts: int = Field(default=4, ge=1, le=20)
    backoff_base_seconds: float = Field(default=0.25, gt=0)
    backoff_max_seconds: float = Field(default=30.0, gt=0)
    max_stream_length: int = Field(default=100_000, ge=100)


class StoreSettings(BaseModel):
    model_config = {"extra": "forbid"}

    provider: Literal["memory", "qdrant"] = "memory"
    url: str = "http://localhost:6333"
    collection: str = "liverag"
    api_key: str = ""
    timeout_seconds: float = Field(default=10.0, gt=0)
    # Upserts go in batches even in the live path: one round trip per chunk is
    # the difference between 40ms and 400ms of ingestion lag for a document
    # that chunks into ten.
    upsert_batch: int = Field(default=64, ge=1)


class RetrievalSettings(BaseModel):
    model_config = {"extra": "forbid"}

    top_k: int = Field(default=6, ge=1)
    # Candidates are fetched by similarity and *then* re-scored with freshness,
    # so this must be comfortably larger than top_k: a fresh chunk that ranks
    # 20th on similarity alone can only win if it is in the candidate set.
    candidates: int = Field(default=40, ge=1)
    min_similarity: float = Field(default=0.05, ge=0.0, le=1.0)
    min_final_score: float = Field(default=0.02, ge=0.0, le=1.0)
    max_per_document: int = Field(default=2, ge=1)


class FreshnessSettings(BaseModel):
    model_config = {"extra": "forbid"}

    # Hours. See liverag/freshness.py for the reasoning behind each default.
    half_life_hours: dict[str, float] = Field(
        default_factory=lambda: {"news": 6.0, "events": 2.0, "wiki": 336.0, "reference": 4320.0}
    )
    # The decay floor: what an infinitely old chunk is still worth. Without it,
    # "what is our support email?" becomes unanswerable because the wiki page
    # is two years old.
    floor: float = Field(default=0.05, ge=0.0, lt=1.0)
    reliability: dict[str, float] = Field(default_factory=dict)
    stale_after_hours: dict[str, float] = Field(default_factory=dict)
    # A hard ceiling on evidence age regardless of kind. 0 disables it, which
    # is the default: staleness is a per-kind judgement (see `stale_after_hours`
    # and the four-half-lives fallback), and a global ceiling flags every
    # reference document as stale, which trains readers to ignore the flag.
    warn_evidence_older_than_hours: float = Field(default=0.0, ge=0)


class ContradictionSettings(BaseModel):
    model_config = {"extra": "forbid"}

    enabled: bool = True
    # Two chunks must be this similar to each other to be candidates for
    # "about the same thing at all".
    subject_overlap: float = Field(default=0.45, ge=0.0, le=1.0)
    # ...and must be at least this far apart in time for the newer one to be
    # treated as superseding rather than corroborating.
    min_gap_seconds: float = Field(default=60.0, ge=0.0)
    # Below this, the answer says information may have changed rather than
    # silently choosing.
    low_confidence_below: float = Field(default=0.6, ge=0.0, le=1.0)


class CacheSettings(BaseModel):
    model_config = {"extra": "forbid"}

    enabled: bool = True
    max_entries: int = Field(default=2048, ge=1)
    ttl_seconds: float = Field(default=300.0, gt=0)
    # A TTL is the backstop, not the mechanism: entries are invalidated the
    # moment a cited chunk's revision changes. See liverag/cache.py.


class IngestSettings(BaseModel):
    model_config = {"extra": "forbid"}

    max_chunk_chars: int = Field(default=1200, ge=200)
    chunk_overlap_chars: int = Field(default=120, ge=0)
    poll_interval_seconds: float = Field(default=5.0, gt=0)
    poll_timeout_seconds: float = Field(default=10.0, gt=0)
    webhook_max_body_bytes: int = Field(default=256_000, ge=1024)
    # A source with no successful poll in this long is reported unavailable and
    # its content is flagged in answers.
    source_unavailable_after_seconds: float = Field(default=120.0, gt=0)
    sources: list[dict[str, Any]] = Field(default_factory=list)


class LLMSettings(BaseModel):
    model_config = {"extra": "forbid"}

    provider: Literal["extractive", "openai", "anthropic"] = "extractive"
    model: str = "gpt-4o-mini"
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_output_tokens: int = Field(default=700, ge=64)
    timeout_seconds: float = Field(default=45.0, gt=0)
    # Tokens are streamed to the client; this is the pacing for the offline
    # extractive generator so the SSE path is exercised without a provider.
    stream_chunk_chars: int = Field(default=24, ge=1)


class AuthSettings(BaseModel):
    model_config = {"extra": "forbid"}

    require_auth: bool = False
    jwt_algorithms: list[str] = Field(default_factory=lambda: ["HS256"])
    jwt_issuer: str = ""
    jwt_audience: str = "liverag"
    rate_limit_per_minute: int = Field(default=120, ge=1)
    # The webhook is a separate trust boundary from the query API: it is
    # authenticated by an HMAC over the body, not by a bearer token.
    webhook_secret: str = ""
    webhook_max_skew_seconds: float = Field(default=300.0, gt=0)


class EvalSettings(BaseModel):
    model_config = {"extra": "forbid"}

    golden_path: str = "src/liverag/eval/golden/golden_set.yaml"
    baseline_path: str = "eval_baseline.json"
    min_freshness_accuracy: float = Field(default=0.90, ge=0.0, le=1.0)
    min_faithfulness: float = Field(default=0.85, ge=0.0, le=1.0)
    min_answer_relevancy: float = Field(default=0.45, ge=0.0, le=1.0)
    min_correctness: float = Field(default=0.90, ge=0.0, le=1.0)
    min_citation_coverage: float = Field(default=0.90, ge=0.0, le=1.0)
    min_contradiction_recall: float = Field(default=0.80, ge=0.0, le=1.0)
    min_staleness_flagging: float = Field(default=0.90, ge=0.0, le=1.0)
    # The headline claim of the system: freshness ranking must beat pure
    # similarity on the examples where the two disagree.
    min_freshness_gain: float = Field(default=0.50, ge=0.0, le=1.0)
    max_p95_ingest_lag_seconds: float = Field(default=2.0, gt=0)
    regression_tolerance: float = Field(default=0.02, ge=0.0, le=0.5)


class ObservabilitySettings(BaseModel):
    model_config = {"extra": "forbid"}

    log_level: str = "INFO"
    log_json: bool = True
    trace_exporter: Literal["none", "console", "otlp"] = "none"
    otlp_endpoint: str = ""
    service_name: str = "liverag"


class ResilienceSettings(BaseModel):
    model_config = {"extra": "forbid"}

    max_attempts: int = Field(default=3, ge=1)
    base_delay_seconds: float = Field(default=0.3, gt=0)
    max_delay_seconds: float = Field(default=8.0, gt=0)
    breaker_failure_threshold: int = Field(default=5, ge=1)
    breaker_reset_seconds: float = Field(default=30.0, gt=0)


class _YamlSource(PydanticBaseSettingsSource):
    """The layered YAML as the LOWEST-priority source.

    Passing the YAML as init kwargs ranks it ABOVE environment variables in
    pydantic-settings, so any key present in base.yaml becomes impossible to
    override from the environment. A custom source does not have that failure
    mode.
    """

    def __init__(self, settings_cls: type[BaseSettings], data: dict[str, Any]) -> None:
        super().__init__(settings_cls)
        self._data = data

    def get_field_value(self, field: Any, field_name: str) -> tuple[Any, str, bool]:  # pragma: no cover
        del field
        return self._data.get(field_name), field_name, False

    def __call__(self) -> dict[str, Any]:
        return dict(self._data)


_LAYERED: dict[str, Any] = {}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="LIVE_",
        env_nested_delimiter="__",
        extra="ignore",
        env_file=".env",
        env_file_encoding="utf-8",
    )

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (init_settings, env_settings, dotenv_settings, file_secret_settings, _YamlSource(settings_cls, _LAYERED))

    env: Literal["dev", "test", "staging", "prod"] = "dev"
    seed_dir: str = "data/seed"
    embedding_provider: Literal["hashing", "openai"] = "hashing"
    embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = Field(default=256, ge=32)

    bus: BusSettings = BusSettings()
    store: StoreSettings = StoreSettings()
    retrieval: RetrievalSettings = RetrievalSettings()
    freshness: FreshnessSettings = FreshnessSettings()
    contradiction: ContradictionSettings = ContradictionSettings()
    cache: CacheSettings = CacheSettings()
    ingest: IngestSettings = IngestSettings()
    llm: LLMSettings = LLMSettings()
    auth: AuthSettings = AuthSettings()
    eval: EvalSettings = EvalSettings()
    observability: ObservabilitySettings = ObservabilitySettings()
    resilience: ResilienceSettings = ResilienceSettings()

    jwt_secret: SecretStr = SecretStr("dev-only-insecure-change-me")
    openai_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None

    def resolved_path(self, path: str | Path) -> Path:
        candidate = Path(path)
        return candidate if candidate.is_absolute() else (REPO_ROOT / candidate)

    def insecure_defaults(self) -> list[str]:
        """Secrets unfit for production, reported by length and never by value."""
        problems: list[str] = []
        value = self.jwt_secret.get_secret_value()
        if value.startswith("dev-only"):
            problems.append("LIVE_JWT_SECRET is the insecure development default")
        elif len(value.encode("utf-8")) < MIN_SECRET_BYTES:
            problems.append(
                f"LIVE_JWT_SECRET is {len(value.encode('utf-8'))} bytes; HMAC keys must be at "
                f"least {MIN_SECRET_BYTES} (RFC 7518 section 3.2)"
            )
        if not self.auth.webhook_secret:
            problems.append(
                "auth.webhook_secret is unset; the webhook accepts unsigned events, "
                "which lets anyone who can reach it write into the index"
            )
        elif len(self.auth.webhook_secret.encode("utf-8")) < MIN_SECRET_BYTES:
            problems.append(f"auth.webhook_secret is shorter than {MIN_SECRET_BYTES} bytes")
        if self.llm.provider == "openai" and self.openai_api_key is None:
            problems.append("llm.provider=openai but LIVE_OPENAI_API_KEY is unset")
        if self.llm.provider == "anthropic" and self.anthropic_api_key is None:
            problems.append("llm.provider=anthropic but LIVE_ANTHROPIC_API_KEY is unset")
        if self.env == "prod" and self.store.provider == "memory":
            problems.append("store.provider=memory in prod; the index does not survive a restart")
        if self.env == "prod" and self.bus.provider == "memory":
            problems.append("bus.provider=memory in prod; events are lost on restart and not shared between replicas")
        return problems


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    return data


def _deep_merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in overlay.items():
        if key in out and isinstance(out[key], dict) and isinstance(value, dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def build_settings(env: str | None = None, **overrides: Any) -> Settings:
    global _LAYERED
    env = env or os.environ.get("LIVE_ENV", "dev")
    layered = _deep_merge(_load_yaml(CONFIG_DIR / "base.yaml"), _load_yaml(CONFIG_DIR / f"{env}.yaml"))
    layered["env"] = env
    _LAYERED = layered
    # `env` is passed as an INIT override, which outranks the environment
    # variable. Without this, `build_settings("prod")` under a shell that has
    # LIVE_ENV=test loads configs/prod.yaml but reports env="test" — so the
    # production guard below never fires and a deployment starts with the
    # development JWT secret and an unsigned webhook. Found by a test that did
    # exactly that; the explicit argument is the caller's decision and must win
    # over the ambient default.
    settings = Settings(env=env, **overrides)  # type: ignore[arg-type]
    if settings.env == "prod":
        problems = settings.insecure_defaults()
        if problems:
            raise RuntimeError("refusing to start in prod with development settings:\n  - " + "\n  - ".join(problems))
    return settings


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return build_settings()
