"""Configuration: YAML overlays + environment, layered for environment promotion.

    code defaults < configs/base.yaml < configs/{RAG_ENV}.yaml < RAG_* env vars

Two rules that exist because this is a platform, not a service:

**Secrets never come from YAML.** The JWT signing key, the PII master key and
provider API keys are environment-only. A config file with a key in it ends up
in a git history.

**Tenant policy is not in this file.** Per-tenant governance lives in the tenant
registry, because it changes on a customer's timetable rather than on a deploy,
and because changing it must produce an audit record. Anything here is a
platform-wide default that a tenant policy may narrow but never widen.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, cast

import yaml
from pydantic import BaseModel, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"

# RFC 7518 section 3.2: an HS256 key must be at least the size of the hash
# output. Shorter keys are recoverable offline from one captured token.
MIN_SECRET_BYTES = 32


class StoreSettings(BaseModel):
    backend: Literal["embedded", "milvus", "elasticsearch"] = "embedded"
    path: Path = Field(default=Path("var/store/chunks.sqlite3"))
    uri: str = "http://localhost:19530"
    collection: str = "rag_chunks"
    index_name: str = "rag-chunks"
    consistency_level: str = "Bounded"
    hnsw_m: int = Field(32, ge=4, le=128)
    hnsw_ef_construction: int = Field(200, ge=16, le=2048)
    hnsw_ef_search: int = Field(128, ge=8, le=2048)


class EmbeddingSettings(BaseModel):
    provider: Literal["hashing", "openai"] = "hashing"
    model: str = "local-hashing-v1"
    dimensions: int = Field(512, ge=32, le=4096)
    batch_size: int = Field(96, ge=1, le=2048)
    api_base: str = "https://api.openai.com/v1"
    timeout_s: float = 30.0


class ChunkingSettings(BaseModel):
    chunk_size: int = Field(800, ge=64, le=8000)
    chunk_overlap: int = Field(120, ge=0, le=2000)


class RetrievalSettings(BaseModel):
    top_k: int = Field(5, ge=1, le=25)
    candidates: int = Field(30, ge=1, le=500)
    low_confidence_threshold: float = 0.25


class RoutingSettings(BaseModel):
    enabled: bool = True
    cheap_model: str = "gpt-4o-mini"
    cheap_prompt_usd_per_1k: float = 0.00015
    cheap_completion_usd_per_1k: float = 0.0006
    capable_model: str = "gpt-4o"
    capable_prompt_usd_per_1k: float = 0.0025
    capable_completion_usd_per_1k: float = 0.01
    simple_below: float = Field(0.30, ge=0.0, le=1.0)
    complex_at: float = Field(0.58, ge=0.0, le=1.0)
    retry_capable_on_failure: bool = True


class CacheSettings(BaseModel):
    enabled: bool = True
    similarity_threshold: float = Field(0.94, ge=0.5, le=1.0)
    max_entries_per_bucket: int = Field(256, ge=1, le=100_000)
    default_ttl_seconds: float = Field(900.0, ge=0.0)


class LLMSettings(BaseModel):
    #: Ordered failover chain. The first entry is primary; each subsequent one
    #: is tried when the previous is unavailable. `extractive` is deliberately
    #: last so the platform degrades to quoting retrieved text rather than to an
    #: error page.
    chain: list[Literal["openai", "anthropic", "ollama", "extractive"]] = Field(
        default_factory=lambda: cast(
            "list[Literal['openai', 'anthropic', 'ollama', 'extractive']]", ["extractive"]
        )
    )
    temperature: float = Field(0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(800, ge=16, le=8192)
    timeout_s: float = 60.0
    openai_base: str = "https://api.openai.com/v1"
    anthropic_base: str = "https://api.anthropic.com/v1"
    ollama_base: str = "http://localhost:11434"
    ollama_model: str = "llama3.1:8b"
    anthropic_model: str = "claude-3-5-haiku-latest"


class GovernanceSettings(BaseModel):
    audit_path: Path = Field(default=Path("var/audit/audit.jsonl"))
    audit_fsync: bool = True
    use_ner: bool = False
    #: Below this fraction of attributed claims, an answer is flagged and the
    #: attribution failure is audited. 0.7 tolerates a sentence of connective
    #: prose; much lower and genuinely ungrounded answers pass.
    attribution_threshold: float = Field(0.70, ge=0.0, le=1.0)
    block_on_attribution_failure: bool = False


class AuthSettings(BaseModel):
    require_auth: bool = True
    jwt_algorithm: Literal["HS256", "RS256"] = "HS256"
    jwt_issuer: str = "rag-platform"
    jwt_audience: str = "rag-platform"
    jwt_leeway_seconds: int = Field(30, ge=0, le=300)
    rate_limit_per_minute: int = Field(60, ge=1)
    max_query_chars: int = Field(4000, ge=16)


class EvalSettings(BaseModel):
    golden_path: Path = Field(default=Path("src/ragplatform/eval/golden/golden_set.yaml"))
    report_path: Path = Field(default=Path("var/eval/report.json"))
    baseline_path: Path = Field(default=Path("eval_baseline.json"))
    isolation_threshold: float = Field(1.0, ge=0.0, le=1.0)
    groundedness_threshold: float = Field(0.80, ge=0.0, le=1.0)
    precision_threshold: float = Field(0.60, ge=0.0, le=1.0)
    #: How far a metric may fall below the stored prod baseline and still
    #: promote. Small but non-zero: a strict equality gate fails on judge noise
    #: and teams learn to bypass it.
    max_regression: float = Field(0.02, ge=0.0, le=0.5)


class ObservabilitySettings(BaseModel):
    log_level: str = "INFO"
    log_json: bool = True
    otel_exporter: Literal["console", "otlp", "none"] = "none"
    otel_endpoint: str = "http://localhost:4318/v1/traces"
    service_name: str = "rag-platform"


class ResilienceSettings(BaseModel):
    max_attempts: int = Field(4, ge=1, le=10)
    base_delay_s: float = Field(0.25, ge=0.0)
    max_delay_s: float = Field(8.0, ge=0.0)
    jitter: float = Field(0.3, ge=0.0, le=1.0)
    breaker_fail_threshold: int = Field(5, ge=1)
    breaker_reset_s: float = Field(30.0, ge=1.0)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="RAG_",
        env_nested_delimiter="__",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    env: Literal["dev", "staging", "prod", "test"] = "dev"
    version: str = "1.0.0"
    data_dir: Path = Field(default=Path("data"))
    tenants_path: Path = Field(default=Path("var/tenants.json"))

    store: StoreSettings = StoreSettings()
    embedding: EmbeddingSettings = EmbeddingSettings()
    chunking: ChunkingSettings = ChunkingSettings()
    retrieval: RetrievalSettings = RetrievalSettings()
    routing: RoutingSettings = RoutingSettings()
    cache: CacheSettings = CacheSettings()
    llm: LLMSettings = LLMSettings()
    governance: GovernanceSettings = GovernanceSettings()
    auth: AuthSettings = AuthSettings()
    eval: EvalSettings = EvalSettings()
    observability: ObservabilitySettings = ObservabilitySettings()
    resilience: ResilienceSettings = ResilienceSettings()

    # -- secrets: environment only --------------------------------------- #
    jwt_secret: SecretStr = SecretStr("dev-only-insecure-change-me")
    jwt_public_key: SecretStr | None = None
    pii_master_key: SecretStr = SecretStr("dev-only-insecure-pii-key-change-me")
    openai_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None

    def resolved_path(self, path: Path | str) -> Path:
        candidate = Path(path)
        return candidate if candidate.is_absolute() else (REPO_ROOT / candidate)

    def insecure_defaults(self) -> list[str]:
        """Which secrets are unfit for production.

        Surfaced by `/health` and refused outright at startup in prod. A
        platform that boots in production with the sample signing key is one
        forged JWT away from a cross-tenant breach, and that has to be a startup
        failure rather than a warning nobody reads.

        Two separate checks, because catching only the first is a trap. The
        prefix check catches the operator who never set the variable. The length
        check catches the one who did but chose `hunter2`: for HMAC, the key IS
        the security parameter, and a short one is recovered offline from a
        single captured token in seconds -- after which the attacker mints a
        token for any tenant and any role set they like. RFC 7518 section 3.2
        requires an HS256 key of at least the hash output size, 32 bytes, and
        that is the floor enforced here.

        The same floor applies to the PII master key, which is the HMAC key
        behind every tokenised surrogate: recovering it lets an attacker
        re-derive the surrogate for a guessed plaintext and confirm, for
        instance, that a specific national ID appears in a specific tenant's
        corpus.
        """
        problems: list[str] = []
        for name, value in (
            ("RAG_JWT_SECRET", self.jwt_secret.get_secret_value()),
            ("RAG_PII_MASTER_KEY", self.pii_master_key.get_secret_value()),
        ):
            if value.startswith("dev-only"):
                problems.append(f"{name} is the insecure development default")
            elif len(value.encode("utf-8")) < MIN_SECRET_BYTES:
                # Deliberately reports the length, never the value: this string
                # reaches `/health` and the startup log.
                problems.append(
                    f"{name} is {len(value.encode('utf-8'))} bytes; "
                    f"HMAC keys must be at least {MIN_SECRET_BYTES} "
                    "(RFC 7518 section 3.2). Generate one with "
                    "`python -c 'import secrets; print(secrets.token_urlsafe(32))'`"
                )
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
    env = env or os.environ.get("RAG_ENV", "dev")
    layered = _deep_merge(
        _load_yaml(CONFIG_DIR / "base.yaml"), _load_yaml(CONFIG_DIR / f"{env}.yaml")
    )
    layered["env"] = env
    layered = _deep_merge(layered, overrides)
    settings = Settings(**layered)

    if settings.env == "prod":
        problems = settings.insecure_defaults()
        if problems:
            raise RuntimeError(
                "refusing to start in prod with development secrets:\n  - "
                + "\n  - ".join(problems)
            )
    return settings


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return build_settings()


def reset_settings_cache() -> None:
    get_settings.cache_clear()
