"""Configuration: layered YAML, then environment, with a production guard.

Layering order, lowest priority first:

    configs/base.yaml  ->  configs/<env>.yaml  ->  environment (LCA_*)  ->  explicit kwargs

The YAML layer is deliberately the *lowest* priority. A file checked into the
repository must never beat an environment variable set by the deployment, or a
staging value committed once quietly becomes the production value everywhere.

Nested settings use a double underscore: `LCA_RETRIEVAL__TOP_K=12`.
"""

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
    """Where `configs/` and `data/` live.

    Walks up from this file looking for `configs/base.yaml`, which works in a
    checkout, and falls back to the current directory otherwise. `LCA_REPO_ROOT`
    overrides both: an installed wheel has no repository above it, and without
    the override every relative path resolves inside the virtualenv — which
    looks like an empty corpus rather than a deployment mistake.
    """
    override = os.environ.get("LCA_REPO_ROOT")
    if override:
        return Path(override).resolve()
    for candidate in Path(__file__).resolve().parents:
        if (candidate / "configs" / "base.yaml").is_file():
            return candidate
    return Path.cwd()


REPO_ROOT = _find_repo_root()
CONFIG_DIR = REPO_ROOT / "configs"


class IngestSettings(BaseModel):
    model_config = {"extra": "forbid"}

    corpus_dir: str = "data/corpus"
    persist_dir: str = "var/chroma"
    collection: str = "handbook"
    # Markdown headers first, then a character split of anything still too big.
    # `docs/ARCHITECTURE.md` section 2 argues this against the alternatives; the
    # short version is that these documents already carry their own semantic
    # boundaries and throwing them away to cut on token counts is throwing away
    # the only structure the corpus has.
    splitter: Literal["markdown_header", "recursive", "token"] = "markdown_header"
    chunk_size: int = Field(default=900, ge=100, le=8000)
    chunk_overlap: int = Field(default=120, ge=0, le=2000)


class RetrievalSettings(BaseModel):
    model_config = {"extra": "forbid"}

    top_k: int = Field(default=5, ge=1, le=50)
    # What the ensemble pulls from each branch before fusion. Larger than
    # `top_k` on purpose: reranking can only reorder what it is given.
    fetch_k: int = Field(default=12, ge=1, le=100)
    # EnsembleRetriever fuses by reciprocal rank, so these weight *ranks*, not
    # scores. Dense slightly ahead of BM25 because the corpus is prose; a
    # corpus of error codes and identifiers would want the reverse.
    dense_weight: float = Field(default=0.6, ge=0.0, le=1.0)
    bm25_weight: float = Field(default=0.4, ge=0.0, le=1.0)
    rerank: bool = True
    # `pairwise` is the deterministic stand-in that needs no model download;
    # `cross_encoder` is the production path (a BGE reranker through
    # LangChain's `CrossEncoderReranker`) and needs the `rerank` extra.
    reranker: Literal["pairwise", "cross_encoder"] = "pairwise"
    rerank_top_n: int = Field(default=5, ge=1, le=50)
    # Below this the compressor drops a document entirely. A reranker that
    # only reorders still hands the generator its worst candidate.
    rerank_min_score: float = Field(default=0.05, ge=0.0, le=1.0)


class AgentSettings(BaseModel):
    model_config = {"extra": "forbid"}

    # Every loop in the graph is bounded. An agent that can rewrite its query
    # forever will, on the one question a week that nothing answers.
    max_rewrites: int = Field(default=2, ge=0, le=5)
    max_generations: int = Field(default=2, ge=1, le=5)
    max_tool_calls: int = Field(default=4, ge=0, le=20)
    recursion_limit: int = Field(default=25, ge=5, le=200)
    # Fraction of retrieved documents that must be graded relevant before the
    # graph will generate from them.
    min_relevant_fraction: float = Field(default=0.34, ge=0.0, le=1.0)
    # Below this groundedness the answer is regenerated, then refused.
    min_groundedness: float = Field(default=0.6, ge=0.0, le=1.0)
    web_search_fallback: bool = True
    # An artificial delay before each node, in seconds. Zero everywhere except
    # where timing-dependent behaviour has to be reproducible: the
    # client-disconnect test needs a window in which to disconnect, and this
    # graph finishes in about twenty milliseconds. A real deployment's nodes
    # take hundreds of milliseconds each because they call a model over a
    # network -- this knob restores that shape without pretending to be a
    # model. It is refused in prod.
    node_delay_seconds: float = Field(default=0.0, ge=0.0, le=5.0)


class LLMSettings(BaseModel):
    model_config = {"extra": "forbid"}

    provider: Literal["deterministic", "openai", "anthropic"] = "deterministic"
    model: str = "gpt-4o-mini"
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=800, ge=64, le=8192)
    timeout_seconds: float = Field(default=45.0, gt=0)
    # Tokens per second the deterministic model emits when streaming. Real
    # models stream at a rate the network decides; this one needs a rate so the
    # cancellation test has something to cancel.
    stream_tokens_per_second: float = Field(default=60.0, gt=0)


class EmbeddingSettings(BaseModel):
    model_config = {"extra": "forbid"}

    provider: Literal["hashing", "openai"] = "hashing"
    model: str = "text-embedding-3-small"
    dim: int = Field(default=384, ge=32, le=4096)


class MemorySettings(BaseModel):
    model_config = {"extra": "forbid"}

    checkpointer: Literal["sqlite", "memory", "postgres"] = "sqlite"
    sqlite_path: str = "var/checkpoints.sqlite"
    postgres_dsn: str = ""
    # Conversation retention. LangGraph's savers do not expire anything on
    # their own, so without this the checkpoint store grows for as long as the
    # service runs -- see `docs/OPERATIONS.md`.
    ttl_hours: int = Field(default=72, ge=1, le=24 * 365)
    max_turns_in_context: int = Field(default=6, ge=1, le=100)


class TracingSettings(BaseModel):
    model_config = {"extra": "forbid"}

    # Both paths are implemented. LangSmith when a key is present and the
    # backend is reachable; OpenTelemetry otherwise, which is what an estate
    # with its own collector and no third-party egress actually needs.
    backend: Literal["none", "langsmith", "otel"] = "otel"
    project: str = "lcagent"
    otlp_endpoint: str = ""
    sample_ratio: float = Field(default=1.0, ge=0.0, le=1.0)


class AuthSettings(BaseModel):
    model_config = {"extra": "forbid"}

    require_auth: bool = True
    jwt_algorithms: list[str] = Field(default_factory=lambda: ["HS256"])
    jwt_audience: str = "lcagent"
    jwt_issuer: str = ""
    rate_limit_per_minute: int = Field(default=60, ge=1, le=10_000)


class ObservabilitySettings(BaseModel):
    model_config = {"extra": "forbid"}

    log_level: str = "INFO"
    log_json: bool = True
    service_name: str = "lcagent"


class EvalSettings(BaseModel):
    model_config = {"extra": "forbid"}

    golden_path: str = "src/lcagent/eval/golden/golden_set.yaml"
    baseline_path: str = "eval_baseline.json"
    dataset_name: str = "lcagent-golden"
    min_groundedness: float = Field(default=0.9, ge=0.0, le=1.0)
    min_answer_relevance: float = Field(default=0.85, ge=0.0, le=1.0)
    min_context_recall: float = Field(default=0.85, ge=0.0, le=1.0)
    min_context_precision: float = Field(default=0.6, ge=0.0, le=1.0)
    # 1.0, and the only metric with no tolerance. Routing is structural and
    # binary: a question either reached the corrective branch it needed or it
    # did not. Averaging it hides exactly the regression it exists to catch --
    # at 0.9 across 35 examples the gate tolerates three failures, and there
    # are exactly three web-route examples, so disabling the entire corrective
    # branch scored 0.914 and PASSED. Answer quality is a distribution and is
    # gated as one; control flow is not.
    min_routing_accuracy: float = Field(default=1.0, ge=0.0, le=1.0)
    min_correction_rate: float = Field(default=0.9, ge=0.0, le=1.0)
    regression_tolerance: float = Field(default=0.02, ge=0.0, le=0.5)


def _yaml_layer(env: str) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    for name in ("base.yaml", f"{env}.yaml"):
        path = CONFIG_DIR / name
        if not path.is_file():
            continue
        loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        for key, value in loaded.items():
            if isinstance(value, dict) and isinstance(merged.get(key), dict):
                merged[key].update(value)
            else:
                merged[key] = value
    return merged


# Which environment's YAML the source below should read. Set by
# `build_settings` before constructing `Settings`, because a settings source is
# instantiated by pydantic-settings and cannot be handed an argument.
_ACTIVE_ENV = "dev"


class YamlConfigSource(PydanticBaseSettingsSource):
    """The YAML layer, as a real settings source at the LOWEST priority.

    The first implementation passed the YAML values to `Settings(**values)`,
    which looks equivalent and is the exact opposite: in pydantic-settings,
    init kwargs are the *highest* priority source. Committed configuration
    therefore beat every environment variable, silently -- `LCA_RETRIEVAL__TOP_K=17`
    did nothing at all, and the docstring promising otherwise was wrong for as
    long as it took a test to ask. Expressing it as a source is the only way to
    put it where it belongs.
    """

    def get_field_value(self, field: Any, field_name: str) -> tuple[Any, str, bool]:  # pragma: no cover - unused
        return None, field_name, False

    def __call__(self) -> dict[str, Any]:
        return _yaml_layer(_ACTIVE_ENV)


class Settings(BaseSettings):
    """Everything the service reads, in one typed object."""

    model_config = SettingsConfigDict(
        env_prefix="LCA_",
        env_nested_delimiter="__",
        env_file=".env",
        extra="ignore",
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
        """Highest priority first. YAML last, deliberately."""
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            file_secret_settings,
            YamlConfigSource(settings_cls),
        )

    env: Literal["dev", "staging", "prod", "test"] = "dev"

    ingest: IngestSettings = Field(default_factory=IngestSettings)
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)
    agent: AgentSettings = Field(default_factory=AgentSettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    embeddings: EmbeddingSettings = Field(default_factory=EmbeddingSettings)
    memory: MemorySettings = Field(default_factory=MemorySettings)
    tracing: TracingSettings = Field(default_factory=TracingSettings)
    auth: AuthSettings = Field(default_factory=AuthSettings)
    observability: ObservabilitySettings = Field(default_factory=ObservabilitySettings)
    eval: EvalSettings = Field(default_factory=EvalSettings)

    jwt_secret: SecretStr = SecretStr("dev-only-insecure-change-me-before-any-deployment")
    openai_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None
    langsmith_api_key: SecretStr | None = None
    tavily_api_key: SecretStr | None = None

    def resolved_path(self, path: str | Path) -> Path:
        candidate = Path(path)
        return candidate if candidate.is_absolute() else (REPO_ROOT / candidate)

    def insecure_defaults(self) -> list[str]:
        """Settings unfit for production, reported by name and never by value."""
        problems: list[str] = []
        secret = self.jwt_secret.get_secret_value()
        if secret.startswith("dev-only"):
            problems.append("LCA_JWT_SECRET is the insecure development default")
        elif len(secret.encode("utf-8")) < MIN_SECRET_BYTES:
            problems.append(
                f"LCA_JWT_SECRET is {len(secret.encode('utf-8'))} bytes; HMAC keys must be at least "
                f"{MIN_SECRET_BYTES} (RFC 7518 section 3.2)"
            )
        if self.llm.provider == "openai" and self.openai_api_key is None:
            problems.append("llm.provider=openai but LCA_OPENAI_API_KEY is unset")
        if self.llm.provider == "anthropic" and self.anthropic_api_key is None:
            problems.append("llm.provider=anthropic but LCA_ANTHROPIC_API_KEY is unset")
        if self.embeddings.provider == "openai" and self.openai_api_key is None:
            problems.append("embeddings.provider=openai but LCA_OPENAI_API_KEY is unset")
        if self.tracing.backend == "langsmith" and self.langsmith_api_key is None:
            problems.append("tracing.backend=langsmith but LCA_LANGSMITH_API_KEY is unset")
        if self.tracing.backend == "otel" and not self.tracing.otlp_endpoint and self.env == "prod":
            problems.append("tracing.backend=otel but tracing.otlp_endpoint is empty")
        if self.env == "prod":
            if self.llm.provider == "deterministic":
                problems.append(
                    "llm.provider=deterministic in prod; the offline model answers from the retrieved "
                    "text and is a fixture, not a product"
                )
            if self.memory.checkpointer == "memory":
                problems.append(
                    "memory.checkpointer=memory in prod; conversations would be lost on every restart "
                    "and would not be shared between replicas"
                )
            if not self.auth.require_auth:
                problems.append("auth.require_auth is off in prod")
            if self.agent.node_delay_seconds:
                problems.append("agent.node_delay_seconds is set in prod; it is a test affordance")
        return problems


def build_settings(env: str | None = None, **overrides: Any) -> Settings:
    global _ACTIVE_ENV  # noqa: PLW0603
    resolved = env or os.environ.get("LCA_ENV", "dev")
    _ACTIVE_ENV = resolved
    settings = Settings(env=resolved, **overrides)
    if settings.env == "prod":
        problems = settings.insecure_defaults()
        if problems:
            raise RuntimeError("refusing to start in prod with development settings:\n  - " + "\n  - ".join(problems))
    return settings


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return build_settings()
