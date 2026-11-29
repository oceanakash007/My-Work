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
    for every other kind (site-packages), which is how a Docker image ships
    with every relative path resolving inside the virtualenv. Learned on the
    previous system in this playbook; a marker search does not have that
    failure mode.
    """
    override = os.environ.get("RAG_REPO_ROOT")
    if override:
        return Path(override).resolve()
    for candidate in Path(__file__).resolve().parents:
        if (candidate / "configs" / "base.yaml").is_file():
            return candidate
    return Path.cwd()


REPO_ROOT = _find_repo_root()
CONFIG_DIR = REPO_ROOT / "configs"


class ChunkSettings(BaseModel):
    model_config = {"extra": "forbid"}

    # Parent: a section. Big enough to carry a clause in its context.
    parent_target_tokens: int = Field(default=1500, ge=200)
    parent_max_tokens: int = Field(default=2200, ge=300)
    # Child: a passage. Small enough that a query about one clause lands on
    # the chunk containing it rather than on a blurred whole-section vector.
    child_target_tokens: int = Field(default=200, ge=40)
    child_overlap_tokens: int = Field(default=30, ge=0)
    child_min_tokens: int = Field(default=40, ge=10)


class DedupSettings(BaseModel):
    model_config = {"extra": "forbid"}

    enabled: bool = True
    num_perm: int = Field(default=128, ge=16, le=512)
    shingle_size: int = Field(default=5, ge=2, le=12)
    threshold: float = Field(default=0.80, ge=0.0, le=1.0)
    # Jaccard estimate at which two children are called duplicates. 0.80 with
    # 5-word shingles catches a boilerplate paragraph with one date changed
    # and misses two clauses that merely share a sentence. ARCHITECTURE.md
    # has the false-positive/false-negative curve behind this number.
    min_tokens_to_consider: int = Field(default=40, ge=5)
    # Tiny chunks (a heading line, a signature block) are near-duplicates of
    # each other by accident; below this they are not fingerprinted at all.


class StoreSettings(BaseModel):
    model_config = {"extra": "forbid"}

    backend: Literal["local", "server"] = "local"
    url: str = "http://localhost:6333"
    path: str = "var/qdrant"  # local mode; ":memory:" for tests
    collection_alias: str = "docrag"
    # Queries go to the ALIAS, never to a collection by name. That indirection
    # is the whole zero-downtime migration mechanism: a new collection is
    # built and verified while the alias still points at the old one, and the
    # cutover is one atomic alias update.
    upload_batch: int = Field(default=512, ge=16)
    hnsw_m: int = Field(default=16, ge=4)
    hnsw_ef_construct: int = Field(default=100, ge=8)
    search_ef: int = Field(default=128, ge=8)
    on_disk_payload: bool = False
    max_inflight_searches: int = Field(default=32, ge=1)
    # Concurrent searches allowed through one store client. A fan-out
    # multiplies request concurrency by its width; without a bound, the
    # client's connection pool is the thing that fails first.


class RetrievalSettings(BaseModel):
    model_config = {"extra": "forbid"}

    candidates: int = Field(default=60, ge=5)
    # How many children to pull from the vector index before grouping,
    # diversity and reranking. Over-fetching is what makes the diversity
    # constraint able to find a second document at all.
    top_k: int = Field(default=8, ge=1)
    max_per_document: int = Field(default=3, ge=1)
    # The diversity constraint. With it at 3, a question about "all vendor
    # contracts" cannot be answered from the one contract whose eight
    # sections all happen to score highest. OPERATIONS.md explains how to tune
    # it from observed query patterns.
    rerank: bool = True
    rerank_candidates: int = Field(default=30, ge=1)
    collapse_duplicates: bool = True
    parent_context_max_tokens: int = Field(default=6000, ge=500)


class DecompositionSettings(BaseModel):
    model_config = {"extra": "forbid"}

    enabled: bool = True
    max_sub_questions: int = Field(default=12, ge=1, le=50)
    min_documents_for_per_document: int = Field(default=2, ge=2)
    use_llm: bool = True
    # Words in a question that name a document population, mapped to the
    # DocType they select. "Which vendor charges the most?" enumerates the
    # vendor contracts; nothing in the retrieval layer knows that unless it
    # is written here. Corpus vocabulary, hence configuration, not code.
    type_words: dict[str, str] = Field(
        default_factory=lambda: {
            "contract": "contract",
            "contracts": "contract",
            "agreement": "contract",
            "agreements": "contract",
            "vendor": "contract",
            "vendors": "contract",
            "supplier": "contract",
            "suppliers": "contract",
            "policy": "policy",
            "policies": "policy",
            "report": "report",
            "reports": "report",
            "review": "report",
            "reviews": "report",
            "memo": "memo",
            "memos": "memo",
        }
    )


class LLMSettings(BaseModel):
    model_config = {"extra": "forbid"}

    provider: Literal["extractive", "openai", "anthropic"] = "extractive"
    model: str = "gpt-4o-mini"
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_output_tokens: int = Field(default=1200, ge=64)
    timeout_seconds: float = Field(default=45.0, gt=0)


class RerankSettings(BaseModel):
    model_config = {"extra": "forbid"}

    provider: Literal["lexical", "cross-encoder"] = "lexical"
    model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    batch_size: int = Field(default=32, ge=1)
    timeout_seconds: float = Field(default=10.0, gt=0)


class IngestSettings(BaseModel):
    model_config = {"extra": "forbid"}

    workers: int = Field(default=4, ge=1, le=64)
    embed_batch: int = Field(default=256, ge=8)


class AuthSettings(BaseModel):
    model_config = {"extra": "forbid"}

    require_auth: bool = False
    jwt_algorithms: list[str] = Field(default_factory=lambda: ["HS256"])
    jwt_issuer: str = ""
    jwt_audience: str = "docrag"
    rate_limit_per_minute: int = Field(default=120, ge=1)


class EvalSettings(BaseModel):
    model_config = {"extra": "forbid"}

    golden_path: str = "src/docrag/eval/golden/golden_set.yaml"
    baseline_path: str = "eval_baseline.json"
    min_faithfulness: float = Field(default=0.85, ge=0.0, le=1.0)
    min_context_recall: float = Field(default=0.80, ge=0.0, le=1.0)
    min_answer_relevancy: float = Field(default=0.50, ge=0.0, le=1.0)
    min_citation_coverage: float = Field(default=0.90, ge=0.0, le=1.0)
    min_citation_precision: float = Field(default=0.90, ge=0.0, le=1.0)
    min_cross_document_rate: float = Field(default=0.90, ge=0.0, le=1.0)
    regression_tolerance: float = Field(default=0.02, ge=0.0, le=0.5)


class ObservabilitySettings(BaseModel):
    model_config = {"extra": "forbid"}

    log_level: str = "INFO"
    log_json: bool = True
    trace_exporter: Literal["none", "console", "otlp"] = "none"
    otlp_endpoint: str = ""
    service_name: str = "docrag"


class ResilienceSettings(BaseModel):
    model_config = {"extra": "forbid"}

    max_attempts: int = Field(default=3, ge=1)
    base_delay_seconds: float = Field(default=0.4, gt=0)
    max_delay_seconds: float = Field(default=8.0, gt=0)
    breaker_failure_threshold: int = Field(default=5, ge=1)
    breaker_reset_seconds: float = Field(default=30.0, gt=0)


class _YamlSource(PydanticBaseSettingsSource):
    """The layered YAML files as the LOWEST-priority settings source.

    The obvious implementation -- read the YAML, pass it as keyword
    arguments to ``Settings(**layered)`` -- is wrong in a way that only
    shows up in operations: pydantic-settings ranks init kwargs above
    environment variables, so any key present in ``base.yaml`` could never
    be overridden from the environment. ``RAG_EMBEDDING_DIM=512`` was
    silently ignored because ``embedding_dim`` was in the YAML. Found by
    running the migration runbook and being unable to point the CLI at the
    new collection. As a custom source, YAML ranks below the environment
    and the ``.env`` file, and explicit ``build_settings(**overrides)``
    kwargs rank above everything.
    """

    def __init__(self, settings_cls: type[BaseSettings], data: dict[str, Any]) -> None:
        super().__init__(settings_cls)
        self._data = data

    def get_field_value(self, field: Any, field_name: str) -> tuple[Any, str, bool]:  # pragma: no cover
        del field  # required by the base class; __call__ supplies everything
        return self._data.get(field_name), field_name, False

    def __call__(self) -> dict[str, Any]:
        return dict(self._data)


_LAYERED: dict[str, Any] = {}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="RAG_",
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
        # Highest priority first: explicit overrides, environment, .env,
        # secrets directory, then the YAML layers.
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            file_secret_settings,
            _YamlSource(settings_cls, _LAYERED),
        )

    env: Literal["dev", "test", "staging", "prod"] = "dev"
    corpus_dir: str = "data/corpus"
    manifest_path: str = "var/manifest.json"
    embedding_provider: Literal["hashing", "openai"] = "hashing"
    embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = Field(default=256, ge=32)

    chunk: ChunkSettings = ChunkSettings()
    dedup: DedupSettings = DedupSettings()
    store: StoreSettings = StoreSettings()
    retrieval: RetrievalSettings = RetrievalSettings()
    decomposition: DecompositionSettings = DecompositionSettings()
    llm: LLMSettings = LLMSettings()
    rerank: RerankSettings = RerankSettings()
    ingest: IngestSettings = IngestSettings()
    auth: AuthSettings = AuthSettings()
    eval: EvalSettings = EvalSettings()
    observability: ObservabilitySettings = ObservabilitySettings()
    resilience: ResilienceSettings = ResilienceSettings()

    jwt_secret: SecretStr = SecretStr("dev-only-insecure-change-me")
    qdrant_api_key: SecretStr | None = None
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
            problems.append("RAG_JWT_SECRET is the insecure development default")
        elif len(value.encode("utf-8")) < MIN_SECRET_BYTES:
            problems.append(
                f"RAG_JWT_SECRET is {len(value.encode('utf-8'))} bytes; HMAC keys must be at "
                f"least {MIN_SECRET_BYTES} (RFC 7518 section 3.2)"
            )
        if self.store.backend == "server" and self.qdrant_api_key is None:
            problems.append("store.backend=server but RAG_QDRANT_API_KEY is unset")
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
    env = env or os.environ.get("RAG_ENV", "dev")
    layered = _deep_merge(_load_yaml(CONFIG_DIR / "base.yaml"), _load_yaml(CONFIG_DIR / f"{env}.yaml"))
    layered["env"] = env
    _LAYERED = layered
    settings = Settings(**overrides)
    if settings.env == "prod":
        problems = settings.insecure_defaults()
        if problems:
            raise RuntimeError(
                "refusing to start in prod with development secrets:\n  - " + "\n  - ".join(problems)
            )
    return settings


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return build_settings()
