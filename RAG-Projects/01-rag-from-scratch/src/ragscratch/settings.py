"""12-factor configuration: YAML overlays + environment variables.

Precedence, lowest to highest:

    defaults in this file
      < configs/base.yaml
      < configs/{RAG_ENV}.yaml
      < environment variables (RAG_*)
      < explicit kwargs

The resolved settings object is hashed into the index manifest, so a config
change that would invalidate the index (embedding model, chunking parameters)
is detected at startup rather than silently serving incompatible vectors.
"""

from __future__ import annotations

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from ragscratch.models import ChunkStrategy, RetrievalMode

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"


class ChunkingSettings(BaseModel):
    strategy: ChunkStrategy = ChunkStrategy.RECURSIVE
    chunk_size: int = Field(800, ge=64, le=8000, description="Target chunk size in characters.")
    chunk_overlap: int = Field(120, ge=0, description="Overlap in characters for fixed/recursive.")
    # Semantic chunking
    semantic_window: int = Field(3, ge=1, le=10, description="Sentences per comparison window.")
    semantic_percentile: float = Field(
        90.0, ge=50.0, le=99.9, description="Breakpoint percentile of consecutive-window distance."
    )
    semantic_min_chars: int = Field(200, ge=50)
    semantic_max_chars: int = Field(2000, ge=200)

    @field_validator("chunk_overlap")
    @classmethod
    def _overlap_sane(cls, v: int, info: Any) -> int:
        size = info.data.get("chunk_size", 800)
        if v >= size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return v


class EmbeddingSettings(BaseModel):
    provider: Literal["openai", "sentence_transformers", "hashing"] = "hashing"
    model: str = "local-hashing-v1"
    dimensions: int = Field(512, ge=32, le=4096)
    batch_size: int = Field(64, ge=1, le=2048)
    # Only used by the openai provider.
    api_base: str = "https://api.openai.com/v1"
    timeout_s: float = 30.0


class IndexSettings(BaseModel):
    dir: Path = Field(default=Path("var/index"))
    # HNSW build/query parameters. See ARCHITECTURE.md for why HNSW over Flat/IVF.
    hnsw_m: int = Field(32, ge=4, le=128, description="Neighbours per node in the HNSW graph.")
    hnsw_ef_construction: int = Field(200, ge=16, le=2048)
    hnsw_ef_search: int = Field(128, ge=8, le=2048)
    # Below this corpus size a flat exact index is faster AND exact, so we use it.
    hnsw_min_vectors: int = Field(2000, ge=0)


class BM25Settings(BaseModel):
    k1: float = Field(1.5, ge=0.0, le=3.0)
    b: float = Field(0.75, ge=0.0, le=1.0)
    min_token_len: int = Field(2, ge=1)
    use_stopwords: bool = True


class RetrievalSettings(BaseModel):
    mode: RetrievalMode = RetrievalMode.HYBRID
    candidates_per_retriever: int = Field(40, ge=1, le=500)
    rrf_k: int = Field(60, ge=1, le=1000, description="RRF smoothing constant (Cormack et al.).")
    mmr_enabled: bool = True
    mmr_lambda: float = Field(0.5, ge=0.0, le=1.0)
    mmr_pool: int = Field(20, ge=1, le=200, description="Fused top-N fed into MMR.")
    rerank_enabled: bool = True
    rerank_pool: int = Field(20, ge=1, le=200, description="Candidates sent to the cross-encoder.")
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    top_k: int = Field(5, ge=1, le=50)
    low_confidence_threshold: float = Field(
        0.15,
        description="Final top-1 score below this triggers the abstain path.",
    )


class LLMSettings(BaseModel):
    provider: Literal["openai", "anthropic", "ollama", "extractive"] = "extractive"
    model: str = "extractive-v1"
    temperature: float = Field(0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(800, ge=16, le=8192)
    timeout_s: float = 60.0
    api_base: str = ""
    max_context_tokens: int = Field(6000, ge=256)


class ResilienceSettings(BaseModel):
    max_attempts: int = Field(4, ge=1, le=10)
    base_delay_s: float = Field(0.25, ge=0.0)
    max_delay_s: float = Field(8.0, ge=0.0)
    jitter: float = Field(0.3, ge=0.0, le=1.0)
    breaker_fail_threshold: int = Field(5, ge=1)
    breaker_reset_s: float = Field(30.0, ge=1.0)


class SecuritySettings(BaseModel):
    api_key: SecretStr | None = None
    require_auth: bool = False
    rate_limit_per_minute: int = Field(60, ge=1)
    max_query_chars: int = Field(4000, ge=16)
    redact_pii_in_output: bool = True
    block_on_injection: bool = True


class EvalSettings(BaseModel):
    golden_path: Path = Field(default=Path("src/ragscratch/eval/golden/golden_set.yaml"))
    faithfulness_threshold: float = Field(0.80, ge=0.0, le=1.0)
    context_precision_threshold: float = Field(0.60, ge=0.0, le=1.0)
    context_recall_threshold: float = Field(0.60, ge=0.0, le=1.0)
    answer_relevancy_threshold: float = Field(0.60, ge=0.0, le=1.0)
    judge: Literal["builtin", "llm", "ragas"] = "builtin"
    report_path: Path = Field(default=Path("var/eval/report.json"))


class ObservabilitySettings(BaseModel):
    log_level: str = "INFO"
    log_json: bool = True
    otel_enabled: bool = True
    otel_exporter: Literal["console", "otlp", "none"] = "none"
    otel_endpoint: str = "http://localhost:4318/v1/traces"
    service_name: str = "rag-from-scratch"


class Settings(BaseSettings):
    """Root settings object. Construct with `get_settings()`."""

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

    chunking: ChunkingSettings = ChunkingSettings()
    embedding: EmbeddingSettings = EmbeddingSettings()
    index: IndexSettings = IndexSettings()
    bm25: BM25Settings = BM25Settings()
    retrieval: RetrievalSettings = RetrievalSettings()
    llm: LLMSettings = LLMSettings()
    resilience: ResilienceSettings = ResilienceSettings()
    security: SecuritySettings = SecuritySettings()
    eval: EvalSettings = EvalSettings()
    observability: ObservabilitySettings = ObservabilitySettings()

    # Secrets are read from the environment only; never from YAML.
    openai_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None

    # ------------------------------------------------------------------ #

    @property
    def index_fingerprint(self) -> str:
        """Hash of every setting that, if changed, invalidates the on-disk index.

        Deliberately narrow: changing `log_level` must NOT force a re-index, but
        changing the embedding model or the chunk size must.
        """
        payload = {
            "embedding_provider": self.embedding.provider,
            "embedding_model": self.embedding.model,
            "embedding_dimensions": self.embedding.dimensions,
            "chunking": self.chunking.model_dump(mode="json"),
        }
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]

    def resolved_path(self, p: Path | str) -> Path:
        p = Path(p)
        return p if p.is_absolute() else (REPO_ROOT / p)


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a YAML mapping at the top level")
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
    # BaseSettings applies env vars on top of whatever we pass in as kwargs.
    return Settings(**layered)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return build_settings()


def reset_settings_cache() -> None:
    get_settings.cache_clear()
