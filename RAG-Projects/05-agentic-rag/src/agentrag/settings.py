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
    for every other kind, which is how a Docker image ships with every
    relative path resolving inside the virtualenv.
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


class BudgetSettings(BaseModel):
    """The hard limits. Every one of them is enforced, and every one is tested.

    These are not tuning knobs with a safety story attached -- they are the
    termination proof. The state machine's transition table alone does not
    bound the loop (REWRITE can return to RETRIEVE, REFINE to GENERATE); these
    counters do, and the graph checks them before every transition.
    """

    model_config = {"extra": "forbid"}

    max_retrievals: int = Field(default=3, ge=1, le=20)
    max_tool_calls: int = Field(default=8, ge=1, le=100)
    max_steps: int = Field(default=24, ge=4, le=500)
    max_refinements: int = Field(default=2, ge=0, le=10)
    max_seconds: float = Field(default=30.0, gt=0)
    max_tokens: int = Field(default=20_000, ge=100)
    max_cost_usd: float = Field(default=0.25, gt=0)


class RetrievalSettings(BaseModel):
    model_config = {"extra": "forbid"}

    top_k: int = Field(default=6, ge=1)
    candidates: int = Field(default=24, ge=1)
    min_score: float = Field(default=0.05, ge=0.0, le=1.0)
    # The lexical half of the hybrid. Dense alone misses exact identifiers
    # ("section 4.2", "INV-2043"); lexical alone misses paraphrase.
    hybrid_alpha: float = Field(default=0.5, ge=0.0, le=1.0)


class ReflectionSettings(BaseModel):
    model_config = {"extra": "forbid"}

    provider: Literal["heuristic", "llm"] = "heuristic"
    # ISREL: a passage below this relevance score is dropped before generation.
    relevance_threshold: float = Field(default=0.30, ge=0.0, le=1.0)
    # CRAG bands over the fraction of retrieved passages judged relevant.
    crag_correct_at: float = Field(default=0.50, ge=0.0, le=1.0)
    crag_incorrect_below: float = Field(default=0.20, ge=0.0, le=1.0)
    # ISSUP: a claim below this support score is unsupported.
    support_threshold: float = Field(default=0.60, ge=0.0, le=1.0)
    # ISRET: queries scoring below this on "needs the corpus" are answered
    # without retrieval; the band between the two is UNCERTAIN, which retrieves.
    retrieval_needed_at: float = Field(default=0.50, ge=0.0, le=1.0)
    retrieval_not_needed_below: float = Field(default=0.20, ge=0.0, le=1.0)


class ToolSettings(BaseModel):
    model_config = {"extra": "forbid"}

    enabled: list[str] = Field(default_factory=lambda: ["search", "calculator", "sql", "web_search"])
    timeout_seconds: float = Field(default=5.0, gt=0)
    sql_path: str = "data/warehouse.sqlite"
    sql_row_limit: int = Field(default=200, ge=1)
    web_provider: Literal["none", "tavily"] = "none"
    web_results: int = Field(default=3, ge=1, le=20)


class LLMSettings(BaseModel):
    model_config = {"extra": "forbid"}

    provider: Literal["extractive", "openai", "anthropic"] = "extractive"
    model: str = "gpt-4o-mini"
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_output_tokens: int = Field(default=800, ge=64)
    timeout_seconds: float = Field(default=45.0, gt=0)
    # Priced per million tokens, used by the cost budget. Wrong numbers here
    # mean a budget that does not bind; they are configuration for that reason.
    input_usd_per_mtok: float = Field(default=0.15, ge=0.0)
    output_usd_per_mtok: float = Field(default=0.60, ge=0.0)


class AuthSettings(BaseModel):
    model_config = {"extra": "forbid"}

    require_auth: bool = False
    jwt_algorithms: list[str] = Field(default_factory=lambda: ["HS256"])
    jwt_issuer: str = ""
    jwt_audience: str = "agentrag"
    rate_limit_per_minute: int = Field(default=60, ge=1)


class EvalSettings(BaseModel):
    model_config = {"extra": "forbid"}

    golden_path: str = "src/agentrag/eval/golden/golden_set.yaml"
    baseline_path: str = "eval_baseline.json"
    min_route_accuracy: float = Field(default=0.90, ge=0.0, le=1.0)
    min_tool_accuracy: float = Field(default=0.90, ge=0.0, le=1.0)
    min_faithfulness: float = Field(default=0.85, ge=0.0, le=1.0)
    min_answer_relevancy: float = Field(default=0.45, ge=0.0, le=1.0)
    min_correctness: float = Field(default=0.90, ge=0.0, le=1.0)
    min_citation_coverage: float = Field(default=0.90, ge=0.0, le=1.0)
    min_abstention: float = Field(default=1.0, ge=0.0, le=1.0)
    # The corrective loop has to earn its budget. If rewriting and falling back
    # recover nothing a single pass would not have found, the branch is cost
    # without benefit and this gate says so.
    min_correction_gain: float = Field(default=0.20, ge=0.0, le=1.0)
    # Hitting a hard limit is safe but not free: it means the agent stopped
    # before it was finished. A deployment where it happens often has a problem
    # upstream of the limit.
    max_limit_hit_rate: float = Field(default=0.10, ge=0.0, le=1.0)
    regression_tolerance: float = Field(default=0.02, ge=0.0, le=0.5)


class ObservabilitySettings(BaseModel):
    model_config = {"extra": "forbid"}

    log_level: str = "INFO"
    log_json: bool = True
    trace_exporter: Literal["none", "console", "otlp"] = "none"
    otlp_endpoint: str = ""
    service_name: str = "agentrag"
    trace_dir: str = "var/traces"
    persist_traces: bool = True


class ResilienceSettings(BaseModel):
    model_config = {"extra": "forbid"}

    max_attempts: int = Field(default=3, ge=1)
    base_delay_seconds: float = Field(default=0.4, gt=0)
    max_delay_seconds: float = Field(default=8.0, gt=0)
    breaker_failure_threshold: int = Field(default=5, ge=1)
    breaker_reset_seconds: float = Field(default=30.0, gt=0)


class _YamlSource(PydanticBaseSettingsSource):
    """The layered YAML as the LOWEST-priority source.

    Passing the YAML as init kwargs ranks it ABOVE environment variables in
    pydantic-settings, so any key present in base.yaml becomes impossible to
    override from the environment. Learned the hard way on the previous system
    in this playbook; a custom source does not have that failure mode.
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
        return (init_settings, env_settings, dotenv_settings, file_secret_settings, _YamlSource(settings_cls, _LAYERED))

    env: Literal["dev", "test", "staging", "prod"] = "dev"
    corpus_dir: str = "data/corpus"
    embedding_provider: Literal["hashing", "openai"] = "hashing"
    embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = Field(default=256, ge=32)

    budget: BudgetSettings = BudgetSettings()
    retrieval: RetrievalSettings = RetrievalSettings()
    reflection: ReflectionSettings = ReflectionSettings()
    tools: ToolSettings = ToolSettings()
    llm: LLMSettings = LLMSettings()
    auth: AuthSettings = AuthSettings()
    eval: EvalSettings = EvalSettings()
    observability: ObservabilitySettings = ObservabilitySettings()
    resilience: ResilienceSettings = ResilienceSettings()

    jwt_secret: SecretStr = SecretStr("dev-only-insecure-change-me")
    openai_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None
    tavily_api_key: SecretStr | None = None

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
        if self.tools.web_provider == "tavily" and self.tavily_api_key is None:
            problems.append("tools.web_provider=tavily but RAG_TAVILY_API_KEY is unset")
        if self.llm.provider == "openai" and self.openai_api_key is None:
            problems.append("llm.provider=openai but RAG_OPENAI_API_KEY is unset")
        if self.llm.provider == "anthropic" and self.anthropic_api_key is None:
            problems.append("llm.provider=anthropic but RAG_ANTHROPIC_API_KEY is unset")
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
            raise RuntimeError("refusing to start in prod with development secrets:\n  - " + "\n  - ".join(problems))
    return settings


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return build_settings()
