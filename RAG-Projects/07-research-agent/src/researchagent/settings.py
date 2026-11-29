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
    path resolving inside the virtualenv.
    """
    override = os.environ.get("RA_REPO_ROOT")
    if override:
        return Path(override).resolve()
    for candidate in Path(__file__).resolve().parents:
        if (candidate / "configs" / "base.yaml").is_file():
            return candidate
    return Path.cwd()


REPO_ROOT = _find_repo_root()
CONFIG_DIR = REPO_ROOT / "configs"


class PlanSettings(BaseModel):
    model_config = {"extra": "forbid"}

    min_sub_questions: int = Field(default=3, ge=1, le=20)
    max_sub_questions: int = Field(default=6, ge=1, le=20)
    default_min_sources: int = Field(default=3, ge=1)
    # The default source mix a sub-question inherits. A floor per kind, not a
    # quota: the failure it guards against is monoculture — a question about
    # production practice answered entirely from papers.
    default_mix: dict[str, int] = Field(default_factory=lambda: {"academic": 1, "web": 1})
    require_approval: bool = False


class SearchSettings(BaseModel):
    model_config = {"extra": "forbid"}

    web_provider: Literal["library", "tavily"] = "library"
    academic_provider: Literal["library", "arxiv"] = "library"
    results_per_query: int = Field(default=6, ge=1, le=50)
    library_dir: str = "data/library"
    internal_dir: str = ""
    timeout_seconds: float = Field(default=15.0, gt=0)
    user_agent: str = "researchagent/0.1 (+https://example.org/researchagent)"
    # Politeness between requests to the same host. A research agent issuing
    # forty fetches is a small crawler, and behaving like one is the difference
    # between being rate-limited and being blocked.
    per_host_delay_seconds: float = Field(default=1.0, ge=0.0)
    obey_robots: bool = True


class FetchSettings(BaseModel):
    model_config = {"extra": "forbid"}

    max_bytes: int = Field(default=4_000_000, ge=1000)
    max_chars: int = Field(default=60_000, ge=1000)
    min_chars: int = Field(default=400, ge=0)
    max_pdf_pages: int = Field(default=40, ge=1)
    allow_pdf: bool = True
    # A fetch that fails must not fail the run: a research agent that stops
    # because one of forty sources is behind a paywall is a research agent
    # nobody can use.
    max_consecutive_failures: int = Field(default=5, ge=1)


class ClaimSettings(BaseModel):
    model_config = {"extra": "forbid"}

    provider: Literal["heuristic", "llm"] = "heuristic"
    max_claims_per_document: int = Field(default=6, ge=1, le=50)
    min_claim_chars: int = Field(default=40, ge=10)
    max_claim_chars: int = Field(default=400, ge=50)
    min_relevance: float = Field(default=0.12, ge=0.0, le=1.0)


class ConsensusSettings(BaseModel):
    model_config = {"extra": "forbid"}

    # Two claims must be at least this similar to be about the same thing.
    same_topic_overlap: float = Field(default=0.34, ge=0.0, le=1.0)
    # ...and a numeric disagreement has to exceed this relative difference to
    # count, so "about 30 days" against "30 days" is not a conflict.
    numeric_tolerance: float = Field(default=0.10, ge=0.0, le=1.0)
    min_sources_for_consensus: int = Field(default=2, ge=2)


class CriticSettings(BaseModel):
    model_config = {"extra": "forbid"}

    provider: Literal["heuristic", "llm"] = "heuristic"
    # The strictness dial. `docs/OPERATIONS.md` section 3 is entirely about it:
    # too strict and the loop burns the budget on every sub-question, too
    # lenient and the report is a list of first-page search results.
    min_sources: int = Field(default=3, ge=1)
    min_claims: int = Field(default=4, ge=1)
    # At least this many propositions must be addressed by more than one
    # source. Counted across stances on purpose: two sources arguing about
    # the same number have engaged with each other, which is what separates
    # researched evidence from a pile of unrelated single statements.
    # Requiring *agreement* instead made every sub-question permanently thin
    # on a corpus whose interesting content is a live controversy.
    min_multi_source_groups: int = Field(default=1, ge=0)
    require_source_mix: bool = True
    # A disagreement is not a failure of coverage — it is a finding. It only
    # demands more research when a *single* source is on one side of it.
    escalate_unresolved_conflicts: bool = True


class BudgetSettings(BaseModel):
    """The limits that make the research loop terminate.

    The loop's shape (critic says thin → search again → critic again) has no
    natural end: a critic that is never satisfied is a plausible failure, not a
    hypothetical one, and it is the single most expensive thing this system can
    do. Every counter here is checked before the next iteration.
    """

    model_config = {"extra": "forbid"}

    max_iterations_per_sub_question: int = Field(default=3, ge=1, le=20)
    max_sources_per_sub_question: int = Field(default=8, ge=1, le=100)
    max_total_sources: int = Field(default=40, ge=1, le=1000)
    max_fetches: int = Field(default=60, ge=1, le=2000)
    max_seconds: float = Field(default=300.0, gt=0)
    max_tokens: int = Field(default=250_000, ge=1000)
    max_cost_usd: float = Field(default=2.50, gt=0)


class ReportSettings(BaseModel):
    model_config = {"extra": "forbid"}

    max_summary_points: int = Field(default=6, ge=1, le=20)
    max_groups_per_finding: int = Field(default=6, ge=1, le=50)
    include_quotes: bool = True
    # The quality gate. A report that fails it is not published.
    require_every_sentence_cited: bool = True
    # Sentences that are structural rather than substantive — headings echoed
    # into prose, "This section covers…" — would otherwise force a citation on
    # a statement that has nothing to cite. Enumerated rather than guessed at.
    allow_uncited_prefixes: list[str] = Field(
        default_factory=lambda: ["No sources", "No evidence", "This report", "Scope:", "Method:"]
    )


class LLMSettings(BaseModel):
    model_config = {"extra": "forbid"}

    provider: Literal["extractive", "openai", "anthropic"] = "extractive"
    model: str = "gpt-4o-mini"
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_output_tokens: int = Field(default=1200, ge=64)
    timeout_seconds: float = Field(default=60.0, gt=0)
    input_usd_per_mtok: float = Field(default=0.15, ge=0.0)
    output_usd_per_mtok: float = Field(default=0.60, ge=0.0)


class AuthSettings(BaseModel):
    model_config = {"extra": "forbid"}

    require_auth: bool = False
    jwt_algorithms: list[str] = Field(default_factory=lambda: ["HS256"])
    jwt_issuer: str = ""
    jwt_audience: str = "researchagent"
    rate_limit_per_minute: int = Field(default=30, ge=1)


class EvalSettings(BaseModel):
    model_config = {"extra": "forbid"}

    golden_path: str = "src/researchagent/eval/golden/golden_set.yaml"
    baseline_path: str = "eval_baseline.json"
    min_citation_integrity: float = Field(default=1.0, ge=0.0, le=1.0)
    min_claim_grounding: float = Field(default=0.95, ge=0.0, le=1.0)
    min_plan_coverage: float = Field(default=0.90, ge=0.0, le=1.0)
    min_consensus_accuracy: float = Field(default=0.80, ge=0.0, le=1.0)
    min_conflict_recall: float = Field(default=0.80, ge=0.0, le=1.0)
    min_source_diversity: float = Field(default=0.60, ge=0.0, le=1.0)
    max_uncited_sentences: int = Field(default=0, ge=0)
    regression_tolerance: float = Field(default=0.02, ge=0.0, le=0.5)


class ObservabilitySettings(BaseModel):
    model_config = {"extra": "forbid"}

    log_level: str = "INFO"
    log_json: bool = True
    trace_exporter: Literal["none", "console", "otlp"] = "none"
    otlp_endpoint: str = ""
    service_name: str = "researchagent"
    run_dir: str = "var/runs"
    persist_runs: bool = True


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
    override from the environment.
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
        env_prefix="RA_",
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
    embedding_provider: Literal["hashing", "openai"] = "hashing"
    embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = Field(default=256, ge=32)

    plan: PlanSettings = PlanSettings()
    search: SearchSettings = SearchSettings()
    fetch: FetchSettings = FetchSettings()
    claims: ClaimSettings = ClaimSettings()
    consensus: ConsensusSettings = ConsensusSettings()
    critic: CriticSettings = CriticSettings()
    budget: BudgetSettings = BudgetSettings()
    report: ReportSettings = ReportSettings()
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
        """Settings unfit for production, reported by length and never by value."""
        problems: list[str] = []
        value = self.jwt_secret.get_secret_value()
        if value.startswith("dev-only"):
            problems.append("RA_JWT_SECRET is the insecure development default")
        elif len(value.encode("utf-8")) < MIN_SECRET_BYTES:
            problems.append(
                f"RA_JWT_SECRET is {len(value.encode('utf-8'))} bytes; HMAC keys must be at "
                f"least {MIN_SECRET_BYTES} (RFC 7518 section 3.2)"
            )
        if self.search.web_provider == "tavily" and self.tavily_api_key is None:
            problems.append("search.web_provider=tavily but RA_TAVILY_API_KEY is unset")
        if self.llm.provider == "openai" and self.openai_api_key is None:
            problems.append("llm.provider=openai but RA_OPENAI_API_KEY is unset")
        if self.llm.provider == "anthropic" and self.anthropic_api_key is None:
            problems.append("llm.provider=anthropic but RA_ANTHROPIC_API_KEY is unset")
        if not self.report.require_every_sentence_cited:
            problems.append("report.require_every_sentence_cited is off; uncited sentences will be published")
        if self.env == "prod" and not self.search.obey_robots:
            problems.append("search.obey_robots is off in prod; the fetcher would ignore robots.txt")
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
    global _LAYERED  # noqa: PLW0603 - the YAML source reads it at construction
    env = env or os.environ.get("RA_ENV", "dev")
    layered = _deep_merge(_load_yaml(CONFIG_DIR / "base.yaml"), _load_yaml(CONFIG_DIR / f"{env}.yaml"))
    layered["env"] = env
    _LAYERED = layered
    # `env` is an INIT override so it outranks the environment variable.
    # Otherwise `build_settings("prod")` under a shell with RA_ENV=test loads
    # configs/prod.yaml but reports env="test", and the production guard below
    # never fires.
    settings = Settings(env=env, **overrides)
    if settings.env == "prod":
        problems = settings.insecure_defaults()
        if problems:
            raise RuntimeError("refusing to start in prod with development settings:\n  - " + "\n  - ".join(problems))
    return settings


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return build_settings()
