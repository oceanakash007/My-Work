"""Configuration: layered YAML, environment, and a production guard.

Layering, lowest priority first:

    configs/base.yaml → configs/<env>.yaml → environment (DI_*) → init kwargs

The YAML layer is expressed as a real settings source at the *bottom* of the
chain rather than passed as constructor arguments, because in pydantic-settings
init kwargs are the highest-priority source — so the obvious implementation
inverts the order and lets a committed file silently beat the deployment's own
environment.

Nested fields use a double underscore: `DI_REVIEW__CONFIDENCE_THRESHOLD=0.85`.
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
    override = os.environ.get("DI_REPO_ROOT")
    if override:
        return Path(override).resolve()
    for candidate in Path(__file__).resolve().parents:
        if (candidate / "configs" / "base.yaml").is_file():
            return candidate
    return Path.cwd()


REPO_ROOT = _find_repo_root()
CONFIG_DIR = REPO_ROOT / "configs"


class ParsingSettings(BaseModel):
    model_config = {"extra": "forbid"}

    corpus_dir: str = "data/corpus"
    render_dir: str = "var/renders"
    # Multiples of the previous line's height. Measured against line height
    # rather than a fixed point value so that a document set in 8pt and one set
    # in 12pt split into paragraphs in the same places.
    paragraph_gap: float = Field(default=0.55, ge=0.0, le=5.0)
    extract_tables: bool = True
    # Ingest a PDF with no extractable text instead of raising. Off by default:
    # a scan that lands in the store as a document with zero clauses is a
    # document that every structured query silently excludes.
    allow_empty: bool = False
    # Dots per inch for the review UI's page renders. 150 is legible on a
    # laptop at full width and keeps a page under ~200 KB.
    render_dpi: int = Field(default=150, ge=72, le=600)


class ExtractionSettings(BaseModel):
    model_config = {"extra": "forbid"}

    provider: Literal["rules", "openai", "anthropic"] = "rules"
    model: str = "gpt-4o-mini"
    temperature: float = 0.0
    max_output_tokens: int = Field(default=1200, ge=128)
    timeout_seconds: float = Field(default=60.0, gt=0)
    # Bumped whenever extraction *logic* changes. Stored on every record, so an
    # auditor can be told exactly which version produced a value -- and so a
    # re-extraction with a new version is a new record rather than an
    # overwrite.
    extractor_version: str = "rules-1"
    prompt_version: str = "contract-1/financial-1"


class ReviewSettings(BaseModel):
    model_config = {"extra": "forbid"}

    # Below this, a field goes to a human instead of into the store as fact.
    # 0.80 is a starting point, not a truth: `docs/OPERATIONS.md` has the
    # procedure for tuning it from observed reviewer-correction rates, which is
    # the only defensible way to set it.
    confidence_threshold: float = Field(default=0.80, ge=0.0, le=1.0)
    # A failed cross-field validation routes to review regardless of
    # confidence. Two individually confident values that contradict each other
    # are exactly the case where confidence is the wrong signal.
    review_on_validation_error: bool = True
    review_on_validation_warning: bool = False
    # Corrections are collected into a few-shot set used to improve later
    # extractions for the same schema.
    collect_corrections: bool = True
    max_few_shot_examples: int = Field(default=12, ge=0, le=100)


class StoreSettings(BaseModel):
    model_config = {"extra": "forbid"}

    sqlite_path: str = "var/docint.sqlite"
    audit_path: str = "var/audit.jsonl"
    # The audit log is append-only and hash-chained: each line carries the hash
    # of the previous one, so a deletion or an edit breaks the chain and `di
    # audit --verify` reports where. It is not tamper-proof, and it is not
    # claimed to be -- it is tamper-*evident*, which is what an audit trail has
    # to be.
    hash_chain: bool = True


class RedactionSettings(BaseModel):
    model_config = {"extra": "forbid"}

    # Off for internal use, on for anything leaving the building. Applied at
    # export and answer time, never at ingest -- redacting on the way in would
    # destroy the source of truth the audit trail depends on.
    redact_exports: bool = True
    redact_answers: bool = False
    patterns: list[str] = Field(
        default_factory=lambda: ["email", "phone", "national_insurance", "iban", "company_number"]
    )


class RetrievalSettings(BaseModel):
    model_config = {"extra": "forbid"}

    top_k: int = Field(default=5, ge=1, le=50)
    min_score: float = Field(default=0.08, ge=0.0, le=1.0)
    # Clause-level chunks, not token windows: a legal document's address space
    # is its clause numbering, and a chunk that spans two clauses cannot be
    # cited as either.
    chunk_strategy: Literal["clause", "block"] = "clause"
    max_chunk_chars: int = Field(default=1400, ge=200, le=8000)


class AuthSettings(BaseModel):
    model_config = {"extra": "forbid"}

    require_auth: bool = True
    jwt_algorithms: list[str] = Field(default_factory=lambda: ["HS256"])
    jwt_audience: str = "docint"
    jwt_issuer: str = ""
    rate_limit_per_minute: int = Field(default=60, ge=1, le=10_000)
    # Every read of document content is logged with the principal. In a legal or
    # financial context "who looked at this" is itself an auditable fact.
    log_access: bool = True


class ObservabilitySettings(BaseModel):
    model_config = {"extra": "forbid"}

    log_level: str = "INFO"
    log_json: bool = True
    service_name: str = "docint"
    trace_exporter: Literal["none", "console", "otlp"] = "none"
    otlp_endpoint: str = ""


class EvalSettings(BaseModel):
    model_config = {"extra": "forbid"}

    golden_path: str = "src/docint/eval/golden/golden_set.yaml"
    baseline_path: str = "eval_baseline.json"
    min_field_accuracy: float = Field(default=0.95, ge=0.0, le=1.0)
    min_anchor_accuracy: float = Field(default=1.0, ge=0.0, le=1.0)
    min_citation_integrity: float = Field(default=1.0, ge=0.0, le=1.0)
    min_routing_accuracy: float = Field(default=1.0, ge=0.0, le=1.0)
    min_validation_recall: float = Field(default=1.0, ge=0.0, le=1.0)
    min_answer_accuracy: float = Field(default=0.9, ge=0.0, le=1.0)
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


_ACTIVE_ENV = "dev"


class YamlConfigSource(PydanticBaseSettingsSource):
    """The YAML layer, as a source at the lowest priority."""

    def get_field_value(self, field: Any, field_name: str) -> tuple[Any, str, bool]:  # pragma: no cover
        return None, field_name, False

    def __call__(self) -> dict[str, Any]:
        return _yaml_layer(_ACTIVE_ENV)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="DI_",
        env_nested_delimiter="__",
        env_file=".env",
        extra="ignore",
    )

    env: Literal["dev", "staging", "prod", "test"] = "dev"

    parsing: ParsingSettings = Field(default_factory=ParsingSettings)
    extraction: ExtractionSettings = Field(default_factory=ExtractionSettings)
    review: ReviewSettings = Field(default_factory=ReviewSettings)
    store: StoreSettings = Field(default_factory=StoreSettings)
    redaction: RedactionSettings = Field(default_factory=RedactionSettings)
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)
    auth: AuthSettings = Field(default_factory=AuthSettings)
    observability: ObservabilitySettings = Field(default_factory=ObservabilitySettings)
    eval: EvalSettings = Field(default_factory=EvalSettings)

    jwt_secret: SecretStr = SecretStr("dev-only-insecure-change-me-before-any-deployment")
    openai_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (init_settings, env_settings, dotenv_settings, file_secret_settings, YamlConfigSource(settings_cls))

    def resolved_path(self, path: str | Path) -> Path:
        candidate = Path(path)
        return candidate if candidate.is_absolute() else (REPO_ROOT / candidate)

    def insecure_defaults(self) -> list[str]:
        """Settings unfit for production, reported by name and never by value."""
        problems: list[str] = []
        secret = self.jwt_secret.get_secret_value()
        if secret.startswith("dev-only"):
            problems.append("DI_JWT_SECRET is the insecure development default")
        elif len(secret.encode("utf-8")) < MIN_SECRET_BYTES:
            problems.append(
                f"DI_JWT_SECRET is {len(secret.encode('utf-8'))} bytes; HMAC keys must be at least "
                f"{MIN_SECRET_BYTES} (RFC 7518 section 3.2)"
            )
        if self.extraction.provider == "openai" and self.openai_api_key is None:
            problems.append("extraction.provider=openai but DI_OPENAI_API_KEY is unset")
        if self.extraction.provider == "anthropic" and self.anthropic_api_key is None:
            problems.append("extraction.provider=anthropic but DI_ANTHROPIC_API_KEY is unset")
        if not self.store.hash_chain:
            problems.append("store.hash_chain is off; the audit trail would not be tamper-evident")
        if self.env == "prod":
            if not self.auth.require_auth:
                problems.append("auth.require_auth is off in prod")
            if not self.auth.log_access:
                problems.append("auth.log_access is off in prod; document reads would not be auditable")
            if not self.redaction.redact_exports:
                problems.append("redaction.redact_exports is off in prod; exports would carry personal data")
            if self.parsing.allow_empty:
                problems.append(
                    "parsing.allow_empty is on in prod; image-only documents would enter the store with no "
                    "clauses and be silently excluded from every structured query"
                )
        return problems


def build_settings(env: str | None = None, **overrides: Any) -> Settings:
    global _ACTIVE_ENV  # noqa: PLW0603
    resolved = env or os.environ.get("DI_ENV", "dev")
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
