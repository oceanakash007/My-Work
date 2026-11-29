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
    path resolving inside the virtualenv — and, here, with an empty corpus.
    """
    override = os.environ.get("MM_REPO_ROOT")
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
    cache_dir: str = "var/cache"
    parser: Literal["layout", "unstructured", "linear"] = "layout"
    # Points of clear vertical space that end a paragraph. Tuned against the
    # corpus: below ~4pt normal line spacing splits every line into its own
    # block, above ~12pt two paragraphs merge into one.
    paragraph_gap: float = Field(default=6.0, ge=0.0)
    # A word is a heading if its font size exceeds body size by this factor.
    heading_size_ratio: float = Field(default=1.25, ge=1.0)
    # Two words belong to the same column if their x-ranges overlap. Column
    # detection is a clustering problem over x-positions, not a fixed split.
    min_column_gap: float = Field(default=18.0, ge=0.0)
    max_columns: int = Field(default=3, ge=1, le=6)
    # A caption must sit within this many points of its figure AND overlap it
    # horizontally. Distance alone picks the wrong column on a two-column page.
    caption_max_gap: float = Field(default=36.0, ge=0.0)
    caption_min_overlap: float = Field(default=0.45, ge=0.0, le=1.0)
    min_figure_area: float = Field(default=4000.0, ge=0.0)
    save_crops: bool = True


class ChunkSettings(BaseModel):
    model_config = {"extra": "forbid"}

    target_words: int = Field(default=120, ge=20)
    overlap_words: int = Field(default=25, ge=0)
    # A chunk never spans two blocks of different kinds, and never two columns.
    # The whole point of layout-aware parsing is lost if the chunker then glues
    # the columns back together.
    respect_blocks: bool = True


class VisionSettings(BaseModel):
    model_config = {"extra": "forbid"}

    provider: Literal["offline", "openai", "anthropic"] = "offline"
    model: str = "gpt-4o-mini"
    max_output_tokens: int = Field(default=600, ge=64)
    timeout_seconds: float = Field(default=45.0, gt=0)
    max_images_per_call: int = Field(default=4, ge=1, le=20)
    max_image_pixels: int = Field(default=1_400_000, ge=10_000)
    input_usd_per_mtok: float = Field(default=0.15, ge=0.0)
    output_usd_per_mtok: float = Field(default=0.60, ge=0.0)
    # Chart reading is the part that makes a figure answer a question rather
    # than decorate one. Below this confidence the reader declines and the
    # figure falls back to its caption — see `vision/chart.py`.
    min_chart_confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    describe_on_ingest: bool = True


class EmbeddingSettings(BaseModel):
    model_config = {"extra": "forbid"}

    text_provider: Literal["hashing", "openai"] = "hashing"
    text_model: str = "text-embedding-3-small"
    # The joint space. `hashing` is the offline stand-in documented in
    # `embeddings/joint.py`; `clip` and `siglip` are the real thing.
    joint_provider: Literal["hashing", "clip", "siglip"] = "hashing"
    joint_model: str = "ViT-B-32"
    dim: int = Field(default=384, ge=64)


class RetrievalSettings(BaseModel):
    model_config = {"extra": "forbid"}

    top_k: int = Field(default=8, ge=1, le=50)
    candidates_per_modality: int = Field(default=12, ge=1, le=100)
    # Fusion weights. A text-text cosine and an image-text cosine are NOT on
    # the same scale — `docs/ARCHITECTURE.md` section 3 explains why — so they
    # are combined by rank, not by raw score, and these weight the ranks.
    weight_text: float = Field(default=1.0, ge=0.0)
    weight_table: float = Field(default=0.9, ge=0.0)
    weight_figure: float = Field(default=0.85, ge=0.0)
    rrf_k: int = Field(default=60, ge=1)
    # A floor on how much of the final context may come from one modality, so
    # a text-heavy corpus cannot crowd figures out entirely.
    min_figures_when_visual: int = Field(default=1, ge=0)
    rerank: bool = True
    rerank_candidates: int = Field(default=10, ge=1, le=50)


class GenerationSettings(BaseModel):
    model_config = {"extra": "forbid"}

    provider: Literal["offline", "openai", "anthropic"] = "offline"
    max_context_chunks: int = Field(default=6, ge=1, le=30)
    max_images: int = Field(default=3, ge=0, le=10)
    require_citations: bool = True
    inline_images: Literal["none", "base64", "url"] = "base64"
    max_inline_bytes: int = Field(default=400_000, ge=1000)
    abstain_below: float = Field(default=0.08, ge=0.0, le=1.0)


class AuthSettings(BaseModel):
    model_config = {"extra": "forbid"}

    require_auth: bool = False
    jwt_algorithms: list[str] = Field(default_factory=lambda: ["HS256"])
    jwt_issuer: str = ""
    jwt_audience: str = "multirag"
    rate_limit_per_minute: int = Field(default=30, ge=1)


class EvalSettings(BaseModel):
    model_config = {"extra": "forbid"}

    golden_path: str = "src/multirag/eval/golden/golden_set.yaml"
    baseline_path: str = "eval_baseline.json"
    # The metric this system exists for: of the questions that can ONLY be
    # answered by looking at an image, how many were answered correctly AND
    # cited a figure. Tracked separately from the text metrics on purpose —
    # a system silently falling back to text scores well on those.
    min_visual_grounding: float = Field(default=0.9, ge=0.0, le=1.0)
    min_answer_accuracy: float = Field(default=0.9, ge=0.0, le=1.0)
    min_citation_integrity: float = Field(default=1.0, ge=0.0, le=1.0)
    min_modality_precision: float = Field(default=0.85, ge=0.0, le=1.0)
    min_table_structure: float = Field(default=1.0, ge=0.0, le=1.0)
    min_layout_fidelity: float = Field(default=0.95, ge=0.0, le=1.0)
    regression_tolerance: float = Field(default=0.02, ge=0.0, le=0.5)


class ObservabilitySettings(BaseModel):
    model_config = {"extra": "forbid"}

    log_level: str = "INFO"
    log_json: bool = True
    trace_exporter: Literal["none", "console", "otlp"] = "none"
    otlp_endpoint: str = ""
    service_name: str = "multirag"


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
        env_prefix="MM_",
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

    ingest: IngestSettings = IngestSettings()
    chunk: ChunkSettings = ChunkSettings()
    vision: VisionSettings = VisionSettings()
    embeddings: EmbeddingSettings = EmbeddingSettings()
    retrieval: RetrievalSettings = RetrievalSettings()
    generation: GenerationSettings = GenerationSettings()
    auth: AuthSettings = AuthSettings()
    eval: EvalSettings = EvalSettings()
    observability: ObservabilitySettings = ObservabilitySettings()
    resilience: ResilienceSettings = ResilienceSettings()

    # Long enough that PyJWT does not warn about the key length on every
    # local run -- the point is for the *health check* to catch this value,
    # by its prefix, rather than for a library warning to be the only
    # signal. A warning that fires in every developer's terminal is a
    # warning nobody reads by the second week.
    jwt_secret: SecretStr = SecretStr("dev-only-insecure-change-me-before-any-deployment")
    openai_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None

    def resolved_path(self, path: str | Path) -> Path:
        candidate = Path(path)
        return candidate if candidate.is_absolute() else (REPO_ROOT / candidate)

    def insecure_defaults(self) -> list[str]:
        """Settings unfit for production, reported by length and never by value."""
        problems: list[str] = []
        value = self.jwt_secret.get_secret_value()
        if value.startswith("dev-only"):
            problems.append("MM_JWT_SECRET is the insecure development default")
        elif len(value.encode("utf-8")) < MIN_SECRET_BYTES:
            problems.append(
                f"MM_JWT_SECRET is {len(value.encode('utf-8'))} bytes; HMAC keys must be at "
                f"least {MIN_SECRET_BYTES} (RFC 7518 section 3.2)"
            )
        for name, provider in (("vision", self.vision.provider), ("generation", self.generation.provider)):
            if provider == "openai" and self.openai_api_key is None:
                problems.append(f"{name}.provider=openai but MM_OPENAI_API_KEY is unset")
            if provider == "anthropic" and self.anthropic_api_key is None:
                problems.append(f"{name}.provider=anthropic but MM_ANTHROPIC_API_KEY is unset")
        if self.embeddings.text_provider == "openai" and self.openai_api_key is None:
            problems.append("embeddings.text_provider=openai but MM_OPENAI_API_KEY is unset")
        if not self.generation.require_citations:
            problems.append("generation.require_citations is off; uncited claims would be published")
        if self.env == "prod" and self.ingest.parser == "linear":
            problems.append(
                "ingest.parser=linear in prod; naive extraction scrambles multi-column pages and drops figures entirely"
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
    global _LAYERED  # noqa: PLW0603 - the YAML source reads it at construction
    env = env or os.environ.get("MM_ENV", "dev")
    layered = _deep_merge(_load_yaml(CONFIG_DIR / "base.yaml"), _load_yaml(CONFIG_DIR / f"{env}.yaml"))
    layered["env"] = env
    _LAYERED = layered
    # `env` is an INIT override so it outranks the environment variable.
    # Otherwise `build_settings("prod")` under a shell with MM_ENV=test loads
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
