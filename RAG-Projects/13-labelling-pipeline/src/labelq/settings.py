"""Layered configuration: `base.yaml` → `<env>.yaml` → `LQ_*` environment.

The environment wins. pydantic-settings treats constructor keyword arguments as its
*highest* priority source, so the natural-looking `Settings(**yaml_dict)` silently beats
every environment variable — a deployment where `LQ_QUALITY__MIN_ALPHA=0.8` does nothing and
no error says so. The YAML is therefore registered as a real settings source at the bottom
of the chain.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, model_validator
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]
ENVS = ("dev", "test", "staging", "prod")

LOWEST_USEFUL_ALPHA = 0.4
"""An alpha floor below this is not a quality bar.

Krippendorff's own guidance is that 0.8 is required for conclusions and 0.667 is the lowest
defensible floor for tentative ones. A pipeline configured to ship at 0.2 is a pipeline with
a quality gate that cannot fail, so `prod` refuses to start there."""

MOST_ANNOTATIONS_WORTH_POOLING = 20
"""More annotators per item than this is a configuration mistake, not thoroughness. The
marginal information from the eleventh independent label on the same item is nearly zero and
the cost is linear."""


def _config_dir() -> Path:
    """Where the YAML lives, in a checkout *and* in an installed wheel."""
    packaged = Path(__file__).resolve().parent / "_configs"
    if packaged.is_dir():
        return packaged
    return REPO_ROOT / "configs"


class QualitySettings(BaseModel):
    """Every number the ship/hold decision depends on, named and in one place.

    Named because each one is a choice with a cost, and a quality bar whose constants are
    buried in the code is a quality bar nobody can argue with.
    """

    model_config = {"extra": "forbid"}

    min_alpha: float = Field(default=0.667, ge=0.0, le=1.0)
    """The chance-corrected agreement floor.

    0.667 is the conventional lowest bar for tentative conclusions, 0.8 for firm ones. This
    is the number to argue about; it is not the number to lower when a batch fails."""

    require_interval: bool = True
    """Gate on the *lower bound* of the bootstrap interval, not only the point estimate.

    A batch whose alpha is 0.71 with a 95% interval of [0.52, 0.86] has not demonstrated
    0.667. Turning this off is how a small batch passes on noise."""

    interval_confidence: float = Field(default=0.95, gt=0.5, lt=1.0)
    bootstrap_resamples: int = Field(default=1000, ge=50, le=20000)

    min_annotations_per_item: int = Field(default=3, ge=1, le=MOST_ANNOTATIONS_WORTH_POOLING)
    """Independent annotations required before an item counts as covered.

    Three, not two: two annotators who disagree give you no way to resolve it, so a two-way
    pipeline either sends every disagreement to a human (expensive) or promotes a coin flip
    (worse)."""

    min_coverage: float = Field(default=0.95, ge=0.0, le=1.0)
    min_majority_support: float = Field(default=0.6, gt=0.5, le=1.0)
    """Share of the vote needed for a majority to become gold.

    Above 0.5 strictly. At exactly 0.5 a two-two split resolves to whichever label the
    tie-break happens to favour, and a tie-break is not evidence."""

    max_unresolved_share: float = Field(default=0.15, ge=0.0, le=1.0)
    """How much of a batch may be unresolved and still ship.

    Not zero. Zero means forcing a label onto every genuinely ambiguous item, which is the
    failure `Resolution.UNRESOLVED` exists to prevent. A *large* share means the guideline is
    ambiguous, which is the signal this threshold exists to raise."""

    weighted_vote: bool = False
    """Weight votes by measured annotator reliability.

    Off by default, and that is a considered choice rather than caution: weighting uses
    scores that were themselves estimated from this corpus, so it quietly lets a confident
    majority reinforce itself. Worth turning on when annotator scores come from an
    independent honeypot history, and dangerous when they do not."""

    allow_single_annotation_gold: bool = False
    """Accept an item labelled once as gold. Recorded as `Resolution.SINGLE` when it happens,
    because such an item has no measured agreement whatever the corpus coefficient says."""


class SpamSettings(BaseModel):
    """Thresholds for the checks that suspend an annotator.

    Every one of these fires on a *conjunction*. A single-signal spam check is a check that
    suspends the fastest good annotator on the team, which is how a labelling operation loses
    its best contributor and the check gets switched off a week later.
    """

    model_config = {"extra": "forbid"}

    min_items_to_judge: int = Field(default=20, ge=1)
    """Below this, an annotator is not judged at all. A 40% honeypot score on five honeypots
    is one unlucky item away from 60%."""

    max_label_entropy_bits: float = Field(default=0.35, ge=0.0)
    """Straight-lining: nearly all one label. Only acts together with the speed check."""

    min_seconds_ratio: float = Field(default=0.35, ge=0.0, le=1.0)
    """How fast, relative to the median annotator on the same task, counts as suspicious."""

    min_honeypot_accuracy: float = Field(default=0.6, ge=0.0, le=1.0)
    min_honeypots_to_judge: int = Field(default=5, ge=1)

    disputed_honeypot_accuracy: float = Field(default=0.9, ge=0.0, le=1.0)
    """The honeypot record an annotator needs before their disagreement with everybody else is
    read as evidence against the *consensus* rather than against them.

    Higher than `min_honeypot_accuracy`, and deliberately: avoiding suspension is a low bar, and
    overturning the majority is a high one. Set them equal and a colluder whose item-independent
    label happens to match a few honeypot answers gets treated as the one person in the room who
    is right."""

    disputed_min_honeypots: int = Field(default=10, ge=1)
    """And enough of them. Eight out of twelve is not a record; it is a coin landing well."""
    no_signal_kappa: float = Field(default=0.1, ge=-1.0, le=1.0)
    """At or below this, an annotator's labels carry no information about the consensus, and
    that suspends -- unless their honeypot record contradicts it, in which case the finding is
    about the consensus rather than the annotator. Zero is chance; 0.1 is a hair above it."""

    min_leave_one_out_kappa: float = Field(default=0.35, ge=-1.0, le=1.0)
    """Chance-corrected agreement with the independent consensus, below which an annotator is
    *flagged*.

    Corrected, not raw: on a corpus that is 78% one class, an annotator who always picks that
    class agrees with the consensus 78% of the time. A raw threshold of 0.45 passes them.

    Flagged rather than suspended, because this is also what an annotator who is right about a
    badly written guideline looks like. Suspension needs the coefficient to go *negative* --
    worse than that annotator's own habits applied at random, which is the signature of a
    colluding pair rather than a disagreement."""


class StoreSettings(BaseModel):
    model_config = {"extra": "forbid"}

    corpus_path: str = "data/corpus.jsonl"
    annotations_path: str = "data/annotations.jsonl"
    gold_path: str = "var/gold.jsonl"


class RedactionSettings(BaseModel):
    """What never leaves the service.

    Annotation payloads are raw user text: support tickets, messages, medical notes. The
    default is to redact the obvious identifiers before an item reaches an annotator, because
    an annotation queue is the widest audience any of that text will ever have.
    """

    model_config = {"extra": "forbid"}

    redact_pii: bool = True
    hide_honeypot_answers: bool = True
    """A honeypot whose answer is in the payload measures nothing. Configurable only so the
    ablation suite can prove the gate notices when it is off."""

    raw_text_scope: str = "items:raw"


class AuthSettings(BaseModel):
    model_config = {"extra": "forbid"}

    require_auth: bool = True
    jwt_secret: str = "dev-only-not-a-secret-000000000000"  # noqa: S105
    jwt_algorithm: str = "HS256"
    jwt_audience: str = "labelq"
    jwt_issuer: str = "labelq-dev"
    rate_limit_per_minute: int = Field(default=600, ge=1)


class EvalSettings(BaseModel):
    model_config = {"extra": "forbid"}

    golden_path: str = "eval/golden/golden_set.yaml"
    baseline_path: str = "eval_baseline.json"
    regression_tolerance: float = Field(default=0.0, ge=0.0, le=1.0)
    min_coefficient_accuracy: float = Field(default=1.0, ge=0.0, le=1.0)
    """Cases whose expected coefficient follows from the construction of their data. No
    tolerance: an agreement coefficient that is wrong is not partially useful."""

    min_verdict_accuracy: float = Field(default=1.0, ge=0.0, le=1.0)
    min_circularity_detection: float = Field(default=1.0, ge=0.0, le=1.0)
    """Colluding and lazy annotators the leave-one-out score must catch."""

    min_spam_detection: float = Field(default=1.0, ge=0.0, le=1.0)
    max_false_suspension_rate: float = Field(default=0.05, ge=0.0, le=1.0)
    """How often a *good* annotator may be suspended. The metric that keeps the spam checks
    honest: a check that suspends everybody catches every spammer."""

    min_redaction: float = Field(default=1.0, ge=0.0, le=1.0)


class ObservabilitySettings(BaseModel):
    model_config = {"extra": "forbid"}

    log_level: str = "INFO"
    log_json: bool = False
    tracing: Literal["none", "console", "otlp"] = "none"
    otlp_endpoint: str = ""
    service_name: str = "labelq"


class YamlSource(PydanticBaseSettingsSource):
    """The YAML layer, at the *lowest* priority. See the module docstring."""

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
    model_config = SettingsConfigDict(
        env_prefix="LQ_", env_nested_delimiter="__", extra="ignore", validate_default=True
    )

    env: str = "dev"
    quality: QualitySettings = Field(default_factory=QualitySettings)
    spam: SpamSettings = Field(default_factory=SpamSettings)
    store: StoreSettings = Field(default_factory=StoreSettings)
    redaction: RedactionSettings = Field(default_factory=RedactionSettings)
    auth: AuthSettings = Field(default_factory=AuthSettings)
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
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            file_secret_settings,
            YamlSource(settings_cls, _env_name()),
        )

    def resolved_path(self, value: str) -> Path:
        """Resolve a configured relative path in a checkout *and* in an installed wheel.

        The layouts differ: a checkout keeps `data/corpus.jsonl` beside the source tree, and
        the wheel carries it inside the package at `labelq/_data/corpus.jsonl`, because a data
        file outside the package is not installed anywhere a running process can find it. A
        resolver that knew only the checkout layout would work for everyone who cloned the
        repository and fail, at import, for everyone who installed it.

        The checkout wins when both exist, so an operator editing the corpus in a working tree
        is not silently served the copy baked into the wheel.
        """
        path = Path(value)
        if path.is_absolute():
            return path
        in_checkout = REPO_ROOT / path
        if in_checkout.exists() or len(path.parts) == 1:
            # A single-component path is an output (the eval baseline), not shipped data.
            return in_checkout
        packaged = Path(__file__).resolve().parent / f"_{path.parts[0]}" / Path(*path.parts[1:])
        return packaged if packaged.exists() else in_checkout

    @model_validator(mode="after")
    def _guard_prod(self) -> Settings:
        """`prod` refuses the settings that make the quality bar meaningless."""
        if self.env != "prod":
            return self
        problems: list[str] = []
        if self.auth.require_auth and self.auth.jwt_secret.startswith("dev-only-not-a-secret"):
            problems.append("auth.jwt_secret is still the development value")
        if self.quality.min_alpha < LOWEST_USEFUL_ALPHA:
            problems.append(
                f"quality.min_alpha is {self.quality.min_alpha}: below {LOWEST_USEFUL_ALPHA} the "
                "floor cannot fail a batch, which is the same as having no quality bar"
            )
        if not self.quality.require_interval:
            problems.append(
                "quality.require_interval is off, so a batch of forty items can clear the floor "
                "on noise -- the point estimate is not the evidence"
            )
        if self.quality.allow_single_annotation_gold:
            problems.append(
                "quality.allow_single_annotation_gold is on in prod: items labelled once have no "
                "measured agreement, whatever the corpus coefficient says"
            )
        if not self.redaction.hide_honeypot_answers:
            problems.append("redaction.hide_honeypot_answers is off, so the honeypots measure nothing")
        if not self.redaction.redact_pii:
            problems.append("redaction.redact_pii is off, and an annotation queue is a wide audience")
        if problems:
            raise ValueError("refusing to start in prod: " + "; ".join(problems))
        return self


def _env_name() -> str:
    return os.environ.get("LQ_ENV", "dev")


def build_settings(env: str | None = None) -> Settings:
    """The one way to construct settings.

    `env` is passed through the environment rather than to the constructor, because a
    constructor argument would outrank the `LQ_*` variables and quietly disable them.
    """
    if env is not None:
        if env not in ENVS:
            raise ValueError(f"unknown env {env!r}; expected one of {ENVS}")
        os.environ["LQ_ENV"] = env
    return Settings(env=os.environ.get("LQ_ENV", "dev"))
