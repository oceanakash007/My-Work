"""
Differential Privacy Budget & Federated Learning Accounting
===========================================================

A service over a privacy ledger: 4,500 releases drawn from 220 datasets by 48
analysts, through 16 mechanisms, with 36 federated training jobs behind them.

What it is for
--------------
A differential privacy deployment fails in one of two ways. Either the
accounting is wrong -- the noise does not deliver the epsilon that was
claimed, the sensitivity ignored that one person appears twelve times, the
delta is larger than one over the number of people in the file -- or the
accounting is right and nobody is watching the total, so the budget is spent
and the guarantee is gone. This service does the accounting and watches the
total.

The accountant
--------------
Renyi differential privacy throughout, because it is the only accountant that
composes tightly across heterogeneous mechanisms and captures what subsampling
buys. Each mechanism contributes a curve over Renyi orders; curves add; the
sum is converted back to an approximate guarantee at the end, at the order
that gives the smallest epsilon.

* **Gaussian**: the curve is exact and linear in the order.
* **Laplace**: the curve is exact and in closed form.
* **Any pure mechanism**: the tight bound from its epsilon alone.
* **Subsampled Gaussian**: the binomial bound, which is what makes training on
  private data affordable and is the whole reason this accountant exists.
* **Conversion**: the improved form, not the classical one, minimised over the
  order grid -- and the service says when the grid itself is the binding
  constraint.

What else it checks
-------------------
Noise against the calibration the claim requires. Delta against the number of
people in the file. The sensitivity norm against the mechanism that consumes
it. Whether a subject can appear more than once and whether anybody accounted
for that. k-anonymity, l-diversity and attribute disclosure on the cells a
release would actually publish. Whether a secure aggregation can reach its
threshold once the clients have dropped out. And whether the answer, after all
that noise, still means anything.

Endpoints
---------
GET  /api/v1/releases/privacy    Per-release accounting and findings.
POST /api/v1/budget/allocate     Spend what is left of a budget (SIMULATE/COMMIT).
GET  /api/v1/datasets/ledger     Per-dataset budget ledger and composed curve.
GET  /health                     Liveness and readiness.
"""

import hashlib
import hmac
import json
import logging
import math
import threading
import time
import uuid
from collections import OrderedDict, defaultdict
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from starlette.exceptions import HTTPException as StarletteHTTPException

BASE_DIR = Path(__file__).resolve().parent

# =========================================================================== #
# Service infrastructure: settings base, errors, security, dataset IO         #
# =========================================================================== #
DEV_API_KEY = "dev-dp-key-change-me"
CENT = Decimal("0.01")


class ServiceSettings(BaseSettings):
    """Common runtime settings. Every field can be overridden with ``DP_<FIELD_NAME>``."""

    model_config = SettingsConfigDict(env_prefix="DP_", env_file=".env", extra="ignore")

    app_version: str = "1.0.0"
    log_level: str = "INFO"
    auto_generate_dataset: bool = True
    require_api_key: bool = True
    api_keys: list[str] = Field(default_factory=lambda: [DEV_API_KEY])
    rate_limit_per_minute: int = Field(default=1200, ge=1)
    cors_origins: list[str] = Field(default_factory=lambda: ["*"])
    idempotency_cache_size: int = Field(default=50_000, ge=100)


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def money(value: Decimal) -> Decimal:
    """Round half-up to the cent (banking-style display rounding)."""
    return value.quantize(CENT, rounding=ROUND_HALF_UP)


def require_aware(value: datetime | None, label: str) -> datetime | None:
    """Reject naive timestamps; normalise aware ones to UTC."""
    if value is None:
        return None
    if value.tzinfo is None:
        raise ValueError(f"{label} must include a timezone offset")
    return value.astimezone(timezone.utc)


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class ErrorBody(BaseModel):
    code: str
    message: str
    details: Any | None = None
    request_id: str | None = None


class ErrorEnvelope(BaseModel):
    error: ErrorBody


class PageMeta(BaseModel):
    page: int
    page_size: int
    total_items: int
    total_pages: int
    has_next: bool
    has_previous: bool


def paginate(rows: list[Any], page: int, page_size: int) -> tuple[list[Any], PageMeta]:
    total = len(rows)
    start = (page - 1) * page_size
    meta = PageMeta(page=page, page_size=page_size, total_items=total,
                    total_pages=math.ceil(total / page_size) if total else 0,
                    has_next=start + page_size < total, has_previous=page > 1 and total > 0)
    return rows[start:start + page_size], meta


def api_error(status_code: int, code: str, message: str, details: Any = None) -> HTTPException:
    return HTTPException(status_code, detail={"code": code, "message": message, "details": details})


class RateLimiter:
    """Fixed-window, per-credential limiter (in-process; use Redis INCR+EXPIRE across replicas)."""

    def __init__(self) -> None:
        self._windows: dict[str, tuple[int, int]] = {}
        self._lock = threading.Lock()

    def hit(self, key: str) -> None:
        window = int(time.time() // 60)
        with self._lock:
            current, count = self._windows.get(key, (window, 0))
            if current != window:
                current, count = window, 0
            count += 1
            self._windows[key] = (current, count)
            if len(self._windows) > 50_000:
                self._windows = {k: v for k, v in self._windows.items() if v[0] == window}
        if count > settings.rate_limit_per_minute:
            raise api_error(429, "RATE_LIMITED", "Too many requests; retry in the next minute.")


rate_limiter = RateLimiter()


class IdempotencyCache:
    """Bounded LRU of idempotency key -> response model."""

    def __init__(self) -> None:
        self._data: OrderedDict[str, Any] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: str) -> Any | None:
        with self._lock:
            value = self._data.get(key)
            if value is not None:
                self._data.move_to_end(key)
            return value

    def put(self, key: str, value: Any) -> None:
        with self._lock:
            self._data[key] = value
            self._data.move_to_end(key)
            while len(self._data) > settings.idempotency_cache_size:
                self._data.popitem(last=False)

    def __len__(self) -> int:
        return len(self._data)


def require_api_key(request: Request, x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None) -> str:
    """Constant-time API-key check plus rate limiting; returns a pseudonymous actor id."""
    if settings.require_api_key:
        if not x_api_key:
            raise api_error(401, "API_KEY_MISSING", "X-API-Key header is required.")
        if not any(hmac.compare_digest(x_api_key, key) for key in settings.api_keys):
            raise api_error(401, "API_KEY_INVALID", "API key is not recognised.")
    identity = x_api_key or (request.client.host if request.client else "anonymous")
    actor = "key:" + hashlib.sha256(identity.encode()).hexdigest()[:12]
    rate_limiter.hit(actor)
    return actor


def configure_logging(name: str) -> logging.Logger:
    logging.basicConfig(level=getattr(logging, settings.log_level.upper(), logging.INFO),
                        format="%(asctime)s %(levelname)s [%(name)s] %(message)s")
    return logging.getLogger(name)


def load_dataset(path: Path) -> dict[str, Any]:
    """Load the JSON dataset, generating it with dataset_generator.py on first boot if allowed."""
    if not path.exists():
        if not settings.auto_generate_dataset:
            raise FileNotFoundError(f"{path} not found; run dataset_generator.py first")
        logging.getLogger("bootstrap").warning("Dataset %s missing -- generating it now", path)
        import dataset_generator

        payload = dataset_generator.build_payload(dataset_generator.DEFAULT_COUNT, dataset_generator.DEFAULT_SEED,
                                                  utcnow().replace(microsecond=0))
        dataset_generator.write_atomic(str(path), payload)
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return raw


def parse_rows(model: type[BaseModel], raw: dict[str, Any], key: str) -> list[Any]:
    """Validate every record with Pydantic; refuse to boot on any invalid row."""
    if key not in raw or not isinstance(raw[key], list):
        raise ValueError(f"dataset is missing the '{key}' array")
    rows, errors = [], []
    for index, record in enumerate(raw[key]):
        try:
            rows.append(model.model_validate(record))
        except ValidationError as exc:
            first = exc.errors()[0]
            errors.append(f"{key}[{index}] {list(first.get('loc', []))}: {first.get('msg')}")
    if errors:
        raise ValueError(f"{len(errors)} invalid {key} record(s); first: {errors[:3]}")
    return rows


def _error_response(request: Request, status_code: int, code: str, message: str, details: Any = None) -> JSONResponse:
    body = ErrorEnvelope(error=ErrorBody(code=code, message=message, details=details,
                                         request_id=getattr(request.state, "request_id", None)))
    return JSONResponse(status_code=status_code, content=body.model_dump(mode="json"),
                        headers={"Cache-Control": "no-store"})


def install_infra(application: FastAPI) -> None:
    """CORS, request-id/timing/security-header middleware and the uniform error envelope."""
    application.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["GET", "POST"],
                               allow_headers=["*"], expose_headers=["X-Request-ID", "X-Process-Time-Ms"])
    access_log = logging.getLogger("access")

    @application.middleware("http")
    async def request_context(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
        request.state.request_id = request_id
        started = time.perf_counter()
        response = await call_next(request)
        elapsed = (time.perf_counter() - started) * 1000
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Process-Time-Ms"] = f"{elapsed:.2f}"
        response.headers["X-Content-Type-Options"] = "nosniff"
        if "Cache-Control" not in response.headers:
            response.headers["Cache-Control"] = "no-store"
        access_log.info("%s %s -> %s %.2fms rid=%s", request.method, request.url.path, response.status_code,
                        elapsed, request_id)
        return response

    @application.exception_handler(StarletteHTTPException)
    async def http_exception_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        if isinstance(exc.detail, dict):
            return _error_response(request, exc.status_code, exc.detail.get("code", "HTTP_ERROR"),
                                   exc.detail.get("message", "Request failed."), exc.detail.get("details"))
        code = {404: "NOT_FOUND", 405: "METHOD_NOT_ALLOWED"}.get(exc.status_code, "HTTP_ERROR")
        return _error_response(request, exc.status_code, code, str(exc.detail))

    @application.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        details = [{"loc": list(e.get("loc", [])), "msg": e.get("msg"), "type": e.get("type")} for e in exc.errors()]
        return _error_response(request, 422, "VALIDATION_ERROR", "Request failed validation.", details)

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logging.getLogger("errors").exception("Unhandled error rid=%s", getattr(request.state, "request_id", None))
        return _error_response(request, 500, "INTERNAL_ERROR", "An unexpected error occurred.")

    if settings.require_api_key and DEV_API_KEY in settings.api_keys:
        logging.getLogger("security").warning("Default development API key is active -- set DP_API_KEYS.")


class Settings(ServiceSettings):
    dataset_path: Path = BASE_DIR / "privacy_ledger.json"
    max_allocation_candidates: int = Field(default=60, ge=1, le=500)
    subsampled_order_cap: int = Field(default=64, ge=2, le=256)


settings = Settings()
logger = configure_logging("dp")

FLAGS = {
    "NOISE_BELOW_CALIBRATION": "The accountant makes this release cost more epsilon than "
                               "it asked for; the guarantee published is not the one "
                               "delivered.",
    "PURE_MECHANISM_WITH_DELTA": "A pure mechanism was given a delta, which it neither "
                                 "needs nor spends; the claim is weaker than the "
                                 "mechanism.",
    "DELTA_TOO_LARGE": "Delta is large enough that releasing a few records outright would "
                       "satisfy it.",
    "SENSITIVITY_NORM_MISMATCH": "The sensitivity was measured in one norm and consumed by "
                                 "a mechanism calibrated to another.",
    "UNBOUNDED_SENSITIVITY": "A sum or a mean without clamped bounds has no finite "
                             "sensitivity, so no amount of noise makes it private.",
    "GROUP_PRIVACY_IGNORED": "A subject contributes more than one record and the "
                             "sensitivity was not scaled for it, so the spend is larger "
                             "than declared.",
    "BUDGET_EXHAUSTED": "This dataset's lifetime epsilon has been spent.",
    "BUDGET_AT_RISK": "Less of the budget is left than the policy's threshold.",
    "COHORT_BELOW_MINIMUM": "The cohort is smaller than the policy allows to be published "
                            "at all.",
    "K_ANONYMITY_VIOLATION": "A published cell holds fewer people than the anonymity "
                             "threshold.",
    "L_DIVERSITY_VIOLATION": "A published cell carries too few distinct sensitive values; "
                             "membership of the cell reveals the value.",
    "ATTRIBUTE_DISCLOSURE_RISK": "One sensitive value dominates a cell, so the attribute "
                                 "is disclosed even where the identity is not.",
    "UTILITY_BELOW_FLOOR": "The noise is a larger share of the answer than this kind of "
                           "query tolerates.",
    "NOISE_EXCEEDS_SIGNAL": "The noise is larger than the quantity being measured; the "
                            "release costs budget and says nothing.",
    "SELECTION_WITHOUT_SELECTION_MECHANISM": "A top-k or quantile answered by adding noise "
                                             "to every candidate rather than by a "
                                             "selection mechanism.",
    "AMPLIFICATION_CLAIMED_WITHOUT_POISSON": "Subsampling is claimed, but the sampling is "
                                             "not Poisson, so the amplification does not "
                                             "hold.",
    "RDP_ORDER_GRID_TOO_NARROW": "The best order is at the edge of the grid; a wider grid "
                                 "would report a materially smaller epsilon for the same "
                                 "mechanism.",
    "CLIPPING_NORM_MISSING": "Gradient training without a clipping norm has unbounded "
                             "sensitivity.",
    "SECURE_AGGREGATION_UNRECOVERABLE": "After the expected dropout, the aggregation is "
                                        "unlikely to reach its threshold, so the round "
                                        "yields nothing.",
    "FEDERATED_COHORT_TOO_SMALL": "Fewer clients per round than the policy allows.",
    "ANALYST_NOT_APPROVED_FOR_DOMAIN": "The analyst is not approved for this data domain.",
    "RETENTION_EXCEEDED": "The release is older than the dataset's retention period.",
}

SEVERITY_OF_FLAG = {
    "NOISE_BELOW_CALIBRATION": "CRITICAL", "UNBOUNDED_SENSITIVITY": "CRITICAL",
    "GROUP_PRIVACY_IGNORED": "CRITICAL", "BUDGET_EXHAUSTED": "CRITICAL",
    "K_ANONYMITY_VIOLATION": "CRITICAL", "COHORT_BELOW_MINIMUM": "CRITICAL",
    "CLIPPING_NORM_MISSING": "CRITICAL", "DELTA_TOO_LARGE": "HIGH",
    "SENSITIVITY_NORM_MISMATCH": "HIGH", "L_DIVERSITY_VIOLATION": "HIGH",
    "ATTRIBUTE_DISCLOSURE_RISK": "HIGH",
    "SELECTION_WITHOUT_SELECTION_MECHANISM": "HIGH",
    "AMPLIFICATION_CLAIMED_WITHOUT_POISSON": "HIGH",
    "SECURE_AGGREGATION_UNRECOVERABLE": "HIGH",
    "ANALYST_NOT_APPROVED_FOR_DOMAIN": "HIGH", "RETENTION_EXCEEDED": "HIGH",
    "BUDGET_AT_RISK": "MEDIUM", "NOISE_EXCEEDS_SIGNAL": "MEDIUM",
    "UTILITY_BELOW_FLOOR": "MEDIUM", "FEDERATED_COHORT_TOO_SMALL": "MEDIUM",
    "RDP_ORDER_GRID_TOO_NARROW": "LOW", "PURE_MECHANISM_WITH_DELTA": "LOW",
}
SEVERITY_RANK = {"CRITICAL": 4, "HIGH": 3, "MEDIUM": 2, "LOW": 1}


# =========================================================================== #
# Dataset models                                                              #
# =========================================================================== #
class Policy(StrictModel):
    name: str
    standard: str
    as_of_utc: datetime
    accountant: str
    rdp_orders: list[int] = Field(min_length=2)
    subsampled_order_cap: int = Field(ge=2)
    target_delta: float = Field(gt=0, lt=1)
    delta_subject_multiple: float = Field(gt=0)
    budget_at_risk_pct: float = Field(ge=0, le=100)
    rdp_grid_slack_pct: float = Field(ge=0, le=100)
    minimum_cohort_size: int = Field(ge=1)
    k_anonymity_min: int = Field(ge=1)
    k_anonymity_min_health: int = Field(ge=1)
    l_diversity_min: int = Field(ge=1)
    attribute_disclosure_max_share: float = Field(gt=0, le=1)
    secure_aggregation_failure_tolerance: float = Field(gt=0, lt=1)
    federated_minimum_cohort: int = Field(ge=1)
    noise_exceeds_signal_relative_error: float = Field(gt=0)
    utility_ceiling_by_query: dict[str, float]
    domain_epsilon_budget: dict[str, float]
    notes: str

    @field_validator("as_of_utc")
    @classmethod
    def _aware(cls, value: datetime) -> datetime:
        return require_aware(value, "as_of_utc")


class Mechanism(StrictModel):
    mechanism_id: str
    family: str
    sensitivity_norm: Literal["L1", "L2"]
    pure_dp: bool
    rdp_curve: Literal["GAUSSIAN", "SUBSAMPLED_GAUSSIAN", "LAPLACE", "PURE"]
    requires_bounds: bool
    supports_poisson_subsampling: bool
    output_kind: Literal["ADDITIVE", "SELECTION", "MODEL"]
    note: str


class SourceDataset(StrictModel):
    dataset_id: str
    name: str
    domain: str
    subject_count: int = Field(ge=1)
    record_count: int = Field(ge=1)
    max_contributions_per_subject: int = Field(ge=1)
    quasi_identifiers: list[str]
    sensitive_attribute: str
    epsilon_budget: float = Field(gt=0)
    target_delta: float = Field(gt=0, lt=1)
    retention_days: int = Field(ge=1)
    curator_trusted: bool
    note: str


class Analyst(StrictModel):
    analyst_id: str
    name: str
    team: str
    approved_domains: list[str]
    training_current: bool


class FederatedJob(StrictModel):
    job_id: str
    name: str
    client_population: int = Field(ge=1)
    clients_per_round: int = Field(ge=1)
    rounds: int = Field(ge=1)
    client_dropout_rate: float = Field(ge=0, lt=1)
    secure_aggregation_threshold: int = Field(ge=1)
    local_epochs: int = Field(ge=1)
    note: str


class EquivalenceClass(StrictModel):
    class_index: int = Field(ge=0)
    size: int = Field(ge=1)
    distinct_sensitive_values: int = Field(ge=1)
    top_value_share: float = Field(gt=0, le=1)


class ValueBounds(StrictModel):
    lower: float
    upper: float


class Release(StrictModel):
    release_id: str
    dataset_id: str
    analyst_id: str
    federated_job_id: str | None
    purpose: str
    query_type: str
    mechanism_id: str
    requested_epsilon: float = Field(gt=0)
    requested_delta: float = Field(ge=0, lt=1)
    declared_sensitivity: float = Field(gt=0)
    declared_sensitivity_norm: Literal["L1", "L2"]
    sensitivity_scaled_for_contributions: bool
    value_bounds: ValueBounds | None
    clipping_norm: float | None = Field(default=None, gt=0)
    noise_scale: float = Field(gt=0)
    sampling_rate: float = Field(gt=0, le=1)
    sampling_method: Literal["NONE", "POISSON", "FIXED_BATCH", "SHUFFLED"]
    composition_steps: int = Field(ge=1)
    cohort_size: int = Field(ge=1)
    expected_magnitude: float = Field(gt=0)
    equivalence_classes: list[EquivalenceClass] = Field(min_length=1)
    released_at_utc: datetime
    synthetic_scenario: str
    synthetic_expected_flags: list[str]

    @field_validator("released_at_utc")
    @classmethod
    def _aware(cls, value: datetime) -> datetime:
        return require_aware(value, "released_at_utc")


# =========================================================================== #
# Response models                                                             #
# =========================================================================== #
class AccountingView(BaseModel):
    mechanism_id: str
    rdp_curve_kind: str
    declared_sensitivity: float
    effective_sensitivity: float
    contributions_per_subject: int
    noise_scale: float
    required_noise_scale: float
    noise_shortfall_ratio: float
    pure_epsilon: float | None
    amplified_by_subsampling: bool
    sampling_rate: float
    composition_steps: int
    delta_used: float
    rdp_curve: dict[str, float]
    epsilon: float
    optimal_order: int
    order_at_grid_edge: bool
    epsilon_outside_grid: float | None
    requested_epsilon: float
    spends_more_than_requested: bool
    explanation: str


class AnonymityView(BaseModel):
    cohort_size: int
    minimum_cohort_size: int
    classes: int
    smallest_class: int
    k_anonymity_threshold: int
    k_anonymity_met: bool
    least_diverse_class: int
    l_diversity_threshold: int
    l_diversity_met: bool
    largest_value_share: float
    attribute_disclosure_threshold: float
    attribute_disclosure_safe: bool
    suppressed_classes: int


class UtilityView(BaseModel):
    applies: bool
    expected_magnitude: float
    noise_scale: float
    relative_error: float | None
    ceiling: float
    within_ceiling: bool | None
    signal_survives: bool | None
    note: str


class FederatedView(BaseModel):
    job_id: str | None
    clients_per_round: int | None
    dropout_rate: float | None
    expected_survivors: float | None
    secure_aggregation_threshold: int | None
    failure_probability: float | None
    failure_tolerance: float
    recoverable: bool | None
    clipping_norm: float | None


class BudgetView(BaseModel):
    dataset_id: str
    epsilon_budget: float
    epsilon_spent: float
    epsilon_remaining: float
    remaining_pct: float
    exhausted: bool
    at_risk: bool
    releases_against_budget: int
    this_release_share_pct: float


class ReleaseRow(BaseModel):
    release_id: str
    dataset_id: str
    dataset_name: str
    domain: str
    analyst_id: str
    analyst_name: str
    approved_for_domain: bool
    purpose: str
    query_type: str
    released_at_utc: datetime
    age_days: int
    retention_days: int
    accounting: AccountingView
    anonymity: AnonymityView
    utility: UtilityView
    federated: FederatedView
    budget: BudgetView
    severity: str | None
    flags: list[str]
    flag_notes: list[str]
    allocation_id: str | None


class PrivacyPage(BaseModel):
    as_of_utc: datetime
    standard: str
    accountant: str
    rdp_orders: list[int]
    data: list[ReleaseRow]
    pagination: PageMeta
    summary: dict[str, Any]


class Candidate(StrictModel):
    label: str = Field(min_length=1, max_length=80)
    query_type: Literal["COUNT", "SUM", "MEAN", "QUANTILE", "HISTOGRAM", "TOPK", "MODEL"]
    mechanism_id: str
    sensitivity: float = Field(gt=0, le=1e9)
    expected_magnitude: float = Field(gt=0, le=1e15)
    target_relative_error: float = Field(gt=0, le=1)
    composition_steps: int = Field(default=1, ge=1, le=100_000)
    sampling_rate: float = Field(default=1.0, gt=0, le=1)
    utility_weight: float = Field(default=1.0, gt=0, le=1000)


class AllocateRequest(StrictModel):
    request_id: uuid.UUID
    mode: Literal["SIMULATE", "COMMIT"] = "SIMULATE"
    allocation_id: str = Field(pattern=r"^ALLOC-[A-Z0-9-]{3,24}$")
    allocation_name: str = Field(min_length=3, max_length=160)
    requested_by: str = Field(min_length=2, max_length=80)
    dataset_id: str
    candidates: list[Candidate] = Field(min_length=1, max_length=60)
    reserve_pct: float = Field(default=0.0, ge=0, le=90)
    note: str | None = Field(default=None, max_length=500)

    @model_validator(mode="after")
    def _coherent(self) -> "AllocateRequest":
        labels = [c.label for c in self.candidates]
        if len(set(labels)) != len(labels):
            raise ValueError("candidate labels must be distinct")
        return self


class AllocationLine(BaseModel):
    label: str
    accepted: bool
    mechanism_id: str
    query_type: str
    noise_scale: float
    epsilon_standalone: float
    marginal_epsilon: float
    utility_weight: float
    utility_per_epsilon: float | None
    epsilon_after: float
    reason: str


class AllocateResponse(BaseModel):
    request_id: uuid.UUID
    idempotent_replay: bool
    mode: str
    committed: bool
    allocation_id: str
    allocation_name: str
    requested_by: str
    allocated_at: datetime
    dataset_id: str
    dataset_name: str
    epsilon_budget: float
    epsilon_spent_before: float
    reserve_epsilon: float
    epsilon_available: float
    epsilon_spent_after: float
    epsilon_remaining_after: float
    candidates_considered: int
    candidates_accepted: int
    accepted_utility: float
    lines: list[AllocationLine]
    composed_curve: dict[str, float]
    optimal_order: int
    warnings: list[str]


class LedgerRow(BaseModel):
    dataset_id: str
    name: str
    domain: str
    subject_count: int
    max_contributions_per_subject: int
    target_delta: float
    epsilon_budget: float
    epsilon_spent: float
    epsilon_remaining: float
    remaining_pct: float
    exhausted: bool
    at_risk: bool
    optimal_order: int
    releases: int
    releases_with_findings: int
    top_spenders: list[dict[str, Any]]
    spend_by_mechanism: dict[str, float]
    composed_curve: dict[str, float]
    naive_sum_epsilon: float
    composition_saving_pct: float


class LedgerPage(BaseModel):
    as_of_utc: datetime
    standard: str
    data: list[LedgerRow]
    pagination: PageMeta
    summary: dict[str, Any]


# =========================================================================== #
# The accountant                                                              #
# =========================================================================== #
def rdp_gaussian(order: int, sensitivity: float, sigma: float) -> float:
    """Renyi divergence of the Gaussian mechanism: exact, and linear in the order."""
    if sigma <= 0:
        return math.inf
    return order * sensitivity ** 2 / (2.0 * sigma ** 2)


def rdp_laplace(order: int, pure_epsilon: float) -> float:
    """Renyi divergence of the Laplace mechanism at integer order, in closed form."""
    if pure_epsilon <= 0:
        return 0.0
    if order <= 1:
        return pure_epsilon
    a = order / (2.0 * order - 1.0)
    b = (order - 1.0) / (2.0 * order - 1.0)
    try:
        value = math.log(a * math.exp((order - 1.0) * pure_epsilon)
                         + b * math.exp(-order * pure_epsilon)) / (order - 1.0)
    except OverflowError:
        return pure_epsilon
    return max(0.0, min(value, pure_epsilon))


def rdp_pure(order: int, pure_epsilon: float) -> float:
    """The tight Renyi curve of any pure epsilon-differentially-private mechanism."""
    if pure_epsilon <= 0:
        return 0.0
    if order <= 1:
        return pure_epsilon
    try:
        numerator = math.sinh(order * pure_epsilon) - math.sinh((order - 1.0) * pure_epsilon)
        value = math.log(numerator / math.sinh(pure_epsilon)) / (order - 1.0)
    except (OverflowError, ValueError, ZeroDivisionError):
        return pure_epsilon
    return max(0.0, min(value, pure_epsilon))


def rdp_subsampled_gaussian(order: int, sensitivity: float, sigma: float, rate: float,
                            cap: int) -> float:
    """Renyi divergence of the Poisson-subsampled Gaussian mechanism, at integer order.

    The binomial bound. Above the cap the plain Gaussian curve is used instead, which is
    always a valid upper bound because subsampling can only reduce the divergence, and
    the bound's own terms overflow long before the top of a useful order grid.
    """
    if sigma <= 0:
        return math.inf
    if rate <= 0:
        return 0.0
    if rate >= 1.0 or order > cap:
        return rdp_gaussian(order, sensitivity, sigma)
    scale = sensitivity ** 2 / (2.0 * sigma ** 2)
    try:
        second = math.exp(2.0 * scale)
        total = 1.0 + rate ** 2 * math.comb(order, 2) * min(4.0 * (second - 1.0),
                                                            2.0 * second)
        for j in range(3, order + 1):
            total += (rate ** j * math.comb(order, j) * 2.0
                      * math.exp((j - 1.0) * j * scale))
    except OverflowError:
        return rdp_gaussian(order, sensitivity, sigma)
    return min(math.log(total) / (order - 1.0), rdp_gaussian(order, sensitivity, sigma))


def rdp_to_epsilon(order: int, rdp_epsilon: float, delta: float) -> float:
    """Convert a Renyi guarantee at one order into an approximate guarantee."""
    if order <= 1 or delta <= 0 or delta >= 1:
        return math.inf
    if math.isinf(rdp_epsilon):
        return math.inf
    return (rdp_epsilon + math.log((order - 1.0) / order)
            - (math.log(delta) + math.log(order)) / (order - 1.0))


def amplify_pure(pure_epsilon: float, rate: float) -> float:
    """Privacy amplification by subsampling, for a pure mechanism."""
    if rate >= 1.0 or pure_epsilon <= 0:
        return pure_epsilon
    return math.log(1.0 + rate * (math.exp(pure_epsilon) - 1.0))


def gaussian_sigma_for(sensitivity: float, epsilon: float, delta: float) -> float:
    """The classical Gaussian calibration: the noise an (epsilon, delta) claim requires."""
    if epsilon <= 0 or delta <= 0 or delta >= 1:
        return math.inf
    return sensitivity * math.sqrt(2.0 * math.log(1.25 / delta)) / epsilon


def binomial_tail_below(n: int, p: float, threshold: int) -> float:
    """P(fewer than `threshold` of n independent clients survive), each surviving with p."""
    if threshold <= 0:
        return 0.0
    if threshold > n:
        return 1.0
    total = 0.0
    for k in range(0, threshold):
        total += math.comb(n, k) * p ** k * (1.0 - p) ** (n - k)
    return min(1.0, max(0.0, total))


# =========================================================================== #
# Engine                                                                      #
# =========================================================================== #
class Engine:
    def __init__(self, raw: dict[str, Any]) -> None:
        self.metadata = raw.get("metadata", {})
        self.policy = Policy.model_validate(raw["policy"])
        self.mechanisms = {m.mechanism_id: m for m in parse_rows(Mechanism, raw, "mechanisms")}
        self.datasets = {d.dataset_id: d for d in parse_rows(SourceDataset, raw, "datasets")}
        self.analysts = {a.analyst_id: a for a in parse_rows(Analyst, raw, "analysts")}
        self.jobs = {j.job_id: j for j in parse_rows(FederatedJob, raw, "federated_jobs")}
        self.releases = {r.release_id: r for r in parse_rows(Release, raw, "releases")}
        self.as_of = self.policy.as_of_utc
        self.orders = list(self.policy.rdp_orders)
        self.cap = self.policy.subsampled_order_cap
        self.lock = threading.RLock()
        self.allocations: dict[str, dict[str, Any]] = {}
        self._rows: dict[str, ReleaseRow] = {}

        for release in self.releases.values():
            if release.dataset_id not in self.datasets:
                raise ValueError(f"{release.release_id}: unknown dataset")
            if release.analyst_id not in self.analysts:
                raise ValueError(f"{release.release_id}: unknown analyst")
            if release.mechanism_id not in self.mechanisms:
                raise ValueError(f"{release.release_id}: unknown mechanism")
            if release.federated_job_id is not None \
                    and release.federated_job_id not in self.jobs:
                raise ValueError(f"{release.release_id}: unknown federated job")

        self.releases_by_dataset: dict[str, list[Release]] = defaultdict(list)
        for release in self.releases.values():
            self.releases_by_dataset[release.dataset_id].append(release)

        self.views = {r.release_id: self.account(r) for r in self.releases.values()}
        self.ledger = self._build_ledger()

    # ------------------------------------------------------------------ #
    def curve_for(self, curve_kind: str, sensitivity: float, scale: float, steps: int,
                  rate: float, amplified: bool, pure_epsilon: float | None,
                  orders: list[int] | None = None) -> dict[int, float]:
        """The Renyi curve one mechanism contributes, over the policy's order grid."""
        grid = orders if orders is not None else self.orders
        out: dict[int, float] = {}
        for order in grid:
            if curve_kind == "GAUSSIAN":
                value = rdp_gaussian(order, sensitivity, scale)
            elif curve_kind == "SUBSAMPLED_GAUSSIAN":
                value = (rdp_subsampled_gaussian(order, sensitivity, scale, rate, self.cap)
                         if amplified else rdp_gaussian(order, sensitivity, scale))
            elif curve_kind == "LAPLACE":
                value = rdp_laplace(order, pure_epsilon or 0.0)
            else:
                value = rdp_pure(order, pure_epsilon or 0.0)
            out[order] = steps * value
        return out

    def best_epsilon(self, curve: dict[int, float], delta: float) -> tuple[float, int]:
        best, best_order = math.inf, self.orders[0]
        for order in sorted(curve):
            candidate = rdp_to_epsilon(order, curve[order], delta)
            if candidate < best:
                best, best_order = candidate, order
        return best, best_order

    # ------------------------------------------------------------------ #
    def account(self, release: Release) -> dict[str, Any]:
        dataset = self.datasets[release.dataset_id]
        mechanism = self.mechanisms[release.mechanism_id]
        contributions = dataset.max_contributions_per_subject
        declared = release.declared_sensitivity
        effective = (declared if release.sensitivity_scaled_for_contributions
                     else declared * contributions)
        amplified = (release.sampling_method == "POISSON"
                     and mechanism.supports_poisson_subsampling
                     and release.sampling_rate < 1.0)

        pure_epsilon = None
        if mechanism.rdp_curve in ("LAPLACE", "PURE"):
            pure_epsilon = (effective / release.noise_scale if release.noise_scale > 0
                            else math.inf)
            if amplified:
                pure_epsilon = amplify_pure(pure_epsilon, release.sampling_rate)

        curve = self.curve_for(mechanism.rdp_curve, effective, release.noise_scale,
                               release.composition_steps, release.sampling_rate,
                               amplified, pure_epsilon)
        delta = release.requested_delta if release.requested_delta > 0 else dataset.target_delta
        epsilon, order = self.best_epsilon(curve, delta)

        edge = order in (self.orders[0], self.orders[-1])
        outside = None
        grid_too_narrow = False
        if edge and len(self.orders) > 1:
            probe = (self.orders[-1] * 2 if order == self.orders[-1]
                     else max(2, self.orders[0] - 1))
            probe_curve = self.curve_for(mechanism.rdp_curve, effective, release.noise_scale,
                                         release.composition_steps, release.sampling_rate,
                                         amplified, pure_epsilon, orders=[probe])
            outside = rdp_to_epsilon(probe, probe_curve[probe], delta)
            grid_too_narrow = outside < epsilon * (1.0 - self.policy.rdp_grid_slack_pct / 100.0)

        if mechanism.family in ("GAUSSIAN", "SUBSAMPLED_GAUSSIAN"):
            required = gaussian_sigma_for(declared, release.requested_epsilon, delta)
        else:
            required = (declared / release.requested_epsilon
                        if release.requested_epsilon > 0 else math.inf)
        relative_error = (release.noise_scale / release.expected_magnitude
                          if release.expected_magnitude > 0 else math.inf)
        return {
            "effective_sensitivity": effective, "pure_epsilon": pure_epsilon,
            "curve": curve, "epsilon": epsilon, "optimal_order": order, "edge": edge,
            "epsilon_outside_grid": outside, "grid_too_narrow": grid_too_narrow,
            "required_noise_scale": required, "relative_error": relative_error,
            "amplified": amplified, "delta_used": delta,
        }

    # ------------------------------------------------------------------ #
    def _build_ledger(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for dataset_id, owned in self.releases_by_dataset.items():
            dataset = self.datasets[dataset_id]
            curve = {order: 0.0 for order in self.orders}
            naive = 0.0
            by_mechanism: dict[str, float] = defaultdict(float)
            for release in owned:
                view = self.views[release.release_id]
                for order in self.orders:
                    curve[order] += view["curve"][order]
                naive += view["epsilon"]
                by_mechanism[release.mechanism_id] += view["epsilon"]
            spent, order = self.best_epsilon(curve, dataset.target_delta)
            remaining = dataset.epsilon_budget - spent
            out[dataset_id] = {
                "curve": curve, "epsilon_spent": spent, "optimal_order": order,
                "epsilon_remaining": remaining,
                "remaining_pct": remaining / dataset.epsilon_budget * 100.0,
                "exhausted": spent > dataset.epsilon_budget,
                "at_risk": (spent <= dataset.epsilon_budget
                            and remaining / dataset.epsilon_budget * 100.0
                            < self.policy.budget_at_risk_pct),
                "releases": len(owned), "naive_sum_epsilon": naive,
                "spend_by_mechanism": dict(by_mechanism),
            }
        for dataset_id in self.datasets:
            if dataset_id not in out:
                dataset = self.datasets[dataset_id]
                out[dataset_id] = {
                    "curve": {order: 0.0 for order in self.orders}, "epsilon_spent": 0.0,
                    "optimal_order": self.orders[0],
                    "epsilon_remaining": dataset.epsilon_budget, "remaining_pct": 100.0,
                    "exhausted": False, "at_risk": False, "releases": 0,
                    "naive_sum_epsilon": 0.0, "spend_by_mechanism": {}}
        return out

    # ------------------------------------------------------------------ #
    def flags_for(self, release: Release, view: dict[str, Any]) -> list[str]:
        policy = self.policy
        dataset = self.datasets[release.dataset_id]
        mechanism = self.mechanisms[release.mechanism_id]
        analyst = self.analysts[release.analyst_id]
        ledger = self.ledger[release.dataset_id]
        flags: list[str] = []

        # Judged by the accountant in use, not by the classical calibration. The
        # closed-form Gaussian bound is conservative, so noise below it can still
        # deliver the epsilon claimed; what matters is what the curve actually spends.
        if view["epsilon"] > release.requested_epsilon * (1.0 + 1e-9):
            flags.append("NOISE_BELOW_CALIBRATION")
        if mechanism.pure_dp and release.requested_delta > 0:
            flags.append("PURE_MECHANISM_WITH_DELTA")
        if not mechanism.pure_dp and release.requested_delta > 0:
            if release.requested_delta > 1.0 / (policy.delta_subject_multiple
                                                * dataset.subject_count):
                flags.append("DELTA_TOO_LARGE")
        if release.declared_sensitivity_norm != mechanism.sensitivity_norm:
            flags.append("SENSITIVITY_NORM_MISMATCH")
        if release.query_type in ("SUM", "MEAN") and release.value_bounds is None:
            flags.append("UNBOUNDED_SENSITIVITY")
        if mechanism.requires_bounds and mechanism.output_kind != "MODEL" \
                and release.value_bounds is None:
            flags.append("UNBOUNDED_SENSITIVITY")
        if dataset.max_contributions_per_subject > 1 \
                and not release.sensitivity_scaled_for_contributions:
            flags.append("GROUP_PRIVACY_IGNORED")
        if ledger["exhausted"]:
            flags.append("BUDGET_EXHAUSTED")
        elif ledger["at_risk"]:
            flags.append("BUDGET_AT_RISK")

        if release.cohort_size < policy.minimum_cohort_size:
            flags.append("COHORT_BELOW_MINIMUM")
        k_min = (policy.k_anonymity_min_health if dataset.domain == "HEALTH"
                 else policy.k_anonymity_min)
        sizes = [c.size for c in release.equivalence_classes]
        diversity = [c.distinct_sensitive_values for c in release.equivalence_classes]
        shares = [c.top_value_share for c in release.equivalence_classes]
        if min(sizes) < k_min:
            flags.append("K_ANONYMITY_VIOLATION")
        if min(diversity) < policy.l_diversity_min:
            flags.append("L_DIVERSITY_VIOLATION")
        if max(shares) > policy.attribute_disclosure_max_share:
            flags.append("ATTRIBUTE_DISCLOSURE_RISK")

        if mechanism.output_kind == "ADDITIVE":
            ceiling = policy.utility_ceiling_by_query[release.query_type]
            if view["relative_error"] > policy.noise_exceeds_signal_relative_error:
                flags.append("NOISE_EXCEEDS_SIGNAL")
            elif view["relative_error"] > ceiling:
                flags.append("UTILITY_BELOW_FLOOR")

        if release.query_type in ("TOPK", "QUANTILE") \
                and mechanism.output_kind != "SELECTION":
            flags.append("SELECTION_WITHOUT_SELECTION_MECHANISM")
        if release.sampling_rate < 1.0 and release.sampling_method != "POISSON":
            flags.append("AMPLIFICATION_CLAIMED_WITHOUT_POISSON")
        if view["grid_too_narrow"]:
            flags.append("RDP_ORDER_GRID_TOO_NARROW")
        if mechanism.output_kind == "MODEL" and release.clipping_norm is None:
            flags.append("CLIPPING_NORM_MISSING")

        if release.federated_job_id is not None:
            job = self.jobs[release.federated_job_id]
            failure = binomial_tail_below(job.clients_per_round,
                                          1.0 - job.client_dropout_rate,
                                          job.secure_aggregation_threshold)
            if failure > policy.secure_aggregation_failure_tolerance:
                flags.append("SECURE_AGGREGATION_UNRECOVERABLE")
            if job.clients_per_round < policy.federated_minimum_cohort:
                flags.append("FEDERATED_COHORT_TOO_SMALL")

        if dataset.domain not in analyst.approved_domains:
            flags.append("ANALYST_NOT_APPROVED_FOR_DOMAIN")
        if (self.as_of - release.released_at_utc).days > dataset.retention_days:
            flags.append("RETENTION_EXCEEDED")
        return sorted(set(flags))

    # ------------------------------------------------------------------ #
    def row(self, release: Release) -> ReleaseRow:
        with self.lock:
            cached = self._rows.get(release.release_id)
            if cached is None:
                cached = self._build_row(release)
                self._rows[release.release_id] = cached
            return cached

    def _build_row(self, release: Release) -> ReleaseRow:
        policy = self.policy
        dataset = self.datasets[release.dataset_id]
        mechanism = self.mechanisms[release.mechanism_id]
        analyst = self.analysts[release.analyst_id]
        view = self.views[release.release_id]
        ledger = self.ledger[release.dataset_id]
        flags = self.flags_for(release, view)
        severity = None
        if flags:
            severity = max((SEVERITY_OF_FLAG[f] for f in flags),
                           key=lambda s: SEVERITY_RANK[s])

        k_min = (policy.k_anonymity_min_health if dataset.domain == "HEALTH"
                 else policy.k_anonymity_min)
        sizes = [c.size for c in release.equivalence_classes]
        diversity = [c.distinct_sensitive_values for c in release.equivalence_classes]
        shares = [c.top_value_share for c in release.equivalence_classes]
        additive = mechanism.output_kind == "ADDITIVE"
        ceiling = policy.utility_ceiling_by_query[release.query_type]

        if mechanism.rdp_curve == "SUBSAMPLED_GAUSSIAN" and view["amplified"]:
            explanation = (
                f"{release.composition_steps} steps of a Gaussian mechanism at a sampling "
                f"rate of {release.sampling_rate:g}. The binomial bound is what makes this "
                f"affordable: without the amplification the same noise over the same steps "
                f"would cost far more.")
        elif mechanism.rdp_curve in ("GAUSSIAN", "SUBSAMPLED_GAUSSIAN"):
            explanation = (
                f"A Gaussian mechanism at sigma {release.noise_scale:g} against an "
                f"effective sensitivity of {view['effective_sensitivity']:g}. The curve is "
                f"linear in the order, and the best order here is "
                f"{view['optimal_order']}."
                + ("" if mechanism.rdp_curve == "GAUSSIAN" else
                   " The sampling is not Poisson, so no amplification is claimed."))
        elif mechanism.rdp_curve == "LAPLACE":
            explanation = (
                f"A Laplace mechanism at scale {release.noise_scale:g}, which is pure "
                f"{view['pure_epsilon']:.4f}-differential privacy; its Renyi curve is "
                f"exact and saturates at that value.")
        else:
            explanation = (
                f"A pure {view['pure_epsilon']:.4f}-differentially-private mechanism; the "
                f"tight Renyi curve is used rather than the loose bound of taking epsilon "
                f"at every order.")

        job = self.jobs.get(release.federated_job_id) if release.federated_job_id else None
        failure = None
        if job is not None:
            failure = binomial_tail_below(job.clients_per_round,
                                          1.0 - job.client_dropout_rate,
                                          job.secure_aggregation_threshold)
        allocation_id = None
        for allocation in self.allocations.values():
            if release.release_id in allocation.get("releases", ()):  # pragma: no cover
                allocation_id = allocation["allocation_id"]
                break
        return ReleaseRow(
            release_id=release.release_id, dataset_id=release.dataset_id,
            dataset_name=dataset.name, domain=dataset.domain,
            analyst_id=release.analyst_id, analyst_name=analyst.name,
            approved_for_domain=dataset.domain in analyst.approved_domains,
            purpose=release.purpose, query_type=release.query_type,
            released_at_utc=release.released_at_utc,
            age_days=(self.as_of - release.released_at_utc).days,
            retention_days=dataset.retention_days,
            accounting=AccountingView(
                mechanism_id=release.mechanism_id, rdp_curve_kind=mechanism.rdp_curve,
                declared_sensitivity=release.declared_sensitivity,
                effective_sensitivity=view["effective_sensitivity"],
                contributions_per_subject=dataset.max_contributions_per_subject,
                noise_scale=release.noise_scale,
                required_noise_scale=view["required_noise_scale"],
                noise_shortfall_ratio=(view["required_noise_scale"] / release.noise_scale
                                       if release.noise_scale > 0 else math.inf),
                pure_epsilon=view["pure_epsilon"], amplified_by_subsampling=view["amplified"],
                sampling_rate=release.sampling_rate,
                composition_steps=release.composition_steps, delta_used=view["delta_used"],
                rdp_curve={str(k): v for k, v in view["curve"].items()},
                epsilon=view["epsilon"], optimal_order=view["optimal_order"],
                order_at_grid_edge=view["edge"],
                epsilon_outside_grid=view["epsilon_outside_grid"],
                requested_epsilon=release.requested_epsilon,
                spends_more_than_requested=view["epsilon"] > release.requested_epsilon,
                explanation=explanation),
            anonymity=AnonymityView(
                cohort_size=release.cohort_size,
                minimum_cohort_size=policy.minimum_cohort_size,
                classes=len(release.equivalence_classes), smallest_class=min(sizes),
                k_anonymity_threshold=k_min, k_anonymity_met=min(sizes) >= k_min,
                least_diverse_class=min(diversity),
                l_diversity_threshold=policy.l_diversity_min,
                l_diversity_met=min(diversity) >= policy.l_diversity_min,
                largest_value_share=max(shares),
                attribute_disclosure_threshold=policy.attribute_disclosure_max_share,
                attribute_disclosure_safe=max(shares)
                <= policy.attribute_disclosure_max_share,
                suppressed_classes=sum(1 for s in sizes if s < k_min)),
            utility=UtilityView(
                applies=additive, expected_magnitude=release.expected_magnitude,
                noise_scale=release.noise_scale,
                relative_error=view["relative_error"] if additive else None,
                ceiling=ceiling,
                within_ceiling=(view["relative_error"] <= ceiling) if additive else None,
                signal_survives=(view["relative_error"]
                                 <= policy.noise_exceeds_signal_relative_error)
                if additive else None,
                note="Noise over the quantity being measured." if additive
                else "A selection mechanism returns an item, not a noisy number, so a "
                     "noise-to-signal ratio would say nothing about it."),
            federated=FederatedView(
                job_id=release.federated_job_id,
                clients_per_round=None if job is None else job.clients_per_round,
                dropout_rate=None if job is None else job.client_dropout_rate,
                expected_survivors=None if job is None
                else round(job.clients_per_round * (1.0 - job.client_dropout_rate), 4),
                secure_aggregation_threshold=None if job is None
                else job.secure_aggregation_threshold,
                failure_probability=failure,
                failure_tolerance=policy.secure_aggregation_failure_tolerance,
                recoverable=None if failure is None
                else failure <= policy.secure_aggregation_failure_tolerance,
                clipping_norm=release.clipping_norm),
            budget=BudgetView(
                dataset_id=release.dataset_id, epsilon_budget=dataset.epsilon_budget,
                epsilon_spent=ledger["epsilon_spent"],
                epsilon_remaining=ledger["epsilon_remaining"],
                remaining_pct=ledger["remaining_pct"], exhausted=ledger["exhausted"],
                at_risk=ledger["at_risk"], releases_against_budget=ledger["releases"],
                this_release_share_pct=(view["epsilon"] / ledger["naive_sum_epsilon"] * 100.0
                                        if ledger["naive_sum_epsilon"] > 0 else 0.0)),
            severity=severity, flags=flags,
            flag_notes=[f"{f}: {FLAGS[f]}" for f in flags],
            allocation_id=allocation_id)

    # ------------------------------------------------------------------ #
    def candidate_curve(self, candidate: Candidate, dataset: SourceDataset,
                        mechanism: Mechanism) -> tuple[dict[int, float], float, float]:
        """The noise a candidate needs for its target error, and what that costs."""
        noise = candidate.target_relative_error * candidate.expected_magnitude
        effective = candidate.sensitivity * dataset.max_contributions_per_subject
        amplified = (mechanism.supports_poisson_subsampling and candidate.sampling_rate < 1.0)
        pure_epsilon = None
        if mechanism.rdp_curve in ("LAPLACE", "PURE"):
            pure_epsilon = effective / noise if noise > 0 else math.inf
            if amplified:
                pure_epsilon = amplify_pure(pure_epsilon, candidate.sampling_rate)
        curve = self.curve_for(mechanism.rdp_curve, effective, noise,
                               candidate.composition_steps, candidate.sampling_rate,
                               amplified, pure_epsilon)
        standalone, _order = self.best_epsilon(curve, dataset.target_delta)
        return curve, noise, standalone


# =========================================================================== #
# App wiring                                                                  #
# =========================================================================== #
class AppState:
    engine: Engine
    started_at: datetime
    rate_limiter: RateLimiter
    idempotency: IdempotencyCache
    payloads: dict[str, str]


state = AppState()


@asynccontextmanager
async def lifespan(application: FastAPI):
    if not settings.dataset_path.exists() and settings.auto_generate_dataset:
        logger.warning("Dataset %s missing -- generating it now", settings.dataset_path)
        import subprocess

        subprocess.run(["python3", str(BASE_DIR / "dataset_generator.py"),
                        "--output", str(settings.dataset_path)], check=True, cwd=str(BASE_DIR))
    raw = load_dataset(settings.dataset_path)
    state.engine = Engine(raw)
    state.started_at = utcnow()
    state.rate_limiter = RateLimiter()
    state.idempotency = IdempotencyCache()
    state.payloads = {}
    if settings.require_api_key and DEV_API_KEY in settings.api_keys:
        logger.warning("Default development API key is active -- set DP_API_KEYS.")
    logger.info("Loaded %d releases over %d datasets", len(state.engine.releases),
                len(state.engine.datasets))
    yield


app = FastAPI(
    title="Differential Privacy Budget & Federated Learning Accounting",
    version=settings.app_version,
    description="Renyi accounting across heterogeneous mechanisms, calibration and "
                "sensitivity checks, anonymity of the cells a release would publish, "
                "secure-aggregation recoverability, and a budget ledger that composes "
                "rather than adds.",
    lifespan=lifespan)
install_infra(app)


@app.get("/health", tags=["ops"])
def health() -> dict[str, Any]:
    engine = state.engine
    return {"status": "ok", "version": settings.app_version,
            "releases": len(engine.releases), "datasets": len(engine.datasets),
            "mechanisms": len(engine.mechanisms), "analysts": len(engine.analysts),
            "federated_jobs": len(engine.jobs), "accountant": engine.policy.accountant,
            "rdp_orders": len(engine.orders),
            "as_of_utc": engine.as_of.isoformat(),
            "allocations_recorded": len(engine.allocations),
            "uptime_seconds": int((utcnow() - state.started_at).total_seconds())}


# --------------------------------------------------------------------------- #
# GET /api/v1/releases/privacy                                                 #
# --------------------------------------------------------------------------- #
@app.get("/api/v1/releases/privacy", response_model=PrivacyPage, tags=["accounting"])
def releases_privacy(
    _: Annotated[str, Depends(require_api_key)],
    dataset_id: Annotated[list[str] | None, Query(max_length=60)] = None,
    domain: Annotated[list[str] | None, Query(max_length=8)] = None,
    analyst_id: Annotated[list[str] | None, Query(max_length=48)] = None,
    mechanism_id: Annotated[list[str] | None, Query(max_length=16)] = None,
    query_type: Annotated[list[str] | None, Query(max_length=8)] = None,
    flag: Annotated[list[str] | None, Query(max_length=24)] = None,
    severity: Annotated[list[Literal["CRITICAL", "HIGH", "MEDIUM", "LOW"]] | None,
                        Query()] = None,
    amplified: Annotated[bool | None, Query()] = None,
    over_requested: Annotated[bool | None, Query()] = None,
    budget_exhausted: Annotated[bool | None, Query()] = None,
    min_epsilon: Annotated[float | None, Query(ge=0)] = None,
    max_epsilon: Annotated[float | None, Query(ge=0)] = None,
    sort_by: Annotated[Literal["epsilon", "overspend", "relative_error", "age",
                               "release_id"], Query()] = "epsilon",
    sort_dir: Annotated[Literal["asc", "desc"], Query()] = "desc",
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=200)] = 50,
) -> PrivacyPage:
    engine = state.engine
    if dataset_id:
        unknown = sorted(set(dataset_id) - set(engine.datasets))
        if unknown:
            raise api_error(404, "DATASET_NOT_FOUND", "Unknown dataset.", {"unknown": unknown})
    if analyst_id:
        unknown_analyst = sorted(set(analyst_id) - set(engine.analysts))
        if unknown_analyst:
            raise api_error(404, "ANALYST_NOT_FOUND", "Unknown analyst.",
                            {"unknown": unknown_analyst})
    if mechanism_id:
        unknown_mechanism = sorted(set(mechanism_id) - set(engine.mechanisms))
        if unknown_mechanism:
            raise api_error(404, "MECHANISM_NOT_FOUND", "Unknown mechanism.",
                            {"unknown": unknown_mechanism,
                             "known": sorted(engine.mechanisms)})
    if flag:
        unknown_flag = sorted(set(flag) - set(FLAGS))
        if unknown_flag:
            raise api_error(404, "FLAG_NOT_FOUND", "Unknown flag.",
                            {"unknown": unknown_flag, "known": sorted(FLAGS)})
    known_domains = {d.domain for d in engine.datasets.values()}
    if domain:
        unknown_domain = sorted(set(domain) - known_domains)
        if unknown_domain:
            raise api_error(404, "DOMAIN_NOT_FOUND", "Unknown data domain.",
                            {"unknown": unknown_domain, "known": sorted(known_domains)})

    rows = [engine.row(r) for r in engine.releases.values()]
    all_rows = list(rows)
    if dataset_id:
        rows = [r for r in rows if r.dataset_id in set(dataset_id)]
    if domain:
        rows = [r for r in rows if r.domain in set(domain)]
    if analyst_id:
        rows = [r for r in rows if r.analyst_id in set(analyst_id)]
    if mechanism_id:
        rows = [r for r in rows if r.accounting.mechanism_id in set(mechanism_id)]
    if query_type:
        rows = [r for r in rows if r.query_type in set(query_type)]
    if flag:
        wanted = set(flag)
        rows = [r for r in rows if wanted & set(r.flags)]
    if severity:
        rows = [r for r in rows if r.severity in set(severity)]
    if amplified is not None:
        rows = [r for r in rows if r.accounting.amplified_by_subsampling is amplified]
    if over_requested is not None:
        rows = [r for r in rows if r.accounting.spends_more_than_requested is over_requested]
    if budget_exhausted is not None:
        rows = [r for r in rows if r.budget.exhausted is budget_exhausted]
    if min_epsilon is not None:
        rows = [r for r in rows if r.accounting.epsilon >= min_epsilon]
    if max_epsilon is not None:
        rows = [r for r in rows if r.accounting.epsilon <= max_epsilon]

    keys = {
        "epsilon": lambda r: (r.accounting.epsilon,),
        "overspend": lambda r: (r.accounting.epsilon - r.accounting.requested_epsilon,),
        "relative_error": lambda r: (r.utility.relative_error
                                     if r.utility.relative_error is not None else -1.0,),
        "age": lambda r: (float(r.age_days),),
        "release_id": lambda r: (0.0,),
    }
    rows.sort(key=lambda r: r.release_id)
    if sort_by != "release_id":
        rows.sort(key=keys[sort_by], reverse=(sort_dir == "desc"))
    elif sort_dir == "desc":
        rows.reverse()
    window, meta = paginate(rows, page, page_size)
    return PrivacyPage(as_of_utc=engine.as_of, standard=engine.policy.standard,
                       accountant=engine.policy.accountant, rdp_orders=engine.orders,
                       data=window, pagination=meta,
                       summary=privacy_summary(engine, rows, all_rows))


def privacy_summary(engine: Engine, rows: list[ReleaseRow],
                    all_rows: list[ReleaseRow]) -> dict[str, Any]:
    flag_counts: dict[str, int] = defaultdict(int)
    severity_counts: dict[str, int] = defaultdict(int)
    by_mechanism: dict[str, int] = defaultdict(int)
    by_domain: dict[str, int] = defaultdict(int)
    by_query: dict[str, int] = defaultdict(int)
    epsilons: list[float] = []
    overspend = 0
    amplified = 0
    for row in rows:
        for code in row.flags:
            flag_counts[code] += 1
        if row.severity is not None:
            severity_counts[row.severity] += 1
        by_mechanism[row.accounting.mechanism_id] += 1
        by_domain[row.domain] += 1
        by_query[row.query_type] += 1
        if not math.isinf(row.accounting.epsilon):
            epsilons.append(row.accounting.epsilon)
        overspend += 1 if row.accounting.spends_more_than_requested else 0
        amplified += 1 if row.accounting.amplified_by_subsampling else 0
    epsilons.sort()
    exhausted = sum(1 for d in engine.datasets if engine.ledger[d]["exhausted"])
    at_risk = sum(1 for d in engine.datasets if engine.ledger[d]["at_risk"])
    return {
        "releases": len(rows),
        "releases_before_filters": len(all_rows),
        "flags": dict(sorted(flag_counts.items())),
        "severities": dict(sorted(severity_counts.items())),
        "spending_more_than_requested": overspend,
        "amplified_by_subsampling": amplified,
        "epsilon": {
            "median": round(epsilons[len(epsilons) // 2], 6) if epsilons else None,
            "p90": round(epsilons[int(0.90 * (len(epsilons) - 1))], 6) if epsilons else None,
            "worst": round(epsilons[-1], 6) if epsilons else None},
        "by_mechanism": dict(sorted(by_mechanism.items())),
        "by_domain": dict(sorted(by_domain.items())),
        "by_query_type": dict(sorted(by_query.items())),
        "datasets_exhausted": exhausted,
        "datasets_at_risk": at_risk,
        "datasets_total": len(engine.datasets),
        "policy": {
            "accountant": engine.policy.accountant, "rdp_orders": engine.orders,
            "subsampled_order_cap": engine.cap,
            "target_delta": engine.policy.target_delta,
            "k_anonymity_min": engine.policy.k_anonymity_min,
            "l_diversity_min": engine.policy.l_diversity_min,
            "attribute_disclosure_max_share": engine.policy.attribute_disclosure_max_share},
        "flag_catalogue": dict(sorted(FLAGS.items())),
        "flag_severity": dict(sorted(SEVERITY_OF_FLAG.items())),
    }


# --------------------------------------------------------------------------- #
# POST /api/v1/budget/allocate                                                 #
# --------------------------------------------------------------------------- #
@app.post("/api/v1/budget/allocate", response_model=AllocateResponse, tags=["budget"])
def budget_allocate(req: AllocateRequest,
                    actor: Annotated[str, Depends(require_api_key)]) -> AllocateResponse:
    engine = state.engine
    key = str(req.request_id)
    state.rate_limiter.hit(actor)
    fingerprint = hashlib.sha256(
        req.model_dump_json(exclude={"request_id"}).encode()).hexdigest()
    cached = state.idempotency.get(key)
    if cached is not None:
        if state.payloads.get(key) != fingerprint:
            raise api_error(409, "IDEMPOTENCY_KEY_REUSED",
                            "This request_id was used with a different payload.",
                            {"request_id": key})
        return cached.model_copy(update={"idempotent_replay": True})

    if req.dataset_id not in engine.datasets:
        raise api_error(404, "DATASET_NOT_FOUND", "Unknown dataset.",
                        {"dataset_id": req.dataset_id})
    unknown = sorted({c.mechanism_id for c in req.candidates} - set(engine.mechanisms))
    if unknown:
        raise api_error(404, "MECHANISM_NOT_FOUND", "Unknown mechanism.",
                        {"unknown": unknown, "known": sorted(engine.mechanisms)})
    if len(req.candidates) > settings.max_allocation_candidates:
        raise api_error(413, "TOO_MANY_CANDIDATES",
                        f"At most {settings.max_allocation_candidates} candidates in one "
                        "allocation.", {"submitted": len(req.candidates)})

    dataset = engine.datasets[req.dataset_id]
    with engine.lock:
        if req.mode == "COMMIT" and req.allocation_id in engine.allocations:
            previous = engine.allocations[req.allocation_id]
            raise api_error(409, "ALLOCATION_ALREADY_COMMITTED",
                            "This allocation has already been committed.",
                            {"allocation_id": req.allocation_id,
                             "allocated_at": previous["allocated_at"]})

        ledger = engine.ledger[req.dataset_id]
        spent_before = ledger["epsilon_spent"]
        reserve = dataset.epsilon_budget * req.reserve_pct / 100.0
        available = dataset.epsilon_budget - reserve
        if spent_before >= available:
            raise api_error(422, "BUDGET_ALREADY_SPENT",
                            "This dataset has nothing left to allocate once the reserve is "
                            "held back.",
                            {"dataset_id": req.dataset_id,
                             "epsilon_budget": dataset.epsilon_budget,
                             "epsilon_spent": spent_before, "reserve": reserve})

        running = dict(ledger["curve"])
        current, _order = engine.best_epsilon(running, dataset.target_delta)
        prepared = []
        for candidate in req.candidates:
            mechanism = engine.mechanisms[candidate.mechanism_id]
            curve, noise, standalone = engine.candidate_curve(candidate, dataset, mechanism)
            prepared.append({"candidate": candidate, "mechanism": mechanism,
                             "curve": curve, "noise": noise, "standalone": standalone})

        # Greedy by utility per *marginal* epsilon. The marginal cost of a release falls
        # as the ledger fills -- composition is sublinear -- so the ratio has to be
        # recomputed against the running curve at every step rather than once.
        lines: list[AllocationLine] = []
        accepted: set[str] = set()
        warnings: list[str] = []
        accepted_utility = 0.0
        while True:
            best = None
            for entry in prepared:
                label = entry["candidate"].label
                if label in accepted:
                    continue
                trial = {order: running[order] + entry["curve"][order]
                         for order in engine.orders}
                epsilon_after, _ = engine.best_epsilon(trial, dataset.target_delta)
                marginal = epsilon_after - current
                if epsilon_after > available:
                    continue
                ratio = (entry["candidate"].utility_weight / marginal if marginal > 0
                         else math.inf)
                if best is None or ratio > best[0]:
                    best = (ratio, entry, marginal, epsilon_after, trial)
            if best is None:
                break
            ratio, entry, marginal, epsilon_after, trial = best
            running = trial
            current = epsilon_after
            accepted.add(entry["candidate"].label)
            accepted_utility += entry["candidate"].utility_weight
            lines.append(AllocationLine(
                label=entry["candidate"].label, accepted=True,
                mechanism_id=entry["candidate"].mechanism_id,
                query_type=entry["candidate"].query_type,
                noise_scale=round(entry["noise"], 6),
                epsilon_standalone=round(entry["standalone"], 8),
                marginal_epsilon=round(marginal, 8),
                utility_weight=entry["candidate"].utility_weight,
                utility_per_epsilon=None if math.isinf(ratio) else round(ratio, 6),
                epsilon_after=round(epsilon_after, 8),
                reason=f"Accepted: {entry['candidate'].utility_weight:g} of utility for "
                       f"{marginal:.6f} of epsilon, the best ratio available at the time "
                       f"it was chosen."))
        for entry in prepared:
            label = entry["candidate"].label
            if label in accepted:
                continue
            trial = {order: running[order] + entry["curve"][order] for order in engine.orders}
            epsilon_after, _ = engine.best_epsilon(trial, dataset.target_delta)
            lines.append(AllocationLine(
                label=label, accepted=False,
                mechanism_id=entry["candidate"].mechanism_id,
                query_type=entry["candidate"].query_type,
                noise_scale=round(entry["noise"], 6),
                epsilon_standalone=round(entry["standalone"], 8),
                marginal_epsilon=round(epsilon_after - current, 8),
                utility_weight=entry["candidate"].utility_weight,
                utility_per_epsilon=None, epsilon_after=round(epsilon_after, 8),
                reason=f"Refused: adding it would take the dataset to "
                       f"{epsilon_after:.6f} against an available "
                       f"{available:.6f}."))

        if not accepted:
            warnings.append("Nothing fits in what is left of this budget; the candidates "
                            "need more noise, a smaller cohort or a larger reserve "
                            "released.")
        if req.reserve_pct > 0:
            warnings.append(f"{reserve:.6f} of epsilon is held in reserve and was not "
                            "offered to this allocation.")
        final_epsilon, final_order = engine.best_epsilon(running, dataset.target_delta)
        response = AllocateResponse(
            request_id=req.request_id, idempotent_replay=False, mode=req.mode,
            committed=req.mode == "COMMIT", allocation_id=req.allocation_id,
            allocation_name=req.allocation_name, requested_by=req.requested_by,
            allocated_at=utcnow(), dataset_id=req.dataset_id, dataset_name=dataset.name,
            epsilon_budget=dataset.epsilon_budget,
            epsilon_spent_before=round(spent_before, 8), reserve_epsilon=round(reserve, 8),
            epsilon_available=round(available, 8),
            epsilon_spent_after=round(final_epsilon, 8),
            epsilon_remaining_after=round(dataset.epsilon_budget - final_epsilon, 8),
            candidates_considered=len(req.candidates), candidates_accepted=len(accepted),
            accepted_utility=round(accepted_utility, 6),
            lines=sorted(lines, key=lambda line: (not line.accepted, line.label)),
            composed_curve={str(k): v for k, v in running.items()},
            optimal_order=final_order, warnings=warnings)
        if req.mode == "COMMIT":
            engine.allocations[req.allocation_id] = {
                "allocation_id": req.allocation_id, "allocation_name": req.allocation_name,
                "allocated_at": response.allocated_at.isoformat(),
                "dataset_id": req.dataset_id, "accepted": sorted(accepted),
                "requested_by": req.requested_by, "request_id": key, "actor": actor,
                "releases": ()}

    state.idempotency.put(key, response)
    state.payloads[key] = fingerprint
    logger.info("allocate %s id=%s mode=%s dataset=%s accepted=%d actor=%s", key,
                req.allocation_id, req.mode, req.dataset_id, len(accepted), actor)
    return response


# --------------------------------------------------------------------------- #
# GET /api/v1/datasets/ledger                                                  #
# --------------------------------------------------------------------------- #
@app.get("/api/v1/datasets/ledger", response_model=LedgerPage, tags=["budget"])
def datasets_ledger(
    _: Annotated[str, Depends(require_api_key)],
    dataset_id: Annotated[list[str] | None, Query(max_length=60)] = None,
    domain: Annotated[list[str] | None, Query(max_length=8)] = None,
    exhausted: Annotated[bool | None, Query()] = None,
    at_risk: Annotated[bool | None, Query()] = None,
    min_remaining_pct: Annotated[float | None, Query(ge=-10000, le=100)] = None,
    sort_by: Annotated[Literal["spent", "remaining", "releases", "saving", "dataset_id"],
                       Query()] = "spent",
    sort_dir: Annotated[Literal["asc", "desc"], Query()] = "desc",
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=200)] = 50,
) -> LedgerPage:
    engine = state.engine
    if dataset_id:
        unknown = sorted(set(dataset_id) - set(engine.datasets))
        if unknown:
            raise api_error(404, "DATASET_NOT_FOUND", "Unknown dataset.", {"unknown": unknown})
    known_domains = {d.domain for d in engine.datasets.values()}
    if domain:
        unknown_domain = sorted(set(domain) - known_domains)
        if unknown_domain:
            raise api_error(404, "DOMAIN_NOT_FOUND", "Unknown data domain.",
                            {"unknown": unknown_domain, "known": sorted(known_domains)})

    rows: list[LedgerRow] = []
    for dataset in engine.datasets.values():
        ledger = engine.ledger[dataset.dataset_id]
        owned = engine.releases_by_dataset.get(dataset.dataset_id, [])
        findings = sum(1 for r in owned if engine.row(r).flags)
        spenders = sorted(owned, key=lambda r: -engine.views[r.release_id]["epsilon"])[:5]
        saving = (100.0 * (1.0 - ledger["epsilon_spent"] / ledger["naive_sum_epsilon"])
                  if ledger["naive_sum_epsilon"] > 0 else 0.0)
        rows.append(LedgerRow(
            dataset_id=dataset.dataset_id, name=dataset.name, domain=dataset.domain,
            subject_count=dataset.subject_count,
            max_contributions_per_subject=dataset.max_contributions_per_subject,
            target_delta=dataset.target_delta, epsilon_budget=dataset.epsilon_budget,
            epsilon_spent=ledger["epsilon_spent"],
            epsilon_remaining=ledger["epsilon_remaining"],
            remaining_pct=ledger["remaining_pct"], exhausted=ledger["exhausted"],
            at_risk=ledger["at_risk"], optimal_order=ledger["optimal_order"],
            releases=ledger["releases"], releases_with_findings=findings,
            top_spenders=[{"release_id": r.release_id, "mechanism_id": r.mechanism_id,
                           "query_type": r.query_type,
                           "epsilon": round(engine.views[r.release_id]["epsilon"], 8)}
                          for r in spenders],
            spend_by_mechanism={k: round(v, 8)
                                for k, v in sorted(ledger["spend_by_mechanism"].items())},
            composed_curve={str(k): v for k, v in ledger["curve"].items()},
            naive_sum_epsilon=ledger["naive_sum_epsilon"],
            composition_saving_pct=round(saving, 4)))

    if dataset_id:
        rows = [r for r in rows if r.dataset_id in set(dataset_id)]
    if domain:
        rows = [r for r in rows if r.domain in set(domain)]
    if exhausted is not None:
        rows = [r for r in rows if r.exhausted is exhausted]
    if at_risk is not None:
        rows = [r for r in rows if r.at_risk is at_risk]
    if min_remaining_pct is not None:
        rows = [r for r in rows if r.remaining_pct >= min_remaining_pct]

    keys = {
        "spent": lambda r: (r.epsilon_spent,),
        "remaining": lambda r: (r.remaining_pct,),
        "releases": lambda r: (float(r.releases),),
        "saving": lambda r: (r.composition_saving_pct,),
        "dataset_id": lambda r: (0.0,),
    }
    rows.sort(key=lambda r: r.dataset_id)
    if sort_by != "dataset_id":
        rows.sort(key=keys[sort_by], reverse=(sort_dir == "desc"))
    elif sort_dir == "desc":
        rows.reverse()
    window, meta = paginate(rows, page, page_size)
    total_budget = sum(r.epsilon_budget for r in rows)
    total_spent = sum(r.epsilon_spent for r in rows)
    savings = [r.composition_saving_pct for r in rows if r.releases > 0]
    savings.sort()
    return LedgerPage(
        as_of_utc=engine.as_of, standard=engine.policy.standard, data=window,
        pagination=meta,
        summary={
            "datasets": len(rows),
            "exhausted": sum(1 for r in rows if r.exhausted),
            "at_risk": sum(1 for r in rows if r.at_risk),
            "epsilon_budget_total": round(total_budget, 6),
            "epsilon_spent_total": round(total_spent, 6),
            "releases_total": sum(r.releases for r in rows),
            "composition_saving_pct": {
                "median": round(savings[len(savings) // 2], 4) if savings else None,
                "best": round(savings[-1], 4) if savings else None},
            "by_domain": {
                d: {"datasets": sum(1 for r in rows if r.domain == d),
                    "exhausted": sum(1 for r in rows if r.domain == d and r.exhausted),
                    "budget": engine.policy.domain_epsilon_budget.get(d)}
                for d in sorted({r.domain for r in rows})},
            "explanation":
                "The spend is the composed curve converted once at the end, not the sum of "
                "the per-release epsilons. Composing rather than adding is what makes a "
                "budget last, and the saving is reported so the difference is visible."})


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000)
