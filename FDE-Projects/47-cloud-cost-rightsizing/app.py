"""
app.py -- Cloud Cost Anomaly Detection & Rightsizing
=====================================================

FastAPI + Pydantic v2 FinOps service over a vendor-neutral, multi-account cloud
estate with 30 days of daily cost and utilisation telemetry.

* **Cost model.** Following the FinOps Foundation framework and the **FOCUS**
  billing-data vocabulary, every resource reports both ``BilledCost`` -- what
  the invoice says -- and ``EffectiveCost``, which spreads a commitment
  purchase daily across its term instead of charging it up front. Compute is
  priced per vCPU-hour by family and region, storage per gibibyte-month plus
  provisioned IOPS and throughput.

* **Rightsizing.** Sizing is to a **high percentile with headroom**, never to
  the mean. A downsize is refused on insufficient observation days, and refused
  outright where the 99th percentile is near the ceiling: a resource whose mean
  is low but whose peak saturates is bursty, not oversized, and cutting it is
  how a FinOps programme loses the engineering team's trust. The waste classes
  are idle, oversized, overprovisioned storage, unattached volumes, stopped
  instances still paying for storage, zombie load balancers with no targets,
  and old-generation families whose successor is cheaper per unit.

* **Anomaly detection.** Three detectors run over each daily cost series, and
  they are reported in order of seriousness:

  ```
  spike  a single day far from a robust baseline that respects the weekly cycle:
         modified z = 0.6745 (x - median) / MAD, on same-weekday history
  step   a sustained change in level, found with a two-sided CUSUM on the
         standardised series: S+ = max(0, S+ + z - k), alarm at h, change point
         at the last reset
  drift  a significant trend: the ordinary-least-squares slope with its
         t-statistic, and a total change over the window above the threshold
  ```

  Each finding reports the change point, the excess cost since it, and what the
  excess is attributable to.

* **Commitments.** Each term and payment option is priced to an effective
  hourly rate, a **break-even utilisation** (the share of the hours at which
  the commitment beats on demand), a net present value at the discount rate and
  a payback period. The recommendation is made on the **stable baseline** -- a
  low percentile of recent usage -- net of the usage that rightsizing is about
  to remove, because buying a commitment for an instance you are about to
  delete is the classic FinOps mistake. The plan therefore sequences
  rightsizing before purchase, and says so.

Endpoints
---------
GET  /api/v1/resources/analysis  Utilisation, waste, anomalies and rightsizing per resource.
POST /api/v1/commitments/plan    Sequence rightsizing and commitment purchases (MODEL/APPROVE).
GET  /health                     Liveness and readiness.
"""

import hashlib
import hmac
import json
import logging
import math
import statistics
import threading
import time
import uuid
from collections import OrderedDict, defaultdict
from contextlib import asynccontextmanager
from datetime import date, datetime, timezone
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from starlette.exceptions import HTTPException as StarletteHTTPException

BASE_DIR = Path(__file__).resolve().parent

# =========================================================================== #
# Service infrastructure: settings base, errors, security, dataset IO         #
# =========================================================================== #
DEV_API_KEY = "dev-cloudcost-key-change-me"
CENT = Decimal("0.01")


class ServiceSettings(BaseSettings):
    """Common runtime settings. Every field can be overridden with ``CLOUDCOST_<FIELD_NAME>``."""

    model_config = SettingsConfigDict(env_prefix="CLOUDCOST_", env_file=".env", extra="ignore")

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
        logging.getLogger("security").warning("Default development API key is active -- set CLOUDCOST_API_KEYS.")


class Settings(ServiceSettings):
    app_name: str = "Cloud Cost Anomaly Detection & Rightsizing"
    dataset_path: Path = BASE_DIR / "cloud_resources.json"
    baseline_percentile: float = Field(default=0.10, gt=0, lt=1)
    discount_rate: float = Field(default=0.09, ge=0, le=1)
    commitment_min_monthly_spend: float = Field(default=50.0, ge=0)
    max_plan_actions: int = Field(default=500, ge=1, le=5000)
    min_saving_to_report: float = Field(default=1.0, ge=0)


settings = Settings()
logger = configure_logging("cloudcost")

HUNDRED = Decimal("100")
MAD_SCALE = 0.6745

FLAGS = {
    "IDLE_RESOURCE": "Utilisation never rises off the floor and there is no traffic.",
    "OVERSIZED": "The high percentile fits comfortably inside a smaller size, with headroom.",
    "BURSTY_DO_NOT_DOWNSIZE": "The mean is low but the peak saturates; this one is left alone.",
    "OVERPROVISIONED_STORAGE": "Allocated capacity or provisioned IOPS far exceed what is used.",
    "UNATTACHED_VOLUME": "A block volume attached to nothing is pure waste.",
    "ZOMBIE_LOAD_BALANCER": "A load balancer with no targets behind it.",
    "STOPPED_PAYING_STORAGE": "The instance is stopped and its storage is still billed.",
    "OLD_GENERATION": "A newer generation of this family is cheaper per unit of the same work.",
    "COST_SPIKE": "One day stands far outside the robust weekly baseline.",
    "COST_STEP_CHANGE": "The cost moved to a new level and stayed there.",
    "COST_DRIFT": "The cost is trending, significantly and materially, over the window.",
    "UNTAGGED": "A required allocation tag is missing.",
    "INSUFFICIENT_OBSERVATION": "Too few days of telemetry to size anything safely.",
}
ACTION_TYPES = ("DOWNSIZE", "TERMINATE", "DETACH_AND_DELETE", "MODERNISE_FAMILY",
                "RIGHTSIZE_STORAGE", "REDUCE_PROVISIONED_IOPS", "INVESTIGATE_ANOMALY", "TAG")
RISK = ("LOW", "MEDIUM", "HIGH")


# =========================================================================== #
# Dataset models                                                              #
# =========================================================================== #
class BillingPeriod(StrictModel):
    start_date: date
    end_date: date
    days: int = Field(gt=0, le=400)
    currency: str
    hours_per_month: int = Field(gt=0)
    focus_columns: list[str]
    amortisation: str
    standard: str


class Account(StrictModel):
    account_id: str
    name: str
    business_unit: str
    environment: str
    owning_team: str


class ServiceRow(StrictModel):
    service: str
    name: str
    charge_categories: list[str]


class Region(StrictModel):
    region: str
    rate_multiplier: float = Field(gt=0, le=5)
    carbon_g_per_kwh: float = Field(ge=0)


class SizeRow(StrictModel):
    size: str
    vcpu: int = Field(gt=0)


class InstanceFamily(StrictModel):
    family: str
    generation: int = Field(gt=0)
    current_generation: bool
    price_per_vcpu_hour: Decimal = Field(gt=0)
    memory_gb_per_vcpu: float = Field(gt=0)
    successor_family: str | None = None
    sizes: list[SizeRow] = Field(min_length=1)


class StorageType(StrictModel):
    storage_type: str
    kind: str
    price_per_gib_month: Decimal = Field(ge=0)
    price_per_provisioned_iops_month: Decimal = Field(ge=0)
    price_per_provisioned_mibps_month: Decimal = Field(ge=0)


class CommitmentTerm(StrictModel):
    term: str
    term_years: int = Field(gt=0, le=10)
    payment_option: Literal["NO_UPFRONT", "PARTIAL_UPFRONT", "ALL_UPFRONT"]
    discount_off_on_demand: float = Field(gt=0, lt=1)
    upfront_share: float = Field(ge=0, le=1)


class ExistingCommitment(StrictModel):
    commitment_id: str
    term: str
    term_years: int = Field(gt=0)
    payment_option: str
    instance_family: str
    committed_hourly_spend: Decimal = Field(gt=0)
    used_hourly_spend: Decimal = Field(ge=0)
    utilisation_pct: float = Field(ge=0, le=100)
    start_date: date
    end_date: date
    upfront_paid: Decimal = Field(ge=0)


class TagPolicy(StrictModel):
    required_tags: list[str] = Field(min_length=1)
    shared_cost_allocation: str
    allocation_note: str


class RightsizingPolicy(StrictModel):
    idle_cpu_ceiling_pct: float = Field(gt=0, le=100)
    idle_network_ceiling_gb: float = Field(ge=0)
    headroom_pct: float = Field(ge=0, le=100)
    bursty_p99_floor_pct: float = Field(gt=0, le=100)
    minimum_observation_days: int = Field(gt=0, le=400)
    storage_used_floor_pct: float = Field(gt=0, le=100)
    iops_used_floor_pct: float = Field(gt=0, le=100)
    note: str


class AnomalyPolicy(StrictModel):
    mad_z_threshold: float = Field(gt=0, le=20)
    spike_min_change_pct: float = Field(ge=0, le=10_000)
    step_vs_drift_sse_ratio: float = Field(gt=0, le=1)
    cusum_k: float = Field(ge=0, le=10)
    cusum_h: float = Field(gt=0, le=50)
    step_min_change_pct: float = Field(ge=0, le=1000)
    drift_min_change_pct: float = Field(ge=0, le=1000)
    drift_min_t_statistic: float = Field(gt=0, le=20)
    note: str


class DailyPoint(StrictModel):
    date: date
    billed_cost: Decimal = Field(ge=0)
    running_hours: int = Field(ge=0, le=24)
    cpu_p50_pct: float = Field(ge=0, le=100)
    cpu_p95_pct: float = Field(ge=0, le=100)
    memory_p95_pct: float = Field(ge=0, le=100)
    network_gb: float = Field(ge=0)
    disk_iops_p95: int = Field(ge=0)


class WindowStats(StrictModel):
    cpu_p50_pct: float = Field(ge=0, le=100)
    cpu_p95_pct: float = Field(ge=0, le=100)
    cpu_p99_pct: float = Field(ge=0, le=100)
    cpu_max_pct: float = Field(ge=0, le=100)
    memory_p95_pct: float = Field(ge=0, le=100)
    memory_max_pct: float = Field(ge=0, le=100)
    observation_days: int = Field(ge=0, le=400)
    duty_cycle_pct: float = Field(ge=0, le=100)


class Resource(StrictModel):
    resource_id: str = Field(pattern=r"^RES-\d{6}$")
    name: str
    account_id: str
    service: str
    charge_category: str
    kind: Literal["COMPUTE", "DATABASE", "BLOCK_STORAGE", "OBJECT_STORAGE", "LOAD_BALANCER",
                  "NAT_GATEWAY", "K8S_NODEGROUP", "FUNCTION"]
    region: str
    availability_zone: str
    instance_family: str | None = None
    instance_size: str | None = None
    vcpu: int = Field(ge=0)
    memory_gb: float = Field(ge=0)
    node_count: int = Field(ge=1)
    on_demand_hourly_rate: Decimal = Field(ge=0)
    storage_type: str | None = None
    allocated_gb: int = Field(ge=0)
    used_gb: int = Field(ge=0)
    provisioned_iops: int = Field(ge=0)
    attached: bool
    load_balancer_target_count: int = Field(ge=0)
    stopped: bool
    tags: dict[str, str]
    window: WindowStats
    daily: list[DailyPoint] = Field(min_length=1)
    synthetic_scenario: str
    synthetic_expected_flags: list[str]


# =========================================================================== #
# Response models                                                             #
# =========================================================================== #
class AnomalyFinding(BaseModel):
    kind: Literal["SPIKE", "STEP", "DRIFT"]
    detected_on: date
    change_point: date
    statistic: float
    threshold: float
    baseline_daily_cost: Decimal
    observed_daily_cost: Decimal
    change_pct: float
    excess_cost_since: Decimal
    attributed_to: dict[str, str]
    detail: str


class RightsizingRecommendation(BaseModel):
    action: str
    from_configuration: str
    to_configuration: str
    rationale: str
    risk: str
    monthly_saving: Decimal
    saving_pct: float
    rollback: str
    blocked: bool
    blocked_reason: str | None


class CostView(BaseModel):
    billed_cost_window: Decimal
    effective_cost_window: Decimal
    amortised_commitment_window: Decimal
    monthly_run_rate: Decimal
    daily_mean: Decimal
    daily_p95: Decimal


class UtilisationView(BaseModel):
    observation_days: int
    cpu_p50_pct: float
    cpu_p95_pct: float
    cpu_p99_pct: float
    cpu_max_pct: float
    memory_p95_pct: float
    duty_cycle_pct: float
    network_gb_total: float
    sizing_percentile_pct: float
    headroom_pct: float
    required_capacity_pct: float


class ResourceRow(BaseModel):
    resource_id: str
    name: str
    account_id: str
    account_name: str
    business_unit: str
    environment: str
    team: str | None
    service: str
    kind: str
    region: str
    instance_family: str | None
    instance_size: str | None
    vcpu: int
    storage_type: str | None
    allocated_gb: int
    used_gb: int
    cost: CostView
    utilisation: UtilisationView
    anomalies: list[AnomalyFinding]
    recommendation: RightsizingRecommendation | None
    monthly_saving: Decimal
    flags: list[str]
    flag_notes: list[str]
    missing_tags: list[str]
    approved: bool
    approved_action: str | None


class AnalysisPage(BaseModel):
    period_start: date
    period_end: date
    currency: str
    standard: str
    data: list[ResourceRow]
    pagination: PageMeta
    summary: dict[str, Any]


class PlanRequest(StrictModel):
    request_id: uuid.UUID
    mode: Literal["MODEL", "APPROVE"] = "MODEL"
    plan_name: str = Field(min_length=3, max_length=120)
    accounts: list[str] | None = Field(default=None, max_length=40)
    environments: list[str] | None = Field(default=None, max_length=8)
    resource_ids: list[str] | None = Field(default=None, max_length=500)
    actions: list[str] | None = Field(default=None, max_length=12)
    max_risk: Literal["LOW", "MEDIUM", "HIGH"] = "MEDIUM"
    min_monthly_saving: Decimal = Field(default=Decimal("1.00"), ge=0, max_digits=12,
                                        decimal_places=2)
    commitment_terms: list[str] | None = Field(default=None, max_length=12)
    discount_rate: float | None = Field(default=None, ge=0, le=1)
    coverage_target_pct: float = Field(default=75.0, ge=0, le=100)
    note: str | None = Field(default=None, max_length=500)

    @field_validator("accounts", "environments", "resource_ids", "actions", "commitment_terms")
    @classmethod
    def _non_empty(cls, value: list[str] | None) -> list[str] | None:
        if value is not None and not value:
            raise ValueError("list must not be empty when provided")
        return value


class PlanAction(BaseModel):
    sequence: int
    resource_id: str
    name: str
    account_id: str
    action: str
    from_configuration: str
    to_configuration: str
    monthly_saving: Decimal
    annual_saving: Decimal
    risk: str
    rationale: str
    rollback: str
    removes_committable_spend: Decimal


class CommitmentOption(BaseModel):
    term: str
    term_years: int
    payment_option: str
    discount_off_on_demand: float
    committable_hourly_spend: Decimal
    effective_hourly_rate_pct_of_on_demand: float
    break_even_utilisation_pct: float
    upfront_payment: Decimal
    monthly_payment: Decimal
    undiscounted_saving: Decimal
    net_present_value: Decimal
    payback_months: float | None
    recommended: bool
    reason: str


class PlanResponse(BaseModel):
    request_id: uuid.UUID
    idempotent_replay: bool
    mode: str
    committed: bool
    plan_id: str
    plan_name: str
    evaluated_at: datetime
    discount_rate: float
    sequence_note: str
    actions: list[PlanAction]
    blocked: list[dict[str, Any]]
    committable_baseline_hourly: Decimal
    committable_after_rightsizing_hourly: Decimal
    coverage_now_pct: float
    coverage_target_pct: float
    commitment_options: list[CommitmentOption]
    recommended_commitment: CommitmentOption | None
    existing_commitments: list[dict[str, Any]]
    totals: dict[str, Any]
    warnings: list[str]


# =========================================================================== #
# Statistics                                                                  #
# =========================================================================== #
def median(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2.0


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = q * (len(ordered) - 1)
    low = int(math.floor(position))
    high = min(len(ordered) - 1, low + 1)
    weight = position - low
    return ordered[low] * (1 - weight) + ordered[high] * weight


def mad(values: list[float], centre: float) -> float:
    return median([abs(v - centre) for v in values]) if values else 0.0


def ols_slope(values: list[float]) -> tuple[float, float]:
    """Ordinary least squares slope against the day index, with its t-statistic."""
    n = len(values)
    if n < 3:
        return 0.0, 0.0
    xs = list(range(n))
    mean_x = statistics.fmean(xs)
    mean_y = statistics.fmean(values)
    denominator = sum((x - mean_x) ** 2 for x in xs)
    if denominator <= 0:
        return 0.0, 0.0
    slope = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, values)) / denominator
    intercept = mean_y - slope * mean_x
    residuals = [y - (intercept + slope * x) for x, y in zip(xs, values)]
    degrees = n - 2
    variance = sum(e * e for e in residuals) / degrees if degrees > 0 else 0.0
    standard_error = math.sqrt(variance / denominator) if variance > 0 and denominator > 0 else 0.0
    return slope, (slope / standard_error if standard_error > 0 else 0.0)


# =========================================================================== #
# Engine                                                                      #
# =========================================================================== #
class Engine:
    def __init__(self, raw: dict[str, Any]) -> None:
        self.metadata = raw.get("metadata", {})
        self.period = BillingPeriod.model_validate(raw["billing_period"])
        self.accounts = {a.account_id: a for a in parse_rows(Account, raw, "accounts")}
        self.services = {s.service: s for s in parse_rows(ServiceRow, raw, "services")}
        self.regions = {r.region: r for r in parse_rows(Region, raw, "regions")}
        self.families = {f.family: f for f in parse_rows(InstanceFamily, raw, "instance_families")}
        self.storage = {s.storage_type: s for s in parse_rows(StorageType, raw, "storage_types")}
        self.terms = {t.term: t for t in parse_rows(CommitmentTerm, raw, "commitment_terms")}
        self.commitments = {c.commitment_id: c
                            for c in parse_rows(ExistingCommitment, raw, "existing_commitments")}
        self.tag_policy = TagPolicy.model_validate(raw["tag_policy"])
        self.rightsizing = RightsizingPolicy.model_validate(raw["rightsizing_policy"])
        self.anomaly = AnomalyPolicy.model_validate(raw["anomaly_policy"])
        self.resources = {r.resource_id: r for r in parse_rows(Resource, raw, "resources")}
        self.lock = threading.RLock()
        self.approved: dict[str, dict[str, Any]] = {}
        self.approved_plan: dict[str, Any] | None = None
        self.version = 0
        self._rows: dict[str, ResourceRow] = {}
        for resource in self.resources.values():
            if resource.account_id not in self.accounts:
                raise ValueError(f"{resource.resource_id}: unknown account")
            if resource.region not in self.regions:
                raise ValueError(f"{resource.resource_id}: unknown region")
            if resource.instance_family and resource.instance_family not in self.families:
                raise ValueError(f"{resource.resource_id}: unknown instance family")
            if resource.storage_type and resource.storage_type not in self.storage:
                raise ValueError(f"{resource.resource_id}: unknown storage type")
        # The daily amortisation of every commitment, shared across the estate.
        self.amortised_daily = money(sum(
            (c.committed_hourly_spend * Decimal(24) for c in self.commitments.values()),
            Decimal("0")))

    # ------------------------------------------------------------------ #
    def size_vcpu(self, family: str, size: str) -> int:
        return next(s.vcpu for s in self.families[family].sizes if s.size == size)

    def rate_for(self, family: str, size: str, region: str) -> Decimal:
        info = self.families[family]
        vcpu = self.size_vcpu(family, size)
        return (info.price_per_vcpu_hour * Decimal(vcpu)
                * Decimal(str(self.regions[region].rate_multiplier)))

    # ------------------------------------------------------------------ #
    # Anomaly detection                                                  #
    # ------------------------------------------------------------------ #
    def detect_anomalies(self, resource: Resource) -> list[AnomalyFinding]:
        """Step and drift first, then a spike against what is left.

        A level change makes every day after it look like a spike, so the detectors run in
        order of how much they explain: a sustained move, then a trend, then a single day.
        """
        series = [float(point.billed_cost) for point in resource.daily]
        dates = [point.date for point in resource.daily]
        if len(series) < 10 or sum(series) <= 0:
            return []
        findings: list[AnomalyFinding] = []
        policy = self.anomaly
        count = len(series)

        def attribution() -> dict[str, str]:
            return {"resource_id": resource.resource_id, "service": resource.service,
                    "account_id": resource.account_id,
                    "team": resource.tags.get("team", "UNTAGGED")}

        def sum_squares(values: list[float]) -> float:
            if not values:
                return 0.0
            centre = statistics.fmean(values)
            return sum((v - centre) ** 2 for v in values)

        # ---- the straight line, as the model a step has to beat ---------------
        slope, t_statistic = ols_slope(series)
        mean_index = (count - 1) / 2.0
        intercept = statistics.fmean(series) - slope * mean_index
        sse_line = sum((value - (intercept + slope * index)) ** 2
                       for index, value in enumerate(series))

        # ---- the change point that best splits the series into two levels -----
        best: tuple[float, int] | None = None
        for split in range(4, count - 3):
            sse = sum_squares(series[:split]) + sum_squares(series[split:])
            if best is None or sse < best[0]:
                best = (sse, split)
        step_found = False
        if best is not None:
            sse_step, split = best
            level_before = statistics.fmean(series[:split])
            level_after = statistics.fmean(series[split:])
            change = (level_after - level_before) / level_before * 100.0 if level_before else 0.0
            # CUSUM against the in-control mean estimated from the pre-change days, which is
            # the textbook formulation; monitoring against the whole series' mean would alarm
            # on the quiet half of a step.
            spread = statistics.pstdev(series[:split]) or statistics.pstdev(series) or 1e-9
            cusum = 0.0
            peak = 0.0
            for value in series[split:]:
                cusum = max(0.0, cusum + abs(value - level_before) / spread - policy.cusum_k)
                peak = max(peak, cusum)
            beats_line = sse_line <= 0 or sse_step <= sse_line * policy.step_vs_drift_sse_ratio
            if abs(change) >= policy.step_min_change_pct and peak > policy.cusum_h and beats_line:
                step_found = True
                findings.append(AnomalyFinding(
                    kind="STEP", detected_on=dates[min(count - 1, split + 1)],
                    change_point=dates[split], statistic=round(peak, 4),
                    threshold=policy.cusum_h,
                    baseline_daily_cost=money(Decimal(str(level_before))),
                    observed_daily_cost=money(Decimal(str(level_after))),
                    change_pct=round(change, 4),
                    excess_cost_since=money(Decimal(str((level_after - level_before)
                                                         * (count - split)))),
                    attributed_to=attribution(),
                    detail=f"The level moved from {level_before:.2f} to {level_after:.2f} a day "
                           f"on {dates[split].isoformat()} and stayed there; CUSUM {peak:.1f} "
                           f"against {policy.cusum_h}, and the two-level model beats a straight "
                           f"line.")) 

        # ---- drift: a significant and material trend ---------------------------
        drift_found = False
        if not step_found:
            total_change = slope * (count - 1)
            start_level = statistics.fmean(series[:5])
            change_pct = total_change / start_level * 100.0 if start_level else 0.0
            if abs(t_statistic) >= policy.drift_min_t_statistic \
                    and abs(change_pct) >= policy.drift_min_change_pct:
                drift_found = True
                findings.append(AnomalyFinding(
                    kind="DRIFT", detected_on=dates[-1], change_point=dates[0],
                    statistic=round(t_statistic, 4), threshold=policy.drift_min_t_statistic,
                    baseline_daily_cost=money(Decimal(str(start_level))),
                    observed_daily_cost=money(Decimal(str(statistics.fmean(series[-5:])))),
                    change_pct=round(change_pct, 4),
                    excess_cost_since=money(Decimal(str(max(0.0, total_change * count / 2)))),
                    attributed_to=attribution(),
                    detail=f"The daily cost trends by {slope:.3f} a day ({change_pct:.0f} per "
                           f"cent over the window); t = {t_statistic:.1f}."))

        # ---- spike: one day against a robust, weekday-aware baseline -----------
        if not step_found and not drift_found:
            candidate: tuple[float, int, float] | None = None
            for index in range(count):
                weekend = dates[index].weekday() >= 5
                history = [series[j] for j in range(count)
                           if j != index and (dates[j].weekday() >= 5) == weekend]
                if len(history) < 4:
                    continue
                centre = median(history)
                spread = mad(history, centre)
                if spread <= 0 or centre <= 0:
                    continue
                z = MAD_SCALE * (series[index] - centre) / spread
                change = (series[index] - centre) / centre * 100.0
                # A robust z-score alone fires on a quiet series where the deviation is
                # pennies, so the day also has to move the bill by a material share.
                if z >= policy.mad_z_threshold and change >= policy.spike_min_change_pct \
                        and (candidate is None or z > candidate[0]):
                    candidate = (z, index, centre)
            if candidate is not None:
                z, index, centre = candidate
                findings.append(AnomalyFinding(
                    kind="SPIKE", detected_on=dates[index], change_point=dates[index],
                    statistic=round(z, 4), threshold=policy.mad_z_threshold,
                    baseline_daily_cost=money(Decimal(str(centre))),
                    observed_daily_cost=money(Decimal(str(series[index]))),
                    change_pct=round((series[index] - centre) / centre * 100.0, 4),
                    excess_cost_since=money(Decimal(str(max(0.0, series[index] - centre)))),
                    attributed_to=attribution(),
                    detail=f"{dates[index].isoformat()} cost {series[index]:.2f} against a "
                           f"same-weekday median of {centre:.2f}; modified z-score {z:.1f}."))
        return findings

    # ------------------------------------------------------------------ #
    # Rightsizing                                                        #
    # ------------------------------------------------------------------ #
    def recommend(self, resource: Resource, flags: list[str],
                  monthly: Decimal) -> RightsizingRecommendation | None:
        policy = self.rightsizing
        window = resource.window
        if "UNATTACHED_VOLUME" in flags:
            return RightsizingRecommendation(
                action="DETACH_AND_DELETE",
                from_configuration=f"{resource.allocated_gb} GiB {resource.storage_type}, "
                                   "attached to nothing",
                to_configuration="snapshot and delete",
                rationale="The volume is attached to no instance, so nothing it stores is being "
                          "read.",
                risk="MEDIUM", monthly_saving=monthly, saving_pct=100.0,
                rollback="Restore the volume from the snapshot taken before deletion.",
                blocked=False, blocked_reason=None)
        if "ZOMBIE_LOAD_BALANCER" in flags:
            return RightsizingRecommendation(
                action="TERMINATE",
                from_configuration="load balancer with 0 targets",
                to_configuration="deleted",
                rationale="No target is registered behind the load balancer, so it balances "
                          "nothing.",
                risk="MEDIUM", monthly_saving=monthly, saving_pct=100.0,
                rollback="Recreate the listener and target group from infrastructure code.",
                blocked=False, blocked_reason=None)
        if "STOPPED_PAYING_STORAGE" in flags:
            return RightsizingRecommendation(
                action="TERMINATE",
                from_configuration="stopped instance still billing for its root volume",
                to_configuration="snapshot and terminate",
                rationale="The instance has not run for the whole window and only its storage is "
                          "being billed.",
                risk="MEDIUM", monthly_saving=monthly, saving_pct=100.0,
                rollback="Relaunch from the snapshot and the launch template.",
                blocked=False, blocked_reason=None)
        if "IDLE_RESOURCE" in flags:
            return RightsizingRecommendation(
                action="TERMINATE",
                from_configuration=f"{resource.instance_family or resource.kind} "
                                   f"{resource.instance_size or ''}".strip(),
                to_configuration="snapshot and terminate",
                rationale=f"The 99th percentile of CPU is {window.cpu_p99_pct} per cent and the "
                          "resource carries no traffic.",
                risk="MEDIUM", monthly_saving=monthly, saving_pct=100.0,
                rollback="Relaunch from the snapshot; keep it for the retention period first.",
                blocked=False, blocked_reason=None)
        if "OVERPROVISIONED_STORAGE" in flags and resource.storage_type:
            used_share = resource.used_gb / resource.allocated_gb if resource.allocated_gb else 1.0
            target_gb = max(16, int(math.ceil(resource.used_gb * (1 + policy.headroom_pct / 100.0))))
            price = self.storage[resource.storage_type].price_per_gib_month
            saving = money(Decimal(resource.allocated_gb - target_gb) * price)
            return RightsizingRecommendation(
                action="RIGHTSIZE_STORAGE",
                from_configuration=f"{resource.allocated_gb} GiB allocated, {resource.used_gb} GiB "
                                   "used",
                to_configuration=f"{target_gb} GiB",
                rationale=f"Only {used_share * 100:.0f} per cent of the volume is used; the target "
                          f"keeps {policy.headroom_pct:.0f} per cent of headroom over what is.",
                risk="MEDIUM" if used_share < 0.2 else "LOW",
                monthly_saving=max(Decimal("0.00"), saving),
                saving_pct=round(float(saving / monthly * HUNDRED), 4) if monthly > 0 else 0.0,
                rollback="Grow the volume again; block volumes grow online but do not shrink.",
                blocked=False, blocked_reason=None)
        if resource.instance_family is None or resource.instance_size is None:
            return None

        family = self.families[resource.instance_family]
        if window.observation_days < policy.minimum_observation_days:
            return RightsizingRecommendation(
                action="DOWNSIZE", from_configuration=f"{family.family}.{resource.instance_size}",
                to_configuration="unchanged", rationale="Not enough telemetry to size safely.",
                risk="HIGH", monthly_saving=Decimal("0.00"), saving_pct=0.0,
                rollback="None; nothing changes.", blocked=True,
                blocked_reason=f"{window.observation_days} days of telemetry against a "
                               f"{policy.minimum_observation_days} day minimum.")
        if window.cpu_p99_pct >= policy.bursty_p99_floor_pct:
            return RightsizingRecommendation(
                action="DOWNSIZE", from_configuration=f"{family.family}.{resource.instance_size}",
                to_configuration="unchanged",
                rationale="The peak saturates the resource even though the mean is low.",
                risk="HIGH", monthly_saving=Decimal("0.00"), saving_pct=0.0,
                rollback="None; nothing changes.", blocked=True,
                blocked_reason=f"The 99th percentile of CPU is {window.cpu_p99_pct} per cent, at "
                               f"or above the {policy.bursty_p99_floor_pct} per cent floor; this "
                               "is a bursty workload, not an oversized one.")

        # Size to the high percentile with headroom, never to the mean.
        required = max(window.cpu_p95_pct, window.memory_p95_pct) \
            * (1.0 + policy.headroom_pct / 100.0)
        current_vcpu = self.size_vcpu(family.family, resource.instance_size)
        candidates = sorted((s for s in family.sizes if s.vcpu < current_vcpu),
                            key=lambda s: s.vcpu)
        target = None
        for candidate in candidates:
            # Utilisation scales with the ratio of the sizes.
            projected = required * current_vcpu / candidate.vcpu
            if projected <= 100.0:
                target = candidate
                break
        successor = family.successor_family
        if target is not None:
            new_rate = self.rate_for(family.family, target.size, resource.region)
            old_rate = self.rate_for(family.family, resource.instance_size, resource.region)
            saving = money((old_rate - new_rate) * Decimal(self.period.hours_per_month)
                           * Decimal(resource.node_count))
            projected = required * current_vcpu / target.vcpu
            return RightsizingRecommendation(
                action="DOWNSIZE", from_configuration=f"{family.family}.{resource.instance_size}",
                to_configuration=f"{family.family}.{target.size}",
                rationale=f"The 95th percentile is {window.cpu_p95_pct} per cent of "
                          f"{current_vcpu} vCPU; with {policy.headroom_pct:.0f} per cent headroom "
                          f"that is {projected:.0f} per cent of {target.vcpu} vCPU.",
                risk="LOW" if projected <= 70 else "MEDIUM", monthly_saving=saving,
                saving_pct=round(float(saving / monthly * HUNDRED), 4) if monthly > 0 else 0.0,
                rollback="Resize back to the original type; the change needs one restart.",
                blocked=False, blocked_reason=None)
        if successor is not None:
            new_rate = self.rate_for(successor, resource.instance_size, resource.region)
            old_rate = self.rate_for(family.family, resource.instance_size, resource.region)
            saving = money((old_rate - new_rate) * Decimal(self.period.hours_per_month)
                           * Decimal(resource.node_count))
            if saving > 0:
                return RightsizingRecommendation(
                    action="MODERNISE_FAMILY",
                    from_configuration=f"{family.family}.{resource.instance_size}",
                    to_configuration=f"{successor}.{resource.instance_size}",
                    rationale=f"{successor} is the current generation of this family and is "
                              f"cheaper per vCPU-hour for the same shape.",
                    risk="LOW", monthly_saving=saving,
                    saving_pct=round(float(saving / monthly * HUNDRED), 4) if monthly > 0 else 0.0,
                    rollback="Resize back to the previous family; the change needs one restart.",
                    blocked=False, blocked_reason=None)
        return None

    # ------------------------------------------------------------------ #
    def row(self, resource: Resource) -> ResourceRow:
        with self.lock:
            cached = self._rows.get(resource.resource_id)
            if cached is None:
                cached = self._build_row(resource)
                self._rows[resource.resource_id] = cached
            return cached

    def _build_row(self, resource: Resource) -> ResourceRow:
        account = self.accounts[resource.account_id]
        policy = self.rightsizing
        window = resource.window
        series = [float(point.billed_cost) for point in resource.daily]
        billed = money(sum((point.billed_cost for point in resource.daily), Decimal("0")))
        share = Decimal(len(self.resources))
        amortised = money(self.amortised_daily * Decimal(len(resource.daily)) / share)
        monthly = money(billed / Decimal(len(resource.daily)) * Decimal(30))
        network_total = round(sum(point.network_gb for point in resource.daily), 4)
        flags: list[str] = []
        notes: list[str] = []

        def flag(code: str, note: str) -> None:
            if code not in flags:
                flags.append(code)
                notes.append(f"{code}: {note}")

        compute = resource.instance_family is not None
        if compute and window.observation_days < policy.minimum_observation_days:
            flag("INSUFFICIENT_OBSERVATION",
                 f"{window.observation_days} days of telemetry against a "
                 f"{policy.minimum_observation_days} day minimum")
        bursty = compute and window.cpu_p99_pct >= policy.bursty_p99_floor_pct \
            and window.cpu_p50_pct < policy.bursty_p99_floor_pct / 2
        if bursty:
            flag("BURSTY_DO_NOT_DOWNSIZE",
                 f"the 99th percentile is {window.cpu_p99_pct} per cent while the median is "
                 f"{window.cpu_p50_pct} per cent; the peak is the workload")
        if compute and not resource.stopped and not bursty \
                and window.cpu_p99_pct < policy.idle_cpu_ceiling_pct \
                and network_total <= policy.idle_network_ceiling_gb * len(resource.daily):
            flag("IDLE_RESOURCE",
                 f"the 99th percentile of CPU is {window.cpu_p99_pct} per cent over "
                 f"{window.observation_days} days, with {network_total} GiB of traffic")
        if resource.stopped and billed > 0:
            flag("STOPPED_PAYING_STORAGE",
                 f"the instance ran for no hours in the window and still billed {billed}")
        if resource.kind == "BLOCK_STORAGE" and not resource.attached:
            flag("UNATTACHED_VOLUME", "the volume is attached to no instance")
        if resource.kind == "LOAD_BALANCER" and resource.load_balancer_target_count == 0:
            flag("ZOMBIE_LOAD_BALANCER", "no target is registered behind the load balancer")
        if resource.allocated_gb > 0:
            used_share = resource.used_gb / resource.allocated_gb * 100.0
            if used_share < policy.storage_used_floor_pct:
                flag("OVERPROVISIONED_STORAGE",
                     f"{resource.used_gb} GiB used of {resource.allocated_gb} GiB allocated "
                     f"({used_share:.0f} per cent)")
            elif resource.provisioned_iops > 0:
                peak_iops = max(point.disk_iops_p95 for point in resource.daily)
                if peak_iops < resource.provisioned_iops * policy.iops_used_floor_pct / 100.0:
                    flag("OVERPROVISIONED_STORAGE",
                         f"{peak_iops} IOPS at peak against {resource.provisioned_iops} "
                         "provisioned")
        if compute and not self.families[resource.instance_family].current_generation:
            successor = self.families[resource.instance_family].successor_family
            flag("OLD_GENERATION",
                 f"{resource.instance_family} is generation "
                 f"{self.families[resource.instance_family].generation}; {successor} is current")
        oversized = False
        if compute and not bursty and not resource.stopped \
                and window.observation_days >= policy.minimum_observation_days:
            required = max(window.cpu_p95_pct, window.memory_p95_pct) \
                * (1.0 + policy.headroom_pct / 100.0)
            current_vcpu = self.size_vcpu(resource.instance_family, resource.instance_size)
            smaller = sorted((s for s in self.families[resource.instance_family].sizes
                              if s.vcpu < current_vcpu), key=lambda s: s.vcpu)
            if smaller and required * current_vcpu / smaller[-1].vcpu <= 100.0 \
                    and "IDLE_RESOURCE" not in flags:
                oversized = True
                flag("OVERSIZED",
                     f"the 95th percentile with {policy.headroom_pct:.0f} per cent headroom is "
                     f"{required:.0f} per cent of {current_vcpu} vCPU, which fits a smaller size")
        missing = sorted(set(self.tag_policy.required_tags) - set(resource.tags))
        if missing:
            flag("UNTAGGED", "missing " + ", ".join(missing))

        anomalies = self.detect_anomalies(resource)
        for finding in anomalies:
            flag(f"COST_{finding.kind}" if finding.kind != "STEP" else "COST_STEP_CHANGE",
                 finding.detail)

        recommendation = self.recommend(resource, flags, monthly)
        saving = recommendation.monthly_saving if recommendation and not recommendation.blocked \
            else Decimal("0.00")
        required_capacity = 0.0
        if compute:
            required_capacity = round(max(window.cpu_p95_pct, window.memory_p95_pct)
                                      * (1.0 + policy.headroom_pct / 100.0), 4)
        approved = self.approved.get(resource.resource_id)
        del oversized
        return ResourceRow(
            resource_id=resource.resource_id, name=resource.name, account_id=resource.account_id,
            account_name=account.name, business_unit=account.business_unit,
            environment=account.environment, team=resource.tags.get("team"),
            service=resource.service, kind=resource.kind, region=resource.region,
            instance_family=resource.instance_family, instance_size=resource.instance_size,
            vcpu=resource.vcpu, storage_type=resource.storage_type,
            allocated_gb=resource.allocated_gb, used_gb=resource.used_gb,
            cost=CostView(billed_cost_window=billed,
                          effective_cost_window=money(billed + amortised),
                          amortised_commitment_window=amortised, monthly_run_rate=monthly,
                          daily_mean=money(Decimal(str(statistics.fmean(series)))),
                          daily_p95=money(Decimal(str(percentile(series, 0.95))))),
            utilisation=UtilisationView(
                observation_days=window.observation_days, cpu_p50_pct=window.cpu_p50_pct,
                cpu_p95_pct=window.cpu_p95_pct, cpu_p99_pct=window.cpu_p99_pct,
                cpu_max_pct=window.cpu_max_pct, memory_p95_pct=window.memory_p95_pct,
                duty_cycle_pct=window.duty_cycle_pct, network_gb_total=network_total,
                sizing_percentile_pct=95.0, headroom_pct=policy.headroom_pct,
                required_capacity_pct=required_capacity),
            anomalies=anomalies, recommendation=recommendation, monthly_saving=saving,
            flags=flags, flag_notes=notes, missing_tags=missing,
            approved=approved is not None,
            approved_action=None if approved is None else approved["action"])


# =========================================================================== #
# App wiring                                                                  #
# =========================================================================== #
class AppState:
    engine: Engine
    idempotency: IdempotencyCache
    payloads: dict[str, str]
    started_at: datetime


state = AppState()


@asynccontextmanager
async def lifespan(_: FastAPI):
    raw = load_dataset(settings.dataset_path)
    state.engine = Engine(raw)
    state.idempotency = IdempotencyCache()
    state.payloads = {}
    state.started_at = utcnow()
    logger.info("Loaded %d resources across %d accounts", len(state.engine.resources),
                len(state.engine.accounts))
    yield


app = FastAPI(title=settings.app_name, version=settings.app_version, lifespan=lifespan,
              responses={401: {"model": ErrorEnvelope}, 422: {"model": ErrorEnvelope},
                         429: {"model": ErrorEnvelope}})
install_infra(app)


@app.get("/health", tags=["ops"])
def health() -> dict[str, Any]:
    engine = state.engine
    return {"status": "ok", "version": settings.app_version, "resources": len(engine.resources),
            "accounts": len(engine.accounts), "instance_families": len(engine.families),
            "existing_commitments": len(engine.commitments),
            "period_start": engine.period.start_date.isoformat(),
            "period_end": engine.period.end_date.isoformat(),
            "approved_plan": None if engine.approved_plan is None
            else engine.approved_plan["plan_id"],
            "approved_actions": len(engine.approved),
            "uptime_seconds": int((utcnow() - state.started_at).total_seconds())}


@app.get("/api/v1/resources/analysis", response_model=AnalysisPage, tags=["analysis"])
def resources_analysis(
    _: Annotated[str, Depends(require_api_key)],
    account_id: Annotated[list[str] | None, Query(max_length=40)] = None,
    service: Annotated[list[str] | None, Query(max_length=16)] = None,
    region: Annotated[list[str] | None, Query(max_length=12)] = None,
    kind: Annotated[list[str] | None, Query(max_length=12)] = None,
    environment: Annotated[list[str] | None, Query(max_length=8)] = None,
    team: Annotated[list[str] | None, Query(max_length=24)] = None,
    flag: Annotated[list[str] | None, Query(max_length=16)] = None,
    anomaly: Annotated[Literal["SPIKE", "STEP", "DRIFT"] | None, Query()] = None,
    action: Annotated[list[str] | None, Query(max_length=12)] = None,
    risk: Annotated[Literal["LOW", "MEDIUM", "HIGH"] | None, Query()] = None,
    untagged_only: Annotated[bool | None, Query()] = None,
    approved: Annotated[bool | None, Query()] = None,
    min_monthly_saving: Annotated[float | None, Query(ge=0)] = None,
    min_monthly_cost: Annotated[float | None, Query(ge=0)] = None,
    sort_by: Annotated[Literal["saving", "cost", "utilisation", "anomaly", "flags",
                               "resource_id"], Query()] = "saving",
    sort_dir: Annotated[Literal["asc", "desc"], Query()] = "desc",
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=200)] = 50,
) -> AnalysisPage:
    engine = state.engine
    if account_id:
        unknown = sorted(set(account_id) - set(engine.accounts))
        if unknown:
            raise api_error(404, "ACCOUNT_NOT_FOUND", "Unknown account.",
                            {"unknown": unknown, "known": sorted(engine.accounts)})
    if service:
        unknown_service = sorted(set(service) - set(engine.services))
        if unknown_service:
            raise api_error(404, "SERVICE_NOT_FOUND", "Unknown service.",
                            {"unknown": unknown_service, "known": sorted(engine.services)})
    if region:
        unknown_region = sorted(set(region) - set(engine.regions))
        if unknown_region:
            raise api_error(404, "REGION_NOT_FOUND", "Unknown region.",
                            {"unknown": unknown_region, "known": sorted(engine.regions)})
    if flag:
        unknown_flag = sorted(set(flag) - set(FLAGS))
        if unknown_flag:
            raise api_error(404, "FLAG_NOT_FOUND", "Unknown flag.",
                            {"unknown": unknown_flag, "known": sorted(FLAGS)})
    if action:
        bad_action = sorted(set(action) - set(ACTION_TYPES))
        if bad_action:
            raise api_error(422, "INVALID_ACTION", "Unknown action type.",
                            {"unknown": bad_action, "allowed": list(ACTION_TYPES)})

    rows = [engine.row(r) for r in engine.resources.values()]
    all_rows = list(rows)
    if account_id:
        rows = [r for r in rows if r.account_id in set(account_id)]
    if service:
        rows = [r for r in rows if r.service in set(service)]
    if region:
        rows = [r for r in rows if r.region in set(region)]
    if kind:
        rows = [r for r in rows if r.kind in set(kind)]
    if environment:
        rows = [r for r in rows if r.environment in set(environment)]
    if team:
        rows = [r for r in rows if r.team in set(team)]
    if flag:
        wanted = set(flag)
        rows = [r for r in rows if wanted & set(r.flags)]
    if anomaly:
        rows = [r for r in rows if any(a.kind == anomaly for a in r.anomalies)]
    if action:
        rows = [r for r in rows if r.recommendation is not None
                and r.recommendation.action in set(action)]
    if risk:
        rows = [r for r in rows if r.recommendation is not None and r.recommendation.risk == risk]
    if untagged_only is not None:
        rows = [r for r in rows if bool(r.missing_tags) is untagged_only]
    if approved is not None:
        rows = [r for r in rows if r.approved is approved]
    if min_monthly_saving is not None:
        rows = [r for r in rows if float(r.monthly_saving) >= min_monthly_saving]
    if min_monthly_cost is not None:
        rows = [r for r in rows if float(r.cost.monthly_run_rate) >= min_monthly_cost]

    keys = {
        "saving": lambda r: (float(r.monthly_saving),),
        "cost": lambda r: (float(r.cost.monthly_run_rate),),
        "utilisation": lambda r: (r.utilisation.cpu_p95_pct,),
        "anomaly": lambda r: (max((abs(a.statistic) for a in r.anomalies), default=0.0),),
        "flags": lambda r: (float(len(r.flags)),),
        "resource_id": lambda r: (0.0,),
    }
    rows.sort(key=lambda r: r.resource_id)
    if sort_by != "resource_id":
        rows.sort(key=keys[sort_by], reverse=(sort_dir == "desc"))
    elif sort_dir == "desc":
        rows.reverse()
    window, meta = paginate(rows, page, page_size)
    return AnalysisPage(period_start=engine.period.start_date, period_end=engine.period.end_date,
                        currency=engine.period.currency, standard=engine.period.standard,
                        data=window, pagination=meta,
                        summary=build_summary(engine, rows, all_rows))


def build_summary(engine: Engine, rows: list[ResourceRow],
                  all_rows: list[ResourceRow]) -> dict[str, Any]:
    flag_counts: dict[str, int] = defaultdict(int)
    waste_by_class: dict[str, Decimal] = defaultdict(lambda: Decimal("0"))
    by_service: dict[str, Decimal] = defaultdict(lambda: Decimal("0"))
    by_team: dict[str, Decimal] = defaultdict(lambda: Decimal("0"))
    by_environment: dict[str, Decimal] = defaultdict(lambda: Decimal("0"))
    action_counts: dict[str, int] = defaultdict(int)
    billed = Decimal("0")
    effective = Decimal("0")
    saving = Decimal("0")
    untagged_spend = Decimal("0")
    anomalies: list[dict[str, Any]] = []
    for row in rows:
        for code in row.flags:
            flag_counts[code] += 1
            if code in ("IDLE_RESOURCE", "OVERSIZED", "OVERPROVISIONED_STORAGE",
                        "UNATTACHED_VOLUME", "ZOMBIE_LOAD_BALANCER", "OLD_GENERATION",
                        "STOPPED_PAYING_STORAGE"):
                waste_by_class[code] += row.monthly_saving
        billed += row.cost.billed_cost_window
        effective += row.cost.effective_cost_window
        saving += row.monthly_saving
        by_service[row.service] += row.cost.monthly_run_rate
        by_environment[row.environment] += row.cost.monthly_run_rate
        if row.team:
            by_team[row.team] += row.cost.monthly_run_rate
        else:
            untagged_spend += row.cost.monthly_run_rate
        if row.recommendation is not None and not row.recommendation.blocked:
            action_counts[row.recommendation.action] += 1
        for finding in row.anomalies:
            anomalies.append({"resource_id": row.resource_id, "kind": finding.kind,
                              "change_point": finding.change_point.isoformat(),
                              "change_pct": finding.change_pct,
                              "excess_cost": str(finding.excess_cost_since),
                              "attributed_to": finding.attributed_to})
    anomalies.sort(key=lambda a: -float(a["excess_cost"]))
    tagged_total = sum(by_team.values(), Decimal("0"))
    proportional: dict[str, str] = {}
    even: dict[str, str] = {}
    if by_team:
        for name, amount in sorted(by_team.items()):
            share = (amount / tagged_total) if tagged_total > 0 else Decimal("0")
            proportional[name] = str(money(amount + untagged_spend * share))
            even[name] = str(money(amount + untagged_spend / Decimal(len(by_team))))
    commitments = []
    for commitment in engine.commitments.values():
        commitments.append({
            "commitment_id": commitment.commitment_id, "term": commitment.term,
            "instance_family": commitment.instance_family,
            "committed_hourly_spend": str(commitment.committed_hourly_spend),
            "used_hourly_spend": str(commitment.used_hourly_spend),
            "utilisation_pct": commitment.utilisation_pct,
            "wasted_monthly": str(money((commitment.committed_hourly_spend
                                         - commitment.used_hourly_spend)
                                        * Decimal(engine.period.hours_per_month))),
            "underused": commitment.utilisation_pct < 85.0})
    return {
        "resources": len(rows),
        "resources_before_filters": len(all_rows),
        "flags": dict(sorted(flag_counts.items())),
        "billed_cost_window": str(money(billed)),
        "effective_cost_window": str(money(effective)),
        "monthly_run_rate": str(money(sum((r.cost.monthly_run_rate for r in rows), Decimal("0")))),
        "identified_monthly_saving": str(money(saving)),
        "waste_by_class_monthly": {k: str(money(v)) for k, v in sorted(waste_by_class.items())},
        "recommended_actions": dict(sorted(action_counts.items())),
        "blocked_downsizes": sum(1 for r in rows
                                 if r.recommendation is not None and r.recommendation.blocked),
        "bursty_protected": sum(1 for r in rows if "BURSTY_DO_NOT_DOWNSIZE" in r.flags),
        "anomalies": anomalies[:25],
        "anomaly_counts": {kind: sum(1 for a in anomalies if a["kind"] == kind)
                           for kind in ("SPIKE", "STEP", "DRIFT")},
        "spend_by_service": {k: str(money(v)) for k, v in sorted(by_service.items())},
        "spend_by_environment": {k: str(money(v)) for k, v in sorted(by_environment.items())},
        "showback": {"tagged_monthly": str(money(tagged_total)),
                     "untagged_monthly": str(money(untagged_spend)),
                     "untagged_share_pct": round(float(untagged_spend
                                                       / (tagged_total + untagged_spend)
                                                       * HUNDRED), 4)
                     if tagged_total + untagged_spend > 0 else 0.0,
                     "allocation_rule": engine.tag_policy.shared_cost_allocation,
                     "proportional": proportional, "even_split": even},
        "commitments": commitments,
        "commitment_coverage_pct": round(float(
            sum((c.used_hourly_spend for c in engine.commitments.values()), Decimal("0"))
            / (sum((r.cost.monthly_run_rate for r in rows), Decimal("0"))
               / Decimal(engine.period.hours_per_month)) * HUNDRED), 4)
        if rows and sum((r.cost.monthly_run_rate for r in rows), Decimal("0")) > 0 else 0.0,
        "approved_actions": len(engine.approved),
        "approved_plan": engine.approved_plan,
        "flag_catalogue": dict(sorted(FLAGS.items())),
    }


@app.post("/api/v1/commitments/plan", response_model=PlanResponse, tags=["commitments"])
def commitments_plan(req: PlanRequest,
                     actor: Annotated[str, Depends(require_api_key)]) -> PlanResponse:
    engine = state.engine
    key = str(req.request_id)
    fingerprint = hashlib.sha256(req.model_dump_json(exclude={"request_id"}).encode()).hexdigest()
    cached = state.idempotency.get(key)
    if cached is not None:
        if state.payloads.get(key) != fingerprint:
            raise api_error(409, "IDEMPOTENCY_KEY_REUSED",
                            "This request_id was used with a different payload.", {"request_id": key})
        return cached.model_copy(update={"idempotent_replay": True})

    if req.accounts:
        unknown = sorted(set(req.accounts) - set(engine.accounts))
        if unknown:
            raise api_error(404, "ACCOUNT_NOT_FOUND", "Unknown account.", {"unknown": unknown})
    if req.resource_ids:
        unknown_resources = sorted(set(req.resource_ids) - set(engine.resources))
        if unknown_resources:
            raise api_error(404, "RESOURCE_NOT_FOUND", "Unknown resource.",
                            {"unknown": unknown_resources})
    if req.commitment_terms:
        unknown_terms = sorted(set(req.commitment_terms) - set(engine.terms))
        if unknown_terms:
            raise api_error(404, "COMMITMENT_TERM_NOT_FOUND", "Unknown commitment term.",
                            {"unknown": unknown_terms, "known": sorted(engine.terms)})
    if req.actions:
        bad = sorted(set(req.actions) - set(ACTION_TYPES))
        if bad:
            raise api_error(422, "INVALID_ACTION", "Unknown action type.",
                            {"unknown": bad, "allowed": list(ACTION_TYPES)})

    with engine.lock:
        if req.mode == "APPROVE" and engine.approved_plan is not None:
            raise api_error(409, "PLAN_ALREADY_APPROVED",
                            "A plan has already been approved for this window.",
                            {"plan_id": engine.approved_plan["plan_id"],
                             "approved_at": engine.approved_plan["approved_at"]})
        scope = [engine.row(r) for r in engine.resources.values()
                 if (not req.accounts or r.account_id in set(req.accounts))
                 and (not req.environments
                      or engine.accounts[r.account_id].environment in set(req.environments))
                 and (not req.resource_ids or r.resource_id in set(req.resource_ids))]
        if not scope:
            raise api_error(404, "NO_RESOURCES_IN_SCOPE", "No resource matches the request.",
                            {"accounts": req.accounts, "environments": req.environments})
        rank = {name: index for index, name in enumerate(RISK)}
        allowed_actions = set(req.actions) if req.actions else set(ACTION_TYPES)
        actions: list[PlanAction] = []
        blocked: list[dict[str, Any]] = []
        for row in scope:
            recommendation = row.recommendation
            if recommendation is None:
                continue
            if recommendation.blocked:
                blocked.append({"resource_id": row.resource_id, "name": row.name,
                                "action": recommendation.action,
                                "reason": recommendation.blocked_reason,
                                "monthly_cost": str(row.cost.monthly_run_rate),
                                "cpu_p99_pct": row.utilisation.cpu_p99_pct})
                continue
            if recommendation.action not in allowed_actions:
                continue
            if rank[recommendation.risk] > rank[req.max_risk]:
                blocked.append({"resource_id": row.resource_id, "name": row.name,
                                "action": recommendation.action,
                                "reason": f"Risk {recommendation.risk} is above the plan's "
                                          f"{req.max_risk} ceiling.",
                                "monthly_cost": str(row.cost.monthly_run_rate),
                                "cpu_p99_pct": row.utilisation.cpu_p99_pct})
                continue
            if recommendation.monthly_saving < req.min_monthly_saving:
                continue
            resource = engine.resources[row.resource_id]
            removed = Decimal("0")
            if recommendation.action in ("TERMINATE", "DOWNSIZE", "MODERNISE_FAMILY") \
                    and resource.on_demand_hourly_rate > 0:
                removed = money(recommendation.monthly_saving
                                / Decimal(engine.period.hours_per_month))
            actions.append(PlanAction(
                sequence=0, resource_id=row.resource_id, name=row.name,
                account_id=row.account_id, action=recommendation.action,
                from_configuration=recommendation.from_configuration,
                to_configuration=recommendation.to_configuration,
                monthly_saving=recommendation.monthly_saving,
                annual_saving=money(recommendation.monthly_saving * Decimal(12)),
                risk=recommendation.risk, rationale=recommendation.rationale,
                rollback=recommendation.rollback, removes_committable_spend=removed))
        actions.sort(key=lambda a: (rank[a.risk], -float(a.monthly_saving)))
        if len(actions) > settings.max_plan_actions:
            raise api_error(413, "TOO_MANY_ACTIONS",
                            f"At most {settings.max_plan_actions} actions in one plan.",
                            {"actions": len(actions)})
        for index, item in enumerate(actions, start=1):
            item.sequence = index

        # ---- what is left to commit, after the rightsizing has happened ------
        hours = Decimal(engine.period.hours_per_month)
        compute_rows = [r for r in scope if r.instance_family is not None]
        baseline_daily = []
        for row in compute_rows:
            resource = engine.resources[row.resource_id]
            if resource.stopped:
                continue
            baseline_daily.append(float(row.cost.monthly_run_rate / Decimal(30)))
        stable_daily = percentile(baseline_daily, settings.baseline_percentile) * len(baseline_daily) \
            if baseline_daily else 0.0
        committable_now = money(Decimal(str(sum(baseline_daily) / 24.0)))
        removed_total = money(sum((a.removes_committable_spend for a in actions), Decimal("0")))
        committable_after = money(max(Decimal("0"), committable_now - removed_total))
        del stable_daily

        existing_used = sum((c.used_hourly_spend for c in engine.commitments.values()),
                            Decimal("0"))
        coverage_now = round(float(existing_used / committable_now * HUNDRED), 4) \
            if committable_now > 0 else 0.0
        target_hourly = money(committable_after * Decimal(str(req.coverage_target_pct)) / HUNDRED)
        head_room = money(max(Decimal("0"), target_hourly - existing_used))
        discount_rate = req.discount_rate if req.discount_rate is not None else settings.discount_rate

        wanted_terms = [engine.terms[t] for t in (req.commitment_terms or sorted(engine.terms))]
        options: list[CommitmentOption] = []
        for term in sorted(wanted_terms, key=lambda t: (t.term_years, t.payment_option)):
            effective_share = 1.0 - term.discount_off_on_demand
            commit_hourly = head_room
            months = term.term_years * 12
            total_on_demand = commit_hourly * hours * Decimal(months)
            total_commitment = money(total_on_demand * Decimal(str(effective_share)))
            upfront = money(total_commitment * Decimal(str(term.upfront_share)))
            monthly_payment = money((total_commitment - upfront) / Decimal(months)) if months else \
                Decimal("0.00")
            undiscounted = money(total_on_demand - total_commitment)
            # Net present value of the saving stream, less the upfront payment.
            monthly_rate = Decimal(str(discount_rate)) / Decimal(12)
            net = -upfront
            monthly_saving = money(commit_hourly * hours * Decimal(str(term.discount_off_on_demand)))
            for month in range(1, months + 1):
                net += (monthly_saving - Decimal("0")) / ((Decimal("1") + monthly_rate) ** month)
            net = money(net)
            payback = None
            if monthly_saving > 0 and upfront > 0:
                payback = round(float(upfront / monthly_saving), 4)
            elif monthly_saving > 0:
                payback = 0.0
            options.append(CommitmentOption(
                term=term.term, term_years=term.term_years, payment_option=term.payment_option,
                discount_off_on_demand=term.discount_off_on_demand,
                committable_hourly_spend=commit_hourly,
                effective_hourly_rate_pct_of_on_demand=round(effective_share * 100.0, 4),
                # The commitment beats on demand once this share of the hours is actually used.
                break_even_utilisation_pct=round(effective_share * 100.0, 4),
                upfront_payment=upfront, monthly_payment=monthly_payment,
                undiscounted_saving=undiscounted, net_present_value=net, payback_months=payback,
                recommended=False,
                reason=f"{term.term_years} year {term.payment_option.replace('_', ' ').lower()}: "
                       f"{term.discount_off_on_demand * 100:.0f} per cent off on demand, "
                       f"break-even at {effective_share * 100:.0f} per cent utilisation."))
        recommended = None
        warnings: list[str] = []
        if head_room <= 0:
            warnings.append("Existing commitments already cover the target, so nothing new is "
                            "recommended.")
        elif float(head_room * hours) < settings.commitment_min_monthly_spend:
            warnings.append("The uncovered baseline is too small to be worth committing.")
        else:
            recommended = max(options, key=lambda o: o.net_present_value) if options else None
            if recommended is not None:
                recommended.recommended = True
        if removed_total > 0:
            warnings.append(f"{removed_total} per hour of committable spend disappears once the "
                            "rightsizing actions are done; the recommendation is made on what is "
                            "left, not on today's bill.")
        underused = [c for c in engine.commitments.values() if c.utilisation_pct < 85.0]
        if underused:
            warnings.append(f"{len(underused)} existing commitments are under 85 per cent used; "
                            "fix those before buying more.")

        plan_id = "PLAN-" + uuid.uuid5(uuid.NAMESPACE_URL, key).hex[:10].upper()
        response = PlanResponse(
            request_id=req.request_id, idempotent_replay=False, mode=req.mode,
            committed=req.mode == "APPROVE", plan_id=plan_id, plan_name=req.plan_name,
            evaluated_at=utcnow(), discount_rate=discount_rate,
            sequence_note="Rightsizing runs first and the commitment is sized on what survives it. "
                          "Buying a commitment for an instance that is about to be deleted is the "
                          "classic way to lock in waste for three years.",
            actions=actions, blocked=blocked, committable_baseline_hourly=committable_now,
            committable_after_rightsizing_hourly=committable_after, coverage_now_pct=coverage_now,
            coverage_target_pct=req.coverage_target_pct, commitment_options=options,
            recommended_commitment=recommended,
            existing_commitments=[{"commitment_id": c.commitment_id, "term": c.term,
                                   "utilisation_pct": c.utilisation_pct,
                                   "wasted_monthly": str(money((c.committed_hourly_spend
                                                                - c.used_hourly_spend) * hours)),
                                   "underused": c.utilisation_pct < 85.0}
                                  for c in engine.commitments.values()],
            totals={"resources_in_scope": len(scope), "actions": len(actions),
                    "blocked": len(blocked),
                    "monthly_saving": str(money(sum((a.monthly_saving for a in actions),
                                                    Decimal("0")))),
                    "annual_saving": str(money(sum((a.annual_saving for a in actions),
                                                   Decimal("0")))),
                    "by_action": {name: sum(1 for a in actions if a.action == name)
                                  for name in sorted({a.action for a in actions})},
                    "by_risk": {name: sum(1 for a in actions if a.risk == name) for name in RISK},
                    "monthly_run_rate_in_scope": str(money(sum((r.cost.monthly_run_rate
                                                                for r in scope), Decimal("0")))),
                    "committable_removed_hourly": str(removed_total)},
            warnings=warnings)
        if req.mode == "APPROVE":
            for item in actions:
                engine.approved[item.resource_id] = {
                    "resource_id": item.resource_id, "action": item.action,
                    "monthly_saving": str(item.monthly_saving), "plan_id": plan_id,
                    "approved_at": utcnow().isoformat()}
            engine.approved_plan = {"plan_id": plan_id, "plan_name": req.plan_name,
                                    "approved_at": utcnow().isoformat(), "actor": actor,
                                    "actions": len(actions),
                                    "monthly_saving": response.totals["monthly_saving"],
                                    "request_id": key}
            engine.version += 1
            engine._rows.clear()

    state.idempotency.put(key, response)
    state.payloads[key] = fingerprint
    logger.info("plan %s id=%s mode=%s scope=%d actions=%d blocked=%d saving=%s actor=%s",
                key, plan_id, req.mode, len(scope), len(actions), len(blocked),
                response.totals["monthly_saving"], actor)
    return response


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000)
