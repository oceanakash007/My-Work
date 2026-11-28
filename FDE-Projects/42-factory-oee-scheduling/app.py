"""
app.py -- Factory OEE & Changeover Sequencing
=============================================

FastAPI + Pydantic v2 service for a multi-line packaged-goods plant. It turns
14 days of shift-level machine events into Overall Equipment Effectiveness and
the six big losses, and it sequences the order book on the lines against a
sequence-dependent changeover matrix.

* **OEE (JIPM / Nakajima).** ``availability = run time / planned production
  time``, ``performance = (ideal cycle time x total count) / run time``,
  ``quality = good count / total count`` and ``OEE = A x P x Q``. Planned
  production time is calendar time less planned downtime; TEEP measures the
  valuable operating time against *all* calendar time, so unstaffed shifts and
  weekend nights count against it. Mixed-product shifts use the per-product
  ideal cycle time of the line, so the net operating time is the sum of
  ``ICT(line, product) x count`` over the events.
* **The six big losses, in minutes.** Breakdowns and setup/adjustment are the
  availability losses and sum exactly to ``planned production time - run
  time``. Idling/minor stops and reduced speed are the performance losses and
  sum to ``run time - net operating time``. Process defects and reduced yield
  at start-up are the quality losses and sum to ``net operating time -
  valuable operating time``. The six buckets are disjoint by construction and
  together equal ``planned production time - valuable operating time``.
* **Diagnosis.** Each loss share is compared against the plant's own baseline
  (a high quantile of that category's share across every operated shift), and
  the category with the largest excess names the shift's loss mode. This is a
  Pareto-against-baseline reading rather than a raw "biggest bucket wins",
  so a shift with an ordinary changeover is not called changeover-bound.
* **Theory of constraints.** Lines are loaded from the order book on their
  fastest eligible line; the highest loading ratio is the constraint. Only the
  constraint's lost minutes cost the plant throughput, so loss cost is the
  conversion cost of the minute everywhere plus the contribution margin per
  minute on the constraint alone.
* **Sequencing.** Orders are assigned to the least-loaded eligible line,
  batched into campaigns per product (split to respect the work-in-progress
  stability limit), sequenced by a nearest-neighbour construction on the
  asymmetric changeover matrix and improved by or-opt segment moves and 2-opt
  reversals under the due-date objective. Hard rules: allergen campaigns are
  contiguous and every exit from an allergen is a validated wash-down, colour
  darkness is non-decreasing except for a bounded number of full cleans, a die
  is never on two lines at once and never inside its maintenance window, every
  shift worked has a certified operator, nothing starts before its material is
  available, and campaigns meet the minimum campaign size.

Endpoints
---------
GET  /api/v1/lines/oee          OEE, TEEP and the six big losses per line and shift.
POST /api/v1/schedule/sequence  Sequence (PLAN) or book (COMMIT) the order book.
GET  /health                    Liveness and readiness.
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
from datetime import date, datetime, timedelta, timezone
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
DEV_API_KEY = "dev-oee-key-change-me"
CENT = Decimal("0.01")


class ServiceSettings(BaseSettings):
    """Common runtime settings. Every field can be overridden with ``OEE_<FIELD_NAME>``."""

    model_config = SettingsConfigDict(env_prefix="OEE_", env_file=".env", extra="ignore")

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
        logging.getLogger("security").warning("Default development API key is active -- set OEE_API_KEYS.")


class Settings(ServiceSettings):
    app_name: str = "Factory OEE & Changeover Sequencing"
    dataset_path: Path = BASE_DIR / "production_orders.json"
    loss_baseline_quantile: float = Field(default=0.70, gt=0, lt=1)
    diagnosis_excess_threshold: float = Field(default=0.06, gt=0, lt=1)
    band_world_class: float = Field(default=0.85, gt=0, le=1)
    band_typical: float = Field(default=0.60, gt=0, le=1)
    band_low: float = Field(default=0.40, gt=0, le=1)
    starvation_share_threshold: float = Field(default=0.50, gt=0, le=1)
    speed_risk_threshold: float = Field(default=0.88, gt=0, le=1)
    quality_risk_threshold: float = Field(default=0.96, gt=0, le=1)
    micro_stop_share_threshold: float = Field(default=0.08, gt=0, le=1)
    setup_intensive_minutes: float = Field(default=45.0, gt=0, le=600)
    bottleneck_idle_minutes: float = Field(default=30.0, gt=0, le=600)
    default_horizon_days: int = Field(default=7, ge=1, le=28)
    campaign_stability_fraction: float = Field(default=0.30, gt=0, le=1)
    max_plan_orders: int = Field(default=500, ge=1, le=5000)
    max_window_lookahead: int = Field(default=400, ge=1, le=5000)


settings = Settings()
logger = configure_logging("oee")

RUN_STATE_EVENTS = ("RUN", "REDUCED_SPEED", "MINOR_STOP", "STARTUP")
LOSS_CATEGORIES = ("BREAKDOWNS", "SETUP_AND_ADJUSTMENT", "IDLING_AND_MINOR_STOPS",
                   "REDUCED_SPEED", "PROCESS_DEFECTS", "STARTUP_REJECTS")
DIAGNOSIS_FOR_LOSS = {
    "BREAKDOWNS": "BREAKDOWN_BOUND",
    "SETUP_AND_ADJUSTMENT": "SETUP_BOUND",
    "IDLING_AND_MINOR_STOPS": "MICRO_STOP_BOUND",
    "REDUCED_SPEED": "SPEED_BOUND",
    "PROCESS_DEFECTS": "QUALITY_BOUND",
    "STARTUP_REJECTS": "STARTUP_BOUND",
}


# =========================================================================== #
# Dataset models                                                              #
# =========================================================================== #
class ShiftWindowSpec(StrictModel):
    shift: Literal["A", "B", "C"]
    start_hour_utc: int = Field(ge=0, le=23)
    minutes: int = Field(gt=0, le=1440)


class Plant(StrictModel):
    plant_id: str
    name: str
    country: str
    currency: str
    shift_pattern: list[ShiftWindowSpec]
    calendar_minutes_per_day: int = Field(gt=0, le=1440)
    world_class_benchmarks: dict[str, float]
    planning_horizon_days: int = Field(ge=1, le=60)
    max_colour_resets_per_line: int = Field(ge=0, le=10)
    shift_excluded_weekdays: dict[str, list[int]]
    allergen_washdown_minutes: int = Field(ge=0, le=600)
    history_days: int = Field(ge=1, le=120)
    history_start_date: date
    history_end_date: date


class WorkCentre(StrictModel):
    work_centre_id: str
    name: str
    description: str


class Line(StrictModel):
    line_id: str = Field(pattern=r"^LN-\d{2}$")
    work_centre_id: str
    name: str
    nameplate_units_per_hour: int = Field(gt=0)
    shifts_operated: list[Literal["A", "B", "C"]] = Field(min_length=1)
    conversion_cost_per_minute: Decimal = Field(ge=0)
    tooling_families: list[str]


class QualitySpec(StrictModel):
    attribute: str
    target: float
    lower_spec_limit_pct: float
    upper_spec_limit_pct: float


class Product(StrictModel):
    product_id: str = Field(pattern=r"^PRD-\d{2}$")
    name: str
    family: str
    colour: str
    colour_darkness: int = Field(ge=1, le=10)
    allergen: str | None = None
    material_grade: str
    tooling_family: str
    ideal_cycle_time_seconds_by_line: dict[str, float]
    eligible_lines: list[str] = Field(min_length=1)
    nominal_speed_factor: float = Field(gt=0, le=1)
    base_scrap_rate: float = Field(ge=0, le=1)
    startup_scrap_rate: float = Field(ge=0, le=1)
    minor_stops_per_run_hour: float = Field(ge=0, le=120)
    required_skill_level: int = Field(ge=1, le=3)
    quality_spec: QualitySpec
    min_campaign_units: int = Field(ge=0)
    wip_stability_hours: int = Field(gt=0, le=720)
    contribution_margin_per_unit: Decimal = Field(ge=0)
    synthetic_role: str


class ChangeoverCell(StrictModel):
    minutes: int = Field(ge=0, le=1000)
    reasons: list[str]
    washdown: bool
    colour_reset: bool


class Die(StrictModel):
    die_id: str = Field(pattern=r"^DIE-\d{3}$")
    tooling_family: str
    description: str
    compatible_lines: list[str] = Field(min_length=1)
    maintenance_interval_minutes: int = Field(gt=0)
    minutes_since_maintenance: int = Field(ge=0)
    maintenance_window_start_utc: datetime | None = None
    maintenance_window_end_utc: datetime | None = None
    status: str


class Operator(StrictModel):
    operator_id: str = Field(pattern=r"^OP-\d{3}$")
    name: str
    shift: Literal["A", "B", "C"]
    certified_lines: dict[str, int]
    rest_weekdays: list[int]
    allergen_handling_certified: bool


class InboundReceipt(StrictModel):
    available_from_utc: datetime
    units: int = Field(ge=0)


class Material(StrictModel):
    material_id: str
    grade: str
    description: str
    supplier: str
    lead_time_days: int = Field(ge=0, le=365)
    unit_cost: Decimal = Field(ge=0)
    on_hand_units: int = Field(ge=0)
    available_from_utc: datetime
    inbound_receipts: list[InboundReceipt]


class ProductionEvent(StrictModel):
    event_id: str
    line_id: str
    work_centre_id: str
    shift_id: str
    shift_date: date
    shift: Literal["A", "B", "C"]
    sequence: int = Field(ge=1)
    start_utc: datetime
    end_utc: datetime
    duration_minutes: int = Field(gt=0, le=1440)
    event_type: Literal["RUN", "REDUCED_SPEED", "MINOR_STOP", "STARTUP", "CHANGEOVER",
                        "UNPLANNED_STOP", "PLANNED_STOP"]
    reason_code: str | None = None
    product_id: str | None = None
    ideal_cycle_time_seconds: float | None = Field(default=None, gt=0)
    good_count: int = Field(ge=0)
    scrap_count: int = Field(ge=0)


class ShiftPlan(StrictModel):
    shift_id: str
    line_id: str
    work_centre_id: str
    shift_date: date
    shift: Literal["A", "B", "C"]
    operated: bool
    planned_units: int = Field(ge=0)
    crew: list[str]
    synthetic_scenario: str


class ProductionOrder(StrictModel):
    order_id: str = Field(pattern=r"^ORD-\d{5}$")
    product_id: str
    product_name: str
    customer: str
    quantity_units: int = Field(gt=0)
    eligible_lines: list[str] = Field(min_length=1)
    material_grade: str
    material_available_from_utc: datetime
    earliest_start_utc: datetime
    due_utc: datetime
    priority: int = Field(ge=1, le=5)
    status: Literal["RELEASED", "FIRM_PLANNED"]
    penalty_per_day_late: Decimal = Field(ge=0)
    penalty_cap: Decimal = Field(ge=0)
    contribution_margin_per_unit: Decimal = Field(ge=0)
    synthetic_scenario: str


# =========================================================================== #
# Response models                                                             #
# =========================================================================== #
class LossBreakdown(BaseModel):
    breakdowns_minutes: float
    setup_and_adjustment_minutes: float
    idling_and_minor_stops_minutes: float
    reduced_speed_minutes: float
    process_defects_minutes: float
    startup_rejects_minutes: float
    availability_loss_minutes: float
    performance_loss_minutes: float
    quality_loss_minutes: float
    total_loss_minutes: float
    breakdown_minutes_by_reason: dict[str, float]


class OEEView(BaseModel):
    group_key: str
    line_id: str | None
    line_name: str | None
    work_centre_id: str | None
    shift: str | None
    shift_date: date | None
    shifts_in_group: int
    calendar_minutes: float
    planned_downtime_minutes: float
    planned_production_time_minutes: float
    downtime_minutes: float
    run_time_minutes: float
    net_operating_time_minutes: float
    valuable_operating_time_minutes: float
    total_count: int
    good_count: int
    scrap_count: int
    weighted_ideal_cycle_time_seconds: float | None
    availability: float | None
    performance: float | None
    quality: float | None
    oee: float | None
    utilisation: float
    teep: float
    oee_band: str | None
    meets_world_class: bool | None
    world_class_gap: dict[str, float] | None
    losses: LossBreakdown
    loss_cost: dict[str, str]
    dominant_loss: str | None
    dominant_loss_excess: float | None
    diagnosis: str
    top_stop_reason: str | None
    is_constraint_line: bool
    planned_units: int
    schedule_attainment: float | None
    nameplate_units: float
    hidden_factory_units: float
    hidden_factory_pct: float | None


class OEEPage(BaseModel):
    as_of: datetime
    history_start_date: date
    history_end_date: date
    group_by: str
    data: list[OEEView]
    pagination: PageMeta
    summary: dict[str, Any]


class SequenceRequest(StrictModel):
    request_id: uuid.UUID
    mode: Literal["PLAN", "COMMIT"] = "PLAN"
    horizon_start_utc: datetime | None = None
    horizon_days: int = Field(default=7, ge=1, le=28)
    line_ids: list[str] | None = Field(default=None, max_length=12)
    order_ids: list[str] | None = Field(default=None, max_length=500)
    include_firm_planned: bool = False
    due_grace_days: float = Field(default=3.0, ge=0, le=60)
    lateness_weight_minutes_per_hour: float = Field(default=18.0, ge=0, le=1000)
    max_colour_resets_per_line: int | None = Field(default=None, ge=0, le=10)
    improvement_passes: int = Field(default=4, ge=0, le=20)
    max_orders: int = Field(default=400, ge=1, le=500)

    @field_validator("horizon_start_utc")
    @classmethod
    def _aware(cls, value: datetime | None) -> datetime | None:
        return require_aware(value, "horizon_start_utc")

    @field_validator("line_ids", "order_ids")
    @classmethod
    def _non_empty(cls, value: list[str] | None) -> list[str] | None:
        if value is not None and not value:
            raise ValueError("list must not be empty when provided")
        return value


class ScheduledOrder(BaseModel):
    order_id: str
    product_id: str
    product_name: str
    line_id: str
    work_centre_id: str
    campaign_id: str
    sequence_position: int
    changeover_from_product: str | None
    changeover_minutes: float
    changeover_reasons: list[str]
    requires_washdown: bool
    colour_reset: bool
    changeover_start_utc: datetime | None
    start_utc: datetime
    end_utc: datetime
    run_minutes: float
    elapsed_hours: float
    units: int
    min_campaign_fill_units: int
    die_id: str
    operator_ids: list[str]
    idle_before_minutes: float
    wait_reasons: list[str]
    predicted_availability: float
    predicted_performance: float
    predicted_quality: float
    predicted_oee: float
    predicted_good_units: int
    due_utc: datetime
    lateness_hours: float
    days_late: int
    penalty: Decimal
    flags: list[str]


class UnplacedOrder(BaseModel):
    order_id: str
    product_id: str
    line_id: str | None
    binding_constraint: str
    detail: str
    due_utc: datetime
    flags: list[str]


class CampaignView(BaseModel):
    campaign_id: str
    line_id: str
    position: int
    product_id: str
    colour_darkness: int
    allergen: str | None
    from_product: str | None
    changeover_minutes: float
    changeover_reasons: list[str]
    requires_washdown: bool
    colour_reset: bool
    start_utc: datetime
    end_utc: datetime
    run_minutes: float
    units: int
    order_ids: list[str]
    die_id: str
    predicted_oee: float


class LinePlan(BaseModel):
    line_id: str
    line_name: str
    work_centre_id: str
    is_constraint: bool
    campaigns: list[CampaignView]
    terminal_washdown_minutes: float
    changeover_minutes_nearest_neighbour: float
    changeover_minutes_sequenced: float
    changeover_minutes_saved: float
    improvement_pct: float
    total_run_minutes: float
    idle_minutes: float
    available_minutes: float
    utilisation: float
    colour_resets: int
    washdowns: int


class ResourceBooking(BaseModel):
    resource_id: str
    resource_type: Literal["LINE", "DIE", "OPERATOR"]
    line_id: str
    start_utc: datetime
    end_utc: datetime
    reference: str


class SequenceResponse(BaseModel):
    request_id: uuid.UUID
    idempotent_replay: bool
    mode: str
    committed: bool
    horizon_start_utc: datetime
    horizon_end_utc: datetime
    constraint_line_id: str
    lines: list[LinePlan]
    scheduled: list[ScheduledOrder]
    unplaced: list[UnplacedOrder]
    bookings: list[ResourceBooking]
    metrics: dict[str, Any]


# =========================================================================== #
# OEE engine                                                                  #
# =========================================================================== #
class ShiftAggregate:
    """Raw, additive minute and unit counters for one line-date-shift."""

    __slots__ = ("shift_id", "line_id", "work_centre_id", "shift_date", "shift", "operated",
                 "calendar", "planned_downtime", "run", "breakdown", "setup", "minor",
                 "net", "vot", "startup_reject", "good", "scrap", "total", "starvation",
                 "by_reason", "planned_units", "products")

    def __init__(self, plan: ShiftPlan) -> None:
        self.shift_id = plan.shift_id
        self.line_id = plan.line_id
        self.work_centre_id = plan.work_centre_id
        self.shift_date = plan.shift_date
        self.shift = plan.shift
        self.operated = plan.operated
        self.planned_units = plan.planned_units
        self.calendar = 0.0
        self.planned_downtime = 0.0
        self.run = 0.0
        self.breakdown = 0.0
        self.setup = 0.0
        self.minor = 0.0
        self.net = 0.0
        self.vot = 0.0
        self.startup_reject = 0.0
        self.good = 0
        self.scrap = 0
        self.total = 0
        self.starvation = 0.0
        self.by_reason: dict[str, float] = {}
        self.products: set[str] = set()

    def add(self, event: ProductionEvent) -> None:
        minutes = float(event.duration_minutes)
        self.calendar += minutes
        kind = event.event_type
        if kind == "PLANNED_STOP":
            self.planned_downtime += minutes
        elif kind == "CHANGEOVER":
            self.setup += minutes
        elif kind == "UNPLANNED_STOP":
            self.breakdown += minutes
            reason = event.reason_code or "UNSPECIFIED"
            self.by_reason[reason] = self.by_reason.get(reason, 0.0) + minutes
            if reason == "MATERIAL_STARVATION":
                self.starvation += minutes
        if kind in RUN_STATE_EVENTS:
            self.run += minutes
            if kind == "MINOR_STOP":
                self.minor += minutes
        count = event.good_count + event.scrap_count
        if event.ideal_cycle_time_seconds and count:
            ict_minutes = event.ideal_cycle_time_seconds / 60.0
            self.net += ict_minutes * count
            self.vot += ict_minutes * event.good_count
            if kind == "STARTUP":
                self.startup_reject += ict_minutes * event.scrap_count
            self.good += event.good_count
            self.scrap += event.scrap_count
            self.total += count
        if event.product_id:
            self.products.add(event.product_id)

    @property
    def ppt(self) -> float:
        return self.calendar - self.planned_downtime

    def shares(self) -> dict[str, float]:
        ppt = self.ppt
        if ppt <= 0:
            return {c: 0.0 for c in LOSS_CATEGORIES}
        losses = self.losses()
        return {c: losses[c] / ppt for c in LOSS_CATEGORIES}

    def losses(self) -> dict[str, float]:
        """The six big losses in minutes; disjoint, and summing to PPT - valuable time."""
        reduced_speed = self.run - self.net - self.minor
        process_defects = self.net - self.vot - self.startup_reject
        return {
            "BREAKDOWNS": self.breakdown,
            "SETUP_AND_ADJUSTMENT": self.setup,
            "IDLING_AND_MINOR_STOPS": self.minor,
            "REDUCED_SPEED": max(0.0, reduced_speed),
            "PROCESS_DEFECTS": max(0.0, process_defects),
            "STARTUP_REJECTS": self.startup_reject,
        }


class Bucket:
    """Sum of shift aggregates for one output row."""

    def __init__(self, key: str, line_id: str | None, line_name: str | None,
                 work_centre_id: str | None, shift: str | None, shift_date: date | None) -> None:
        self.key = key
        self.line_id = line_id
        self.line_name = line_name
        self.work_centre_id = work_centre_id
        self.shift = shift
        self.shift_date = shift_date
        self.shifts = 0
        self.calendar = 0.0
        self.planned_downtime = 0.0
        self.run = 0.0
        self.net = 0.0
        self.vot = 0.0
        self.good = 0
        self.scrap = 0
        self.total = 0
        self.planned_units = 0
        self.nameplate_units = 0.0
        self.starvation = 0.0
        self.losses: dict[str, float] = {c: 0.0 for c in LOSS_CATEGORIES}
        self.cost: dict[str, Decimal] = {c: Decimal("0") for c in LOSS_CATEGORIES}
        self.by_reason: dict[str, float] = {}
        self.constraint = False

    def add(self, agg: ShiftAggregate, line: Line, rate: Decimal, constraint: bool) -> None:
        self.shifts += 1
        self.calendar += agg.calendar
        self.planned_downtime += agg.planned_downtime
        self.run += agg.run
        self.net += agg.net
        self.vot += agg.vot
        self.good += agg.good
        self.scrap += agg.scrap
        self.total += agg.total
        self.planned_units += agg.planned_units
        self.starvation += agg.starvation
        self.nameplate_units += agg.calendar / 60.0 * line.nameplate_units_per_hour
        for reason, minutes in agg.by_reason.items():
            self.by_reason[reason] = self.by_reason.get(reason, 0.0) + minutes
        for category, minutes in agg.losses().items():
            self.losses[category] += minutes
            self.cost[category] += Decimal(str(round(minutes, 6))) * rate
        if constraint:
            self.constraint = True


def _band(oee: float) -> str:
    if oee >= settings.band_world_class:
        return "WORLD_CLASS"
    if oee >= settings.band_typical:
        return "TYPICAL"
    if oee >= settings.band_low:
        return "LOW"
    return "UNACCEPTABLE"


def quantile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(q * (len(ordered) - 1)))
    return ordered[index]


class Engine:
    def __init__(self, raw: dict[str, Any]) -> None:
        self.metadata = raw.get("metadata", {})
        self.plant = Plant.model_validate(raw["plant"])
        self.work_centres = {w.work_centre_id: w for w in parse_rows(WorkCentre, raw, "work_centres")}
        self.lines = {line.line_id: line for line in parse_rows(Line, raw, "lines")}
        self.products = {p.product_id: p for p in parse_rows(Product, raw, "products")}
        self.dies = {d.die_id: d for d in parse_rows(Die, raw, "tooling")}
        self.operators = {o.operator_id: o for o in parse_rows(Operator, raw, "operators")}
        self.materials = {m.grade: m for m in parse_rows(Material, raw, "materials")}
        self.orders = {o.order_id: o for o in parse_rows(ProductionOrder, raw, "production_orders")}
        self.plans = {p.shift_id: p for p in parse_rows(ShiftPlan, raw, "shift_plans")}
        self.matrix: dict[str, dict[str, ChangeoverCell]] = {}
        for origin, row in raw["changeover_matrix"].items():
            self.matrix[origin] = {target: ChangeoverCell.model_validate(cell) for target, cell in row.items()}
        self.lock = threading.RLock()
        self.committed_blocks: list[dict[str, Any]] = []
        self.committed_bookings: list[dict[str, Any]] = []
        self.anchor = datetime.fromisoformat(str(self.metadata.get("anchor_utc", "")).replace("Z", "+00:00")) \
            if self.metadata.get("anchor_utc") else utcnow()

        for product in self.products.values():
            for line_id in product.eligible_lines:
                if line_id not in self.lines:
                    raise ValueError(f"{product.product_id}: unknown line {line_id}")
            if product.material_grade not in self.materials:
                raise ValueError(f"{product.product_id}: unknown material grade")
        for order in self.orders.values():
            if order.product_id not in self.products:
                raise ValueError(f"{order.order_id}: unknown product")

        # Shift aggregates.
        self.shifts: dict[str, ShiftAggregate] = {sid: ShiftAggregate(plan) for sid, plan in self.plans.items()}
        for event in parse_rows(ProductionEvent, raw, "production_events"):
            agg = self.shifts.get(event.shift_id)
            if agg is None:
                raise ValueError(f"event {event.event_id} has no shift plan")
            agg.add(event)
        self.last_product: dict[str, str | None] = {lid: None for lid in self.lines}
        latest: dict[str, tuple[date, str, int]] = {}
        for event in parse_rows(ProductionEvent, raw, "production_events"):
            if not event.product_id:
                continue
            key = (event.shift_date, event.shift, event.sequence)
            if event.line_id not in latest or key > latest[event.line_id]:
                latest[event.line_id] = key
                self.last_product[event.line_id] = event.product_id

        # Plant baselines for the loss-mode diagnosis.
        operated = [a for a in self.shifts.values() if a.operated and a.ppt > 0]
        self.baselines = {c: quantile([a.shares()[c] for a in operated], settings.loss_baseline_quantile)
                          for c in LOSS_CATEGORIES}

        # Per (line, product) historical factors used for the predicted block OEE.
        self.pair_stats: dict[tuple[str, str], dict[str, float]] = {}
        self.line_stats: dict[str, dict[str, float]] = {}
        self._build_stats(parse_rows(ProductionEvent, raw, "production_events"))

        # Theory-of-constraints loading from the order book.
        self.loading, self.constraint_line_id, self.throughput_rate = self._load_constraint()

    def _build_stats(self, events: list[ProductionEvent]) -> None:
        pair: dict[tuple[str, str], dict[str, float]] = {}
        line: dict[str, dict[str, float]] = {}
        for event in events:
            lstat = line.setdefault(event.line_id, {"run": 0.0, "net": 0.0, "minor": 0.0,
                                                    "breakdown": 0.0, "ppt": 0.0, "good": 0.0, "total": 0.0})
            minutes = float(event.duration_minutes)
            if event.event_type != "PLANNED_STOP":
                lstat["ppt"] += minutes
            if event.event_type in RUN_STATE_EVENTS:
                lstat["run"] += minutes
                if event.event_type == "MINOR_STOP":
                    lstat["minor"] += minutes
            if event.event_type == "UNPLANNED_STOP":
                lstat["breakdown"] += minutes
            if not event.product_id:
                continue
            key = (event.line_id, event.product_id)
            stat = pair.setdefault(key, {"run": 0.0, "net": 0.0, "minor": 0.0, "good": 0.0, "total": 0.0})
            if event.event_type in RUN_STATE_EVENTS:
                stat["run"] += minutes
                if event.event_type == "MINOR_STOP":
                    stat["minor"] += minutes
            count = event.good_count + event.scrap_count
            if event.ideal_cycle_time_seconds and count:
                contribution = event.ideal_cycle_time_seconds / 60.0 * count
                stat["net"] += contribution
                stat["good"] += event.good_count
                stat["total"] += count
                lstat["net"] += contribution
                lstat["good"] += event.good_count
                lstat["total"] += count
        self.pair_stats = pair
        self.line_stats = line

    def factors(self, line_id: str, product_id: str) -> dict[str, float]:
        """Historical performance, quality and minor-stop share for a line and product."""
        stat = self.pair_stats.get((line_id, product_id))
        line = self.line_stats.get(line_id, {})
        if not stat or stat["run"] <= 0 or stat["total"] <= 0:
            run = line.get("run", 0.0) or 1.0
            total = line.get("total", 0.0) or 1.0
            product = self.products[product_id]
            return {"performance": min(1.0, (line.get("net", 0.0) / run) if run else product.nominal_speed_factor),
                    "quality": (line.get("good", 0.0) / total) if total else 1 - product.base_scrap_rate,
                    "minor_share": (line.get("minor", 0.0) / run) if run else 0.0,
                    "breakdown_share": (line.get("breakdown", 0.0) / run) if run else 0.0,
                    "samples": 0.0}
        run = line.get("run", 0.0) or 1.0
        return {"performance": min(1.0, stat["net"] / stat["run"]),
                "quality": stat["good"] / stat["total"],
                "minor_share": stat["minor"] / stat["run"],
                "breakdown_share": (line.get("breakdown", 0.0) / run),
                "samples": stat["run"]}

    def _load_constraint(self) -> tuple[dict[str, dict[str, float]], str, dict[str, Decimal]]:
        horizon_end = self.anchor + timedelta(days=self.plant.planning_horizon_days)
        required: dict[str, float] = {lid: 0.0 for lid in self.lines}
        margin: dict[str, Decimal] = {lid: Decimal("0") for lid in self.lines}
        minutes_for_margin: dict[str, float] = {lid: 0.0 for lid in self.lines}
        for order in self.orders.values():
            if order.due_utc > horizon_end:
                continue
            product = self.products[order.product_id]
            fastest = min(product.eligible_lines,
                          key=lambda lid: product.ideal_cycle_time_seconds_by_line[lid])
            run = order.quantity_units * product.ideal_cycle_time_seconds_by_line[fastest] / 60.0
            required[fastest] += run
            margin[fastest] += order.contribution_margin_per_unit * order.quantity_units
            minutes_for_margin[fastest] += run
        available: dict[str, float] = {}
        for lid, line in self.lines.items():
            windows = self.windows(lid, self.anchor, horizon_end)
            available[lid] = sum((w[1] - w[0]).total_seconds() / 60.0 for w in windows) or 1.0
        loading = {lid: {"required_minutes": round(required[lid], 2),
                         "available_minutes": round(available[lid], 2),
                         "loading_ratio": round(required[lid] / available[lid], 4)} for lid in self.lines}
        constraint = max(loading, key=lambda lid: loading[lid]["loading_ratio"])
        throughput = {}
        for lid in self.lines:
            denom = minutes_for_margin[lid]
            throughput[lid] = (margin[lid] / Decimal(str(round(denom, 6)))) if denom > 0 else Decimal("0")
        return loading, constraint, throughput

    # ------------------------------------------------------------------ #
    # Shift calendar                                                     #
    # ------------------------------------------------------------------ #
    def windows(self, line_id: str, start: datetime, end: datetime) -> list[tuple[datetime, datetime, str, date]]:
        """Operated shift windows of a line that intersect [start, end)."""
        line = self.lines[line_id]
        specs = {spec.shift: spec for spec in self.plant.shift_pattern}
        out: list[tuple[datetime, datetime, str, date]] = []
        day = (start - timedelta(days=1)).date()
        last = end.date()
        while day <= last:
            for shift in line.shifts_operated:
                spec = specs[shift]
                if day.weekday() in self.plant.shift_excluded_weekdays.get(shift, []):
                    continue
                begin = datetime(day.year, day.month, day.day, tzinfo=timezone.utc) + \
                    timedelta(hours=spec.start_hour_utc)
                finish = begin + timedelta(minutes=spec.minutes)
                if finish <= start or begin >= end:
                    continue
                out.append((max(begin, start), min(finish, end), shift, day))
            day += timedelta(days=1)
        out.sort(key=lambda w: w[0])
        return out


# =========================================================================== #
# Sequencing engine                                                           #
# =========================================================================== #
class Chunk:
    """One campaign chunk: a run of a single product made of one or more orders."""

    def __init__(self, campaign_id: str, line_id: str, product: Product) -> None:
        self.campaign_id = campaign_id
        self.line_id = line_id
        self.product = product
        self.orders: list[ProductionOrder] = []
        self.units = 0
        self.fill_units = 0
        self.run_minutes = 0.0
        self.earliest = datetime.min.replace(tzinfo=timezone.utc)
        self.due = datetime.max.replace(tzinfo=timezone.utc)
        self.die_id: str | None = None
        self.start: datetime | None = None
        self.end: datetime | None = None
        self.changeover_start: datetime | None = None
        self.changeover: ChangeoverCell | None = None
        self.from_product: str | None = None
        self.idle_before = 0.0
        self.wait_reasons: list[str] = []
        self.operator_windows: list[tuple[str, datetime, datetime, str]] = []
        self.predicted: dict[str, float] = {}

    @property
    def total_units(self) -> int:
        return self.units + self.fill_units


class Scheduler:
    def __init__(self, engine: Engine, req: SequenceRequest) -> None:
        self.engine = engine
        self.req = req
        self.start = (req.horizon_start_utc or engine.anchor).replace(second=0, microsecond=0)
        self.end = self.start + timedelta(days=req.horizon_days)
        self.max_resets = req.max_colour_resets_per_line \
            if req.max_colour_resets_per_line is not None else engine.plant.max_colour_resets_per_line
        self.die_bookings: dict[str, list[tuple[datetime, datetime, str]]] = defaultdict(list)
        self.die_used_minutes: dict[str, float] = defaultdict(float)
        self.operator_bookings: dict[str, list[tuple[datetime, datetime, str]]] = defaultdict(list)
        self.window_owner: dict[tuple[str, datetime], str] = {}
        self.unplaced: list[UnplacedOrder] = []

    # ------------------------------------------------------------------ #
    def select_orders(self) -> dict[str, list[ProductionOrder]]:
        engine = self.engine
        if self.req.order_ids:
            unknown = [oid for oid in self.req.order_ids if oid not in engine.orders]
            if unknown:
                raise api_error(404, "ORDER_NOT_FOUND", "Unknown order ids.", {"unknown": unknown[:20]})
            pool = [engine.orders[oid] for oid in dict.fromkeys(self.req.order_ids)]
        else:
            cutoff = self.end + timedelta(days=self.req.due_grace_days)
            pool = [o for o in engine.orders.values() if o.due_utc <= cutoff]
        if not self.req.include_firm_planned:
            pool = [o for o in pool if o.status == "RELEASED"]
        committed = {b["order_id"] for b in engine.committed_blocks}
        pool = [o for o in pool if o.order_id not in committed]
        if not pool:
            raise api_error(404, "NO_ORDERS_IN_SCOPE", "No released orders fall in the horizon.",
                            {"horizon_start_utc": self.start.isoformat(),
                             "horizon_end_utc": self.end.isoformat()})
        if len(pool) > self.req.max_orders:
            raise api_error(413, "TOO_MANY_ORDERS",
                            f"{len(pool)} orders in scope; at most {self.req.max_orders} per request.",
                            {"orders_in_scope": len(pool), "max_orders": self.req.max_orders})
        pool.sort(key=lambda o: (o.due_utc, o.priority, o.order_id))
        allowed = set(self.req.line_ids) if self.req.line_ids else set(self.engine.lines)
        unknown_lines = sorted(allowed - set(self.engine.lines))
        if unknown_lines:
            raise api_error(404, "LINE_NOT_FOUND", "Unknown line ids.", {"unknown": unknown_lines})
        assigned: dict[str, list[ProductionOrder]] = defaultdict(list)
        load: dict[str, float] = {lid: 0.0 for lid in allowed}
        for order in pool:
            product = self.engine.products[order.product_id]
            eligible = [lid for lid in order.eligible_lines if lid in allowed]
            if not eligible:
                self.unplaced.append(UnplacedOrder(
                    order_id=order.order_id, product_id=order.product_id, line_id=None,
                    binding_constraint="NO_ELIGIBLE_LINE",
                    detail="No eligible line for this product is in scope.",
                    due_utc=order.due_utc, flags=["NO_ELIGIBLE_LINE"]))
                continue
            best = min(eligible, key=lambda lid: (
                load[lid] + order.quantity_units * product.ideal_cycle_time_seconds_by_line[lid] / 60.0, lid))
            load[best] += order.quantity_units * product.ideal_cycle_time_seconds_by_line[best] / 60.0
            assigned[best].append(order)
        return assigned

    def build_chunks(self, line_id: str, orders: list[ProductionOrder]) -> list[Chunk]:
        """Campaign batching: same product runs together, split by WIP stability."""
        by_product: dict[str, list[ProductionOrder]] = defaultdict(list)
        for order in orders:
            by_product[order.product_id].append(order)
        chunks: list[Chunk] = []
        counter = 0
        for product_id, group in sorted(by_product.items()):
            product = self.engine.products[product_id]
            ict = product.ideal_cycle_time_seconds_by_line[line_id] / 60.0
            cap = product.wip_stability_hours * 60.0 * settings.campaign_stability_fraction
            group.sort(key=lambda o: (o.due_utc, o.order_id))
            current: Chunk | None = None
            for order in group:
                minutes = order.quantity_units * ict
                if current is None or (current.run_minutes + minutes > cap and current.orders):
                    counter += 1
                    current = Chunk(f"CMP-{line_id[-2:]}-{counter:03d}", line_id, product)
                    chunks.append(current)
                current.orders.append(order)
                current.units += order.quantity_units
                current.run_minutes += minutes
                current.earliest = max(current.earliest,
                                       order.earliest_start_utc,
                                       order.material_available_from_utc,
                                       self.engine.materials[product.material_grade].available_from_utc)
                current.due = min(current.due, order.due_utc)
        for chunk in chunks:
            ict = chunk.product.ideal_cycle_time_seconds_by_line[line_id] / 60.0
            if chunk.units < chunk.product.min_campaign_units:
                chunk.fill_units = chunk.product.min_campaign_units - chunk.units
                chunk.run_minutes = chunk.total_units * ict
        return chunks

    # ------------------------------------------------------------------ #
    # Sequencing: feasibility, objective, construction and improvement   #
    # ------------------------------------------------------------------ #
    def cell(self, origin: str | None, target: str) -> ChangeoverCell:
        row = self.engine.matrix[origin] if origin else self.engine.matrix["__START__"]
        return row[target]

    def feasible(self, seq: list[Chunk], current: str | None) -> bool:
        seen_allergens: set[str] = set()
        active = self.engine.products[current].allergen if current in self.engine.products else None
        resets = 0
        previous = current
        for chunk in seq:
            allergen = chunk.product.allergen
            if allergen != active:
                if allergen is not None and allergen in seen_allergens:
                    return False  # an allergen block may not be reopened
                if active is not None:
                    seen_allergens.add(active)
                active = allergen
            if previous is not None:
                cell = self.cell(previous, chunk.product.product_id)
                if cell.colour_reset:
                    resets += 1
                    if resets > self.max_resets:
                        return False
            previous = chunk.product.product_id
        return True

    def objective(self, seq: list[Chunk], current: str | None) -> tuple[float, float]:
        """Cheap linear-clock objective: changeover minutes plus weighted lateness."""
        previous = current
        clock = 0.0
        setup_total = 0.0
        lateness_total = 0.0
        base = self.start
        for chunk in seq:
            minutes = self.cell(previous, chunk.product.product_id).minutes if previous != \
                chunk.product.product_id else 0
            setup_total += minutes
            earliest = max(0.0, (chunk.earliest - base).total_seconds() / 60.0)
            clock = max(clock, earliest) + minutes + chunk.run_minutes
            due = (chunk.due - base).total_seconds() / 60.0
            lateness_total += max(0.0, clock - due) / 60.0
            previous = chunk.product.product_id
        if previous is not None and seq and seq[-1].product.allergen is not None:
            setup_total += self.engine.plant.allergen_washdown_minutes
        return setup_total, setup_total + self.req.lateness_weight_minutes_per_hour * lateness_total

    def nearest_neighbour(self, chunks: list[Chunk], current: str | None) -> list[Chunk]:
        remaining = list(chunks)
        seq: list[Chunk] = []
        previous = current
        while remaining:
            best = None
            best_cost = None
            for candidate in remaining:
                trial = seq + [candidate]
                if not self.feasible(trial, current):
                    continue
                setup = self.cell(previous, candidate.product.product_id).minutes \
                    if previous != candidate.product.product_id else 0
                urgency = max(0.0, (candidate.due - self.start).total_seconds() / 3600.0)
                cost = setup + self.req.lateness_weight_minutes_per_hour * 0.08 * urgency
                if best_cost is None or cost < best_cost:
                    best_cost, best = cost, candidate
            if best is None:
                # Nothing extends the sequence feasibly: append the rest in house-rule order.
                remaining.sort(key=lambda c: (c.product.allergen is not None, c.product.allergen or "",
                                              c.product.colour_darkness, c.due))
                seq.extend(remaining)
                break
            seq.append(best)
            remaining.remove(best)
            previous = best.product.product_id
        return seq

    def improve(self, seq: list[Chunk], current: str | None) -> list[Chunk]:
        """Or-opt segment relocation plus bounded 2-opt reversal under the due-date objective."""
        best = list(seq)
        _, best_cost = self.objective(best, current)
        n = len(best)
        if n < 3:
            return best
        for _pass in range(self.req.improvement_passes):
            improved = False
            for seg_len in (1, 2, 3):
                for i in range(0, n - seg_len + 1):
                    segment = best[i:i + seg_len]
                    rest = best[:i] + best[i + seg_len:]
                    for offset in range(-5, 6):
                        j = i + offset
                        if offset == 0 or j < 0 or j > len(rest):
                            continue
                        candidate = rest[:j] + segment + rest[j:]
                        if not self.feasible(candidate, current):
                            continue
                        _, cost = self.objective(candidate, current)
                        if cost < best_cost - 1e-9:
                            best, best_cost, improved = candidate, cost, True
                            break
                    if improved:
                        break
                if improved:
                    break
            if not improved:
                for i in range(0, n - 1):
                    for j in range(i + 2, min(i + 6, n) + 1):
                        candidate = best[:i] + list(reversed(best[i:j])) + best[j:]
                        if not self.feasible(candidate, current):
                            continue
                        _, cost = self.objective(candidate, current)
                        if cost < best_cost - 1e-9:
                            best, best_cost, improved = candidate, cost, True
                            break
                    if improved:
                        break
            if not improved:
                break
        return best

    # ------------------------------------------------------------------ #
    # Timing pass                                                        #
    # ------------------------------------------------------------------ #
    def operators_for(self, line_id: str, shift: str, day: date, level: int) -> list[str]:
        out = []
        for operator in self.engine.operators.values():
            if operator.shift != shift or day.weekday() in operator.rest_weekdays:
                continue
            if operator.certified_lines.get(line_id, 0) >= level:
                out.append(operator.operator_id)
        return sorted(out)

    def die_free(self, die: Die, begin: datetime, finish: datetime) -> bool:
        if die.maintenance_window_start_utc and die.maintenance_window_end_utc:
            if begin < die.maintenance_window_end_utc and finish > die.maintenance_window_start_utc:
                return False
        for booked_start, booked_end, _ref in self.die_bookings[die.die_id]:
            if begin < booked_end and finish > booked_start:
                return False
        return True

    def choose_die(self, chunk: Chunk) -> list[Die]:
        return [d for d in self.engine.dies.values()
                if d.tooling_family == chunk.product.tooling_family
                and chunk.line_id in d.compatible_lines]

    def place(self, line_id: str, seq: list[Chunk], current: str | None) -> list[Chunk]:
        """Walk the sequence through the line's shift windows, booking dies and operators."""
        windows = self.engine.windows(line_id, self.start, self.end)[: settings.max_window_lookahead]
        if not windows:
            for chunk in seq:
                self.fail(chunk, "LINE_NOT_OPERATED", "The line has no operated shift in the horizon.")
            return []
        placed: list[Chunk] = []
        previous = current
        clock = self.start
        resets_used = 0
        closed_allergens: set[str] = set()
        active_allergen = self.engine.products[current].allergen \
            if current in self.engine.products else None
        for chunk in seq:
            product = chunk.product
            cell = self.cell(previous, product.product_id) if previous != product.product_id \
                else ChangeoverCell(minutes=0, reasons=["CAMPAIGN_CONTINUATION"], washdown=False,
                                    colour_reset=False)
            # Hard rules are re-checked here because chunks that cannot be placed drop out of
            # the sequence, which changes who follows whom.
            if product.allergen is not None and product.allergen != active_allergen \
                    and product.allergen in closed_allergens:
                self.fail(chunk, "ALLERGEN_SEQUENCE",
                          f"The {product.allergen} block on {line_id} was already closed; "
                          "reopening it would need a second validated wash-down cycle.")
                continue
            if cell.colour_reset and resets_used >= self.max_resets:
                self.fail(chunk, "COLOUR_RESET_BUDGET",
                          f"{line_id} has already used its {self.max_resets} full colour cleans.")
                continue
            candidates = self.choose_die(chunk)
            if not candidates:
                self.fail(chunk, "NO_COMPATIBLE_DIE", f"No die of family {product.tooling_family} fits {line_id}.")
                continue
            attempt = self.walk(line_id, windows, max(clock, chunk.earliest), cell.minutes,
                                chunk.run_minutes, product, candidates, chunk)
            if attempt is None:
                continue
            chunk.changeover = cell
            chunk.from_product = previous if cell.minutes else None
            if chunk.earliest > clock:
                chunk.wait_reasons.append("MATERIAL_AVAILABILITY")
            chunk.changeover_start = attempt["changeover_start"]
            chunk.start = attempt["start"]
            chunk.end = attempt["end"]
            chunk.die_id = attempt["die_id"]
            chunk.operator_windows = attempt["operator_windows"]
            chunk.idle_before = attempt["idle_before"]
            chunk.wait_reasons.extend(attempt["wait_reasons"])
            elapsed = (chunk.end - chunk.start).total_seconds() / 3600.0
            if elapsed > product.wip_stability_hours:
                self.fail(chunk, "WIP_STABILITY_LIMIT",
                          f"Campaign would span {elapsed:.1f} h against a {product.wip_stability_hours} h limit.")
                continue
            self.commit_bookings(attempt, chunk)
            placed.append(chunk)
            if cell.colour_reset:
                resets_used += 1
            if product.allergen != active_allergen:
                if active_allergen is not None:
                    closed_allergens.add(active_allergen)
                active_allergen = product.allergen
            previous = product.product_id
            clock = chunk.end
        return placed

    def walk(self, line_id: str, windows: list[tuple[datetime, datetime, str, date]], earliest: datetime,
             setup_minutes: float, run_minutes: float, product: Product, dies: list[Die],
             chunk: Chunk) -> dict[str, Any] | None:
        """Consume setup then run minutes inside operator-covered windows, holding one die."""
        for die in sorted(dies, key=lambda d: d.die_id):
            remaining_setup = float(setup_minutes)
            remaining_run = float(run_minutes)
            cursor: datetime | None = None
            changeover_start: datetime | None = None
            run_start: datetime | None = None
            idle = 0.0
            waits: list[str] = []
            used_windows: list[tuple[str, datetime, datetime, str]] = []
            ok = False
            for begin, finish, shift, day in windows:
                if finish <= earliest:
                    continue
                window_start = max(begin, earliest)
                if cursor is not None:
                    window_start = max(window_start, cursor)
                if window_start >= finish:
                    continue
                operator = self.free_operator(line_id, shift, day, begin, finish, product.required_skill_level)
                if operator is None:
                    if "OPERATOR_SKILL_COVER" not in waits:
                        waits.append("OPERATOR_SKILL_COVER")
                    if cursor is not None:
                        idle += (finish - window_start).total_seconds() / 60.0
                    continue
                if not self.die_free(die, window_start, finish):
                    if "TOOLING_UNAVAILABLE" not in waits:
                        waits.append("TOOLING_UNAVAILABLE")
                    if cursor is not None:
                        idle += (finish - window_start).total_seconds() / 60.0
                    continue
                available = (finish - window_start).total_seconds() / 60.0
                if available <= 0:
                    continue
                used_windows.append((operator, begin, finish, shift))
                if changeover_start is None:
                    changeover_start = window_start
                take = min(available, remaining_setup)
                remaining_setup -= take
                available -= take
                cursor = window_start + timedelta(minutes=take)
                if remaining_setup <= 1e-9 and run_start is None:
                    run_start = cursor
                if available > 0 and remaining_run > 0:
                    take_run = min(available, remaining_run)
                    remaining_run -= take_run
                    cursor = cursor + timedelta(minutes=take_run)
                if remaining_setup <= 1e-9 and remaining_run <= 1e-9:
                    ok = True
                    break
            if ok and changeover_start is not None and run_start is not None and cursor is not None:
                # The die stays mounted for the whole block, so it must be free across the
                # entire span -- including the idle gaps between the windows that were used.
                if not self.die_free(die, changeover_start, cursor):
                    continue
                return {"die_id": die.die_id, "changeover_start": changeover_start, "start": run_start,
                        "end": cursor, "idle_before": round(idle, 4), "wait_reasons": waits,
                        "operator_windows": used_windows}
        # No die could complete the campaign inside the horizon.
        self.fail(chunk, self.binding_constraint(line_id, windows, earliest, product),
                  "The campaign does not fit the horizon under the tooling, operator and material rules.")
        return None

    def binding_constraint(self, line_id: str, windows: list[tuple[datetime, datetime, str, date]],
                           earliest: datetime, product: Product) -> str:
        if earliest >= self.end:
            return "MATERIAL_SHORTAGE"
        covered = [w for w in windows if w[1] > earliest
                   and self.operators_for(line_id, w[2], w[3], product.required_skill_level)]
        if not covered:
            return "OPERATOR_SKILL_GAP"
        dies = [d for d in self.engine.dies.values() if d.tooling_family == product.tooling_family
                and line_id in d.compatible_lines]
        if dies and all(d.maintenance_window_start_utc is not None for d in dies):
            return "TOOLING_MAINTENANCE"
        if dies and all(self.die_bookings[d.die_id] for d in dies):
            return "TOOLING_CONTENTION"
        return "LINE_CAPACITY"

    def free_operator(self, line_id: str, shift: str, day: date, begin: datetime, finish: datetime,
                      level: int) -> str | None:
        owner = self.window_owner.get((line_id, begin))
        if owner is not None:
            # One operator owns a line for a whole shift window, so a later campaign can only
            # use that window if the operator on it is certified to this product's level.
            certified = self.engine.operators[owner].certified_lines.get(line_id, 0)
            return owner if certified >= level else None
        for operator_id in self.operators_for(line_id, shift, day, level):
            clash = any(begin < end and finish > start
                        for start, end, _ref in self.operator_bookings[operator_id])
            if not clash:
                return operator_id
        return None

    def commit_bookings(self, attempt: dict[str, Any], chunk: Chunk) -> None:
        die_id = attempt["die_id"]
        self.die_bookings[die_id].append((attempt["changeover_start"], attempt["end"], chunk.campaign_id))
        self.die_used_minutes[die_id] += chunk.run_minutes
        for operator_id, begin, finish, _shift in attempt["operator_windows"]:
            key = (chunk.line_id, begin)
            if self.window_owner.get(key) is None:
                self.window_owner[key] = operator_id
                self.operator_bookings[operator_id].append((begin, finish, chunk.line_id))

    def fail(self, chunk: Chunk, constraint: str, detail: str) -> None:
        for order in chunk.orders:
            self.unplaced.append(UnplacedOrder(
                order_id=order.order_id, product_id=order.product_id, line_id=chunk.line_id,
                binding_constraint=constraint, detail=detail, due_utc=order.due_utc,
                flags=[constraint]))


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
    logger.info("Loaded %d orders, %d lines, %d shifts, constraint=%s", len(state.engine.orders),
                len(state.engine.lines), len(state.engine.shifts), state.engine.constraint_line_id)
    yield


app = FastAPI(title=settings.app_name, version=settings.app_version, lifespan=lifespan,
              responses={401: {"model": ErrorEnvelope}, 422: {"model": ErrorEnvelope},
                         429: {"model": ErrorEnvelope}})
install_infra(app)


@app.get("/health", tags=["ops"])
def health() -> dict[str, Any]:
    engine = state.engine
    return {"status": "ok", "version": settings.app_version, "production_orders": len(engine.orders),
            "lines": len(engine.lines), "products": len(engine.products), "shifts": len(engine.shifts),
            "constraint_line_id": engine.constraint_line_id,
            "history_end_date": engine.plant.history_end_date.isoformat(),
            "data_age_days": (utcnow().date() - engine.plant.history_end_date).days,
            "committed_blocks": len(engine.committed_blocks),
            "uptime_seconds": int((utcnow() - state.started_at).total_seconds())}


def build_view(bucket: Bucket, engine: Engine) -> OEEView:
    ppt = bucket.calendar - bucket.planned_downtime
    run = bucket.run
    downtime = ppt - run
    losses = bucket.losses
    availability = (run / ppt) if ppt > 0 else None
    performance = (bucket.net / run) if run > 0 else None
    quality = (bucket.good / bucket.total) if bucket.total > 0 else None
    oee = (availability * performance * quality) if None not in (availability, performance, quality) else None
    benchmarks = engine.plant.world_class_benchmarks
    gap = None
    meets = None
    if oee is not None and availability is not None and performance is not None and quality is not None:
        gap = {"availability": round(availability - benchmarks["availability"], 6),
               "performance": round(performance - benchmarks["performance"], 6),
               "quality": round(quality - benchmarks["quality"], 6),
               "oee": round(oee - benchmarks["oee"], 6)}
        meets = (availability >= benchmarks["availability"] and performance >= benchmarks["performance"]
                 and quality >= benchmarks["quality"] and oee >= benchmarks["oee"])
    dominant = None
    excess = None
    diagnosis = "NO_PRODUCTION"
    top_reason = None
    if ppt > 0:
        excesses = {c: losses[c] / ppt - engine.baselines[c] for c in LOSS_CATEGORIES}
        dominant = max(excesses, key=lambda c: excesses[c])
        excess = excesses[dominant]
        if excess < settings.diagnosis_excess_threshold:
            diagnosis = "BALANCED"
        else:
            diagnosis = DIAGNOSIS_FOR_LOSS[dominant]
            if dominant == "BREAKDOWNS" and losses["BREAKDOWNS"] > 0 and \
                    bucket.starvation / losses["BREAKDOWNS"] >= settings.starvation_share_threshold:
                diagnosis = "STARVED"
    if bucket.by_reason:
        top_reason = max(bucket.by_reason, key=lambda r: bucket.by_reason[r])
    availability_loss = losses["BREAKDOWNS"] + losses["SETUP_AND_ADJUSTMENT"]
    performance_loss = losses["IDLING_AND_MINOR_STOPS"] + losses["REDUCED_SPEED"]
    quality_loss = losses["PROCESS_DEFECTS"] + losses["STARTUP_REJECTS"]
    hidden = bucket.nameplate_units - bucket.good
    return OEEView(
        group_key=bucket.key, line_id=bucket.line_id, line_name=bucket.line_name,
        work_centre_id=bucket.work_centre_id, shift=bucket.shift, shift_date=bucket.shift_date,
        shifts_in_group=bucket.shifts,
        calendar_minutes=round(bucket.calendar, 4), planned_downtime_minutes=round(bucket.planned_downtime, 4),
        planned_production_time_minutes=round(ppt, 4), downtime_minutes=round(downtime, 4),
        run_time_minutes=round(run, 4), net_operating_time_minutes=round(bucket.net, 4),
        valuable_operating_time_minutes=round(bucket.vot, 4), total_count=bucket.total,
        good_count=bucket.good, scrap_count=bucket.scrap,
        weighted_ideal_cycle_time_seconds=round(bucket.net * 60.0 / bucket.total, 6) if bucket.total else None,
        availability=round(availability, 6) if availability is not None else None,
        performance=round(performance, 6) if performance is not None else None,
        quality=round(quality, 6) if quality is not None else None,
        oee=round(oee, 6) if oee is not None else None,
        utilisation=round(ppt / bucket.calendar, 6) if bucket.calendar else 0.0,
        teep=round(bucket.vot / bucket.calendar, 6) if bucket.calendar else 0.0,
        oee_band=_band(oee) if oee is not None else None,
        meets_world_class=meets, world_class_gap=gap,
        losses=LossBreakdown(
            breakdowns_minutes=round(losses["BREAKDOWNS"], 4),
            setup_and_adjustment_minutes=round(losses["SETUP_AND_ADJUSTMENT"], 4),
            idling_and_minor_stops_minutes=round(losses["IDLING_AND_MINOR_STOPS"], 4),
            reduced_speed_minutes=round(losses["REDUCED_SPEED"], 4),
            process_defects_minutes=round(losses["PROCESS_DEFECTS"], 4),
            startup_rejects_minutes=round(losses["STARTUP_REJECTS"], 4),
            availability_loss_minutes=round(availability_loss, 4),
            performance_loss_minutes=round(performance_loss, 4),
            quality_loss_minutes=round(quality_loss, 4),
            total_loss_minutes=round(availability_loss + performance_loss + quality_loss, 4),
            breakdown_minutes_by_reason={k: round(v, 4) for k, v in sorted(bucket.by_reason.items())}),
        loss_cost={c: str(money(bucket.cost[c])) for c in LOSS_CATEGORIES},
        dominant_loss=dominant, dominant_loss_excess=round(excess, 6) if excess is not None else None,
        diagnosis=diagnosis, top_stop_reason=top_reason, is_constraint_line=bucket.constraint,
        planned_units=bucket.planned_units,
        schedule_attainment=round(bucket.good / bucket.planned_units, 6) if bucket.planned_units else None,
        nameplate_units=round(bucket.nameplate_units, 2), hidden_factory_units=round(hidden, 2),
        hidden_factory_pct=round(hidden / bucket.nameplate_units, 6) if bucket.nameplate_units else None)


@app.get("/api/v1/lines/oee", response_model=OEEPage, tags=["oee"])
def lines_oee(
    _: Annotated[str, Depends(require_api_key)],
    line_id: Annotated[list[str] | None, Query(max_length=12)] = None,
    work_centre_id: Annotated[list[str] | None, Query(max_length=12)] = None,
    shift: Annotated[list[Literal["A", "B", "C"]] | None, Query()] = None,
    date_from: Annotated[date | None, Query()] = None,
    date_to: Annotated[date | None, Query()] = None,
    group_by: Annotated[Literal["LINE_DATE_SHIFT", "LINE_SHIFT", "LINE", "WORK_CENTRE", "SHIFT"],
                        Query()] = "LINE_DATE_SHIFT",
    loss_category: Annotated[list[Literal["BREAKDOWNS", "SETUP_AND_ADJUSTMENT", "IDLING_AND_MINOR_STOPS",
                                          "REDUCED_SPEED", "PROCESS_DEFECTS", "STARTUP_REJECTS"]] | None,
                             Query()] = None,
    diagnosis: Annotated[list[Literal["BALANCED", "BREAKDOWN_BOUND", "SETUP_BOUND", "MICRO_STOP_BOUND",
                                      "SPEED_BOUND", "QUALITY_BOUND", "STARTUP_BOUND", "STARVED",
                                      "NO_PRODUCTION"]] | None, Query()] = None,
    oee_band: Annotated[list[Literal["WORLD_CLASS", "TYPICAL", "LOW", "UNACCEPTABLE"]] | None,
                        Query()] = None,
    world_class: Annotated[Literal["AT_OR_ABOVE", "BELOW"] | None, Query()] = None,
    min_oee: Annotated[float | None, Query(ge=0, le=1)] = None,
    max_oee: Annotated[float | None, Query(ge=0, le=1)] = None,
    constraint_only: Annotated[bool, Query()] = False,
    include_unscheduled: Annotated[bool, Query()] = False,
    sort_by: Annotated[Literal["oee", "lost_minutes", "lost_cost", "availability", "performance",
                               "quality", "shift_date", "line"], Query()] = "lost_minutes",
    sort_dir: Annotated[Literal["asc", "desc"], Query()] = "desc",
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=200)] = 50,
) -> OEEPage:
    engine = state.engine
    if line_id:
        unknown = sorted(set(line_id) - set(engine.lines))
        if unknown:
            raise api_error(404, "LINE_NOT_FOUND", "Unknown line ids.", {"unknown": unknown})
    if work_centre_id:
        unknown_wc = sorted(set(work_centre_id) - set(engine.work_centres))
        if unknown_wc:
            raise api_error(404, "WORK_CENTRE_NOT_FOUND", "Unknown work centre ids.", {"unknown": unknown_wc})
    if date_from and date_to and date_from > date_to:
        raise api_error(422, "INVALID_DATE_RANGE", "date_from must not be after date_to.",
                        {"date_from": date_from.isoformat(), "date_to": date_to.isoformat()})
    if min_oee is not None and max_oee is not None and min_oee > max_oee:
        raise api_error(422, "INVALID_OEE_RANGE", "min_oee must not exceed max_oee.")

    lines_filter = set(line_id) if line_id else None
    wc_filter = set(work_centre_id) if work_centre_id else None
    shift_filter = set(shift) if shift else None
    with engine.lock:
        scope = [a for a in engine.shifts.values()
                 if (lines_filter is None or a.line_id in lines_filter)
                 and (wc_filter is None or a.work_centre_id in wc_filter)
                 and (shift_filter is None or a.shift in shift_filter)
                 and (date_from is None or a.shift_date >= date_from)
                 and (date_to is None or a.shift_date <= date_to)]
        if not scope:
            raise api_error(404, "NO_SHIFTS_IN_SCOPE", "No shifts match the filters.",
                            {"lines": sorted(lines_filter) if lines_filter else None})
        buckets: dict[str, Bucket] = {}
        plant_bucket = Bucket("PLANT", None, None, None, None, None)
        for agg in scope:
            line = engine.lines[agg.line_id]
            rate = line.conversion_cost_per_minute
            is_constraint = agg.line_id == engine.constraint_line_id
            if is_constraint:
                rate = rate + engine.throughput_rate[agg.line_id]
            if group_by == "LINE_DATE_SHIFT":
                key = f"{agg.line_id}|{agg.shift_date.isoformat()}|{agg.shift}"
                seed = (agg.line_id, line.name, agg.work_centre_id, agg.shift, agg.shift_date)
            elif group_by == "LINE_SHIFT":
                key = f"{agg.line_id}|{agg.shift}"
                seed = (agg.line_id, line.name, agg.work_centre_id, agg.shift, None)
            elif group_by == "LINE":
                key = agg.line_id
                seed = (agg.line_id, line.name, agg.work_centre_id, None, None)
            elif group_by == "WORK_CENTRE":
                key = agg.work_centre_id
                seed = (None, None, agg.work_centre_id, None, None)
            else:
                key = agg.shift
                seed = (None, None, None, agg.shift, None)
            bucket = buckets.get(key)
            if bucket is None:
                bucket = Bucket(key, *seed)
                buckets[key] = bucket
            bucket.add(agg, line, rate, is_constraint)
            plant_bucket.add(agg, line, rate, is_constraint)

    rows = [build_view(b, engine) for b in buckets.values()]
    summary_rows = list(rows)
    if not include_unscheduled:
        rows = [r for r in rows if r.planned_production_time_minutes > 0]
    if loss_category:
        wanted = set(loss_category)
        rows = [r for r in rows if r.dominant_loss in wanted]
    if diagnosis:
        rows = [r for r in rows if r.diagnosis in set(diagnosis)]
    if oee_band:
        rows = [r for r in rows if r.oee_band in set(oee_band)]
    if world_class == "AT_OR_ABOVE":
        rows = [r for r in rows if r.meets_world_class is True]
    elif world_class == "BELOW":
        rows = [r for r in rows if r.meets_world_class is False]
    if min_oee is not None:
        rows = [r for r in rows if r.oee is not None and r.oee >= min_oee]
    if max_oee is not None:
        rows = [r for r in rows if r.oee is not None and r.oee <= max_oee]
    if constraint_only:
        rows = [r for r in rows if r.is_constraint_line]

    keys = {
        "oee": lambda r: (r.oee if r.oee is not None else -1.0),
        "lost_minutes": lambda r: r.losses.total_loss_minutes,
        "lost_cost": lambda r: float(sum(Decimal(v) for v in r.loss_cost.values())),
        "availability": lambda r: (r.availability if r.availability is not None else -1.0),
        "performance": lambda r: (r.performance if r.performance is not None else -1.0),
        "quality": lambda r: (r.quality if r.quality is not None else -1.0),
        "shift_date": lambda r: (r.shift_date.toordinal() if r.shift_date else 0),
        "line": lambda r: 0.0,
    }
    rows.sort(key=lambda r: r.group_key)
    if sort_by != "line":
        rows.sort(key=keys[sort_by], reverse=(sort_dir == "desc"))
    elif sort_dir == "desc":
        rows.reverse()
    window, meta = paginate(rows, page, page_size)

    plant_view = build_view(plant_bucket, engine)
    ranked_minutes = sorted(((c, getattr(plant_view.losses, _loss_field(c))) for c in LOSS_CATEGORIES),
                            key=lambda item: -item[1])
    ranked_cost = sorted(((c, Decimal(plant_view.loss_cost[c])) for c in LOSS_CATEGORIES),
                         key=lambda item: -item[1])
    constraint = engine.constraint_line_id
    constraint_bucket = Bucket("CONSTRAINT", constraint, engine.lines[constraint].name,
                               engine.lines[constraint].work_centre_id, None, None)
    for agg in scope:
        if agg.line_id == constraint:
            constraint_bucket.add(agg, engine.lines[constraint],
                                  engine.lines[constraint].conversion_cost_per_minute
                                  + engine.throughput_rate[constraint], True)
    constraint_view = build_view(constraint_bucket, engine)
    throughput_loss = money(engine.throughput_rate[constraint]
                            * Decimal(str(round(constraint_view.losses.total_loss_minutes, 6))))
    summary = {
        "plant": {"availability": plant_view.availability, "performance": plant_view.performance,
                  "quality": plant_view.quality, "oee": plant_view.oee, "teep": plant_view.teep,
                  "utilisation": plant_view.utilisation, "oee_band": plant_view.oee_band,
                  "calendar_minutes": plant_view.calendar_minutes,
                  "planned_production_time_minutes": plant_view.planned_production_time_minutes,
                  "run_time_minutes": plant_view.run_time_minutes,
                  "valuable_operating_time_minutes": plant_view.valuable_operating_time_minutes,
                  "good_count": plant_view.good_count, "total_count": plant_view.total_count},
        "losses_ranked_by_minutes": [{"category": c, "minutes": m,
                                      "pct_of_planned_production_time":
                                          round(m / plant_view.planned_production_time_minutes, 6)
                                          if plant_view.planned_production_time_minutes else None}
                                     for c, m in ranked_minutes],
        "losses_ranked_by_cost": [{"category": c, "cost": str(money(v))} for c, v in ranked_cost],
        "constraint_resource": {
            "line_id": constraint, "line_name": engine.lines[constraint].name,
            "work_centre_id": engine.lines[constraint].work_centre_id,
            "loading": engine.loading[constraint],
            "throughput_margin_per_minute": str(money(engine.throughput_rate[constraint])),
            "lost_minutes_in_scope": constraint_view.losses.total_loss_minutes,
            "throughput_loss_cost": str(throughput_loss),
            "note": "Only the constraint's lost minutes cost the plant throughput (theory of constraints)."},
        "line_loading": engine.loading,
        "schedule_attainment": plant_view.schedule_attainment,
        "world_class_benchmarks": engine.plant.world_class_benchmarks,
        "world_class_gap": plant_view.world_class_gap,
        "hidden_factory": {"nameplate_units": plant_view.nameplate_units,
                           "good_units": plant_view.good_count,
                           "gap_units": plant_view.hidden_factory_units,
                           "gap_pct": plant_view.hidden_factory_pct},
        "loss_baselines": {c: round(engine.baselines[c], 6) for c in LOSS_CATEGORIES},
        "bands": {band: sum(1 for r in summary_rows if r.oee_band == band)
                  for band in ("WORLD_CLASS", "TYPICAL", "LOW", "UNACCEPTABLE")},
        "diagnosis_counts": _counts(summary_rows),
        "shifts_in_scope": len(scope),
        "rows_before_filters": len(summary_rows),
        "rows_after_filters": len(rows),
        "committed_blocks": len(engine.committed_blocks),
        "committed_minutes_by_line": _committed_minutes(engine),
    }
    return OEEPage(as_of=utcnow(), history_start_date=engine.plant.history_start_date,
                   history_end_date=engine.plant.history_end_date, group_by=group_by,
                   data=window, pagination=meta, summary=summary)


def _loss_field(category: str) -> str:
    return {"BREAKDOWNS": "breakdowns_minutes",
            "SETUP_AND_ADJUSTMENT": "setup_and_adjustment_minutes",
            "IDLING_AND_MINOR_STOPS": "idling_and_minor_stops_minutes",
            "REDUCED_SPEED": "reduced_speed_minutes",
            "PROCESS_DEFECTS": "process_defects_minutes",
            "STARTUP_REJECTS": "startup_rejects_minutes"}[category]


def _counts(rows: list[OEEView]) -> dict[str, int]:
    out: dict[str, int] = {}
    for row in rows:
        out[row.diagnosis] = out.get(row.diagnosis, 0) + 1
    return dict(sorted(out.items()))


def _committed_minutes(engine: Engine) -> dict[str, float]:
    out: dict[str, float] = {}
    for block in engine.committed_blocks:
        out[block["line_id"]] = round(out.get(block["line_id"], 0.0) + block["run_minutes"], 4)
    return dict(sorted(out.items()))


def predict_block(engine: Engine, chunk: Chunk) -> dict[str, float]:
    factors = engine.factors(chunk.line_id, chunk.product.product_id)
    setup = chunk.changeover.minutes if chunk.changeover else 0
    expected_breakdown = chunk.run_minutes * factors["breakdown_share"]
    denominator = chunk.run_minutes + setup + expected_breakdown
    availability = (chunk.run_minutes / denominator) if denominator > 0 else 0.0
    performance = max(0.0, min(1.0, factors["performance"]))
    quality = max(0.0, min(1.0, factors["quality"]))
    return {"availability": round(availability, 6), "performance": round(performance, 6),
            "quality": round(quality, 6), "oee": round(availability * performance * quality, 6),
            "minor_share": round(factors["minor_share"], 6)}


def order_flags(engine: Engine, chunk: Chunk, order: ProductionOrder, lateness: float,
                single_die_families: set[str], terminal_washdown: bool) -> list[str]:
    flags: list[str] = []
    product = chunk.product
    cell = chunk.changeover
    if cell is not None:
        washdown_minutes = engine.plant.allergen_washdown_minutes if cell.washdown else 0
        if cell.minutes - washdown_minutes >= settings.setup_intensive_minutes:
            flags.append("SETUP_INTENSIVE")
        if cell.washdown:
            flags.append("ALLERGEN_WASHDOWN")
        if cell.colour_reset:
            flags.append("COLOUR_FULL_CLEAN")
    if product.allergen is not None and terminal_washdown and "ALLERGEN_WASHDOWN" not in flags:
        flags.append("ALLERGEN_WASHDOWN")
    if product.tooling_family in single_die_families:
        flags.append("TOOLING_CONTENTION")
    elif "TOOLING_UNAVAILABLE" in chunk.wait_reasons:
        flags.append("TOOLING_CONTENTION")
    if "MATERIAL_AVAILABILITY" in chunk.wait_reasons and chunk.start is not None:
        grade_from = engine.materials[product.material_grade].available_from_utc
        if chunk.start >= grade_from and (grade_from > order.earliest_start_utc):
            flags.append("MATERIAL_WAIT")
        else:
            flags.append("RELEASE_WAIT")
    if "OPERATOR_SKILL_COVER" in chunk.wait_reasons:
        flags.append("OPERATOR_SKILL_GAP")
    if lateness > 0:
        flags.append("LATE")
    predicted = chunk.predicted
    if predicted.get("performance", 1.0) < settings.speed_risk_threshold:
        flags.append("SPEED_LOSS_RISK")
    if predicted.get("quality", 1.0) < settings.quality_risk_threshold:
        flags.append("QUALITY_RISK")
    if predicted.get("minor_share", 0.0) >= settings.micro_stop_share_threshold:
        flags.append("MICRO_STOP_RISK")
    if chunk.line_id == engine.constraint_line_id and chunk.idle_before >= settings.bottleneck_idle_minutes:
        flags.append("BOTTLENECK_IDLE")
    return flags


@app.post("/api/v1/schedule/sequence", response_model=SequenceResponse, tags=["scheduling"])
def schedule_sequence(req: SequenceRequest, actor: Annotated[str, Depends(require_api_key)]) -> SequenceResponse:
    key = str(req.request_id)
    fingerprint = hashlib.sha256(req.model_dump_json(exclude={"request_id"}).encode()).hexdigest()
    cached = state.idempotency.get(key)
    if cached is not None:
        if state.payloads.get(key) != fingerprint:
            raise api_error(409, "IDEMPOTENCY_KEY_REUSED",
                            "This request_id was used with a different payload.", {"request_id": key})
        return cached.model_copy(update={"idempotent_replay": True})

    engine = state.engine
    with engine.lock:
        scheduler = Scheduler(engine, req)
        assigned = scheduler.select_orders()
        families: dict[str, int] = defaultdict(int)
        for die in engine.dies.values():
            families[die.tooling_family] += 1
        single_die = {family for family, count in families.items() if count == 1}

        line_order = sorted(assigned, key=lambda lid: -engine.loading[lid]["loading_ratio"])
        line_plans: list[LinePlan] = []
        scheduled: list[ScheduledOrder] = []
        bookings: list[ResourceBooking] = []
        for line_id in line_order:
            chunks = scheduler.build_chunks(line_id, assigned[line_id])
            if not chunks:
                continue
            current = engine.last_product.get(line_id)
            nn = scheduler.nearest_neighbour(chunks, current)
            nn_setup, _cost = scheduler.objective(nn, current)
            improved = scheduler.improve(nn, current)
            placed = scheduler.place(line_id, improved, current)
            for position, chunk in enumerate(placed, start=1):
                chunk.predicted = predict_block(engine, chunk)
            campaigns: list[CampaignView] = []
            washdowns = 0
            resets = 0
            setup_total = 0.0
            run_total = 0.0
            idle_total = 0.0
            for position, chunk in enumerate(placed, start=1):
                cell = chunk.changeover or ChangeoverCell(minutes=0, reasons=[], washdown=False,
                                                          colour_reset=False)
                setup_total += cell.minutes
                run_total += chunk.run_minutes
                idle_total += chunk.idle_before
                washdowns += 1 if cell.washdown else 0
                resets += 1 if cell.colour_reset else 0
                campaigns.append(CampaignView(
                    campaign_id=chunk.campaign_id, line_id=line_id, position=position,
                    product_id=chunk.product.product_id, colour_darkness=chunk.product.colour_darkness,
                    allergen=chunk.product.allergen, from_product=chunk.from_product,
                    changeover_minutes=round(float(cell.minutes), 4), changeover_reasons=cell.reasons,
                    requires_washdown=cell.washdown, colour_reset=cell.colour_reset,
                    start_utc=chunk.start, end_utc=chunk.end, run_minutes=round(chunk.run_minutes, 4),
                    units=chunk.total_units, order_ids=[o.order_id for o in chunk.orders],
                    die_id=chunk.die_id or "", predicted_oee=chunk.predicted["oee"]))
                bookings.append(ResourceBooking(resource_id=line_id, resource_type="LINE", line_id=line_id,
                                                start_utc=chunk.changeover_start or chunk.start,
                                                end_utc=chunk.end, reference=chunk.campaign_id))
                bookings.append(ResourceBooking(resource_id=chunk.die_id or "", resource_type="DIE",
                                                line_id=line_id,
                                                start_utc=chunk.changeover_start or chunk.start,
                                                end_utc=chunk.end, reference=chunk.campaign_id))
                # Split the campaign across its orders in due-date order.
                cursor = chunk.start
                span = (chunk.end - chunk.start).total_seconds()
                for index, order in enumerate(chunk.orders):
                    share = order.quantity_units / chunk.total_units if chunk.total_units else 1.0
                    seconds = span * share if index < len(chunk.orders) - 1 else \
                        (chunk.end - cursor).total_seconds()
                    order_end = cursor + timedelta(seconds=seconds)
                    if index == len(chunk.orders) - 1:
                        order_end = chunk.end
                    lateness = max(0.0, (order_end - order.due_utc).total_seconds() / 3600.0)
                    days_late = math.ceil(lateness / 24.0) if lateness > 0 else 0
                    penalty = min(order.penalty_per_day_late * days_late, order.penalty_cap)
                    terminal = position == len(placed) and chunk.product.allergen is not None
                    flags = order_flags(engine, chunk, order, lateness, single_die, terminal)
                    scheduled.append(ScheduledOrder(
                        order_id=order.order_id, product_id=order.product_id,
                        product_name=order.product_name, line_id=line_id,
                        work_centre_id=engine.lines[line_id].work_centre_id,
                        campaign_id=chunk.campaign_id, sequence_position=position,
                        changeover_from_product=chunk.from_product if index == 0 else None,
                        changeover_minutes=round(float(cell.minutes), 4) if index == 0 else 0.0,
                        changeover_reasons=cell.reasons if index == 0 else ["CAMPAIGN_CONTINUATION"],
                        requires_washdown=cell.washdown if index == 0 else False,
                        colour_reset=cell.colour_reset if index == 0 else False,
                        changeover_start_utc=chunk.changeover_start if index == 0 else None,
                        start_utc=cursor, end_utc=order_end,
                        run_minutes=round(order.quantity_units
                                          * chunk.product.ideal_cycle_time_seconds_by_line[line_id] / 60.0, 4),
                        elapsed_hours=round((chunk.end - chunk.start).total_seconds() / 3600.0, 4),
                        units=order.quantity_units,
                        min_campaign_fill_units=chunk.fill_units if index == 0 else 0,
                        die_id=chunk.die_id or "",
                        operator_ids=sorted({w[0] for w in chunk.operator_windows}),
                        idle_before_minutes=round(chunk.idle_before, 4) if index == 0 else 0.0,
                        wait_reasons=chunk.wait_reasons if index == 0 else [],
                        predicted_availability=chunk.predicted["availability"],
                        predicted_performance=chunk.predicted["performance"],
                        predicted_quality=chunk.predicted["quality"],
                        predicted_oee=chunk.predicted["oee"],
                        predicted_good_units=int(order.quantity_units * chunk.predicted["quality"]),
                        due_utc=order.due_utc, lateness_hours=round(lateness, 4), days_late=days_late,
                        penalty=money(penalty), flags=flags))
                    cursor = order_end
            terminal_washdown = float(engine.plant.allergen_washdown_minutes) \
                if placed and placed[-1].product.allergen is not None else 0.0
            available = sum((w[1] - w[0]).total_seconds() / 60.0
                            for w in engine.windows(line_id, scheduler.start, scheduler.end))
            improved_setup, _ = scheduler.objective(improved, current)
            line_plans.append(LinePlan(
                line_id=line_id, line_name=engine.lines[line_id].name,
                work_centre_id=engine.lines[line_id].work_centre_id,
                is_constraint=line_id == engine.constraint_line_id, campaigns=campaigns,
                terminal_washdown_minutes=terminal_washdown,
                changeover_minutes_nearest_neighbour=round(nn_setup, 4),
                changeover_minutes_sequenced=round(improved_setup, 4),
                changeover_minutes_saved=round(nn_setup - improved_setup, 4),
                improvement_pct=round((nn_setup - improved_setup) / nn_setup, 6) if nn_setup else 0.0,
                total_run_minutes=round(run_total, 4), idle_minutes=round(idle_total, 4),
                available_minutes=round(available, 4),
                utilisation=round((setup_total + run_total) / available, 6) if available else 0.0,
                colour_resets=resets, washdowns=washdowns))
        for operator_id, intervals in scheduler.operator_bookings.items():
            for start, end, line_ref in intervals:
                bookings.append(ResourceBooking(resource_id=operator_id, resource_type="OPERATOR",
                                                line_id=line_ref, start_utc=start, end_utc=end,
                                                reference=operator_id))
        line_plans.sort(key=lambda p: p.line_id)
        scheduled.sort(key=lambda s: (s.line_id, s.start_utc, s.order_id))
        unplaced = sorted(scheduler.unplaced, key=lambda u: (u.binding_constraint, u.order_id))

        committed = False
        if req.mode == "COMMIT":
            existing_line = [(b["line_id"], b["start_utc"], b["end_utc"]) for b in engine.committed_blocks]
            clashes = []
            for booking in bookings:
                if booking.resource_type != "LINE":
                    continue
                for line_ref, start, end in existing_line:
                    if booking.resource_id == line_ref and booking.start_utc < end and booking.end_utc > start:
                        clashes.append(booking.reference)
            if clashes:
                raise api_error(409, "SCHEDULE_ALREADY_COMMITTED",
                                "The horizon overlaps a committed sequence on at least one line.",
                                {"campaigns": sorted(set(clashes))[:20]})
            for item in scheduled:
                engine.committed_blocks.append({
                    "order_id": item.order_id, "line_id": item.line_id, "die_id": item.die_id,
                    "campaign_id": item.campaign_id, "run_minutes": item.run_minutes,
                    "start_utc": item.changeover_start_utc or item.start_utc, "end_utc": item.end_utc,
                    "request_id": key})
            for booking in bookings:
                engine.committed_bookings.append(booking.model_dump(mode="json"))
            committed = True

    total_penalty = money(sum((s.penalty for s in scheduled), Decimal("0")))
    late = [s for s in scheduled if s.lateness_hours > 0]
    metrics = {
        "orders_in_scope": len(scheduled) + len(unplaced),
        "orders_scheduled": len(scheduled),
        "orders_unplaced": len(unplaced),
        "campaigns": sum(len(p.campaigns) for p in line_plans),
        "total_changeover_minutes": round(sum(p.changeover_minutes_sequenced for p in line_plans), 4),
        "nearest_neighbour_changeover_minutes": round(
            sum(p.changeover_minutes_nearest_neighbour for p in line_plans), 4),
        "changeover_minutes_saved": round(sum(p.changeover_minutes_saved for p in line_plans), 4),
        "total_run_minutes": round(sum(p.total_run_minutes for p in line_plans), 4),
        "idle_minutes": round(sum(p.idle_minutes for p in line_plans), 4),
        "washdowns": sum(p.washdowns for p in line_plans),
        "colour_resets": sum(p.colour_resets for p in line_plans),
        "orders_late": len(late),
        "total_lateness_hours": round(sum(s.lateness_hours for s in late), 4),
        "total_penalty": str(total_penalty),
        "unplaced_by_constraint": _constraint_counts(unplaced),
        "mean_predicted_oee": round(statistics.fmean([s.predicted_oee for s in scheduled]), 6)
        if scheduled else None,
    }
    response = SequenceResponse(
        request_id=req.request_id, idempotent_replay=False, mode=req.mode, committed=committed,
        horizon_start_utc=scheduler.start, horizon_end_utc=scheduler.end,
        constraint_line_id=engine.constraint_line_id, lines=line_plans, scheduled=scheduled,
        unplaced=unplaced, bookings=sorted(bookings, key=lambda b: (b.resource_type, b.resource_id,
                                                                    b.start_utc)),
        metrics=metrics)
    state.idempotency.put(key, response)
    state.payloads[key] = fingerprint
    logger.info("sequence %s mode=%s scheduled=%d unplaced=%d setup=%s late=%d actor=%s", key, req.mode,
                len(scheduled), len(unplaced), metrics["total_changeover_minutes"], len(late), actor)
    return response


def _constraint_counts(rows: list[UnplacedOrder]) -> dict[str, int]:
    out: dict[str, int] = {}
    for row in rows:
        out[row.binding_constraint] = out.get(row.binding_constraint, 0) + 1
    return dict(sorted(out.items()))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000)
