"""
app.py -- Bus Arrival Prediction & Headway Control
==================================================

FastAPI + Pydantic v2 real-time control engine for a frequent-service bus
network. It consumes an AVL snapshot (one record per in-service vehicle-trip,
with the trip's most recent stop-arrival events), predicts downstream arrivals
with a confidence interval, scores route health, and recommends the control
actions a dispatcher can actually take.

* **Arrival prediction.** Downstream running time per stop-to-stop segment
  comes from the agency's historical distribution for the *local* time-of-day
  band (`median_s`, `p85_s`, `n_obs`). Current conditions are folded in with a
  scalar Kalman filter on a route running-time multiplier ``m``: the state is a
  random walk (process variance ``Q``), each observed segment contributes a
  measurement ``z = observed / historical median`` whose noise ``R`` is taken
  from that segment's own dispersion ``sigma = (p85 - median) / Phi^-1(0.85)``,
  and the gain ``K = P / (P + R)`` weights recent evidence against history.
  The in-motion remainder of the current segment blends elapsed time with the
  AVL position projected onto the segment.

* **Dwell time.** The TCQSM / TCRP Report 165 dwell model
  ``t_d = t_oc + (p_b * t_b * f_crowd + p_a * t_a) / channels``, with
  boardings ``p_b = beta * activity_index * headway_minutes`` (riders arrive
  uniformly, so a late bus collects the gap it opened) and alightings
  ``p_a = p_alight * activity_index * load``. ``beta`` and ``p_alight`` are not
  hard-coded: they are fitted at boot by least squares against the observed
  dwell times in the AVL feed, so the model is calibrated to the day in hand.

* **Headway control.** Forward and backward headways are measured at the
  follower's next timepoint (or the leader's position, whichever is further
  along), giving the headway ratio, the headway coefficient of variation per
  route-direction, and the excess waiting time
  ``EWT = E[h^2] / (2 E[h]) - E[h] / 2 = (E[h] / 2) * CV^2`` that is the
  passenger cost of bunching. Holding uses the two-way-looking rule
  ``hold = (h_backward - h_forward) / 2``, which equalises the two headways
  and is the standard equal-headway control law. On-time performance uses the
  agency definition: a timepoint arrival is on time from one minute early to
  five minutes late.

* **Control actions.** Holding, stop-skipping (expressing), short-turning,
  inserting a standby bus from a garage, and speed/dwell advice. Every
  recommendation is checked against operator recovery (break) time, the
  contractual layover minimum, passenger-left-behind limits, ADA
  wheelchair-boarding stops (49 CFR 37.167) and a transfer-wait guarantee, so
  no action that strands riders is ever proposed.

Endpoints
---------
GET  /api/v1/routes/arrivals   Predicted arrivals, headway adherence and route health.
POST /api/v1/service/control   Recommend (and optionally commit) headway control actions.
GET  /health                   Liveness and readiness.
"""

from zoneinfo import ZoneInfo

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
from enum import Enum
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
DEV_API_KEY = "dev-transit-key-change-me"
CENT = Decimal("0.01")


class ServiceSettings(BaseSettings):
    """Common runtime settings. Every field can be overridden with ``TRANSIT_<FIELD_NAME>``."""

    model_config = SettingsConfigDict(env_prefix="TRANSIT_", env_file=".env", extra="ignore")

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
        logging.getLogger("security").warning("Default development API key is active -- set TRANSIT_API_KEYS.")


class Settings(ServiceSettings):
    app_name: str = "Bus Arrival Prediction & Headway Control"
    dataset_path: Path = BASE_DIR / "bus_network.json"
    # --- prediction ---
    run_factor_initial_variance: float = Field(default=0.04, gt=0, le=1)
    run_factor_process_variance: float = Field(default=0.01, gt=0, le=1)
    run_factor_min: float = Field(default=0.40, gt=0, lt=1)
    run_factor_max: float = Field(default=2.50, gt=1, le=6)
    prediction_confidence: float = Field(default=0.90, gt=0.5, lt=1)
    prediction_horizon_minutes: int = Field(default=45, ge=5, le=180)
    # --- dwell (TCQSM / TCRP 165) ---
    door_open_close_seconds: float = Field(default=5.0, ge=0, le=20)
    boarding_seconds_per_passenger: float = Field(default=3.0, gt=0, le=10)
    alighting_seconds_per_passenger: float = Field(default=1.8, gt=0, le=10)
    door_channels: int = Field(default=1, ge=1, le=4)
    dwell_door_model: Literal["SEQUENTIAL", "PARALLEL"] = "SEQUENTIAL"
    crowding_load_factor: float = Field(default=0.85, gt=0, le=2)
    crowding_boarding_penalty: float = Field(default=1.25, ge=1, le=2)
    lift_deployment_seconds: float = Field(default=60.0, ge=0, le=300)
    max_boarding_accumulation_minutes: float = Field(default=30.0, gt=0, le=120)
    default_boardings_per_activity_minute: float = Field(default=0.25, gt=0, le=5)
    default_alighting_fraction: float = Field(default=0.05, gt=0, le=0.5)
    min_calibration_samples: int = Field(default=60, ge=10)
    calibration_iterations: int = Field(default=5, ge=1, le=20)
    dwell_relative_sigma: float = Field(default=0.30, ge=0, le=2)
    max_residual_dwell_seconds: float = Field(default=600.0, gt=0, le=3600)
    # --- headway / schedule standards ---
    bunching_headway_ratio: float = Field(default=0.25, gt=0, lt=1)
    gapping_headway_ratio: float = Field(default=1.75, gt=1, le=5)
    on_time_early_seconds: int = Field(default=60, ge=0, le=300)
    on_time_late_seconds: int = Field(default=300, ge=60, le=1800)
    enforce_timepoint_departure_floor: bool = False
    # --- control rules ---
    max_hold_seconds: int = Field(default=180, ge=0, le=900)
    min_layover_seconds: int = Field(default=180, ge=0, le=1800)
    layover_recovery_fraction: float = Field(default=0.12, ge=0, le=0.5)
    operator_break_seconds: int = Field(default=600, ge=0, le=3600)
    hold_max_load_factor: float = Field(default=1.00, gt=0, le=2)
    short_turn_max_load_factor: float = Field(default=0.45, gt=0, le=2)
    express_max_activity_index: float = Field(default=1.00, gt=0, le=5)
    express_max_expected_alightings: float = Field(default=1.00, gt=0, le=20)
    express_stop_penalty_seconds: float = Field(default=12.0, ge=0, le=60)
    max_skip_stops: int = Field(default=4, ge=1, le=12)
    max_consecutive_skips: int = Field(default=2, ge=1, le=6)
    express_window_stops: int = Field(default=10, ge=2, le=40)
    max_transfer_wait_seconds: int = Field(default=600, ge=60, le=3600)
    standby_gap_ratio: float = Field(default=2.50, gt=1, le=8)
    max_deadhead_minutes: float = Field(default=20.0, gt=0, le=120)
    late_recovery_threshold_seconds: int = Field(default=480, ge=60, le=3600)
    max_dwell_adjust_seconds: float = Field(default=10.0, gt=0, le=60)
    intervention_severity: float = Field(default=50.0, ge=0, le=100)
    max_control_vehicles: int = Field(default=200, ge=1, le=2000)


settings = Settings()
logger = configure_logging("transit")
NORMAL = statistics.NormalDist()
P85_Z = NORMAL.inv_cdf(0.85)            # 1.0364: scales (p85 - median) to a standard deviation
CI_Z = NORMAL.inv_cdf(0.5 + settings.prediction_confidence / 2)
# TCQSM 3rd ed. Exhibit 5-9: passenger-load level of service for buses (load factor = pax / seats).
CROWDING_LOS = ((0.50, "A"), (0.75, "B"), (1.00, "C"), (1.25, "D"), (1.50, "E"))


def clamp(value: float, low: float, high: float) -> float:
    return low if value < low else (high if value > high else value)


# =========================================================================== #
# Dataset models (validated at boot; synthetic_* fields are never read)       #
# =========================================================================== #
class TimeBand(StrictModel):
    band: str
    start_local: str = Field(pattern=r"^\d{2}:\d{2}$")
    end_local: str = Field(pattern=r"^\d{2}:\d{2}$")


class Network(StrictModel):
    agency_name: str
    city: str
    timezone: str
    snapshot_utc: datetime
    vehicle_capacity: int = Field(gt=0, le=400)
    time_bands: list[TimeBand] = Field(min_length=1)

    @field_validator("snapshot_utc")
    @classmethod
    def _aware(cls, value: datetime) -> datetime:
        return require_aware(value, "snapshot_utc")


class Stop(StrictModel):
    stop_sequence: int = Field(ge=0)
    stop_id: str = Field(pattern=r"^S\d{2}-[01]-\d{2}$")
    name: str
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    distance_m: float = Field(ge=0)
    timepoint: bool
    turnback_allowed: bool
    activity_index: float = Field(gt=0, le=20)


class Segment(StrictModel):
    from_sequence: int = Field(ge=0)
    distance_m: float = Field(gt=0)
    median_s: dict[str, float]
    p85_s: dict[str, float]
    n_obs: int = Field(ge=1)


class PatternRow(StrictModel):
    direction_id: int = Field(ge=0, le=1)
    headsign: str
    stops: list[Stop] = Field(min_length=2)
    segments: list[Segment] = Field(min_length=1)


class Route(StrictModel):
    route_id: str = Field(pattern=r"^R\d{1,3}$")
    short_name: str
    long_name: str
    color: str
    frequent: bool
    patterns: list[PatternRow] = Field(min_length=1)


class Trip(StrictModel):
    trip_id: str = Field(pattern=r"^TRP-\d{3}-\d{5}$")
    route_id: str
    direction_id: int = Field(ge=0, le=1)
    service_date: date
    block_id: str
    scheduled_departure_utc: datetime
    scheduled_headway_s: int = Field(gt=0, le=7200)
    stop_offsets_s: list[int] = Field(min_length=2)

    @field_validator("scheduled_departure_utc")
    @classmethod
    def _aware(cls, value: datetime) -> datetime:
        return require_aware(value, "scheduled_departure_utc")


class SpareVehicle(StrictModel):
    vehicle_id: str = Field(pattern=r"^SPARE-\d{2}$")
    garage_id: str
    garage_name: str
    available: bool
    deadhead_minutes: dict[str, float]


class StopEvent(StrictModel):
    stop_sequence: int = Field(ge=0)
    arrival_utc: datetime
    departure_utc: datetime | None = None

    @field_validator("arrival_utc", "departure_utc")
    @classmethod
    def _aware(cls, value: datetime | None) -> datetime | None:
        return require_aware(value, "stop event timestamp")


class VehicleState(StrictModel):
    vehicle_id: str = Field(pattern=r"^BUS-\d{4}$")
    trip_id: str
    route_id: str
    direction_id: int = Field(ge=0, le=1)
    avl_timestamp_utc: datetime
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    load_pct: float = Field(ge=0, le=300)
    last_stop_sequence: int = Field(ge=0)
    last_stop_id: str
    at_stop: bool
    recent_stop_events: list[StopEvent] = Field(min_length=1)
    # Dataset-only ground truth. Declared so the row validates; never read by the engine.
    synthetic_actual_arrivals: list[dict[str, Any]] = Field(default_factory=list)
    synthetic_headway_s: float | None = None
    synthetic_headway_status: str = "NONE"
    synthetic_incident: str = "NONE"

    @field_validator("avl_timestamp_utc")
    @classmethod
    def _aware(cls, value: datetime) -> datetime:
        return require_aware(value, "avl_timestamp_utc")


# =========================================================================== #
# Output models                                                               #
# =========================================================================== #
class HeadwayStatus(str, Enum):
    BUNCHED = "BUNCHED"
    GAPPED = "GAPPED"
    NORMAL = "NORMAL"
    NO_LEADER = "NO_LEADER"


class ScheduleStatus(str, Enum):
    EARLY = "EARLY"
    ON_TIME = "ON_TIME"
    LATE = "LATE"


class ActionKind(str, Enum):
    HOLD = "HOLD"
    EXPRESS = "EXPRESS"
    SHORT_TURN = "SHORT_TURN"
    INSERT_STANDBY = "INSERT_STANDBY"
    SPEED_DWELL_ADVICE = "SPEED_DWELL_ADVICE"
    NO_ACTION = "NO_ACTION"


class StopPrediction(BaseModel):
    stop_sequence: int
    stop_id: str
    stop_name: str
    timepoint: bool
    scheduled_arrival_utc: datetime
    predicted_arrival_utc: datetime
    arrival_ci_lower_utc: datetime
    arrival_ci_upper_utc: datetime
    prediction_sigma_seconds: float
    predicted_schedule_deviation_seconds: int
    predicted_dwell_seconds: float
    predicted_load_pct: float
    minutes_away: float
    skipped: bool


class HeadwayView(BaseModel):
    scheduled_headway_seconds: int
    leader_vehicle_id: str | None
    follower_vehicle_id: str | None
    reference_stop_sequence: int | None
    reference_stop_id: str | None
    forward_headway_seconds: float | None
    backward_headway_seconds: float | None
    headway_ratio: float | None
    headway_status: HeadwayStatus
    position_in_pattern: int
    pattern_vehicles: int
    pattern_headway_cv: float | None
    pattern_excess_wait_seconds: float | None


class ActiveControl(BaseModel):
    action_id: str
    kind: ActionKind
    applied_at_utc: datetime
    control_stop_sequence: int | None
    hold_seconds: float
    skip_stop_ids: list[str]
    standby_vehicle_id: str | None
    actor: str


class ArrivalView(BaseModel):
    vehicle_id: str
    trip_id: str
    block_id: str
    route_id: str
    route_short_name: str
    route_long_name: str
    direction_id: int
    headsign: str
    control_policy: Literal["HEADWAY", "SCHEDULE"]
    avl_timestamp_utc: datetime
    data_age_seconds: int
    lat: float
    lon: float
    last_stop_sequence: int
    last_stop_id: str
    last_stop_name: str
    at_stop: bool
    next_stop_sequence: int | None
    next_stop_id: str | None
    predicted_current_departure_utc: datetime | None
    dwell_overrun_seconds: float
    schedule_deviation_seconds: int
    schedule_status: ScheduleStatus
    timepoints_observed: int
    timepoints_on_time: int
    run_time_factor: float
    run_time_factor_sigma: float
    load_pct: float
    load_factor: float
    crowding_los: str
    standees: int
    headway: HeadwayView
    predicted_terminal_arrival_utc: datetime | None
    scheduled_layover_seconds: float
    projected_layover_seconds: float | None
    required_layover_seconds: float
    severity_score: float
    needs_intervention: bool
    intervention_reasons: list[str]
    recommended_action: ActionKind
    active_control: ActiveControl | None
    predictions: list[StopPrediction]


class ArrivalPage(BaseModel):
    as_of: datetime
    data_age_seconds: int
    data: list[ArrivalView]
    pagination: PageMeta
    summary: dict[str, Any]


class ControlRequest(StrictModel):
    request_id: uuid.UUID
    mode: Literal["DRY_RUN", "COMMIT"] = "DRY_RUN"
    route_id: str | None = Field(default=None, pattern=r"^R\d{1,3}$")
    direction_id: int | None = Field(default=None, ge=0, le=1)
    vehicle_ids: list[str] | None = Field(default=None, max_length=500)
    allowed_actions: list[ActionKind] | None = Field(default=None, max_length=6)
    max_hold_seconds: int | None = Field(default=None, ge=0, le=900)
    min_layover_seconds: int | None = Field(default=None, ge=0, le=1800)
    max_transfer_wait_seconds: int | None = Field(default=None, ge=60, le=3600)
    wheelchair_boarding_stop_ids: list[str] = Field(default_factory=list, max_length=500)
    passengers_waiting_stop_ids: list[str] = Field(default_factory=list, max_length=500)
    alighting_request_stop_ids: list[str] = Field(default_factory=list, max_length=500)
    break_due_vehicle_ids: list[str] = Field(default_factory=list, max_length=500)
    include_no_action: bool = False
    max_actions: int = Field(default=50, ge=1, le=500)

    @model_validator(mode="after")
    def _scope(self) -> "ControlRequest":
        if not self.vehicle_ids and not self.route_id:
            raise ValueError("provide route_id or vehicle_ids")
        if self.direction_id is not None and self.route_id is None:
            raise ValueError("direction_id requires route_id")
        for field, prefix in (("vehicle_ids", "BUS-"), ("break_due_vehicle_ids", "BUS-")):
            for value in getattr(self, field) or []:
                if not value.startswith(prefix):
                    raise ValueError(f"{field} entries must look like {prefix}1234")
        return self


class ControlActionOut(BaseModel):
    action_id: str
    kind: ActionKind
    feasible: bool
    priority: int
    vehicle_id: str
    trip_id: str
    route_id: str
    direction_id: int
    headway_status: HeadwayStatus
    forward_headway_seconds: float | None
    backward_headway_seconds: float | None
    scheduled_headway_seconds: int
    control_stop_sequence: int | None
    control_stop_id: str | None
    control_stop_name: str | None
    hold_seconds: float
    skip_stop_ids: list[str]
    skip_stop_sequences: list[int]
    turnback_stop_id: str | None
    standby_vehicle_id: str | None
    standby_garage_id: str | None
    deadhead_minutes: float | None
    dwell_adjust_seconds_per_stop: float
    speed_advice: Literal["MAINTAIN", "EASE_OFF", "CLOSE_UP", "RUN_EXPRESS"]
    estimated_seconds_recovered: float
    expected_forward_headway_seconds: float | None
    expected_backward_headway_seconds: float | None
    pax_seconds_saved_per_hour: float
    scheduled_layover_seconds: float
    projected_layover_seconds: float | None
    required_layover_seconds: float
    load_factor: float
    rationale: list[str]
    constraints_checked: list[str]
    blocked_by: list[str]
    committed: bool


class ControlResponse(BaseModel):
    request_id: uuid.UUID
    idempotent_replay: bool
    mode: Literal["DRY_RUN", "COMMIT"]
    as_of: datetime
    vehicles_evaluated: int
    actions: list[ControlActionOut]
    committed_action_ids: list[str]
    summary: dict[str, Any]


# =========================================================================== #
# Prediction primitives                                                       #
# =========================================================================== #
class Pattern:
    """One route direction: ordered stops, segment run-time history, control points."""

    def __init__(self, route: Route, pat: PatternRow) -> None:
        self.route_id = route.route_id
        self.short_name = route.short_name
        self.long_name = route.long_name
        self.direction_id = pat.direction_id
        self.headsign = pat.headsign
        self.stops = pat.stops
        self.segments = {s.from_sequence: s for s in pat.segments}
        self.timepoints = sorted(s.stop_sequence for s in pat.stops if s.timepoint)
        self.turnbacks = sorted(s.stop_sequence for s in pat.stops if s.turnback_allowed)
        self.activity_total = sum(s.activity_index for s in pat.stops[:-1])
        self.by_id = {s.stop_id: s for s in pat.stops}
        # Frequent service is controlled to headway; infrequent service is controlled to the clock.
        self.frequent = route.frequent
        self.control_policy = "HEADWAY" if route.frequent else "SCHEDULE"

    @property
    def key(self) -> tuple[str, int]:
        return (self.route_id, self.direction_id)

    def next_timepoint(self, seq: int) -> int:
        for t in self.timepoints:
            if t >= seq:
                return t
        return len(self.stops) - 1

    def next_turnback(self, seq: int) -> int | None:
        for t in self.turnbacks:
            if t >= seq:
                return t
        return None


class Traj:
    """A vehicle's reconstructed and predicted trajectory through its pattern."""

    def __init__(self) -> None:
        self.arrs: dict[int, datetime] = {}
        self.deps: dict[int, datetime] = {}
        self.sigma: dict[int, float] = {}
        self.dwells: dict[int, float] = {}
        self.loads: dict[int, float] = {}
        self.points: list[StopPrediction] = []
        self.run_factor = 1.0
        self.run_sigma = 0.0
        self.terminal_arrival: datetime | None = None
        self.end_seq = 0
        self.first_known = 0
        self.dwell_overrun = 0.0


class ActionOpts:
    """Control constraints for one planning call (defaults, or the POST body)."""

    def __init__(self, req: ControlRequest | None = None) -> None:
        self.max_hold = settings.max_hold_seconds
        self.min_layover = settings.min_layover_seconds
        self.max_transfer_wait = float(settings.max_transfer_wait_seconds)
        self.allowed: set[ActionKind] | None = None
        self.wheelchair: set[str] = set()
        self.waiting: set[str] = set()
        self.alighting: set[str] = set()
        self.break_due: set[str] = set()
        if req is None:
            return
        if req.max_hold_seconds is not None:
            self.max_hold = req.max_hold_seconds
        if req.min_layover_seconds is not None:
            self.min_layover = req.min_layover_seconds
        if req.max_transfer_wait_seconds is not None:
            self.max_transfer_wait = float(req.max_transfer_wait_seconds)
        if req.allowed_actions:
            self.allowed = set(req.allowed_actions)
        self.wheelchair = set(req.wheelchair_boarding_stop_ids)
        self.waiting = set(req.passengers_waiting_stop_ids)
        self.alighting = set(req.alighting_request_stop_ids)
        self.break_due = set(req.break_due_vehicle_ids)

    def permits(self, kind: ActionKind) -> bool:
        return self.allowed is None or kind in self.allowed


DEFAULT_OPTS = ActionOpts()


def excess_wait(headways: list[float]) -> tuple[float, float, float, float]:
    """Mean headway, CV, average waiting time and EWT = E[h^2]/(2 E[h]) - E[h]/2.

    A zero headway (one bus right on another's tail) is kept: it is precisely the case EWT
    exists to price, because the riders it serves are the ones who waited a double headway.
    """
    valid = [h for h in headways if h >= 0]
    if not valid:
        return (0.0, 0.0, 0.0, 0.0)
    mean = statistics.fmean(valid)
    if mean <= 0:
        return (0.0, 0.0, 0.0, 0.0)
    second = statistics.fmean(h * h for h in valid)
    awt = second / (2 * mean)
    cv = math.sqrt(max(0.0, second / (mean * mean) - 1.0))
    return (mean, cv, awt, max(0.0, awt - mean / 2))


def crowding_los(load_factor: float) -> str:
    for limit, letter in CROWDING_LOS:
        if load_factor <= limit:
            return letter
    return "F"


class Engine:
    """Loads the network, calibrates the dwell model, and recomputes the view on demand."""

    def __init__(self, network: Network, routes: list[Route], trips: list[Trip],
                 spares: list[SpareVehicle], vehicles: list[VehicleState], metadata: dict[str, Any]) -> None:
        self.metadata = metadata
        self.network = network
        self.snapshot = network.snapshot_utc
        self.capacity = network.vehicle_capacity
        self.tz = ZoneInfo(network.timezone)
        self.bands: list[tuple[str, int, int]] = []
        for band in network.time_bands:
            sh, sm = band.start_local.split(":")
            eh, em = band.end_local.split(":")
            self.bands.append((band.band, int(sh) * 60 + int(sm), int(eh) * 60 + int(em)))
        self.lock = threading.RLock()
        self.routes = {r.route_id: r for r in routes}
        self.patterns: dict[tuple[str, int], Pattern] = {}
        for r in routes:
            for p in r.patterns:
                pat = Pattern(r, p)
                self.patterns[pat.key] = pat
        self.trips = {t.trip_id: t for t in trips}
        self.blocks: dict[str, list[Trip]] = defaultdict(list)
        for t in trips:
            self.blocks[t.block_id].append(t)
        for block in self.blocks.values():
            block.sort(key=lambda t: t.scheduled_departure_utc)
        self.spares = {s.vehicle_id: s for s in spares}
        self.spare_available = {s.vehicle_id: s.available for s in spares}
        self.vehicles: dict[str, VehicleState] = {}
        self.pattern_vehicles: dict[tuple[str, int], list[str]] = defaultdict(list)
        for v in vehicles:
            if v.vehicle_id in self.vehicles:
                raise ValueError(f"duplicate vehicle {v.vehicle_id}")
            trip = self.trips.get(v.trip_id)
            if trip is None:
                raise ValueError(f"{v.vehicle_id}: unknown trip {v.trip_id}")
            if (v.route_id, v.direction_id) not in self.patterns:
                raise ValueError(f"{v.vehicle_id}: unknown pattern {v.route_id}/{v.direction_id}")
            if v.last_stop_sequence >= len(self.patterns[(v.route_id, v.direction_id)].stops):
                raise ValueError(f"{v.vehicle_id}: last_stop_sequence beyond the pattern")
            self.vehicles[v.vehicle_id] = v
            self.pattern_vehicles[(v.route_id, v.direction_id)].append(v.vehicle_id)
        # Committed control state.
        self.controls: dict[str, ActiveControl] = {}
        self.skips: dict[str, set[int]] = {}
        self.short_turns: dict[str, int] = {}
        self.dispatches: list[dict[str, Any]] = []
        self._cache: dict[str, Any] | None = None
        self.obs_deps: dict[tuple[str, int, int], list[tuple[datetime, str]]] = defaultdict(list)
        for v in vehicles:
            for ev in v.recent_stop_events:
                if ev.departure_utc is not None:
                    self.obs_deps[(v.route_id, v.direction_id, ev.stop_sequence)].append(
                        (ev.departure_utc, v.vehicle_id))
        for lst in self.obs_deps.values():
            lst.sort()
        self.board_rate, self.alight_fraction, self.calibration = self._calibrate()

    # ----------------------------------------------------------------- bands
    def band_for(self, when: datetime) -> str:
        local = when.astimezone(self.tz)
        minute = local.hour * 60 + local.minute
        for name, start, end in self.bands:
            inside = (start <= minute < end) if start < end else (minute >= start or minute < end)
            if inside:
                return name
        return self.bands[0][0]

    def headway_of(self, trip_id: str) -> int:
        trip = self.trips.get(trip_id)
        return trip.scheduled_headway_s if trip else 600

    # ----------------------------------------------- dwell-model calibration
    def _calibrate(self) -> tuple[dict[str, float], dict[str, float], dict[str, Any]]:
        """Fit (boardings per activity-minute, alighting fraction) per time-of-day band.

        The TCQSM dwell model is linear in both unknowns, so with ``y = dwell - t_oc``,
        ``x1 = t_b * activity * gap_minutes * f_crowd`` and ``x2 = t_a * activity * load``
        the 2x2 normal equations give the least-squares fit. The AVL feed reports the load
        only at the snapshot, so the load at each earlier stop is recovered by inverting the
        boarding/alighting recursion ``L_j = L_(j-1) * (1 - p * a_j) + b_j`` backwards from
        the reported load; parameters and load trajectory are then iterated to a fixed point
        with damping.
        """
        cap = settings.max_boarding_accumulation_minutes
        fleet: list[dict[str, Any]] = []
        for v in self.vehicles.values():
            pat = self.patterns[(v.route_id, v.direction_id)]
            fallback = float(self.headway_of(v.trip_id))
            chain: list[tuple[int, float, float]] = []
            samples: list[tuple[int, str, float, float, float]] = []
            for ev in v.recent_stop_events:
                seq = ev.stop_sequence
                act = pat.stops[seq].activity_index
                gap = self._observed_gap(pat.key, seq, ev.arrival_utc, v.vehicle_id)
                chain.append((seq, act, fallback if gap is None else gap))
                if ev.departure_utc is None or gap is None or seq == 0 or seq >= len(pat.stops) - 1:
                    continue
                dwell = (ev.departure_utc - ev.arrival_utc).total_seconds()
                if dwell <= 0:
                    continue
                samples.append((seq, self.band_for(ev.arrival_utc), act, min(gap / 60.0, cap),
                                dwell - settings.door_open_close_seconds))
            if samples:
                fleet.append({"load": v.load_pct / 100.0 * self.capacity, "last": v.last_stop_sequence,
                              "chain": chain, "samples": samples})
        beta = settings.default_boardings_per_activity_minute
        frac = settings.default_alighting_fraction
        buckets: dict[str, list[tuple[float, float, float]]] = defaultdict(list)
        fitted = False
        for _ in range(settings.calibration_iterations):
            buckets = defaultdict(list)
            for row in fleet:
                loads = self._reconstruct_loads(row["load"], row["last"], row["chain"], beta, frac)
                for seq, band, act, gap_min, y in row["samples"]:
                    load = loads.get(seq - 1, row["load"])
                    crowd = settings.crowding_boarding_penalty \
                        if load / self.capacity >= settings.crowding_load_factor else 1.0
                    buckets[band].append((settings.boarding_seconds_per_passenger * act * gap_min * crowd,
                                          settings.alighting_seconds_per_passenger * act * load, y))
            new_beta, new_frac, fitted = self._fit([r for rows in buckets.values() for r in rows])
            beta, frac = 0.5 * (beta + new_beta), 0.5 * (frac + new_frac)
        rates: dict[str, float] = {}
        fracs: dict[str, float] = {}
        per_band: dict[str, Any] = {}
        for band, rows in buckets.items():
            b, f, ok = self._fit(rows)
            if ok and len(rows) >= settings.min_calibration_samples:
                per_band[band] = {"samples": len(rows), "source": "BAND",
                                  "boardings_per_activity_minute": round(b, 4), "alighting_fraction": round(f, 4)}
            else:
                b, f = beta, frac
                per_band[band] = {"samples": len(rows), "source": "POOLED"}
            rates[band], fracs[band] = b, f
        total = sum(len(rows) for rows in buckets.values())
        info = {"samples": total, "pooled_fitted": fitted, "iterations": settings.calibration_iterations,
                "boardings_per_activity_minute": round(beta, 4), "alighting_fraction": round(frac, 4),
                "by_band": per_band}
        return rates, fracs, info

    def _reconstruct_loads(self, load: float, last: int, chain: list[tuple[int, float, float]],
                           beta: float, frac: float) -> dict[int, float]:
        """Invert L_j = L_(j-1) * (1 - p * a_j) + b_j backwards from the reported load."""
        cap = settings.max_boarding_accumulation_minutes
        crush = self.capacity * 1.3
        act = {seq: a for seq, a, _ in chain}
        gaps = {seq: g for seq, _, g in chain}
        loads = {last: load}
        first = min(act) if act else last
        for j in range(last, first, -1):
            a, gap = act.get(j), gaps.get(j)
            if a is None or gap is None:
                break
            boardings = beta * a * min(gap / 60.0, cap)
            loads[j - 1] = clamp((loads[j] - boardings) / max(0.2, 1.0 - frac * a), 0.0, crush)
        return loads

    @staticmethod
    def _fit(rows: list[tuple[float, float, float]]) -> tuple[float, float, bool]:
        if len(rows) < settings.min_calibration_samples:
            return (settings.default_boardings_per_activity_minute, settings.default_alighting_fraction, False)
        s11 = sum(x1 * x1 for x1, _, _ in rows)
        s12 = sum(x1 * x2 for x1, x2, _ in rows)
        s22 = sum(x2 * x2 for _, x2, _ in rows)
        b1 = sum(x1 * y for x1, _, y in rows)
        b2 = sum(x2 * y for _, x2, y in rows)
        det = s11 * s22 - s12 * s12
        if abs(det) < 1e-9 or s11 <= 0 or s22 <= 0:
            return (settings.default_boardings_per_activity_minute, settings.default_alighting_fraction, False)
        beta = (b1 * s22 - b2 * s12) / det
        frac = (b2 * s11 - b1 * s12) / det
        return (clamp(beta, 0.02, 2.0), clamp(frac, 0.005, 0.40), True)

    def _observed_gap(self, key: tuple[str, int], seq: int, when: datetime, vehicle_id: str) -> float | None:
        """Seconds since the previous bus departed this stop (observed departures only)."""
        best: datetime | None = None
        for dep, vid in self.obs_deps.get((key[0], key[1], seq), ()):
            if vid == vehicle_id or dep >= when:
                continue
            if best is None or dep > best:
                best = dep
        return None if best is None else (when - best).total_seconds()

    # ------------------------------------------------------- running factor
    def _run_factor(self, v: VehicleState, pat: Pattern) -> tuple[float, float]:
        """Scalar Kalman filter on the running-time multiplier m (random-walk state)."""
        m = 1.0
        p = settings.run_factor_initial_variance
        events = v.recent_stop_events
        for i in range(len(events) - 1):
            a, b = events[i], events[i + 1]
            if a.departure_utc is None or b.stop_sequence != a.stop_sequence + 1:
                continue
            seg = pat.segments.get(a.stop_sequence)
            if seg is None:
                continue
            band = self.band_for(a.departure_utc)
            med = seg.median_s.get(band, 0.0)
            p85 = seg.p85_s.get(band, med)
            if med <= 0:
                continue
            run = (b.arrival_utc - a.departure_utc).total_seconds()
            if run <= 0:
                continue
            sigma = max(0.04, (p85 - med) / (P85_Z * med))
            r = sigma * sigma
            p += settings.run_factor_process_variance
            gain = p / (p + r)
            m += gain * (run / med - m)
            p = (1 - gain) * p
        return (clamp(m, settings.run_factor_min, settings.run_factor_max), math.sqrt(max(p, 0.0)))

    def _segment_progress(self, v: VehicleState, pat: Pattern) -> float | None:
        """Fraction of the current segment covered, from the AVL position projected on it."""
        seq = v.last_stop_sequence
        if v.at_stop or seq + 1 >= len(pat.stops):
            return None
        a, b = pat.stops[seq], pat.stops[seq + 1]
        kx = 111.32 * math.cos(math.radians(a.lat))
        dx, dy = (b.lon - a.lon) * kx, (b.lat - a.lat) * 111.32
        norm = dx * dx + dy * dy
        if norm < 1e-9:
            return None
        px, py = (v.lon - a.lon) * kx, (v.lat - a.lat) * 111.32
        return clamp((px * dx + py * dy) / norm, 0.0, 1.0)

    # ------------------------------------------------------------ prediction
    def _dwell(self, pat: Pattern, seq: int, when: datetime, gap_s: float, load: float,
               lift: bool) -> tuple[float, float]:
        """TCQSM / TCRP 165 dwell time and its variance, in seconds."""
        band = self.band_for(when)
        act = pat.stops[seq].activity_index
        beta = self.board_rate.get(band, settings.default_boardings_per_activity_minute)
        frac = self.alight_fraction.get(band, settings.default_alighting_fraction)
        gap_min = clamp(gap_s / 60.0, 0.0, settings.max_boarding_accumulation_minutes)
        boardings = beta * act * gap_min
        alightings = min(load, frac * act * load)
        crowd = settings.crowding_boarding_penalty if load / self.capacity >= settings.crowding_load_factor else 1.0
        tb = settings.boarding_seconds_per_passenger * crowd
        ta = settings.alighting_seconds_per_passenger
        if boardings + alightings < 0.5 and not lift:
            return (0.0, 0.0)
        if settings.dwell_door_model == "PARALLEL":
            service = max(boardings * tb, alightings * ta) / settings.door_channels
        else:
            service = (boardings * tb + alightings * ta) / settings.door_channels
        dwell = settings.door_open_close_seconds + service
        if lift:
            dwell += settings.lift_deployment_seconds
        # Poisson boardings and binomial alightings, plus a model-uncertainty term.
        variance = (tb * tb * boardings + ta * ta * alightings) / (settings.door_channels ** 2) \
            + (settings.dwell_relative_sigma * dwell) ** 2
        return (dwell, variance)

    def _predict(self, v: VehicleState, pat: Pattern, trip: Trip, factor: float, fsigma: float,
                 gap_fn: Any, hold: tuple[int, float] | None, skips: set[int],
                 short_turn: int | None, lifts: set[str]) -> Traj:
        traj = Traj()
        traj.run_factor = factor
        traj.run_sigma = fsigma
        n = len(pat.stops)
        offsets = trip.stop_offsets_s
        sched = trip.scheduled_departure_utc
        for ev in v.recent_stop_events:
            traj.arrs[ev.stop_sequence] = ev.arrival_utc
            if ev.departure_utc is not None:
                traj.deps[ev.stop_sequence] = ev.departure_utc
        traj.first_known = min(traj.arrs)
        seq = v.last_stop_sequence
        load = v.load_pct / 100.0 * self.capacity
        traj.loads[seq] = load
        var = 0.0
        cum_run = 0.0
        end = n - 1 if short_turn is None else min(short_turn, n - 1)
        traj.end_seq = end
        if v.at_stop:
            gap = gap_fn(seq, traj.arrs[seq])
            dwell, dvar = self._dwell(pat, seq, traj.arrs[seq], gap, load, pat.stops[seq].stop_id in lifts)
            if hold is not None and hold[0] == seq:
                dwell += hold[1]
            if seq in skips:
                dwell = 0.0
            # The doors are still open. Length-biased sampling: an AVL ping that lands inside a
            # dwell falls on average at its midpoint, so an over-running dwell (lift cycle, fare
            # dispute, incident) is expected to last about as long again as it already has.
            elapsed = max(0.0, (v.avl_timestamp_utc - traj.arrs[seq]).total_seconds())
            residual = elapsed if elapsed > dwell else dwell - elapsed
            traj.dwell_overrun = round(max(0.0, elapsed - dwell), 1)
            depart = v.avl_timestamp_utc + timedelta(
                seconds=max(1.0, min(residual, settings.max_residual_dwell_seconds)))
            depart = self._no_early_departure(pat, seq, depart, sched, offsets)
            traj.deps[seq] = depart
            traj.dwells[seq] = round((depart - traj.arrs[seq]).total_seconds(), 1)
            var += dvar
            t = depart
            first_remaining = None
        else:
            dep = traj.deps.get(seq)
            if dep is None:
                dep = v.avl_timestamp_utc
                traj.deps[seq] = dep
            seg = pat.segments.get(seq)
            total = (seg.median_s.get(self.band_for(dep), 60.0) if seg else 60.0) * factor
            elapsed = (v.avl_timestamp_utc - dep).total_seconds()
            frac = self._segment_progress(v, pat)
            by_time = total - elapsed
            remaining = by_time if frac is None else 0.5 * by_time + 0.5 * total * (1 - frac)
            first_remaining = max(3.0, remaining)
            t = v.avl_timestamp_utc
        for j in range(seq + 1, end + 1):
            seg = pat.segments.get(j - 1)
            band = self.band_for(t)
            med = seg.median_s.get(band, 60.0) if seg else 60.0
            p85 = seg.p85_s.get(band, med * 1.2) if seg else med * 1.2
            run = first_remaining if (j == seq + 1 and first_remaining is not None) else med * factor
            first_remaining = None
            seg_sigma = max(1.0, (p85 - med) / P85_Z) * factor
            # Segment and dwell noise are independent; the running-time multiplier is a single
            # correlated error, so it scales with the cumulative run time rather than its root.
            var += seg_sigma * seg_sigma
            cum_run += run
            arrive = t + timedelta(seconds=run)
            traj.arrs[j] = arrive
            traj.sigma[j] = math.sqrt(var + (fsigma * cum_run) ** 2)
            if j >= n - 1 or j == end:
                traj.terminal_arrival = arrive
                traj.loads[j] = 0.0 if j >= n - 1 else load
                traj.dwells[j] = 0.0
                traj.deps[j] = arrive
                break
            gap = gap_fn(j, arrive)
            skipped = j in skips
            lift = pat.stops[j].stop_id in lifts
            if skipped:
                dwell, dvar, boardings, alightings = 0.0, 0.0, 0.0, 0.0
            else:
                dwell, dvar = self._dwell(pat, j, arrive, gap, load, lift)
                band_j = self.band_for(arrive)
                act = pat.stops[j].activity_index
                boardings = self.board_rate.get(band_j, settings.default_boardings_per_activity_minute) * act * \
                    clamp(gap / 60.0, 0.0, settings.max_boarding_accumulation_minutes)
                alightings = min(load, self.alight_fraction.get(
                    band_j, settings.default_alighting_fraction) * act * load)
            if hold is not None and hold[0] == j:
                dwell += hold[1]
            var += dvar
            load = clamp(load + boardings - alightings, 0.0, self.capacity * 1.3)
            depart = arrive + timedelta(seconds=dwell)
            depart = self._no_early_departure(pat, j, depart, sched, offsets)
            traj.deps[j] = depart
            traj.dwells[j] = round(dwell, 1)
            traj.loads[j] = load
            t = depart
        return traj

    @staticmethod
    def _no_early_departure(pat: Pattern, seq: int, depart: datetime, sched: datetime,
                            offsets: list[int]) -> datetime:
        """Optional: operators may not leave a timepoint ahead of the early tolerance.

        The rule is real (it is what the operator's paddle says), but a predictor has to
        predict what the fleet actually does. Enabling it on a feed where operators do run
        early biases every downstream arrival late, so it defaults to off and is switched on
        only where the agency enforces timepoint departures through the CAD/AVL system.
        """
        if not settings.enforce_timepoint_departure_floor or not pat.stops[seq].timepoint \
                or seq >= len(offsets):
            return depart
        floor = sched + timedelta(seconds=offsets[seq] - settings.on_time_early_seconds)
        return max(depart, floor)

    def _points(self, pat: Pattern, trip: Trip, traj: Traj, seq: int, skips: set[int]) -> list[StopPrediction]:
        points: list[StopPrediction] = []
        offsets = trip.stop_offsets_s
        for j in sorted(k for k in traj.arrs if k > seq):
            sigma = traj.sigma.get(j, 0.0)
            sched = trip.scheduled_departure_utc + timedelta(seconds=offsets[j] if j < len(offsets) else offsets[-1])
            arrive = traj.arrs[j]
            points.append(StopPrediction(
                stop_sequence=j, stop_id=pat.stops[j].stop_id, stop_name=pat.stops[j].name,
                timepoint=pat.stops[j].timepoint, scheduled_arrival_utc=sched, predicted_arrival_utc=arrive,
                arrival_ci_lower_utc=arrive - timedelta(seconds=CI_Z * sigma),
                arrival_ci_upper_utc=arrive + timedelta(seconds=CI_Z * sigma),
                prediction_sigma_seconds=round(sigma, 1),
                predicted_schedule_deviation_seconds=int(round((arrive - sched).total_seconds())),
                predicted_dwell_seconds=traj.dwells.get(j, 0.0),
                predicted_load_pct=round(100.0 * traj.loads.get(j, 0.0) / self.capacity, 1),
                minutes_away=round((arrive - self.snapshot).total_seconds() / 60.0, 1),
                skipped=j in skips))
        return points

    # ------------------------------------------------------------- headways
    def _dep_at(self, traj: Traj, trip: Trip, seq: int) -> datetime:
        """Departure from a stop: observed, predicted, or extrapolated along the schedule."""
        if seq in traj.deps:
            return traj.deps[seq]
        offsets = trip.stop_offsets_s
        known = sorted(traj.deps)
        anchor = known[0] if seq < known[0] else known[-1]
        a = offsets[min(anchor, len(offsets) - 1)]
        b = offsets[min(seq, len(offsets) - 1)]
        return traj.deps[anchor] + timedelta(seconds=b - a)

    def _order(self, vids: list[str], trajs: dict[str, Traj]) -> list[str]:
        """Front-to-back order by departure time at the furthest stop two buses share."""
        order: list[str] = []
        for vid in vids:
            i = 0
            while i < len(order) and self._ahead(order[i], vid, trajs):
                i += 1
            order.insert(i, vid)
        return order

    def _ahead(self, a: str, b: str, trajs: dict[str, Traj]) -> bool:
        va, vb = self.vehicles[a], self.vehicles[b]
        common = max(va.last_stop_sequence, vb.last_stop_sequence)
        ta = self._dep_at(trajs[a], self.trips[va.trip_id], common)
        tb = self._dep_at(trajs[b], self.trips[vb.trip_id], common)
        return (ta, a) < (tb, b)

    def _reference(self, pat: Pattern, follower: VehicleState, leader: VehicleState) -> int:
        start = min(len(pat.stops) - 1,
                    follower.last_stop_sequence if follower.at_stop else follower.last_stop_sequence + 1)
        return max(leader.last_stop_sequence, pat.next_timepoint(start))

    # ----------------------------------------------------------- recomputation
    def invalidate(self) -> None:
        self._cache = None

    def snapshot_view(self) -> dict[str, Any]:
        with self.lock:
            if self._cache is None:
                self._cache = self._recompute()
            return self._cache

    def _recompute(self) -> dict[str, Any]:
        trajs: dict[str, Traj] = {}
        factors: dict[str, tuple[float, float]] = {}
        # Pass 1: predict each bus on its own, using the scheduled headway for boardings.
        for vid, v in self.vehicles.items():
            pat = self.patterns[(v.route_id, v.direction_id)]
            trip = self.trips[v.trip_id]
            factors[vid] = self._run_factor(v, pat)
            headway = float(trip.scheduled_headway_s)
            trajs[vid] = self._predict(v, pat, trip, factors[vid][0], factors[vid][1],
                                       lambda _s, _t, h=headway: h, None, set(), None, set())
        # Departure index across observed and first-pass predicted departures.
        index: dict[tuple[str, int, int], list[tuple[datetime, str]]] = defaultdict(list)
        for key, rows in self.obs_deps.items():
            index[key].extend(rows)
        for vid, traj in trajs.items():
            v = self.vehicles[vid]
            for seq, dep in traj.deps.items():
                index[(v.route_id, v.direction_id, seq)].append((dep, vid))
        for rows in index.values():
            rows.sort()

        def gap_for(key: tuple[str, int], vid: str, fallback: float) -> Any:
            def lookup(seq: int, when: datetime) -> float:
                best: datetime | None = None
                for dep, other in index.get((key[0], key[1], seq), ()):
                    if other == vid or dep >= when:
                        continue
                    if best is None or dep > best:
                        best = dep
                return fallback if best is None else (when - best).total_seconds()
            return lookup

        # Pass 2: re-predict with the leader-follower gap actually implied by the fleet.
        for vid, v in self.vehicles.items():
            pat = self.patterns[(v.route_id, v.direction_id)]
            trip = self.trips[v.trip_id]
            control = self.controls.get(vid)
            hold = None
            if control is not None and control.hold_seconds > 0 and control.control_stop_sequence is not None:
                hold = (control.control_stop_sequence, control.hold_seconds)
            trajs[vid] = self._predict(v, pat, trip, factors[vid][0], factors[vid][1],
                                       gap_for(pat.key, vid, float(trip.scheduled_headway_s)), hold,
                                       self.skips.get(vid, set()), self.short_turns.get(vid), set())

        # Headways per pattern.
        pstates: dict[tuple[str, int], dict[str, Any]] = {}
        headway_of: dict[str, float | None] = {}
        leader_of: dict[str, str | None] = {}
        follower_of: dict[str, str | None] = {}
        ref_of: dict[str, int | None] = {}
        for key, vids in self.pattern_vehicles.items():
            pat = self.patterns[key]
            order = self._order(vids, trajs)
            headways: list[float] = []
            scheduled = float(self.headway_of(self.vehicles[order[0]].trip_id)) if order else 600.0
            for i, vid in enumerate(order):
                leader_of[vid] = order[i - 1] if i else None
                follower_of[vid] = order[i + 1] if i + 1 < len(order) else None
                if i == 0:
                    headway_of[vid], ref_of[vid] = None, None
                    continue
                lead = order[i - 1]
                ref = self._reference(pat, self.vehicles[vid], self.vehicles[lead])
                gap = (self._dep_at(trajs[vid], self.trips[self.vehicles[vid].trip_id], ref)
                       - self._dep_at(trajs[lead], self.trips[self.vehicles[lead].trip_id], ref)).total_seconds()
                headway_of[vid] = max(0.0, gap)
                ref_of[vid] = ref
                headways.append(max(0.0, gap))
            mean, cv, awt, ewt = excess_wait(headways)
            band = self.band_for(self.snapshot)
            beta = self.board_rate.get(band, settings.default_boardings_per_activity_minute)
            pstates[key] = {"order": order, "headways": headways, "scheduled_headway_s": scheduled,
                            "mean_headway_s": mean, "cv": cv, "awt_s": awt, "ewt_s": ewt,
                            "swt_s": scheduled / 2.0, "boardings_per_hour": 60.0 * beta * pat.activity_total}

        # Views.
        views: dict[str, ArrivalView] = {}
        otp_on, otp_total = 0, 0
        seg_stats: dict[tuple[str, int, int], list[float]] = defaultdict(list)
        for key, st in pstates.items():
            pat = self.patterns[key]
            order = st["order"]
            for i, vid in enumerate(order):
                v = self.vehicles[vid]
                trip = self.trips[v.trip_id]
                traj = trajs[vid]
                skips = self.skips.get(vid, set())
                ls = v.last_stop_sequence
                offsets = trip.stop_offsets_s
                dev = (traj.arrs[ls] - trip.scheduled_departure_utc
                       - timedelta(seconds=offsets[min(ls, len(offsets) - 1)])).total_seconds()
                on_tp, total_tp = 0, 0
                for ev in v.recent_stop_events:
                    if not pat.stops[ev.stop_sequence].timepoint:
                        continue
                    total_tp += 1
                    d = (ev.arrival_utc - trip.scheduled_departure_utc
                         - timedelta(seconds=offsets[min(ev.stop_sequence, len(offsets) - 1)])).total_seconds()
                    if -settings.on_time_early_seconds <= d <= settings.on_time_late_seconds:
                        on_tp += 1
                otp_on += on_tp
                otp_total += total_tp
                for a, b in zip(v.recent_stop_events, v.recent_stop_events[1:]):
                    seg = pat.segments.get(a.stop_sequence)
                    if a.departure_utc is None or seg is None or b.stop_sequence != a.stop_sequence + 1:
                        continue
                    med = seg.median_s.get(self.band_for(a.departure_utc), 0.0)
                    if med > 0:
                        seg_stats[(key[0], key[1], a.stop_sequence)].append(
                            (b.arrival_utc - a.departure_utc).total_seconds() - med)
                load_factor = v.load_pct / 100.0
                h_f = headway_of.get(vid)
                follower = follower_of.get(vid)
                h_b = headway_of.get(follower) if follower else None
                scheduled = float(trip.scheduled_headway_s)
                ratio = None if h_f is None else round(h_f / scheduled, 3)
                if h_f is None:
                    status = HeadwayStatus.NO_LEADER
                elif h_f < settings.bunching_headway_ratio * scheduled:
                    status = HeadwayStatus.BUNCHED
                elif h_f > settings.gapping_headway_ratio * scheduled:
                    status = HeadwayStatus.GAPPED
                else:
                    status = HeadwayStatus.NORMAL
                if dev < -settings.on_time_early_seconds:
                    sched_status = ScheduleStatus.EARLY
                elif dev > settings.on_time_late_seconds:
                    sched_status = ScheduleStatus.LATE
                else:
                    sched_status = ScheduleStatus.ON_TIME
                required, sched_layover, projected = self._layover(v, trip, traj, DEFAULT_OPTS)
                reasons: list[str] = []
                head_pen = 0.0
                if status is HeadwayStatus.BUNCHED:
                    head_pen = 100.0 * (1 - (h_f or 0.0) / (settings.bunching_headway_ratio * scheduled))
                    reasons.append("BUNCHED_WITH_LEADER")
                elif status is HeadwayStatus.GAPPED:
                    head_pen = 100.0 * min(1.0, ((h_f or 0.0) / scheduled - settings.gapping_headway_ratio)
                                           / settings.gapping_headway_ratio)
                    reasons.append("SERVICE_GAP_AHEAD")
                dev_pen = 100.0 * clamp((abs(dev) - settings.on_time_late_seconds) / 600.0, 0.0, 1.0)
                if dev > settings.late_recovery_threshold_seconds:
                    reasons.append("LATE_BEYOND_RECOVERY")
                if dev < -settings.on_time_early_seconds:
                    reasons.append("RUNNING_EARLY")
                load_pen = 100.0 * clamp((load_factor - 1.0) / 0.3, 0.0, 1.0)
                if load_factor > 1.0:
                    reasons.append("OVERCROWDED")
                if projected is not None and projected < required:
                    reasons.append("LAYOVER_AT_RISK")
                if traj.dwell_overrun > settings.on_time_early_seconds:
                    reasons.append("EXTENDED_DWELL_AT_STOP")
                severity = min(100.0, head_pen + 0.30 * dev_pen + 0.20 * load_pen)
                points = self._points(pat, trip, traj, ls, skips)
                next_seq = ls if v.at_stop else (ls + 1 if ls + 1 < len(pat.stops) else None)
                view = ArrivalView(
                    vehicle_id=vid, trip_id=v.trip_id, block_id=trip.block_id, route_id=v.route_id,
                    route_short_name=pat.short_name, route_long_name=pat.long_name,
                    direction_id=v.direction_id, headsign=pat.headsign,
                    control_policy=pat.control_policy,  # type: ignore[arg-type]
                    avl_timestamp_utc=v.avl_timestamp_utc,
                    data_age_seconds=int((self.snapshot - v.avl_timestamp_utc).total_seconds()),
                    lat=v.lat, lon=v.lon, last_stop_sequence=ls, last_stop_id=v.last_stop_id,
                    last_stop_name=pat.stops[ls].name, at_stop=v.at_stop, next_stop_sequence=next_seq,
                    next_stop_id=pat.stops[next_seq].stop_id if next_seq is not None else None,
                    predicted_current_departure_utc=traj.deps.get(ls) if v.at_stop else None,
                    dwell_overrun_seconds=traj.dwell_overrun,
                    schedule_deviation_seconds=int(round(dev)), schedule_status=sched_status,
                    timepoints_observed=total_tp, timepoints_on_time=on_tp,
                    run_time_factor=round(traj.run_factor, 3), run_time_factor_sigma=round(traj.run_sigma, 3),
                    load_pct=v.load_pct, load_factor=round(load_factor, 3),
                    crowding_los=crowding_los(load_factor),
                    standees=max(0, int(round(v.load_pct / 100.0 * self.capacity)) - self.capacity),
                    headway=HeadwayView(
                        scheduled_headway_seconds=trip.scheduled_headway_s, leader_vehicle_id=leader_of.get(vid),
                        follower_vehicle_id=follower, reference_stop_sequence=ref_of.get(vid),
                        reference_stop_id=pat.stops[ref_of[vid]].stop_id if ref_of.get(vid) is not None else None,
                        forward_headway_seconds=None if h_f is None else round(h_f, 1),
                        backward_headway_seconds=None if h_b is None else round(h_b, 1),
                        headway_ratio=ratio, headway_status=status, position_in_pattern=i + 1,
                        pattern_vehicles=len(order), pattern_headway_cv=round(st["cv"], 3),
                        pattern_excess_wait_seconds=round(st["ewt_s"], 1)),
                    predicted_terminal_arrival_utc=traj.terminal_arrival,
                    projected_layover_seconds=None if projected is None else round(projected, 1),
                    scheduled_layover_seconds=round(sched_layover, 1),
                    required_layover_seconds=round(required, 1),
                    severity_score=round(severity, 1),
                    needs_intervention=severity >= settings.intervention_severity
                    or status in (HeadwayStatus.BUNCHED, HeadwayStatus.GAPPED),
                    intervention_reasons=reasons, recommended_action=ActionKind.NO_ACTION,
                    active_control=self.controls.get(vid), predictions=points)
                views[vid] = view
        ctx = {"trajs": trajs, "pstates": pstates, "views": views, "headway_of": headway_of,
               "leader_of": leader_of, "follower_of": follower_of, "ref_of": ref_of,
               "otp": (otp_on, otp_total), "segments": seg_stats}
        reserved: set[str] = set()
        for vid, view in views.items():
            plan = self.plan(vid, ctx, DEFAULT_OPTS, reserved)
            views[vid] = view.model_copy(update={"recommended_action": plan.kind})
        return ctx

    def _layover(self, v: VehicleState, trip: Trip, traj: Traj,
                 opts: ActionOpts) -> tuple[float, float, float | None]:
        """(required recovery, scheduled layover, projected layover) in seconds.

        The required recovery is the contractual minimum relief time between trips, plus the
        operator's break when one is due. The scheduled layover is the gap to the block's next
        trip where the block supplies one, and otherwise the agency's scheduled recovery
        allowance, which is set as a fraction of running time. The projected layover is that
        allowance less the delay the bus is predicted to carry into the terminal.
        """
        running = float(trip.stop_offsets_s[-1])
        required = float(opts.min_layover)
        if v.vehicle_id in opts.break_due:
            required += settings.operator_break_seconds
        # The block's next trip is the first one scheduled to leave after this trip is due in.
        due_in = trip.scheduled_departure_utc + timedelta(seconds=running)
        nxt = None
        for cand in self.blocks.get(trip.block_id, ()):
            if cand.trip_id != trip.trip_id and cand.scheduled_departure_utc >= due_in:
                nxt = cand
                break
        scheduled = (nxt.scheduled_departure_utc - due_in).total_seconds() if nxt is not None \
            else settings.layover_recovery_fraction * running
        if traj.terminal_arrival is None:
            return (required, scheduled, None)
        return (required, scheduled, scheduled - (traj.terminal_arrival - due_in).total_seconds())

    # --------------------------------------------------------------- planning
    def plan(self, vid: str, ctx: dict[str, Any], opts: ActionOpts,
             reserved: set[str] | None = None) -> "Plan":
        """Decide the control action for one bus, honouring every operating constraint.

        ``reserved`` holds the standby buses already claimed earlier in this planning sweep, so
        two service gaps on different routes never get assigned the same spare.
        """
        if reserved is None:
            reserved = set()
        v = self.vehicles[vid]
        pat = self.patterns[(v.route_id, v.direction_id)]
        trip = self.trips[v.trip_id]
        traj = ctx["trajs"][vid]
        view = ctx["views"][vid]
        st = ctx["pstates"][pat.key]
        h_f = ctx["headway_of"].get(vid)
        follower = ctx["follower_of"].get(vid)
        h_b = ctx["headway_of"].get(follower) if follower else None
        scheduled = float(trip.scheduled_headway_s)
        plan = Plan(vid, v, trip, pat, h_f, h_b, scheduled, view.headway.headway_status, view.load_factor)
        plan.headway_index = view.headway.position_in_pattern - 2
        required, sched_layover, projected = self._layover(v, trip, traj, opts)
        plan.required_layover = required
        plan.scheduled_layover = sched_layover
        plan.projected_layover = projected
        start = min(len(pat.stops) - 1, v.last_stop_sequence if v.at_stop else v.last_stop_sequence + 1)
        control_seq = pat.next_timepoint(start)
        dev = float(view.schedule_deviation_seconds)
        already = vid in self.controls
        if already:
            plan.blocked_by.append("CONTROL_ALREADY_ACTIVE")
        # 1. A service gap big enough to warrant a gap bus.
        if (plan.status is HeadwayStatus.GAPPED and h_f is not None
                and h_f >= settings.standby_gap_ratio * scheduled and opts.permits(ActionKind.INSERT_STANDBY)):
            plan.constraints_checked.append("STANDBY_AVAILABILITY")
            best, best_dh = None, None
            for sid, spare in self.spares.items():
                if not self.spare_available.get(sid) or sid in reserved:
                    continue
                dh = spare.deadhead_minutes.get(v.route_id)
                if dh is None or dh > settings.max_deadhead_minutes:
                    continue
                if best_dh is None or dh < best_dh:
                    best, best_dh = sid, dh
            if best is not None and best_dh is not None:
                reserved.add(best)
                plan.kind = ActionKind.INSERT_STANDBY
                plan.standby_vehicle_id = best
                plan.standby_garage_id = self.spares[best].garage_id
                plan.deadhead_minutes = best_dh
                plan.control_seq = pat.next_timepoint(0)
                plan.seconds_recovered = h_f / 2.0
                plan.rationale.append(
                    f"forward headway {h_f / 60:.1f} min is {h_f / scheduled:.1f}x the scheduled "
                    f"{scheduled / 60:.1f} min; a standby bus halves the gap")
                plan.speed_advice = "MAINTAIN"
                self._score(plan, st)
                plan.feasible = not already
                return plan
            plan.blocked_by.append("NO_STANDBY_WITHIN_DEADHEAD_LIMIT")
        # 2. Bunched behind the leader: equalise the forward and backward headways by holding.
        if plan.status is HeadwayStatus.BUNCHED and opts.permits(ActionKind.HOLD):
            plan.constraints_checked.extend(["MAX_HOLD", "LAYOVER_MINIMUM", "PASSENGER_LEFT_BEHIND"])
            target = ((h_b - (h_f or 0.0)) / 2.0) if h_b is not None else max(0.0, scheduled - (h_f or 0.0))
            rule = "two-way-looking (h_backward - h_forward) / 2" if h_b is not None \
                else "one-way-looking (scheduled - forward headway)"
            hold = clamp(target, 0.0, float(opts.max_hold))
            slack = None if projected is None else projected - required
            if slack is not None:
                hold = min(hold, max(0.0, slack))
            if plan.load_factor > settings.hold_max_load_factor:
                plan.blocked_by.append("LOAD_ABOVE_HOLD_LIMIT")
            elif slack is not None and slack <= 0:
                plan.blocked_by.append("LAYOVER_BELOW_MINIMUM")
            elif hold < 15.0:
                plan.blocked_by.append("HOLD_BELOW_USEFUL_MINIMUM")
            else:
                plan.kind = ActionKind.HOLD
                plan.hold_seconds = round(hold, 1)
                plan.control_seq = control_seq
                plan.seconds_recovered = hold
                plan.speed_advice = "EASE_OFF"
                plan.rationale.append(
                    f"forward headway {(h_f or 0.0) / 60:.1f} min vs backward "
                    f"{(h_b / 60 if h_b is not None else float('nan')):.1f} min; hold {hold:.0f} s by the {rule} rule")
                self._score(plan, st)
                plan.feasible = not already
                return plan
            # Holding is barred: absorb the surplus with dwell instead of leaving riders behind.
            if opts.permits(ActionKind.SPEED_DWELL_ADVICE):
                return self._advice(plan, st, dev, "EASE_OFF", already,
                                    "holding is barred, so spread the correction over dwell at the next stops")
        # 3. Opening a gap, or very late: express past low-demand stops to close up.
        late = dev > settings.late_recovery_threshold_seconds
        gapped = plan.status is HeadwayStatus.GAPPED
        running_early = dev < -settings.on_time_early_seconds
        if (late or gapped) and not running_early and plan.status is not HeadwayStatus.BUNCHED \
                and opts.permits(ActionKind.EXPRESS):
            plan.constraints_checked.extend(["NO_SKIP_AT_TIMEPOINT", "NO_SKIP_WITH_WAITING_RIDERS",
                                             "ADA_WHEELCHAIR_BOARDING", "TRANSFER_WAIT_GUARANTEE"])
            skips, saved, blocked = self._skippable(pat, v, traj, ctx, opts, start)
            plan.blocked_by.extend(blocked)
            if skips:
                plan.kind = ActionKind.EXPRESS
                plan.skip_seqs = skips
                plan.seconds_recovered = saved
                plan.control_seq = skips[0]
                plan.speed_advice = "RUN_EXPRESS"
                why = f"{dev / 60:.1f} min late" if late else \
                    f"forward headway {(h_f or 0.0) / scheduled:.1f}x scheduled"
                plan.rationale.append(
                    f"{why}; skipping {len(skips)} low-demand stops recovers about "
                    f"{saved:.0f} s and the following bus covers them within the transfer guarantee")
                self._score(plan, st)
                plan.feasible = not already
                return plan
        # 4. The trip will eat the operator's recovery time: protect the next trip by short-turning.
        if (projected is not None and projected < required and opts.permits(ActionKind.SHORT_TURN)):
            plan.constraints_checked.extend(["TURNBACK_PERMITTED", "SHORT_TURN_LOAD_LIMIT",
                                             "TRANSFER_WAIT_GUARANTEE"])
            turn = pat.next_turnback(start)
            if turn is None:
                plan.blocked_by.append("NO_TURNBACK_STOP_AHEAD")
            elif plan.load_factor > settings.short_turn_max_load_factor:
                plan.blocked_by.append("LOAD_ABOVE_SHORT_TURN_LIMIT")
            else:
                wait = self._transfer_wait(ctx, pat, vid, turn, traj)
                if wait is None or wait > opts.max_transfer_wait:
                    plan.blocked_by.append("STRANDING_RISK_NO_FOLLOWING_BUS")
                else:
                    saved = max(0.0, (traj.terminal_arrival - traj.arrs[turn]).total_seconds()) \
                        if traj.terminal_arrival and turn in traj.arrs else 0.0
                    plan.kind = ActionKind.SHORT_TURN
                    plan.turnback_seq = turn
                    plan.control_seq = turn
                    plan.seconds_recovered = saved
                    plan.speed_advice = "MAINTAIN"
                    plan.rationale.append(
                        f"projected layover {projected / 60:.1f} min is below the {required / 60:.1f} min recovery "
                        f"minimum; turning back at sequence {turn} saves {saved / 60:.1f} min and the following "
                        f"bus reaches the turn-back in {wait / 60:.1f} min")
                    self._score(plan, st)
                    plan.feasible = not already
                    return plan
        # 5. Running early: hold to schedule at the timepoint (no early departures).
        if dev < -settings.on_time_early_seconds and opts.permits(ActionKind.HOLD):
            plan.constraints_checked.extend(["MAX_HOLD", "LAYOVER_MINIMUM", "PASSENGER_LEFT_BEHIND"])
            hold = clamp(-dev - settings.on_time_early_seconds, 0.0, float(opts.max_hold))
            slack = None if projected is None else projected - required
            if slack is not None:
                hold = min(hold, max(0.0, slack))
            # On headway-controlled (frequent) service a clock hold may never open a gap behind,
            # so it is additionally capped at the equal-headway bound.
            if pat.frequent and h_b is not None and h_f is not None:
                hold = min(hold, max(0.0, (h_b - h_f) / 2.0))
            if plan.load_factor > settings.hold_max_load_factor:
                plan.blocked_by.append("LOAD_ABOVE_HOLD_LIMIT")
            elif slack is not None and slack <= 0:
                plan.blocked_by.append("LAYOVER_BELOW_MINIMUM")
            elif hold >= 15.0:
                plan.kind = ActionKind.HOLD
                plan.hold_seconds = round(hold, 1)
                plan.control_seq = control_seq
                plan.seconds_recovered = hold
                plan.speed_advice = "EASE_OFF"
                plan.rationale.append(
                    f"{-dev / 60:.1f} min early; hold {hold:.0f} s toward the scheduled timepoint "
                    f"departure, capped by the equal-headway bound on frequent service"
                    if pat.frequent else
                    f"{-dev / 60:.1f} min early; hold {hold:.0f} s to the scheduled timepoint departure")
                self._score(plan, st)
                plan.feasible = not already
                return plan
        # 6. Everything else: speed and dwell advice, or nothing at all.
        if abs(dev) > settings.on_time_late_seconds and opts.permits(ActionKind.SPEED_DWELL_ADVICE):
            advice = "CLOSE_UP" if dev > 0 else "EASE_OFF"
            return self._advice(plan, st, dev, advice, already,
                                f"{dev / 60:.1f} min deviation is recoverable with dwell discipline alone")
        plan.rationale.append("headway and schedule are within tolerance")
        plan.feasible = False
        return plan

    def _advice(self, plan: "Plan", st: dict[str, Any], dev: float, advice: str, already: bool,
                why: str) -> "Plan":
        remaining = max(1, plan.pattern_stops_remaining)
        per_stop = clamp(abs(dev) / remaining, 0.0, settings.max_dwell_adjust_seconds)
        plan.kind = ActionKind.SPEED_DWELL_ADVICE
        plan.dwell_adjust = round(-per_stop if dev > 0 else per_stop, 1)
        plan.speed_advice = advice  # type: ignore[assignment]
        plan.seconds_recovered = per_stop * remaining
        plan.rationale.append(why)
        plan.rationale.append(
            f"adjust dwell by {plan.dwell_adjust:+.1f} s at each of the next {remaining} stops")
        self._score(plan, st)
        plan.feasible = not already
        return plan

    def _skippable(self, pat: Pattern, v: VehicleState, traj: Traj, ctx: dict[str, Any], opts: ActionOpts,
                   start: int) -> tuple[list[int], float, list[str]]:
        """Stops that may be skipped without stranding anyone, with the time recovered.

        A stop is skippable only when it is not a timepoint, not the terminal, carries no
        reported waiting rider, lift request or stop request, has a low boarding-activity
        index, is expected to produce less than one alighting from the modelled load, and is
        reached by the following bus inside the transfer-wait guarantee. Skipping recovers the
        dwell plus the TCQSM deceleration/acceleration stop penalty.
        """
        skips: list[int] = []
        saved = 0.0
        blocked: list[str] = []
        run = 0
        last = len(pat.stops) - 1
        band = self.band_for(self.snapshot)
        frac = self.alight_fraction.get(band, settings.default_alighting_fraction)
        for j in range(start, min(start + settings.express_window_stops, last)):
            stop = pat.stops[j]
            if len(skips) >= settings.max_skip_stops:
                break
            if stop.timepoint or j >= last:
                run = 0
                continue
            if stop.stop_id in opts.wheelchair:
                blocked.append("ADA_WHEELCHAIR_BOARDING_AT_STOP")
                run = 0
                continue
            if stop.stop_id in opts.waiting:
                blocked.append("RIDERS_WAITING_AT_STOP")
                run = 0
                continue
            if stop.stop_id in opts.alighting:
                blocked.append("ALIGHTING_REQUESTED_AT_STOP")
                run = 0
                continue
            if stop.activity_index > settings.express_max_activity_index:
                run = 0
                continue
            load = traj.loads.get(j - 1, traj.loads.get(v.last_stop_sequence, 0.0))
            if frac * stop.activity_index * load >= settings.express_max_expected_alightings:
                blocked.append("ALIGHTING_RIDERS_EXPECTED")
                run = 0
                continue
            if run >= settings.max_consecutive_skips:
                run = 0
                continue
            wait = self._transfer_wait(ctx, pat, v.vehicle_id, j, traj)
            if wait is None or wait > opts.max_transfer_wait:
                blocked.append("STRANDING_RISK_NO_FOLLOWING_BUS")
                run = 0
                continue
            skips.append(j)
            saved += traj.dwells.get(j, 0.0) + settings.express_stop_penalty_seconds
            run += 1
        if not skips and not blocked:
            blocked.append("NO_LOW_DEMAND_STOP_TO_SKIP")
        return (skips, saved, sorted(set(blocked)))

    def _transfer_wait(self, ctx: dict[str, Any], pat: Pattern, vid: str, seq: int,
                       traj: Traj) -> float | None:
        """How long a rider left at `seq` waits for the following bus, in seconds."""
        follower = ctx["follower_of"].get(vid)
        if follower is None or seq not in traj.arrs:
            return None
        ftraj = ctx["trajs"][follower]
        if seq not in ftraj.arrs:
            return None
        return max(0.0, (ftraj.arrs[seq] - traj.arrs[seq]).total_seconds())

    def _score(self, plan: "Plan", st: dict[str, Any]) -> None:
        """Passenger benefit: the change in EWT across the route, times hourly boardings.

        The route's forward-headway vector is edited by this action's effect and EWT is
        recomputed. A schedule-driven hold can show a negative benefit on this scale, because
        regularity and clock adherence are different objectives.
        """
        before = list(st["headways"])
        after = list(before)
        h_f = plan.h_f
        i = plan.headway_index
        if h_f is not None and 0 <= i < len(after):
            if plan.kind is ActionKind.HOLD:
                after[i] = h_f + plan.hold_seconds
                if i + 1 < len(after):
                    after[i + 1] = max(0.0, after[i + 1] - plan.hold_seconds)
            elif plan.kind is ActionKind.INSERT_STANDBY:
                after[i] = h_f / 2.0
                after.insert(i, h_f / 2.0)
            elif plan.kind in (ActionKind.EXPRESS, ActionKind.SPEED_DWELL_ADVICE):
                shift = min(plan.seconds_recovered, after[i])
                after[i] = after[i] - shift
                if i + 1 < len(after):
                    after[i + 1] = after[i + 1] + shift
            elif plan.kind is ActionKind.SHORT_TURN:
                merged = after[i] + (after[i + 1] if i + 1 < len(after) else 0.0)
                after = after[:i] + [merged] + after[i + 2:]
        _, _, _, ewt_before = excess_wait(before)
        _, _, _, ewt_after = excess_wait(after)
        plan.ewt_before = ewt_before
        plan.ewt_after = ewt_after
        plan.pax_seconds = round((ewt_before - ewt_after) * st["boardings_per_hour"], 1)
        if plan.kind is ActionKind.HOLD and h_f is not None:
            plan.expected_h_f = round(h_f + plan.hold_seconds, 1)
            plan.expected_h_b = None if plan.h_b is None else round(max(0.0, plan.h_b - plan.hold_seconds), 1)
        elif plan.kind is ActionKind.INSERT_STANDBY and h_f is not None:
            plan.expected_h_f = round(h_f / 2.0, 1)
        elif plan.kind is ActionKind.EXPRESS and h_f is not None:
            plan.expected_h_f = round(max(0.0, h_f - plan.seconds_recovered), 1)

    # ----------------------------------------------------------------- commit
    def commit(self, plans: list["Plan"], actor: str) -> list[str]:
        """All-or-nothing application of the feasible actions under the engine lock."""
        with self.lock:
            clash = sorted({p.vehicle_id for p in plans if p.vehicle_id in self.controls})
            if clash:
                raise api_error(409, "CONTROL_ALREADY_ACTIVE",
                                "These vehicles already carry a committed control action.", {"vehicles": clash[:20]})
            taken = [p.standby_vehicle_id for p in plans if p.standby_vehicle_id]
            if len(set(taken)) != len(taken) or any(not self.spare_available.get(s) for s in taken):
                raise api_error(409, "STANDBY_UNAVAILABLE", "A standby bus was taken by another request.",
                                {"standby": sorted(set(taken))})
            applied: list[str] = []
            now = utcnow()
            for p in plans:
                pat = self.patterns[(p.vehicle.route_id, p.vehicle.direction_id)]
                self.controls[p.vehicle_id] = ActiveControl(
                    action_id=p.action_id, kind=p.kind, applied_at_utc=now,
                    control_stop_sequence=p.control_seq, hold_seconds=p.hold_seconds,
                    skip_stop_ids=[pat.stops[s].stop_id for s in p.skip_seqs],
                    standby_vehicle_id=p.standby_vehicle_id, actor=actor)
                if p.skip_seqs:
                    self.skips[p.vehicle_id] = set(p.skip_seqs)
                if p.turnback_seq is not None:
                    self.short_turns[p.vehicle_id] = p.turnback_seq
                if p.standby_vehicle_id:
                    self.spare_available[p.standby_vehicle_id] = False
                    self.dispatches.append({"action_id": p.action_id, "standby_vehicle_id": p.standby_vehicle_id,
                                            "route_id": p.vehicle.route_id, "direction_id": p.vehicle.direction_id,
                                            "deadhead_minutes": p.deadhead_minutes, "dispatched_at_utc": iso(now)})
                applied.append(p.action_id)
            self.invalidate()
            return applied


class Plan:
    """A candidate control action before it becomes a response row."""

    def __init__(self, vid: str, v: VehicleState, trip: Trip, pat: Pattern, h_f: float | None,
                 h_b: float | None, scheduled: float, status: HeadwayStatus, load_factor: float) -> None:
        self.action_id = "ACT-" + hashlib.sha256(
            f"{vid}|{trip.trip_id}|{v.avl_timestamp_utc.isoformat()}".encode()).hexdigest()[:12].upper()
        self.vehicle_id = vid
        self.vehicle = v
        self.trip = trip
        self.pattern = pat
        self.h_f = h_f
        self.h_b = h_b
        self.scheduled = scheduled
        self.status = status
        self.load_factor = load_factor
        self.kind = ActionKind.NO_ACTION
        self.feasible = False
        self.hold_seconds = 0.0
        self.skip_seqs: list[int] = []
        self.turnback_seq: int | None = None
        self.standby_vehicle_id: str | None = None
        self.standby_garage_id: str | None = None
        self.deadhead_minutes: float | None = None
        self.dwell_adjust = 0.0
        self.speed_advice: str = "MAINTAIN"
        self.control_seq: int | None = None
        self.seconds_recovered = 0.0
        self.pax_seconds = 0.0
        self.ewt_before = 0.0
        self.ewt_after = 0.0
        self.expected_h_f: float | None = None
        self.expected_h_b: float | None = None
        self.headway_index = -1
        self.required_layover = 0.0
        self.scheduled_layover = 0.0
        self.projected_layover: float | None = None
        self.rationale: list[str] = []
        self.constraints_checked: list[str] = []
        self.blocked_by: list[str] = []
        self.pattern_stops_remaining = max(1, len(pat.stops) - 1 - v.last_stop_sequence)

    def to_out(self, committed: bool, priority: int) -> ControlActionOut:
        stops = self.pattern.stops
        return ControlActionOut(
            action_id=self.action_id, kind=self.kind, feasible=self.feasible, priority=priority,
            vehicle_id=self.vehicle_id, trip_id=self.trip.trip_id, route_id=self.vehicle.route_id,
            direction_id=self.vehicle.direction_id, headway_status=self.status,
            forward_headway_seconds=None if self.h_f is None else round(self.h_f, 1),
            backward_headway_seconds=None if self.h_b is None else round(self.h_b, 1),
            scheduled_headway_seconds=int(self.scheduled), control_stop_sequence=self.control_seq,
            control_stop_id=stops[self.control_seq].stop_id if self.control_seq is not None else None,
            control_stop_name=stops[self.control_seq].name if self.control_seq is not None else None,
            hold_seconds=self.hold_seconds, skip_stop_ids=[stops[s].stop_id for s in self.skip_seqs],
            skip_stop_sequences=self.skip_seqs,
            turnback_stop_id=stops[self.turnback_seq].stop_id if self.turnback_seq is not None else None,
            standby_vehicle_id=self.standby_vehicle_id, standby_garage_id=self.standby_garage_id,
            deadhead_minutes=self.deadhead_minutes, dwell_adjust_seconds_per_stop=self.dwell_adjust,
            speed_advice=self.speed_advice,  # type: ignore[arg-type]
            estimated_seconds_recovered=round(self.seconds_recovered, 1),
            expected_forward_headway_seconds=self.expected_h_f,
            expected_backward_headway_seconds=self.expected_h_b,
            pax_seconds_saved_per_hour=self.pax_seconds,
            scheduled_layover_seconds=round(self.scheduled_layover, 1),
            projected_layover_seconds=None if self.projected_layover is None else round(self.projected_layover, 1),
            required_layover_seconds=round(self.required_layover, 1), load_factor=self.load_factor,
            rationale=self.rationale, constraints_checked=self.constraints_checked,
            blocked_by=sorted(set(self.blocked_by)), committed=committed)


def iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


# =========================================================================== #
# App wiring                                                                  #
# =========================================================================== #
class AppState:
    engine: Engine
    idempotency: IdempotencyCache
    started_at: datetime


state = AppState()


@asynccontextmanager
async def lifespan(_: FastAPI):
    raw = load_dataset(settings.dataset_path)
    state.engine = Engine(Network.model_validate(raw["network"]), parse_rows(Route, raw, "routes"),
                          parse_rows(Trip, raw, "trips"), parse_rows(SpareVehicle, raw, "spare_vehicles"),
                          parse_rows(VehicleState, raw, "vehicle_states"), raw.get("metadata", {}))
    state.idempotency = IdempotencyCache()
    state.started_at = utcnow()
    logger.info("Loaded %d vehicles on %d route directions; dwell calibration %s",
                len(state.engine.vehicles), len(state.engine.patterns), state.engine.calibration["samples"])
    yield


app = FastAPI(title=settings.app_name, version=settings.app_version, lifespan=lifespan,
              responses={401: {"model": ErrorEnvelope}, 422: {"model": ErrorEnvelope}, 429: {"model": ErrorEnvelope}})
install_infra(app)


@app.get("/health", tags=["ops"])
def health() -> dict[str, Any]:
    engine = state.engine
    return {"status": "ok", "version": settings.app_version, "vehicles": len(engine.vehicles),
            "routes": len(engine.routes), "route_directions": len(engine.patterns), "trips": len(engine.trips),
            "snapshot_utc": iso(engine.snapshot),
            "data_age_seconds": int((utcnow() - engine.snapshot).total_seconds()),
            "active_controls": len(engine.controls),
            "standby_available": sum(1 for ok in engine.spare_available.values() if ok),
            "dwell_calibration_samples": engine.calibration["samples"],
            "uptime_seconds": int((utcnow() - state.started_at).total_seconds())}


@app.get("/api/v1/routes/arrivals", response_model=ArrivalPage, tags=["arrivals"])
def route_arrivals(
    _: Annotated[str, Depends(require_api_key)],
    route_id: Annotated[list[str] | None, Query(max_length=40)] = None,
    direction_id: Annotated[int | None, Query(ge=0, le=1)] = None,
    vehicle_id: Annotated[str | None, Query(max_length=20)] = None,
    trip_id: Annotated[str | None, Query(max_length=24)] = None,
    headway_status: Annotated[list[HeadwayStatus] | None, Query()] = None,
    schedule_status: Annotated[list[ScheduleStatus] | None, Query()] = None,
    recommended_action: Annotated[list[ActionKind] | None, Query()] = None,
    needs_intervention: Annotated[bool | None, Query()] = None,
    min_load_factor: Annotated[float | None, Query(ge=0, le=3)] = None,
    min_severity: Annotated[float | None, Query(ge=0, le=100)] = None,
    horizon_minutes: Annotated[int, Query(ge=1, le=180)] = 30,
    max_stops: Annotated[int, Query(ge=0, le=60)] = 6,
    sort_by: Annotated[Literal["severity", "schedule_deviation", "headway_ratio", "load_factor",
                               "excess_wait", "vehicle_id"], Query()] = "severity",
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=200)] = 50,
) -> ArrivalPage:
    engine = state.engine
    ctx = engine.snapshot_view()
    routes = {r.upper() for r in route_id} if route_id else None
    if routes:
        unknown = sorted(r for r in routes if r not in engine.routes)
        if unknown:
            raise api_error(404, "ROUTE_NOT_FOUND", "Unknown route_id filter.",
                            {"unknown": unknown, "known_sample": sorted(engine.routes)[:10]})
    statuses = set(headway_status) if headway_status else None
    sstatuses = set(schedule_status) if schedule_status else None
    actions = set(recommended_action) if recommended_action else None
    rows: list[ArrivalView] = []
    for view in ctx["views"].values():
        if routes and view.route_id not in routes:
            continue
        if direction_id is not None and view.direction_id != direction_id:
            continue
        if vehicle_id and view.vehicle_id != vehicle_id:
            continue
        if trip_id and view.trip_id != trip_id:
            continue
        if statuses and view.headway.headway_status not in statuses:
            continue
        if sstatuses and view.schedule_status not in sstatuses:
            continue
        if actions and view.recommended_action not in actions:
            continue
        if needs_intervention is not None and view.needs_intervention != needs_intervention:
            continue
        if min_load_factor is not None and view.load_factor < min_load_factor:
            continue
        if min_severity is not None and view.severity_score < min_severity:
            continue
        rows.append(view)
    keys: dict[str, Any] = {
        "severity": lambda v: (-v.severity_score, v.vehicle_id),
        "schedule_deviation": lambda v: (-v.schedule_deviation_seconds, v.vehicle_id),
        "headway_ratio": lambda v: (v.headway.headway_ratio if v.headway.headway_ratio is not None else 1e9,
                                    v.vehicle_id),
        "load_factor": lambda v: (-v.load_factor, v.vehicle_id),
        "excess_wait": lambda v: (-(v.headway.pattern_excess_wait_seconds or 0.0), v.vehicle_id),
        "vehicle_id": lambda v: v.vehicle_id}
    rows.sort(key=keys[sort_by])
    window, meta = paginate(rows, page, page_size)
    horizon = engine.snapshot + timedelta(minutes=horizon_minutes)
    trimmed = [v.model_copy(update={"predictions": [p for p in v.predictions
                                                    if p.predicted_arrival_utc <= horizon][:max_stops]})
               for v in window]
    return ArrivalPage(as_of=engine.snapshot,
                       data_age_seconds=int((utcnow() - engine.snapshot).total_seconds()),
                       data=trimmed, pagination=meta, summary=_summary(engine, ctx, rows))


def _summary(engine: Engine, ctx: dict[str, Any], rows: list[ArrivalView]) -> dict[str, Any]:
    by_headway = {s.value: sum(1 for v in rows if v.headway.headway_status is s) for s in HeadwayStatus}
    by_schedule = {s.value: sum(1 for v in rows if v.schedule_status is s) for s in ScheduleStatus}
    by_action = {k.value: sum(1 for v in rows if v.recommended_action is k) for k in ActionKind}
    tp_obs = sum(v.timepoints_observed for v in rows)
    tp_on = sum(v.timepoints_on_time for v in rows)
    scope = {(v.route_id, v.direction_id) for v in rows}
    health = []
    for key in sorted(scope):
        st = ctx["pstates"].get(key)
        if not st or not st["headways"]:
            continue
        pat = engine.patterns[key]
        health.append({"route_id": key[0], "route_short_name": pat.short_name, "direction_id": key[1],
                       "headsign": pat.headsign, "vehicles": len(st["order"]),
                       "scheduled_headway_s": int(st["scheduled_headway_s"]),
                       "mean_headway_s": round(st["mean_headway_s"], 1), "headway_cv": round(st["cv"], 3),
                       "average_wait_s": round(st["awt_s"], 1), "scheduled_wait_s": round(st["swt_s"], 1),
                       "excess_wait_s": round(st["ewt_s"], 1),
                       "excess_wait_pax_minutes_per_hour": round(
                           st["ewt_s"] * st["boardings_per_hour"] / 60.0, 1)})
    health.sort(key=lambda h: -h["excess_wait_s"])
    segments = []
    for (rid, did, seq), excesses in ctx["segments"].items():
        if len(excesses) < 3 or (rid, did) not in scope:
            continue
        pat = engine.patterns[(rid, did)]
        segments.append({"route_id": rid, "route_short_name": pat.short_name, "direction_id": did,
                         "from_stop_id": pat.stops[seq].stop_id, "from_stop_name": pat.stops[seq].name,
                         "to_stop_id": pat.stops[seq + 1].stop_id, "observations": len(excesses),
                         "mean_excess_run_time_s": round(statistics.fmean(excesses), 1),
                         "median_run_time_s": pat.segments[seq].median_s.get(engine.band_for(engine.snapshot), 0.0)})
    segments.sort(key=lambda s: -s["mean_excess_run_time_s"])
    needing = sorted((v for v in rows if v.needs_intervention), key=lambda v: -v.severity_score)
    fleet_headways = [h for key in scope for h in ctx["pstates"].get(key, {}).get("headways", [])]
    mean, cv, awt, ewt = excess_wait(fleet_headways)
    return {
        "vehicles": len(rows), "route_directions": len(scope), "band": engine.band_for(engine.snapshot),
        "on_time_performance": round(tp_on / tp_obs, 4) if tp_obs else None,
        "on_time_definition": f"-{settings.on_time_early_seconds}s to +{settings.on_time_late_seconds}s "
                              f"at timepoints",
        "timepoint_arrivals_observed": tp_obs,
        "by_headway_status": by_headway, "by_schedule_status": by_schedule, "by_recommended_action": by_action,
        "mean_headway_s": round(mean, 1), "headway_cv": round(cv, 3),
        "average_wait_s": round(awt, 1), "excess_wait_s": round(ewt, 1),
        "mean_prediction_sigma_s": round(statistics.fmean(
            [p.prediction_sigma_seconds for v in rows for p in v.predictions[:6]] or [0.0]), 1),
        "mean_schedule_deviation_s": round(statistics.fmean([v.schedule_deviation_seconds for v in rows] or [0.0]), 1),
        "mean_load_factor": round(statistics.fmean([v.load_factor for v in rows] or [0.0]), 3),
        "worst_route_health": health[:5], "worst_segments": segments[:5],
        "buses_needing_intervention": len(needing),
        "intervention_queue": [{"vehicle_id": v.vehicle_id, "route_id": v.route_id,
                                "direction_id": v.direction_id, "severity": v.severity_score,
                                "headway_status": v.headway.headway_status.value,
                                "forward_headway_s": v.headway.forward_headway_seconds,
                                "schedule_deviation_s": v.schedule_deviation_seconds,
                                "load_factor": v.load_factor,
                                "recommended_action": v.recommended_action.value,
                                "reasons": v.intervention_reasons} for v in needing[:10]],
        "active_controls": len(engine.controls),
        "standby_available": sum(1 for ok in engine.spare_available.values() if ok),
        "dwell_calibration": engine.calibration,
    }


@app.post("/api/v1/service/control", response_model=ControlResponse, tags=["control"])
def service_control(req: ControlRequest, actor: Annotated[str, Depends(require_api_key)]) -> ControlResponse:
    fingerprint = hashlib.sha256(req.model_dump_json().encode()).hexdigest()
    cached = state.idempotency.get(str(req.request_id))
    if cached is not None:
        prior_fp, prior = cached
        if prior_fp != fingerprint:
            raise api_error(409, "IDEMPOTENCY_KEY_REUSED", "This request_id was used with a different payload.")
        return prior.model_copy(update={"idempotent_replay": True})
    engine = state.engine
    with engine.lock:
        ctx = engine.snapshot_view()
        if req.route_id is not None and req.route_id not in engine.routes:
            raise api_error(404, "ROUTE_NOT_FOUND", "Unknown route_id.", {"route_id": req.route_id})
        if req.vehicle_ids:
            unknown = sorted({v for v in req.vehicle_ids if v not in engine.vehicles})
            if unknown:
                raise api_error(404, "VEHICLE_NOT_FOUND", "Unknown vehicle ids.", {"unknown": unknown[:20]})
            targets = list(dict.fromkeys(req.vehicle_ids))
        else:
            targets = [vid for vid, v in engine.vehicles.items() if v.route_id == req.route_id
                       and (req.direction_id is None or v.direction_id == req.direction_id)]
            if not targets:
                raise api_error(404, "NO_VEHICLES_IN_SCOPE", "No in-service vehicles match the scope.",
                                {"route_id": req.route_id, "direction_id": req.direction_id})
        if len(targets) > settings.max_control_vehicles:
            raise api_error(413, "TOO_MANY_VEHICLES",
                            f"At most {settings.max_control_vehicles} vehicles per control request.",
                            {"requested": len(targets)})
        known_stops = {s.stop_id for pat in engine.patterns.values() for s in pat.stops}
        bad = sorted({s for s in list(req.wheelchair_boarding_stop_ids) + list(req.passengers_waiting_stop_ids)
                      + list(req.alighting_request_stop_ids) if s not in known_stops})
        if bad:
            raise api_error(422, "UNKNOWN_STOP_ID", "Stop ids are not part of the network.", {"unknown": bad[:20]})
        unknown_break = sorted({v for v in req.break_due_vehicle_ids if v not in engine.vehicles})
        if unknown_break:
            raise api_error(404, "VEHICLE_NOT_FOUND", "Unknown break_due_vehicle_ids.",
                            {"unknown": unknown_break[:20]})
        opts = ActionOpts(req)
        reserved: set[str] = set()
        plans = [engine.plan(vid, ctx, opts, reserved) for vid in targets]
        actionable = [p for p in plans if p.kind is not ActionKind.NO_ACTION]
        actionable.sort(key=lambda p: (not p.feasible, -p.pax_seconds, -p.seconds_recovered, p.vehicle_id))
        shown = actionable[:req.max_actions]
        committed_ids: list[str] = []
        if req.mode == "COMMIT":
            doable = [p for p in shown if p.feasible]
            if not doable:
                held = [p.vehicle_id for p in shown if "CONTROL_ALREADY_ACTIVE" in p.blocked_by]
                if shown and len(held) == len(shown):
                    raise api_error(409, "CONTROL_ALREADY_ACTIVE",
                                    "Every vehicle in scope already carries a committed control action.",
                                    {"vehicles": sorted(held)[:20]})
                raise api_error(409, "NO_FEASIBLE_ACTION", "No feasible control action to commit.",
                                {"blocked": sorted({b for p in shown for b in p.blocked_by})[:10]})
            committed_ids = engine.commit(doable, actor)
        out = [p.to_out(p.action_id in committed_ids, i + 1) for i, p in enumerate(shown)]
        if req.include_no_action:
            out += [p.to_out(False, len(out) + i + 1) for i, p in enumerate(p2 for p2 in plans
                                                                            if p2.kind is ActionKind.NO_ACTION)]
        by_kind = {k.value: sum(1 for p in shown if p.kind is k) for k in ActionKind}
        response = ControlResponse(
            request_id=req.request_id, idempotent_replay=False, mode=req.mode, as_of=engine.snapshot,
            vehicles_evaluated=len(plans), actions=out, committed_action_ids=committed_ids,
            summary={"by_kind": by_kind, "feasible": sum(1 for p in shown if p.feasible),
                     "blocked": sum(1 for p in shown if not p.feasible),
                     "blocked_reasons": {r: sum(1 for p in shown if r in p.blocked_by)
                                         for r in sorted({b for p in shown for b in p.blocked_by})},
                     "no_action": sum(1 for p in plans if p.kind is ActionKind.NO_ACTION),
                     "total_seconds_recovered": round(sum(p.seconds_recovered for p in shown if p.feasible), 1),
                     "pax_seconds_saved_per_hour": round(sum(p.pax_seconds for p in shown if p.feasible), 1),
                     "hold_seconds_total": round(sum(p.hold_seconds for p in shown if p.feasible), 1),
                     "stops_skipped": sum(len(p.skip_seqs) for p in shown if p.feasible),
                     "standby_buses_used": sum(1 for p in shown if p.feasible and p.standby_vehicle_id),
                     "standby_available_after": sum(1 for ok in engine.spare_available.values() if ok),
                     "max_hold_seconds": opts.max_hold, "min_layover_seconds": opts.min_layover})
    state.idempotency.put(str(req.request_id), (fingerprint, response))
    logger.info("control %s mode=%s scope=%s vehicles=%d actions=%d committed=%d pax_s=%.0f actor=%s",
                req.request_id, req.mode, req.route_id or "vehicle-list", len(plans), len(out),
                len(committed_ids), response.summary["pax_seconds_saved_per_hour"], actor)
    return response


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000)
