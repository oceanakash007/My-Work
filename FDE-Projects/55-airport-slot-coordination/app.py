"""
app.py -- Airport Slot Coordination: Declared Capacity, Historic Precedence &
    Seasonal Allocation
=============================================================================

A service over one season's slot filing at 24 Level 3 coordinated airports: 7,000
requests from 90 carriers, flying 32 real aircraft types, against declared capacities
expressed as rolling limits on arrivals, departures, total movements, terminal
passengers and stands.

A slot is not a takeoff time. It is permission to use the whole of an airport's
infrastructure on a day of the week, for a time, across a season -- and almost every
rule that matters attaches to a *series* of them rather than to any one movement. Five
or more slots at the same time on the same day of the week, regularly distributed
through the season, make a series. A series operated at least eighty per cent of the
time keeps its place next equivalent season; one that was not goes into the pool, and
half of what is in the pool is offered to new entrants first. A carrier holding fewer
than five slots at an airport on a day is a new entrant on that day, however large it
is elsewhere.

The service does three things with that. It tests each request against the rules:
whether it is a series at all, whether the historic precedence it claims survives the
eighty per cent test, whether its new entrant claim is true, whether the time it asks
for is on the coordination grid, inside the operating hours, outside the night period
or inside the night quota, and whether the aircraft fits the aerodrome's reference
code. It measures the submitted schedule against the declared capacity on rolling
windows rather than clock hours, because a limit that only bites on the hour is a limit
an airline schedules around. And it runs the allocation in the order the regulation
sets, offering a retimed slot where the requested one will not fit and saying which
constraint refused it.

The standards implemented are the IATA/ACI/WWACG Worldwide Airport Slot Guidelines and
Council Regulation (EEC) No 95/93 as amended -- Article 2(m) on a series, Article 8(2)
on historic precedence, Article 10(2) on utilisation and Article 10(6) on the new
entrant reservation.

Endpoints
---------
GET  /api/v1/slots/requests     Per request: the series test, the historic
                                entitlement, the new entrant test, the capacity
                                windows it sits in, and the local rules it meets or
                                breaks.
POST /api/v1/slots/allocate     Run the coordination for one airport in the
                                regulation's priority order; SIMULATE or COMMIT.
GET  /api/v1/airports/capacity  Declared capacity against submitted demand, by
                                airport and day of the week.
GET  /health                    Liveness and readiness.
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
DEV_API_KEY = "dev-slotco-key-change-me"
CENT = Decimal("0.01")


class ServiceSettings(BaseSettings):
    """Common runtime settings. Every field can be overridden with ``SLOTCO_<FIELD_NAME>``."""

    model_config = SettingsConfigDict(env_prefix="SLOTCO_", env_file=".env", extra="ignore")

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
        logging.getLogger("security").warning("Default development API key is active -- set SLOTCO_API_KEYS.")


class Settings(ServiceSettings):
    app_name: str = ("Airport Slot Coordination: Declared Capacity, Historic "
                     "Precedence & Seasonal Allocation")
    dataset_path: Path = BASE_DIR / "slot_coordination.json"
    max_allocation_requests: int = Field(default=1200, ge=1, le=20_000)


settings = Settings()
logger = configure_logging("slotco")

FLAGS = {
    "NOT_A_SERIES": "Fewer slots than a series needs, so nothing in the regulation "
                    "that attaches to a series applies to it.",
    "SERIES_NOT_CONTIGUOUS": "The request has a hole in the middle of its period, so "
                             "it is not one series regularly distributed through the "
                             "season.",
    "HISTORIC_CLAIM_WITHOUT_PRIOR_SERIES": "Historic precedence is claimed with no "
                                           "series in the equivalent season to claim "
                                           "it from.",
    "HISTORIC_PRECEDENCE_CONFIRMED": "The equivalent season's series was operated "
                                     "above the threshold and the same slots are "
                                     "asked for again.",
    "CHANGE_TO_HISTORIC_REQUESTED": "The entitlement holds but the request is not for "
                                    "the same slots, so it ranks below an unchanged "
                                    "historic.",
    "HISTORIC_PRECEDENCE_LOST": "The equivalent season's series failed the "
                                "utilisation test, so the slots go to the pool.",
    "UTILISATION_BELOW_THRESHOLD": "The series was operated less than eighty per cent "
                                   "of the time it was allocated.",
    "NEW_ENTRANT_QUALIFIED": "The carrier would hold fewer than five slots at this "
                             "airport on this day, so it is a new entrant here.",
    "NEW_ENTRANT_CLAIM_INVALID": "The carrier would hold five or more slots at this "
                                 "airport on a day it is asking for.",
    "ARRIVAL_CAPACITY_EXCEEDED": "A rolling window containing this request is over "
                                 "the declared arrival limit.",
    "DEPARTURE_CAPACITY_EXCEEDED": "A rolling window containing this request is over "
                                   "the declared departure limit.",
    "MOVEMENT_CAPACITY_EXCEEDED": "A rolling window containing this request is over "
                                  "the declared total movement limit.",
    "TERMINAL_CAPACITY_EXCEEDED": "The passengers in a rolling window are over what "
                                  "the terminal is declared to handle.",
    "STAND_CAPACITY_EXCEEDED": "More aircraft would be on stand at once than the "
                               "coordinator has stands for.",
    "WIDE_BODY_STAND_CAPACITY_EXCEEDED": "More wide-body aircraft would be on stand at "
                                         "once than there are stands that take them.",
    "NIGHT_PERIOD_CLOSED": "The time asked for is inside a night period in which the "
                           "airport takes no movements at all.",
    "NIGHT_QUOTA_EXCEEDED": "The night's quota count is over the nightly allowance.",
    "NIGHT_MOVEMENT_LIMIT_EXCEEDED": "The night's movements are over the nightly "
                                     "allowance.",
    "OUTSIDE_OPERATING_HOURS": "The time asked for is outside the hours the airport "
                               "is open.",
    "TIME_NOT_ON_COORDINATION_GRID": "Slots are held on a grid; this time is not on "
                                     "it.",
    "AERODROME_CODE_EXCEEDED": "The aircraft's code letter is larger than the "
                               "aerodrome is certified for.",
    "SLOT_PERFORMANCE_POOR": "Last season's series was operated outside its slot more "
                             "often than the tolerance allows.",
    "INTENTIONAL_OFF_SLOT_SUSPECTED": "Last season's operations were off-slot in one "
                                      "direction systematically, which is a different "
                                      "finding from being late.",
    "TURNAROUND_BELOW_MINIMUM": "The paired arrival and departure leave less time on "
                                "stand than the aircraft type needs.",
    "DUPLICATE_REQUEST": "The same carrier has filed this airport, movement, time, "
                         "days and period more than once.",
}

SEVERITY_OF_FLAG = {
    "NIGHT_PERIOD_CLOSED": "CRITICAL", "OUTSIDE_OPERATING_HOURS": "CRITICAL",
    "AERODROME_CODE_EXCEEDED": "CRITICAL",
    "TIME_NOT_ON_COORDINATION_GRID": "CRITICAL",
    "HISTORIC_CLAIM_WITHOUT_PRIOR_SERIES": "HIGH",
    "HISTORIC_PRECEDENCE_LOST": "HIGH", "NEW_ENTRANT_CLAIM_INVALID": "HIGH",
    "MOVEMENT_CAPACITY_EXCEEDED": "HIGH", "ARRIVAL_CAPACITY_EXCEEDED": "HIGH",
    "DEPARTURE_CAPACITY_EXCEEDED": "HIGH", "NIGHT_QUOTA_EXCEEDED": "HIGH",
    "NIGHT_MOVEMENT_LIMIT_EXCEEDED": "HIGH", "DUPLICATE_REQUEST": "HIGH",
    "TURNAROUND_BELOW_MINIMUM": "MEDIUM", "TERMINAL_CAPACITY_EXCEEDED": "MEDIUM",
    "STAND_CAPACITY_EXCEEDED": "MEDIUM",
    "WIDE_BODY_STAND_CAPACITY_EXCEEDED": "MEDIUM",
    "SLOT_PERFORMANCE_POOR": "MEDIUM",
    "INTENTIONAL_OFF_SLOT_SUSPECTED": "MEDIUM", "NOT_A_SERIES": "MEDIUM",
    "SERIES_NOT_CONTIGUOUS": "MEDIUM", "UTILISATION_BELOW_THRESHOLD": "MEDIUM",
    "HISTORIC_PRECEDENCE_CONFIRMED": "LOW",
    "CHANGE_TO_HISTORIC_REQUESTED": "LOW", "NEW_ENTRANT_QUALIFIED": "LOW",
}
SEVERITY_RANK = {"CRITICAL": 4, "HIGH": 3, "MEDIUM": 2, "LOW": 1}

# A request carrying one of these cannot be allocated at any time, because the
# obstacle is not congestion -- it is the aircraft, the clock or the filing.
UNALLOCATABLE_FLAGS = ("NIGHT_PERIOD_CLOSED", "OUTSIDE_OPERATING_HOURS",
                       "AERODROME_CODE_EXCEEDED", "TIME_NOT_ON_COORDINATION_GRID",
                       "DUPLICATE_REQUEST")

CODE_LETTER_ORDER = {"A": 1, "B": 2, "C": 3, "D": 4, "E": 5, "F": 6}
GRID_POINTS_PER_DAY = 1440


# =========================================================================== #
# Dataset models                                                              #
# =========================================================================== #
class Policy(StrictModel):
    name: str
    standard: str
    as_of_utc: datetime
    season: str
    season_start: date
    season_end: date
    season_days: int = Field(ge=1)
    equivalent_season: str
    series_minimum_slots: int = Field(ge=1)
    historic_utilisation_threshold: float = Field(gt=0, le=1)
    new_entrant_slot_limit: int = Field(ge=1)
    new_entrant_pool_share: float = Field(gt=0, le=1)
    coordination_grid_minutes: int = Field(ge=1, le=60)
    rolling_windows_minutes: list[int] = Field(min_length=1)
    retiming_tolerance_minutes: int = Field(ge=0, le=720)
    off_slot_tolerance_minutes: int = Field(ge=0)
    off_slot_rate_limit: float = Field(gt=0, le=1)
    intentional_off_slot_bias_minutes: float = Field(gt=0)
    intentional_off_slot_share: float = Field(gt=0, le=1)
    passengers_per_seat: float = Field(gt=0, le=1)
    stand_occupancy_hours: float = Field(gt=0)
    allocation_priority: list[str] = Field(min_length=1)
    notes: str

    @field_validator("as_of_utc")
    @classmethod
    def _aware(cls, value: datetime) -> datetime:
        return require_aware(value, "as_of_utc")


class Airport(StrictModel):
    icao: str
    iata: str
    name: str
    city: str
    country: str
    runways: int = Field(ge=1)
    reference_code: Literal["A", "B", "C", "D", "E", "F"]
    coordination_level: int = Field(ge=1, le=3)
    movements_per_hour: int = Field(gt=0)
    arrivals_per_hour: int = Field(gt=0)
    departures_per_hour: int = Field(gt=0)
    movements_per_day: int = Field(gt=0)
    terminal_passengers_per_hour: int = Field(gt=0)
    stands: int = Field(gt=0)
    wide_body_stands: int = Field(ge=0)
    coordinated_stands: int = Field(gt=0)
    coordinated_wide_body_stands: int = Field(gt=0)
    open_hour: float = Field(ge=0, le=24)
    close_hour: float = Field(ge=0, le=24)
    night_period_start: float = Field(ge=0, le=24)
    night_period_end: float = Field(ge=0, le=24)
    night_quota_count_season: int = Field(ge=0)
    night_movements_season: int = Field(ge=0)
    night_quota_count_per_night: float = Field(ge=0)
    night_movements_per_night: float = Field(ge=0)
    note: str


class AircraftType(StrictModel):
    aircraft_type: str
    name: str
    seats: int = Field(gt=0)
    mtow_tonnes: float = Field(gt=0)
    wake_category: Literal["L", "M", "H", "J"]
    code_letter: Literal["A", "B", "C", "D", "E", "F"]
    quota_count_day: float = Field(ge=0)
    quota_count_night: float = Field(ge=0)
    minimum_ground_minutes: int = Field(gt=0)
    note: str


class Airline(StrictModel):
    airline_id: str
    name: str
    designator: str
    business_model: str
    home_country: str
    note: str


class HistoricSeries(StrictModel):
    historic_series_id: str
    season: str
    airport_icao: str
    airline_id: str
    movement: Literal["ARR", "DEP"]
    slot_time: str = Field(pattern=r"^[0-2][0-9]:[0-5][0-9]$")
    days_of_week: list[int] = Field(min_length=1)
    slots_allocated: int = Field(gt=0)
    slots_operated: int = Field(ge=0)


class SlotRequest(StrictModel):
    request_id: str
    rotation_id: str
    rotation_request_ids: list[str] = Field(min_length=1)
    airport_icao: str
    airline_id: str
    flight_number: str
    movement: Literal["ARR", "DEP"]
    requested_time: str = Field(pattern=r"^[0-2][0-9]:[0-5][0-9]$")
    days_of_week: list[int] = Field(min_length=1)
    period_start: date
    period_end: date
    excluded_periods: list[list[str]]
    aircraft_type: str
    seats: int = Field(gt=0)
    service_type: str
    terminal: str
    claims_historic_precedence: bool
    historic_series_id: str | None = None
    claims_new_entrant: bool
    prior_season_slots_operated: int = Field(ge=0)
    prior_season_off_slot_count: int = Field(ge=0)
    prior_season_mean_deviation_minutes: float
    synthetic_scenario: str
    synthetic_expected_flags: list[str]


# =========================================================================== #
# Response models                                                             #
# =========================================================================== #
class SeriesView(BaseModel):
    occurrences: int
    minimum_for_series: int
    is_series: bool
    contiguous: bool
    period_start: date
    period_end: date
    days_of_week: list[int]
    excluded_periods: list[list[str]]


class HistoricView(BaseModel):
    claimed: bool
    historic_series_id: str | None
    season: str | None
    slots_allocated: int | None
    slots_operated: int | None
    utilisation: float | None
    threshold: float
    entitled: bool
    matches_request: bool
    historic_slot_time: str | None


class NewEntrantView(BaseModel):
    claimed: bool
    slot_limit: int
    holdings_by_day: dict[str, int]
    largest_holding: int
    qualified: bool


class WindowView(BaseModel):
    weekday: int
    stream: str
    window_minutes: int
    demand: float
    limit: float
    within: bool


class LocalRuleView(BaseModel):
    on_coordination_grid: bool
    outside_operating_hours: bool
    open_hour: float
    close_hour: float
    in_night_period: bool
    night_is_closed: bool
    night_quota_used: float
    night_quota_limit: float
    night_movements_used: float
    night_movements_limit: float
    aerodrome_reference_code: str
    aircraft_code_letter: str
    code_permitted: bool


class PerformanceView(BaseModel):
    prior_slots_operated: int
    prior_off_slot_count: int
    off_slot_rate: float
    off_slot_rate_limit: float
    mean_deviation_minutes: float
    bias_limit_minutes: float


class RotationView(BaseModel):
    rotation_id: str
    partner_request_id: str | None
    ground_minutes: int | None
    minimum_ground_minutes: int
    sufficient: bool


class RequestRow(BaseModel):
    request_id: str
    airport_icao: str
    airport_name: str
    airline_id: str
    airline_name: str
    designator: str
    flight_number: str
    movement: str
    requested_time: str
    aircraft_type: str
    aircraft_name: str
    seats: int
    service_type: str
    terminal: str
    series: SeriesView
    historic: HistoricView
    new_entrant: NewEntrantView
    priority: Literal["HISTORIC", "CHANGE_TO_HISTORIC", "NEW_ENTRANT", "OTHER"]
    capacity_windows: list[WindowView]
    constraints_exceeded: list[str]
    daily_demand: float
    daily_limit: int
    local_rules: LocalRuleView
    performance: PerformanceView
    rotation: RotationView
    allocatable: bool
    allocated_time: str | None
    allocation_id: str | None
    allocation_outcome: str | None
    severity: str | None
    flags: list[str]
    flag_notes: list[str]


class RequestPage(BaseModel):
    as_of_utc: datetime
    standard: str
    season: str
    data: list[RequestRow]
    pagination: PageMeta
    summary: dict[str, Any]


class AllocateRequest(StrictModel):
    request_id: uuid.UUID
    mode: Literal["SIMULATE", "COMMIT"] = "SIMULATE"
    allocation_id: str = Field(pattern=r"^SAL-[A-Z0-9-]{3,24}$")
    allocation_name: str = Field(min_length=3, max_length=160)
    requested_by: str = Field(min_length=2, max_length=80)
    airport_icao: str = Field(min_length=4, max_length=4)
    retiming_tolerance_minutes: int | None = Field(default=None, ge=0, le=720)
    reserve_for_new_entrants: bool = True
    allow_retiming: bool = True
    note: str | None = Field(default=None, max_length=500)


class AllocationRow(BaseModel):
    request_id: str
    airline_id: str
    flight_number: str
    movement: str
    priority: str
    requested_time: str
    allocated_time: str | None
    shift_minutes: int | None
    outcome: Literal["ALLOCATED_AS_REQUESTED", "OFFERED_RETIMED", "REFUSED",
                     "NOT_ALLOCATABLE"]
    binding_constraint: str | None
    reason: str


class AllocateResponse(BaseModel):
    request_id: uuid.UUID
    idempotent_replay: bool
    mode: str
    committed: bool
    allocation_id: str
    allocation_name: str
    requested_by: str
    decided_at: datetime
    airport_icao: str
    season: str
    priority_order: list[str]
    requests_in_scope: int
    allocated_as_requested: int
    offered_retimed: int
    refused: int
    not_allocatable: int
    by_priority: dict[str, dict[str, int]]
    pool_allocations: int
    new_entrant_allocations: int
    new_entrant_share_of_pool: float
    new_entrant_reservation: float
    reservation_met: bool
    total_shift_minutes: int
    rows: list[AllocationRow]
    warnings: list[str]


class CapacityStreamView(BaseModel):
    stream: str
    window_minutes: int
    limit: float
    peak_demand: float
    utilisation_pct: float
    oversubscribed_windows: int
    worst_window_start: str | None


class CapacityRow(BaseModel):
    airport_icao: str
    airport_name: str
    iata: str
    weekday: int
    weekday_name: str
    movements: int
    arrivals: int
    departures: int
    passengers: float
    movements_per_day: int
    daily_utilisation_pct: float
    historic_movements: int
    pool_movements: int
    new_entrant_requests: int
    streams: list[CapacityStreamView]
    oversubscribed: bool
    binding_streams: list[str]
    night_quota_used: float
    night_quota_limit: float
    night_movements_used: float
    night_movements_limit: float
    note: str


class CapacityPage(BaseModel):
    as_of_utc: datetime
    standard: str
    season: str
    data: list[CapacityRow]
    pagination: PageMeta
    summary: dict[str, Any]


# =========================================================================== #
# The coordination rules                                                      #
# =========================================================================== #
def minutes_of_day(text: str) -> int:
    hour, minute = text.split(":")
    return int(hour) * 60 + int(minute)


def clock(minutes: int) -> str:
    return f"{minutes // 60 % 24:02d}:{minutes % 60:02d}"


def series_occurrences(period_start: date, period_end: date,
                       days_of_week: list[int]) -> int:
    """How many dated slots a request actually asks for.

    A series is the unit the whole system is built on: historic precedence, the
    eighty per cent test and the pool all attach to a series and not to a single
    movement. Counting the dates is therefore the first thing that has to be right.
    """
    wanted = set(days_of_week)
    total = 0
    current = period_start
    while current <= period_end:
        if current.isoweekday() in wanted:
            total += 1
        current += timedelta(days=1)
    return total


def series_is_contiguous(period_start: date, period_end: date,
                         days_of_week: list[int],
                         gaps: list[list[str]]) -> bool:
    """Whether the series runs through its period without a hole in it."""
    if not gaps:
        return True
    wanted = set(days_of_week)
    for pair in gaps:
        start = date.fromisoformat(pair[0])
        end = date.fromisoformat(pair[1])
        current = start
        while current <= end:
            if period_start <= current <= period_end \
                    and current.isoweekday() in wanted:
                return False
            current += timedelta(days=1)
    return True


def in_window(minutes: int, start_hour: float, end_hour: float) -> bool:
    """Whether a time of day falls in a window that may wrap past midnight."""
    if start_hour == end_hour:
        return False
    start = int(round(start_hour * 60))
    end = int(round(end_hour * 60))
    if start < end:
        return start <= minutes < end
    return minutes >= start or minutes < end


def outside_operating_hours(minutes: int, open_hour: float,
                            close_hour: float) -> bool:
    if open_hour <= 0.0 and close_hour >= 24.0:
        return False
    return not (int(round(open_hour * 60)) <= minutes
                <= int(round(close_hour * 60)))


def rolling_limit(hourly: float, window_minutes: int) -> float:
    """The limit for a window, derived from the hourly figure.

    Coordination parameters are published for several window lengths at once
    precisely so that an hour's worth of movements cannot all be asked for in ten
    minutes. The shorter limit is the hourly one shared out, rounded up.
    """
    if window_minutes >= 60:
        return float(hourly)
    return float(math.ceil(hourly * window_minutes / 60.0))


WEEKDAY_NAMES = {1: "Monday", 2: "Tuesday", 3: "Wednesday", 4: "Thursday",
                 5: "Friday", 6: "Saturday", 7: "Sunday"}


# =========================================================================== #
# Engine                                                                      #
# =========================================================================== #
class Profile:
    """One airport's submitted demand on one day of the week, on the grid."""

    __slots__ = ("arrivals", "departures", "movements", "passengers",
                 "stand_occupancy", "wide_body_occupancy", "points")

    def __init__(self, points: int) -> None:
        self.points = points
        self.arrivals = [0.0] * points
        self.departures = [0.0] * points
        self.movements = [0.0] * points
        self.passengers = [0.0] * points
        self.stand_occupancy = [0.0] * points
        self.wide_body_occupancy = [0.0] * points

    def stream(self, name: str) -> list[float]:
        return getattr(self, name)


class Engine:
    def __init__(self, raw: dict[str, Any]) -> None:
        self.metadata = raw.get("metadata", {})
        self.policy = Policy.model_validate(raw["policy"])
        self.airports = {a.icao: a for a in parse_rows(Airport, raw, "airports")}
        self.aircraft = {t.aircraft_type: t
                         for t in parse_rows(AircraftType, raw, "aircraft_types")}
        self.airlines = {a.airline_id: a for a in parse_rows(Airline, raw, "airlines")}
        self.historic = {h.historic_series_id: h
                         for h in parse_rows(HistoricSeries, raw, "historic_series")}
        self.requests = {r.request_id: r
                         for r in parse_rows(SlotRequest, raw, "slot_requests")}
        self.as_of = self.policy.as_of_utc
        self.grid = self.policy.coordination_grid_minutes
        self.points = GRID_POINTS_PER_DAY // self.grid
        self.lock = threading.RLock()
        self.allocations: dict[str, dict[str, Any]] = {}
        self.allocated: dict[str, dict[str, Any]] = {}
        self._rows: dict[str, RequestRow] = {}

        for request in self.requests.values():
            if request.airport_icao not in self.airports:
                raise ValueError(f"{request.request_id}: unknown airport")
            if request.airline_id not in self.airlines:
                raise ValueError(f"{request.request_id}: unknown airline")
            if request.aircraft_type not in self.aircraft:
                raise ValueError(f"{request.request_id}: unknown aircraft type")
            if request.historic_series_id is not None \
                    and request.historic_series_id not in self.historic:
                raise ValueError(f"{request.request_id}: unknown historic series")
        self.by_airport: dict[str, list[SlotRequest]] = defaultdict(list)
        self.by_rotation: dict[str, list[SlotRequest]] = defaultdict(list)
        for request in self.requests.values():
            self.by_airport[request.airport_icao].append(request)
            self.by_rotation[request.rotation_id].append(request)
        for owned in self.by_airport.values():
            owned.sort(key=lambda r: r.request_id)
        self._build_demand()

    # ------------------------------------------------------------------ #
    def _build_demand(self) -> None:
        """Bucket the submitted schedule onto the grid, per day of the week.

        A slot is a permission for a time on a day of the week, so the demand that
        has to fit inside a declared capacity is the demand on each day of the week
        -- not the average over the season, and not the busiest single date.
        """
        self.profiles: dict[tuple[str, int], Profile] = {}
        self.daily: dict[tuple[str, int], float] = defaultdict(float)
        self.night_quota: dict[tuple[str, int], float] = defaultdict(float)
        self.night_movements: dict[tuple[str, int], float] = defaultdict(float)
        self.holdings: dict[tuple[str, str, int], int] = defaultdict(int)
        self.signatures: dict[tuple, int] = defaultdict(int)
        for request in self.requests.values():
            airport = self.airports[request.airport_icao]
            kind = self.aircraft[request.aircraft_type]
            minutes = minutes_of_day(request.requested_time)
            slot = minutes // self.grid
            for weekday in request.days_of_week:
                key = (request.airport_icao, weekday)
                profile = self.profiles.get(key)
                if profile is None:
                    profile = Profile(self.points)
                    self.profiles[key] = profile
                profile.movements[slot] += 1.0
                self.daily[key] += 1.0
                self.holdings[(request.airport_icao, request.airline_id,
                               weekday)] += 1
                if request.movement == "ARR":
                    profile.arrivals[slot] += 1.0
                    profile.passengers[slot] += (request.seats
                                                 * self.policy.passengers_per_seat)
                    span = max(1, math.ceil(kind.minimum_ground_minutes / self.grid))
                    for step in range(span):
                        position = (slot + step) % self.points
                        profile.stand_occupancy[position] += 1.0
                        if CODE_LETTER_ORDER[kind.code_letter] >= 5:
                            profile.wide_body_occupancy[position] += 1.0
                else:
                    profile.departures[slot] += 1.0
                    profile.passengers[slot] += (request.seats
                                                 * self.policy.passengers_per_seat)
                if in_window(minutes, airport.night_period_start,
                             airport.night_period_end):
                    self.night_quota[key] += kind.quota_count_night
                    self.night_movements[key] += 1.0
            self.signatures[self._signature(request)] += 1

    @staticmethod
    def _signature(request: SlotRequest) -> tuple:
        return (request.airport_icao, request.airline_id, request.movement,
                request.requested_time, tuple(request.days_of_week),
                request.period_start.isoformat(), request.period_end.isoformat())

    def window_peak(self, series: list[float], slot: int,
                    window_minutes: int) -> float:
        """The largest total over any window of that length containing this slot.

        Rolling windows, not clock hours: a limit that only bites on the hour is a
        limit an airline schedules around.
        """
        span = max(1, window_minutes // self.grid)
        best = 0.0
        for offset in range(span):
            start = slot - offset
            total = sum(series[(start + step) % self.points]
                        for step in range(span))
            if total > best:
                best = total
        return best

    # ------------------------------------------------------------------ #
    def evaluate(self, request: SlotRequest) -> dict[str, Any]:
        policy = self.policy
        airport = self.airports[request.airport_icao]
        kind = self.aircraft[request.aircraft_type]
        minutes = minutes_of_day(request.requested_time)
        slot = minutes // self.grid

        occurrences = series_occurrences(request.period_start, request.period_end,
                                         request.days_of_week)
        contiguous = series_is_contiguous(request.period_start, request.period_end,
                                          request.days_of_week,
                                          request.excluded_periods)
        is_series = occurrences >= policy.series_minimum_slots
        series = SeriesView(
            occurrences=occurrences,
            minimum_for_series=policy.series_minimum_slots, is_series=is_series,
            contiguous=contiguous, period_start=request.period_start,
            period_end=request.period_end, days_of_week=request.days_of_week,
            excluded_periods=request.excluded_periods)

        record = (self.historic.get(request.historic_series_id)
                  if request.historic_series_id else None)
        entitled = False
        matches = False
        utilisation = None
        if record is not None:
            utilisation = record.slots_operated / record.slots_allocated
            entitled = (record.slots_allocated >= policy.series_minimum_slots
                        and utilisation
                        >= policy.historic_utilisation_threshold - 1e-12)
            matches = (record.slot_time == request.requested_time
                       and record.days_of_week == request.days_of_week
                       and record.movement == request.movement)
        historic = HistoricView(
            claimed=request.claims_historic_precedence,
            historic_series_id=request.historic_series_id,
            season=record.season if record else None,
            slots_allocated=record.slots_allocated if record else None,
            slots_operated=record.slots_operated if record else None,
            utilisation=utilisation,
            threshold=policy.historic_utilisation_threshold, entitled=entitled,
            matches_request=matches,
            historic_slot_time=record.slot_time if record else None)

        holdings = {str(weekday): self.holdings[(request.airport_icao,
                                                 request.airline_id, weekday)]
                    for weekday in request.days_of_week}
        largest = max(holdings.values()) if holdings else 0
        qualified = largest < policy.new_entrant_slot_limit
        new_entrant = NewEntrantView(
            claimed=request.claims_new_entrant,
            slot_limit=policy.new_entrant_slot_limit, holdings_by_day=holdings,
            largest_holding=largest, qualified=qualified)

        if entitled and matches and is_series:
            priority = "HISTORIC"
        elif entitled and is_series:
            priority = "CHANGE_TO_HISTORIC"
        elif qualified and request.claims_new_entrant:
            priority = "NEW_ENTRANT"
        else:
            priority = "OTHER"

        windows: list[WindowView] = []
        exceeded: set[str] = set()
        for weekday in request.days_of_week:
            profile = self.profiles.get((request.airport_icao, weekday))
            if profile is None:
                continue
            for window in policy.rolling_windows_minutes:
                for name, hourly, code in (
                        ("arrivals", airport.arrivals_per_hour, "ARRIVAL"),
                        ("departures", airport.departures_per_hour, "DEPARTURE"),
                        ("movements", airport.movements_per_hour, "TOTAL")):
                    if name == "arrivals" and request.movement != "ARR":
                        continue
                    if name == "departures" and request.movement != "DEP":
                        continue
                    limit = rolling_limit(hourly, window)
                    peak = self.window_peak(profile.stream(name), slot, window)
                    windows.append(WindowView(weekday=weekday, stream=code,
                                              window_minutes=window, demand=peak,
                                              limit=limit, within=peak <= limit))
                    if peak > limit:
                        exceeded.add(code)
                passengers = self.window_peak(profile.passengers, slot, window)
                passenger_limit = rolling_limit(
                    airport.terminal_passengers_per_hour, window)
                windows.append(WindowView(
                    weekday=weekday, stream="PASSENGERS", window_minutes=window,
                    demand=passengers, limit=passenger_limit,
                    within=passengers <= passenger_limit))
                if passengers > passenger_limit:
                    exceeded.add("PASSENGERS")
            if request.movement == "ARR":
                # The aircraft is on stand for the whole of its ground time, so
                # the constraint has to be read over that span and not only at
                # the moment it lands.
                span = max(1, math.ceil(kind.minimum_ground_minutes / self.grid))
                stands = max(profile.stand_occupancy[(slot + step) % self.points]
                             for step in range(span))
                wide = max(profile.wide_body_occupancy[(slot + step)
                                                       % self.points]
                           for step in range(span))
                windows.append(WindowView(
                    weekday=weekday, stream="STANDS", window_minutes=0,
                    demand=stands, limit=float(airport.coordinated_stands),
                    within=stands <= airport.coordinated_stands))
                windows.append(WindowView(
                    weekday=weekday, stream="WIDE_BODY_STANDS", window_minutes=0,
                    demand=wide,
                    limit=float(airport.coordinated_wide_body_stands),
                    within=wide <= airport.coordinated_wide_body_stands))
                if stands > airport.coordinated_stands:
                    exceeded.add("STANDS")
                if wide > airport.coordinated_wide_body_stands:
                    exceeded.add("WIDE_BODY_STANDS")

        night_quota_used = 0.0
        night_movements_used = 0.0
        daily_demand = 0.0
        for weekday in request.days_of_week:
            key = (request.airport_icao, weekday)
            night_quota_used = max(night_quota_used, self.night_quota[key])
            night_movements_used = max(night_movements_used,
                                       self.night_movements[key])
            daily_demand = max(daily_demand, self.daily[key])
        in_night = in_window(minutes, airport.night_period_start,
                             airport.night_period_end)
        local = LocalRuleView(
            on_coordination_grid=minutes % self.grid == 0,
            outside_operating_hours=outside_operating_hours(
                minutes, airport.open_hour, airport.close_hour),
            open_hour=airport.open_hour, close_hour=airport.close_hour,
            in_night_period=in_night,
            night_is_closed=(airport.night_period_start
                             != airport.night_period_end
                             and airport.night_quota_count_season == 0),
            night_quota_used=night_quota_used,
            night_quota_limit=airport.night_quota_count_per_night,
            night_movements_used=night_movements_used,
            night_movements_limit=airport.night_movements_per_night,
            aerodrome_reference_code=airport.reference_code,
            aircraft_code_letter=kind.code_letter,
            code_permitted=(CODE_LETTER_ORDER[kind.code_letter]
                            <= CODE_LETTER_ORDER[airport.reference_code]))

        off_slot_rate = (request.prior_season_off_slot_count
                         / request.prior_season_slots_operated
                         if request.prior_season_slots_operated > 0 else 0.0)
        performance = PerformanceView(
            prior_slots_operated=request.prior_season_slots_operated,
            prior_off_slot_count=request.prior_season_off_slot_count,
            off_slot_rate=off_slot_rate,
            off_slot_rate_limit=policy.off_slot_rate_limit,
            mean_deviation_minutes=request.prior_season_mean_deviation_minutes,
            bias_limit_minutes=policy.intentional_off_slot_bias_minutes)

        partner = next((r for r in self.by_rotation[request.rotation_id]
                        if r.request_id != request.request_id
                        and r.movement != request.movement), None)
        ground = None
        if partner is not None:
            arrival = request if request.movement == "ARR" else partner
            departure = partner if request.movement == "ARR" else request
            gap = (minutes_of_day(departure.requested_time)
                   - minutes_of_day(arrival.requested_time))
            if gap < 0:
                gap += GRID_POINTS_PER_DAY
            ground = gap
        rotation = RotationView(
            rotation_id=request.rotation_id,
            partner_request_id=partner.request_id if partner else None,
            ground_minutes=ground,
            minimum_ground_minutes=kind.minimum_ground_minutes,
            sufficient=ground is None or ground >= kind.minimum_ground_minutes)

        return {"series": series, "historic": historic, "new_entrant": new_entrant,
                "priority": priority, "windows": windows,
                "exceeded": sorted(exceeded), "local": local,
                "performance": performance, "rotation": rotation,
                "daily_demand": daily_demand, "slot": slot, "minutes": minutes}

    def flags_for(self, request: SlotRequest, view: dict[str, Any]) -> list[str]:
        policy = self.policy
        series = view["series"]
        historic = view["historic"]
        new_entrant = view["new_entrant"]
        local = view["local"]
        performance = view["performance"]
        rotation = view["rotation"]
        flags: list[str] = []
        if not series.is_series:
            flags.append("NOT_A_SERIES")
        if not series.contiguous:
            flags.append("SERIES_NOT_CONTIGUOUS")
        if request.claims_historic_precedence \
                and request.historic_series_id is None:
            flags.append("HISTORIC_CLAIM_WITHOUT_PRIOR_SERIES")
        if request.historic_series_id is not None:
            if historic.entitled:
                if historic.matches_request and series.is_series:
                    flags.append("HISTORIC_PRECEDENCE_CONFIRMED")
                else:
                    flags.append("CHANGE_TO_HISTORIC_REQUESTED")
            else:
                flags.append("HISTORIC_PRECEDENCE_LOST")
                flags.append("UTILISATION_BELOW_THRESHOLD")
        if request.claims_new_entrant:
            flags.append("NEW_ENTRANT_QUALIFIED" if new_entrant.qualified
                         else "NEW_ENTRANT_CLAIM_INVALID")
        for code, flag in (("ARRIVAL", "ARRIVAL_CAPACITY_EXCEEDED"),
                           ("DEPARTURE", "DEPARTURE_CAPACITY_EXCEEDED"),
                           ("TOTAL", "MOVEMENT_CAPACITY_EXCEEDED"),
                           ("PASSENGERS", "TERMINAL_CAPACITY_EXCEEDED"),
                           ("STANDS", "STAND_CAPACITY_EXCEEDED"),
                           ("WIDE_BODY_STANDS",
                            "WIDE_BODY_STAND_CAPACITY_EXCEEDED")):
            if code in view["exceeded"]:
                flags.append(flag)
        if local.in_night_period and local.night_is_closed:
            flags.append("NIGHT_PERIOD_CLOSED")
        if local.in_night_period and not local.night_is_closed:
            if local.night_quota_used > local.night_quota_limit:
                flags.append("NIGHT_QUOTA_EXCEEDED")
            if local.night_movements_used > local.night_movements_limit:
                flags.append("NIGHT_MOVEMENT_LIMIT_EXCEEDED")
        if local.outside_operating_hours:
            flags.append("OUTSIDE_OPERATING_HOURS")
        if not local.on_coordination_grid:
            flags.append("TIME_NOT_ON_COORDINATION_GRID")
        if not local.code_permitted:
            flags.append("AERODROME_CODE_EXCEEDED")
        if performance.off_slot_rate > policy.off_slot_rate_limit:
            flags.append("SLOT_PERFORMANCE_POOR")
        if abs(performance.mean_deviation_minutes) \
                > policy.intentional_off_slot_bias_minutes \
                and performance.off_slot_rate >= policy.intentional_off_slot_share:
            flags.append("INTENTIONAL_OFF_SLOT_SUSPECTED")
        if not rotation.sufficient:
            flags.append("TURNAROUND_BELOW_MINIMUM")
        if self.signatures[self._signature(request)] > 1:
            flags.append("DUPLICATE_REQUEST")
        return sorted(set(flags))

    def row(self, request: SlotRequest) -> RequestRow:
        with self.lock:
            cached = self._rows.get(request.request_id)
            if cached is None:
                cached = self._build_row(request)
                self._rows[request.request_id] = cached
            return cached

    def _build_row(self, request: SlotRequest) -> RequestRow:
        airport = self.airports[request.airport_icao]
        airline = self.airlines[request.airline_id]
        kind = self.aircraft[request.aircraft_type]
        view = self.evaluate(request)
        flags = self.flags_for(request, view)
        severity = None
        if flags:
            severity = max((SEVERITY_OF_FLAG[f] for f in flags),
                           key=lambda s: SEVERITY_RANK[s])
        decision = self.allocated.get(request.request_id)
        return RequestRow(
            request_id=request.request_id, airport_icao=request.airport_icao,
            airport_name=airport.name, airline_id=request.airline_id,
            airline_name=airline.name, designator=airline.designator,
            flight_number=request.flight_number, movement=request.movement,
            requested_time=request.requested_time,
            aircraft_type=request.aircraft_type, aircraft_name=kind.name,
            seats=request.seats, service_type=request.service_type,
            terminal=request.terminal, series=view["series"],
            historic=view["historic"], new_entrant=view["new_entrant"],
            priority=view["priority"], capacity_windows=view["windows"],
            constraints_exceeded=view["exceeded"],
            daily_demand=view["daily_demand"],
            daily_limit=airport.movements_per_day, local_rules=view["local"],
            performance=view["performance"], rotation=view["rotation"],
            allocatable=not any(f in flags for f in UNALLOCATABLE_FLAGS),
            allocated_time=decision["allocated_time"] if decision else None,
            allocation_id=decision["allocation_id"] if decision else None,
            allocation_outcome=decision["outcome"] if decision else None,
            severity=severity, flags=flags,
            flag_notes=[f"{f}: {FLAGS[f]}" for f in flags])

    # ------------------------------------------------------------------ #
    # Allocation                                                          #
    # ------------------------------------------------------------------ #
    def _apply(self, profile: Profile, request: SlotRequest,
               kind: AircraftType, slot: int, sign: float) -> None:
        profile.movements[slot] += sign
        passengers = request.seats * self.policy.passengers_per_seat * sign
        if request.movement == "ARR":
            profile.arrivals[slot] += sign
            profile.passengers[slot] += passengers
            span = max(1, math.ceil(kind.minimum_ground_minutes / self.grid))
            for step in range(span):
                position = (slot + step) % self.points
                profile.stand_occupancy[position] += sign
                if CODE_LETTER_ORDER[kind.code_letter] >= 5:
                    profile.wide_body_occupancy[position] += sign
        else:
            profile.departures[slot] += sign
            profile.passengers[slot] += passengers

    def _violation(self, airport: Airport, request: SlotRequest,
                   kind: AircraftType, profile: Profile, slot: int) -> str | None:
        """The first declared limit this placement would break, if any."""
        for window in self.policy.rolling_windows_minutes:
            for name, hourly, code in (
                    ("arrivals", airport.arrivals_per_hour, "ARRIVAL"),
                    ("departures", airport.departures_per_hour, "DEPARTURE"),
                    ("movements", airport.movements_per_hour, "TOTAL")):
                if name == "arrivals" and request.movement != "ARR":
                    continue
                if name == "departures" and request.movement != "DEP":
                    continue
                if self.window_peak(profile.stream(name), slot, window) \
                        > rolling_limit(hourly, window):
                    return code
            if self.window_peak(profile.passengers, slot, window) \
                    > rolling_limit(airport.terminal_passengers_per_hour, window):
                return "PASSENGERS"
        if request.movement == "ARR":
            span = max(1, math.ceil(kind.minimum_ground_minutes / self.grid))
            for step in range(span):
                position = (slot + step) % self.points
                if profile.stand_occupancy[position] > airport.coordinated_stands:
                    return "STANDS"
                if profile.wide_body_occupancy[position] \
                        > airport.coordinated_wide_body_stands:
                    return "WIDE_BODY_STANDS"
        return None

    def _time_permitted(self, airport: Airport, minutes: int) -> bool:
        """Whether a time could be offered at all, congestion aside."""
        if minutes % self.grid != 0:
            return False
        if outside_operating_hours(minutes, airport.open_hour, airport.close_hour):
            return False
        if in_window(minutes, airport.night_period_start, airport.night_period_end) \
                and airport.night_quota_count_season == 0:
            return False
        return True

    def allocate(self, airport: Airport, requests: list[SlotRequest],
                 tolerance: int, reserve: bool,
                 allow_retiming: bool) -> dict[str, Any]:
        """Run the coordination for one airport in the regulation's own order.

        Historic series are placed first and unchanged historics ahead of changes to
        them, because that is what Article 8(2) entitles them to. New entrants are
        then given first refusal on what is left -- which is the operative effect of
        reserving half the pool for them, since a slot offered to a new entrant and
        declined goes on to everybody else. Only then is the rest of the demand
        considered.
        """
        profiles: dict[int, Profile] = {weekday: Profile(self.points)
                                        for weekday in range(1, 8)}
        rows: list[AllocationRow] = []
        counts = {"ALLOCATED_AS_REQUESTED": 0, "OFFERED_RETIMED": 0,
                  "REFUSED": 0, "NOT_ALLOCATABLE": 0}
        by_priority: dict[str, dict[str, int]] = {
            name: {k: 0 for k in counts} for name in self.policy.allocation_priority}
        decisions: dict[str, dict[str, Any]] = {}
        pool_allocated = 0
        new_entrant_allocated = 0
        total_shift = 0

        prepared = []
        for request in requests:
            row = self.row(request)
            prepared.append((row.priority, request, row))
        order = {name: index
                 for index, name in enumerate(self.policy.allocation_priority)}
        if not reserve:
            # Without the reservation a new entrant takes its turn with everybody
            # else, which is exactly the effect the reservation exists to prevent.
            order["NEW_ENTRANT"] = order["OTHER"]
        prepared.sort(key=lambda item: (order[item[0]],
                                        minutes_of_day(item[1].requested_time),
                                        item[1].request_id))

        for priority, request, row in prepared:
            kind = self.aircraft[request.aircraft_type]
            requested = minutes_of_day(request.requested_time)
            if not row.allocatable:
                outcome = "NOT_ALLOCATABLE"
                blocking = [f for f in row.flags if f in UNALLOCATABLE_FLAGS]
                reason = ("The request cannot be held at any time: "
                          + ", ".join(blocking) + ".")
                rows.append(AllocationRow(
                    request_id=request.request_id, airline_id=request.airline_id,
                    flight_number=request.flight_number,
                    movement=request.movement, priority=priority,
                    requested_time=request.requested_time, allocated_time=None,
                    shift_minutes=None, outcome=outcome,
                    binding_constraint=blocking[0] if blocking else None,
                    reason=reason))
                counts[outcome] += 1
                by_priority[priority][outcome] += 1
                continue

            steps = [0]
            if allow_retiming:
                for step in range(self.grid, tolerance + 1, self.grid):
                    steps.extend([-step, step])
            placed = None
            binding = None
            for shift in steps:
                candidate = requested + shift
                if candidate < 0 or candidate >= GRID_POINTS_PER_DAY:
                    continue
                if not self._time_permitted(airport, candidate):
                    continue
                slot = candidate // self.grid
                for weekday in request.days_of_week:
                    self._apply(profiles[weekday], request, kind, slot, 1.0)
                failure = None
                for weekday in request.days_of_week:
                    failure = self._violation(airport, request, kind,
                                              profiles[weekday], slot)
                    if failure is not None:
                        break
                if failure is None:
                    placed = (candidate, shift)
                    break
                binding = failure
                for weekday in request.days_of_week:
                    self._apply(profiles[weekday], request, kind, slot, -1.0)

            if placed is None:
                outcome = "REFUSED"
                reason = (f"No time within {tolerance} minutes of the request fits "
                          f"the declared capacity; the binding limit is "
                          f"{binding or 'the airport operating conditions'}.")
                allocated_time = None
                shift_minutes = None
            else:
                candidate, shift = placed
                allocated_time = clock(candidate)
                shift_minutes = shift
                total_shift += abs(shift)
                if shift == 0:
                    outcome = "ALLOCATED_AS_REQUESTED"
                    reason = "Held at the time requested."
                else:
                    outcome = "OFFERED_RETIMED"
                    reason = (f"The time requested was full; "
                              f"{allocated_time} is the nearest that fits, "
                              f"{abs(shift)} minutes "
                              + ("earlier" if shift < 0 else "later") + ".")
                decisions[request.request_id] = {
                    "allocated_time": allocated_time, "outcome": outcome,
                    "priority": priority, "shift_minutes": shift}
                if priority in ("NEW_ENTRANT", "OTHER"):
                    pool_allocated += 1
                    if priority == "NEW_ENTRANT":
                        new_entrant_allocated += 1
            counts[outcome] += 1
            by_priority[priority][outcome] += 1
            rows.append(AllocationRow(
                request_id=request.request_id, airline_id=request.airline_id,
                flight_number=request.flight_number, movement=request.movement,
                priority=priority, requested_time=request.requested_time,
                allocated_time=allocated_time, shift_minutes=shift_minutes,
                outcome=outcome, binding_constraint=binding, reason=reason))

        rows.sort(key=lambda r: (r.priority, r.requested_time, r.request_id))
        share = (new_entrant_allocated / pool_allocated if pool_allocated else 0.0)
        return {"rows": rows, "counts": counts, "by_priority": by_priority,
                "decisions": decisions, "pool_allocated": pool_allocated,
                "new_entrant_allocated": new_entrant_allocated,
                "new_entrant_share": share, "total_shift": total_shift}

    # ------------------------------------------------------------------ #
    def capacity_rows(self) -> list[CapacityRow]:
        """Declared capacity against submitted demand, by airport and day."""
        with self.lock:
            cached = getattr(self, "_capacity", None)
            if cached is not None:
                return cached
            rows: list[CapacityRow] = []
            priorities: dict[tuple[str, int], dict[str, int]] = defaultdict(
                lambda: defaultdict(int))
            for request in self.requests.values():
                row = self.row(request)
                for weekday in request.days_of_week:
                    priorities[(request.airport_icao, weekday)][row.priority] += 1
            for (icao, weekday), profile in sorted(self.profiles.items()):
                airport = self.airports[icao]
                streams: list[CapacityStreamView] = []
                binding: list[str] = []
                definitions = [
                    ("ARRIVAL", profile.arrivals, airport.arrivals_per_hour),
                    ("DEPARTURE", profile.departures, airport.departures_per_hour),
                    ("TOTAL", profile.movements, airport.movements_per_hour),
                    ("PASSENGERS", profile.passengers,
                     airport.terminal_passengers_per_hour),
                ]
                for name, series, hourly in definitions:
                    for window in self.policy.rolling_windows_minutes:
                        limit = rolling_limit(hourly, window)
                        span = max(1, window // self.grid)
                        peak = 0.0
                        over = 0
                        worst = None
                        for start in range(self.points):
                            total = sum(series[(start + step) % self.points]
                                        for step in range(span))
                            if total > peak:
                                peak = total
                                worst = start
                            if total > limit:
                                over += 1
                        streams.append(CapacityStreamView(
                            stream=name, window_minutes=window, limit=limit,
                            peak_demand=peak,
                            utilisation_pct=round(peak / limit * 100.0, 4)
                            if limit > 0 else 0.0,
                            oversubscribed_windows=over,
                            worst_window_start=clock(worst * self.grid)
                            if worst is not None else None))
                        if over:
                            binding.append(name)
                for name, series, limit in (
                        ("STANDS", profile.stand_occupancy,
                         float(airport.coordinated_stands)),
                        ("WIDE_BODY_STANDS", profile.wide_body_occupancy,
                         float(airport.coordinated_wide_body_stands))):
                    peak = max(series) if series else 0.0
                    over = sum(1 for value in series if value > limit)
                    worst = series.index(peak) if series else None
                    streams.append(CapacityStreamView(
                        stream=name, window_minutes=0, limit=limit,
                        peak_demand=peak,
                        utilisation_pct=round(peak / limit * 100.0, 4)
                        if limit > 0 else 0.0,
                        oversubscribed_windows=over,
                        worst_window_start=clock(worst * self.grid)
                        if worst is not None else None))
                    if over:
                        binding.append(name)
                counts = priorities[(icao, weekday)]
                historic_movements = (counts.get("HISTORIC", 0)
                                      + counts.get("CHANGE_TO_HISTORIC", 0))
                movements = int(sum(profile.movements))
                rows.append(CapacityRow(
                    airport_icao=icao, airport_name=airport.name,
                    iata=airport.iata, weekday=weekday,
                    weekday_name=WEEKDAY_NAMES[weekday], movements=movements,
                    arrivals=int(sum(profile.arrivals)),
                    departures=int(sum(profile.departures)),
                    passengers=round(sum(profile.passengers), 3),
                    movements_per_day=airport.movements_per_day,
                    daily_utilisation_pct=round(
                        movements / airport.movements_per_day * 100.0, 4),
                    historic_movements=historic_movements,
                    pool_movements=movements - historic_movements,
                    new_entrant_requests=counts.get("NEW_ENTRANT", 0),
                    streams=streams, oversubscribed=bool(binding),
                    binding_streams=sorted(set(binding)),
                    night_quota_used=self.night_quota[(icao, weekday)],
                    night_quota_limit=airport.night_quota_count_per_night,
                    night_movements_used=self.night_movements[(icao, weekday)],
                    night_movements_limit=airport.night_movements_per_night,
                    note=f"{airport.name} on {WEEKDAY_NAMES[weekday]}: "
                         f"{movements} movements filed against "
                         f"{airport.movements_per_hour} an hour declared"
                         + ("; binding limits " + ", ".join(sorted(set(binding)))
                            if binding else "; inside every declared limit") + "."))
            self._capacity = rows
            return rows



# =========================================================================== #
# App wiring                                                                  #
# =========================================================================== #
class AppState:
    engine: Engine
    idempotency: IdempotencyCache
    payloads: dict[str, str]
    rate_limiter: RateLimiter
    started_at: datetime


state = AppState()


@asynccontextmanager
async def lifespan(_: FastAPI):
    raw = load_dataset(settings.dataset_path)
    state.engine = Engine(raw)
    state.idempotency = IdempotencyCache()
    state.payloads = {}
    state.rate_limiter = rate_limiter
    state.started_at = utcnow()
    logger.info("Loaded %d slot requests from %d carriers at %d airports for %s",
                len(state.engine.requests), len(state.engine.airlines),
                len(state.engine.airports), state.engine.policy.season)
    if settings.require_api_key and DEV_API_KEY in settings.api_keys:
        logger.warning("Default development API key is active -- set SLOTCO_API_KEYS.")
    yield


app = FastAPI(title=settings.app_name, version=settings.app_version, lifespan=lifespan,
              responses={401: {"model": ErrorEnvelope}, 404: {"model": ErrorEnvelope},
                         409: {"model": ErrorEnvelope}, 413: {"model": ErrorEnvelope},
                         422: {"model": ErrorEnvelope}, 429: {"model": ErrorEnvelope}})
install_infra(app)


@app.get("/health", tags=["ops"])
def health() -> dict[str, Any]:
    engine = state.engine
    return {"status": "ok", "version": settings.app_version,
            "slot_requests": len(engine.requests), "airports": len(engine.airports),
            "aircraft_types": len(engine.aircraft), "airlines": len(engine.airlines),
            "historic_series": len(engine.historic),
            "season": engine.policy.season,
            "as_of_utc": engine.as_of.isoformat(),
            "allocations_recorded": len(engine.allocations),
            "uptime_seconds": int((utcnow() - state.started_at).total_seconds())}


# --------------------------------------------------------------------------- #
# GET /api/v1/slots/requests                                                   #
# --------------------------------------------------------------------------- #
@app.get("/api/v1/slots/requests", response_model=RequestPage, tags=["requests"])
def slots_requests(
    _: Annotated[str, Depends(require_api_key)],
    airport_icao: Annotated[list[str] | None, Query(max_length=24)] = None,
    airline_id: Annotated[list[str] | None, Query(max_length=90)] = None,
    aircraft_type: Annotated[list[str] | None, Query(max_length=32)] = None,
    movement: Annotated[Literal["ARR", "DEP"] | None, Query()] = None,
    priority: Annotated[list[Literal["HISTORIC", "CHANGE_TO_HISTORIC",
                                     "NEW_ENTRANT", "OTHER"]] | None,
                        Query()] = None,
    service_type: Annotated[list[str] | None, Query(max_length=6)] = None,
    weekday: Annotated[int | None, Query(ge=1, le=7)] = None,
    flag: Annotated[list[str] | None, Query(max_length=26)] = None,
    severity: Annotated[list[Literal["CRITICAL", "HIGH", "MEDIUM", "LOW"]] | None,
                        Query()] = None,
    is_series: Annotated[bool | None, Query()] = None,
    allocatable: Annotated[bool | None, Query()] = None,
    within_capacity: Annotated[bool | None, Query()] = None,
    sort_by: Annotated[Literal["time", "occurrences", "utilisation", "holding",
                               "request_id"], Query()] = "time",
    sort_dir: Annotated[Literal["asc", "desc"], Query()] = "asc",
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=200)] = 50,
) -> RequestPage:
    engine = state.engine
    for value, known, code, label in (
            (airport_icao, engine.airports, "AIRPORT_NOT_FOUND", "airport"),
            (airline_id, engine.airlines, "AIRLINE_NOT_FOUND", "airline"),
            (aircraft_type, engine.aircraft, "AIRCRAFT_TYPE_NOT_FOUND",
             "aircraft type")):
        if value:
            unknown = sorted(set(value) - set(known))
            if unknown:
                raise api_error(404, code, f"Unknown {label}.",
                                {"unknown": unknown})
    if flag:
        unknown_flag = sorted(set(flag) - set(FLAGS))
        if unknown_flag:
            raise api_error(404, "FLAG_NOT_FOUND", "Unknown flag.",
                            {"unknown": unknown_flag, "known": sorted(FLAGS)})

    rows = [engine.row(r) for r in engine.requests.values()]
    all_rows = list(rows)
    if airport_icao:
        rows = [r for r in rows if r.airport_icao in set(airport_icao)]
    if airline_id:
        rows = [r for r in rows if r.airline_id in set(airline_id)]
    if aircraft_type:
        rows = [r for r in rows if r.aircraft_type in set(aircraft_type)]
    if movement is not None:
        rows = [r for r in rows if r.movement == movement]
    if priority:
        rows = [r for r in rows if r.priority in set(priority)]
    if service_type:
        rows = [r for r in rows if r.service_type in set(service_type)]
    if weekday is not None:
        rows = [r for r in rows if weekday in r.series.days_of_week]
    if flag:
        wanted = set(flag)
        rows = [r for r in rows if wanted & set(r.flags)]
    if severity:
        rows = [r for r in rows if r.severity in set(severity)]
    if is_series is not None:
        rows = [r for r in rows if r.series.is_series is is_series]
    if allocatable is not None:
        rows = [r for r in rows if r.allocatable is allocatable]
    if within_capacity is not None:
        rows = [r for r in rows if (not r.constraints_exceeded) is within_capacity]

    keys = {
        "time": lambda r: (minutes_of_day(r.requested_time),),
        "occurrences": lambda r: (r.series.occurrences,),
        "utilisation": lambda r: (r.historic.utilisation
                                  if r.historic.utilisation is not None else 2.0,),
        "holding": lambda r: (r.new_entrant.largest_holding,),
        "request_id": lambda r: (0.0,),
    }
    rows.sort(key=lambda r: r.request_id)
    if sort_by != "request_id":
        rows.sort(key=keys[sort_by], reverse=(sort_dir == "desc"))
    elif sort_dir == "desc":
        rows.reverse()
    window, meta = paginate(rows, page, page_size)
    return RequestPage(as_of_utc=engine.as_of, standard=engine.policy.standard,
                       season=engine.policy.season, data=window, pagination=meta,
                       summary=request_summary(engine, rows, all_rows))


def request_summary(engine: Engine, rows: list[RequestRow],
                    all_rows: list[RequestRow]) -> dict[str, Any]:
    flag_counts: dict[str, int] = defaultdict(int)
    severity_counts: dict[str, int] = defaultdict(int)
    priorities: dict[str, int] = defaultdict(int)
    by_airport: dict[str, int] = defaultdict(int)
    constraints: dict[str, int] = defaultdict(int)
    slots = 0
    series_count = 0
    allocatable = 0
    for row in rows:
        for code in row.flags:
            flag_counts[code] += 1
        if row.severity is not None:
            severity_counts[row.severity] += 1
        priorities[row.priority] += 1
        by_airport[row.airport_icao] += 1
        for code in row.constraints_exceeded:
            constraints[code] += 1
        slots += row.series.occurrences
        series_count += 1 if row.series.is_series else 0
        allocatable += 1 if row.allocatable else 0
    return {
        "requests": len(rows),
        "requests_before_filters": len(all_rows),
        "dated_slots": slots,
        "series": series_count,
        "allocatable": allocatable,
        "flags": dict(sorted(flag_counts.items())),
        "severities": dict(sorted(severity_counts.items())),
        "priorities": dict(sorted(priorities.items())),
        "constraints_exceeded": dict(sorted(constraints.items())),
        "by_airport": dict(sorted(by_airport.items())),
        "policy": {
            "season": engine.policy.season,
            "series_minimum_slots": engine.policy.series_minimum_slots,
            "historic_utilisation_threshold":
                engine.policy.historic_utilisation_threshold,
            "new_entrant_slot_limit": engine.policy.new_entrant_slot_limit,
            "new_entrant_pool_share": engine.policy.new_entrant_pool_share,
            "coordination_grid_minutes": engine.policy.coordination_grid_minutes,
            "rolling_windows_minutes": engine.policy.rolling_windows_minutes},
        "explanation":
            "Almost everything here attaches to a series rather than to a "
            "movement: five or more slots at the same time on the same day of the "
            "week make one, a series operated eighty per cent of the time keeps "
            "its place, and a carrier holding fewer than five slots at an airport "
            "on a day is a new entrant on that day however large it is elsewhere.",
        "flag_catalogue": dict(sorted(FLAGS.items())),
        "flag_severity": dict(sorted(SEVERITY_OF_FLAG.items())),
    }


# --------------------------------------------------------------------------- #
# POST /api/v1/slots/allocate                                                  #
# --------------------------------------------------------------------------- #
@app.post("/api/v1/slots/allocate", response_model=AllocateResponse,
          tags=["allocation"])
def slots_allocate(req: AllocateRequest,
                   actor: Annotated[str, Depends(require_api_key)]
                   ) -> AllocateResponse:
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

    airport = engine.airports.get(req.airport_icao)
    if airport is None:
        raise api_error(404, "AIRPORT_NOT_FOUND", "Unknown airport.",
                        {"unknown": [req.airport_icao],
                         "known": sorted(engine.airports)})

    with engine.lock:
        if req.mode == "COMMIT" and req.allocation_id in engine.allocations:
            previous = engine.allocations[req.allocation_id]
            raise api_error(409, "ALLOCATION_ALREADY_COMMITTED",
                            "This allocation has already been committed.",
                            {"allocation_id": req.allocation_id,
                             "decided_at": previous["decided_at"]})

        scope = list(engine.by_airport.get(req.airport_icao, []))
        if not scope:
            raise api_error(422, "NO_REQUESTS_IN_SCOPE",
                            "No slot request was filed at this airport.",
                            {"airport_icao": req.airport_icao})
        if len(scope) > settings.max_allocation_requests:
            raise api_error(413, "TOO_MANY_REQUESTS",
                            f"At most {settings.max_allocation_requests} requests "
                            "in one allocation run.", {"in_scope": len(scope)})

        tolerance = (req.retiming_tolerance_minutes
                     if req.retiming_tolerance_minutes is not None
                     else engine.policy.retiming_tolerance_minutes)
        result = engine.allocate(airport, scope, tolerance,
                                 req.reserve_for_new_entrants, req.allow_retiming)

        warnings: list[str] = []
        reservation = engine.policy.new_entrant_pool_share
        met = (result["new_entrant_share"] >= reservation
               or result["by_priority"]["NEW_ENTRANT"]["REFUSED"] == 0)
        if not met:
            warnings.append("New entrants took less than the reserved share of the "
                            "pool and some were refused, which means the "
                            "reservation did not hold.")
        if result["counts"]["REFUSED"]:
            warnings.append(f"{result['counts']['REFUSED']} requests found no time "
                            f"within {tolerance} minutes; the declared capacity is "
                            "short at the times asked for.")
        if result["counts"]["NOT_ALLOCATABLE"]:
            warnings.append(f"{result['counts']['NOT_ALLOCATABLE']} requests cannot "
                            "be held at any time and were set aside before "
                            "coordination.")
        if not req.allow_retiming:
            warnings.append("Retiming was not permitted, so every request that did "
                            "not fit its own time was refused.")
        if not req.reserve_for_new_entrants:
            warnings.append("The new entrant reservation was switched off, so new "
                            "entrants took their turn with everybody else.")

        response = AllocateResponse(
            request_id=req.request_id, idempotent_replay=False, mode=req.mode,
            committed=req.mode == "COMMIT", allocation_id=req.allocation_id,
            allocation_name=req.allocation_name, requested_by=req.requested_by,
            decided_at=utcnow(), airport_icao=req.airport_icao,
            season=engine.policy.season,
            priority_order=list(engine.policy.allocation_priority),
            requests_in_scope=len(scope),
            allocated_as_requested=result["counts"]["ALLOCATED_AS_REQUESTED"],
            offered_retimed=result["counts"]["OFFERED_RETIMED"],
            refused=result["counts"]["REFUSED"],
            not_allocatable=result["counts"]["NOT_ALLOCATABLE"],
            by_priority=result["by_priority"],
            pool_allocations=result["pool_allocated"],
            new_entrant_allocations=result["new_entrant_allocated"],
            new_entrant_share_of_pool=round(result["new_entrant_share"], 6),
            new_entrant_reservation=reservation, reservation_met=met,
            total_shift_minutes=result["total_shift"], rows=result["rows"],
            warnings=warnings)

        if req.mode == "COMMIT":
            engine.allocations[req.allocation_id] = {
                "allocation_id": req.allocation_id,
                "allocation_name": req.allocation_name,
                "decided_at": response.decided_at.isoformat(),
                "requested_by": req.requested_by, "request_id": key,
                "actor": actor, "airport_icao": req.airport_icao,
                "requests": sorted(result["decisions"])}
            for request_id, decision in result["decisions"].items():
                engine.allocated[request_id] = {**decision,
                                                "allocation_id": req.allocation_id}
                engine._rows.pop(request_id, None)

    state.idempotency.put(key, response)
    state.payloads[key] = fingerprint
    logger.info("allocate %s id=%s mode=%s airport=%s scope=%d held=%d retimed=%d "
                "refused=%d actor=%s", key, req.allocation_id, req.mode,
                req.airport_icao, len(scope),
                result["counts"]["ALLOCATED_AS_REQUESTED"],
                result["counts"]["OFFERED_RETIMED"], result["counts"]["REFUSED"],
                actor)
    return response


# --------------------------------------------------------------------------- #
# GET /api/v1/airports/capacity                                                #
# --------------------------------------------------------------------------- #
@app.get("/api/v1/airports/capacity", response_model=CapacityPage,
         tags=["capacity"])
def airports_capacity(
    _: Annotated[str, Depends(require_api_key)],
    airport_icao: Annotated[list[str] | None, Query(max_length=24)] = None,
    weekday: Annotated[list[int] | None, Query()] = None,
    oversubscribed: Annotated[bool | None, Query()] = None,
    stream: Annotated[list[Literal["ARRIVAL", "DEPARTURE", "TOTAL", "PASSENGERS",
                                   "STANDS", "WIDE_BODY_STANDS"]] | None,
                      Query()] = None,
    min_utilisation_pct: Annotated[float | None, Query(ge=0, le=500)] = None,
    sort_by: Annotated[Literal["utilisation", "movements", "oversubscribed",
                               "airport"], Query()] = "utilisation",
    sort_dir: Annotated[Literal["asc", "desc"], Query()] = "desc",
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=200)] = 50,
) -> CapacityPage:
    engine = state.engine
    if airport_icao:
        unknown = sorted(set(airport_icao) - set(engine.airports))
        if unknown:
            raise api_error(404, "AIRPORT_NOT_FOUND", "Unknown airport.",
                            {"unknown": unknown})
    if weekday and any(d < 1 or d > 7 for d in weekday):
        raise api_error(422, "VALIDATION_ERROR",
                        "A day of the week runs from 1 to 7.", {"weekday": weekday})

    rows = engine.capacity_rows()
    all_rows = list(rows)
    if airport_icao:
        rows = [r for r in rows if r.airport_icao in set(airport_icao)]
    if weekday:
        rows = [r for r in rows if r.weekday in set(weekday)]
    if oversubscribed is not None:
        rows = [r for r in rows if r.oversubscribed is oversubscribed]
    if stream:
        wanted = set(stream)
        rows = [r for r in rows if wanted & set(r.binding_streams)]
    if min_utilisation_pct is not None:
        rows = [r for r in rows
                if max((s.utilisation_pct for s in r.streams), default=0.0)
                >= min_utilisation_pct]

    keys = {
        "utilisation": lambda r: (max((s.utilisation_pct for s in r.streams),
                                      default=0.0),),
        "movements": lambda r: (r.movements,),
        "oversubscribed": lambda r: (sum(s.oversubscribed_windows
                                         for s in r.streams),),
        "airport": lambda r: (0.0,),
    }
    rows.sort(key=lambda r: (r.airport_icao, r.weekday))
    if sort_by != "airport":
        rows.sort(key=keys[sort_by], reverse=(sort_dir == "desc"))
    elif sort_dir == "desc":
        rows.reverse()
    window, meta = paginate(rows, page, page_size)

    binding: dict[str, int] = defaultdict(int)
    by_airport: dict[str, int] = defaultdict(int)
    movements = 0
    oversubscribed_rows = 0
    for row in rows:
        for code in row.binding_streams:
            binding[code] += 1
        by_airport[row.airport_icao] += row.movements
        movements += row.movements
        oversubscribed_rows += 1 if row.oversubscribed else 0
    return CapacityPage(
        as_of_utc=engine.as_of, standard=engine.policy.standard,
        season=engine.policy.season, data=window, pagination=meta,
        summary={
            "airport_days": len(rows),
            "airport_days_before_filters": len(all_rows),
            "oversubscribed_airport_days": oversubscribed_rows,
            "movements": movements,
            "binding_streams": dict(sorted(binding.items())),
            "movements_by_airport": dict(sorted(by_airport.items())),
            "explanation":
                "The limits are tested on rolling windows rather than clock hours, "
                "so a cluster of movements inside ten minutes breaches a "
                "ten-minute limit even when the hour it sits in is half empty. "
                "The daily cap is reported for reference: this file carries a "
                "sample of a season's filing rather than all of it.",
        })


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000)
