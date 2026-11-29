"""
app.py -- Airside Capacity: Wake Turbulence Separation, Departure Sequencing &
    Stand Allocation
=============================================================================

A service over one operational day of airside planning at six European hubs: 6,500
movements on 23 real runways, flown by 38 real ICAO aircraft types, against the
RECAT-EU wake turbulence scheme, the radar separation minima, the runway occupancy
each category costs, the A-CDM off-block and take-off milestones, and the stands the
aircraft then has to fit on.

Three constraints run in parallel between any two consecutive movements on a runway
and the largest of them wins. The wake minimum is read off the *declared* categories,
because a declaration is what a controller works to; the radar minimum and the runway
occupancy are read off the aircraft themselves, because no amount of paperwork changes
how fast one flies or how long it takes to vacate. Most pairs of medium aircraft have
no wake minimum between them at all -- RECAT-EU says so with a blank and not with a
small number -- and reading that blank as a zero distance would be the same arithmetic
making a different claim.

RECAT-EU is also not a lookup table of type designators. It is two bounds: above a
hundred tonnes the wingspan decides whether an aircraft is upper or lower heavy, and
below it whether it is upper or lower medium, with two types named outright. The
service derives each aircraft's category from the scheme carried in the dataset and
compares it with what the operator declared, because a misdeclared category is a
separation problem and not a paperwork one.

The order of the sequence is itself a capacity decision. Behind a heavy aircraft a
light follower costs eight miles and a heavy follower costs three, so the same set of
movements can clear a runway in materially different times depending only on the order
they are taken in. ``POST /api/v1/sequence/optimise`` resequences one runway stream
under a constrained position shift -- no movement may move more than a set number of
places from where it was planned -- and reports what the reordering is worth in
seconds and in movements an hour.

Endpoints
---------
GET  /api/v1/movements/airside   Per movement: the category it declared against the
                                 one the scheme derives, the constraint binding
                                 against its leader, the A-CDM milestones, the stand
                                 it is planned onto and the quarter hour it lands in.
POST /api/v1/sequence/optimise   Resequence one runway stream under a constrained
                                 position shift; SIMULATE or COMMIT.
GET  /api/v1/runways/capacity    Declared capacity against planned demand, the
                                 capacity the sequence loses, and what the stream
                                 could carry if it were ordered well.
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
from datetime import date, datetime, timedelta, timezone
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
DEV_API_KEY = "dev-airside-key-change-me"
CENT = Decimal("0.01")


class ServiceSettings(BaseSettings):
    """Common runtime settings. Every field can be overridden with ``AIRSIDE_<FIELD_NAME>``."""

    model_config = SettingsConfigDict(env_prefix="AIRSIDE_", env_file=".env", extra="ignore")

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
        logging.getLogger("security").warning("Default development API key is active -- set AIRSIDE_API_KEYS.")


class Settings(ServiceSettings):
    app_name: str = ("Airside Capacity: Wake Turbulence Separation, Departure "
                     "Sequencing & Stand Allocation")
    dataset_path: Path = BASE_DIR / "airside_operations.json"
    max_sequence_movements: int = Field(default=400, ge=2, le=5_000)
    max_position_shift_limit: int = Field(default=4, ge=1, le=6)


settings = Settings()
logger = configure_logging("airside")

FLAGS = {
    "WAKE_CATEGORY_MISDECLARED": "The category filed for the aircraft is not the one "
                                 "the scheme's own bounds put it in, so every "
                                 "separation taken behind it was taken against the "
                                 "wrong row of the matrix.",
    "WAKE_SEPARATION_INFRINGED": "The gap behind the leader is less than the arrival "
                                 "wake minimum for the declared pair.",
    "DEPARTURE_SEPARATION_INFRINGED": "The gap behind the leader is less than the "
                                      "departure wake minimum for the declared pair, "
                                      "after any divergent-track credit.",
    "RADAR_SEPARATION_INFRINGED": "The gap behind the leader is less than the radar "
                                  "minimum flown at the follower's approach speed, "
                                  "whatever the wake categories are.",
    "RUNWAY_OCCUPANCY_CONFLICT": "The follower is planned to use the runway before "
                                 "the leader is expected to have vacated it.",
    "CAPACITY_WASTED_BY_SEQUENCE": "The gap is longer than both what separation "
                                   "requires and what the runway's declaration "
                                   "promises, by more than the tolerance -- capacity "
                                   "the sequence gives away.",
    "DIVERGENT_DEPARTURE_CREDIT_APPLIED": "The two departure tracks diverge enough to "
                                          "earn the reduced departure minimum, so the "
                                          "pair is separated on a credit.",
    "CTOT_ABSENT_WHILE_REGULATED": "The departure is in a regulated flow with no "
                                   "calculated take-off time against which to plan.",
    "CTOT_WINDOW_MISSED": "The planned take-off time falls outside the slot "
                          "tolerance window around the calculated take-off time.",
    "TSAT_BEFORE_TOBT": "Start-up is approved before the aircraft says it will be "
                        "ready, which is an approval nobody can use.",
    "TOBT_BEFORE_ESTIMATED_OFF_BLOCK": "The target off-block time is earlier than the "
                                       "estimated one, so the two milestones "
                                       "contradict each other.",
    "TAXI_TIME_IMPLAUSIBLE": "The taxi-out time filed differs from the stand's "
                             "nominal taxi time by more than the tolerance.",
    "STAND_CODE_INCOMPATIBLE": "The aircraft's aerodrome code letter is larger than "
                               "the stand's.",
    "STAND_WINGSPAN_EXCEEDED": "The stand's own wingspan limit is less than the "
                               "aircraft's wingspan, whatever its code letter says.",
    "ADJACENT_STAND_BLOCKED": "A wide body on a shared ramp takes the stands beside "
                              "it out of use, and one of them is occupied.",
    "STAND_BORDER_MISMATCH": "The stand does not serve the flight's border regime.",
    "STAND_DOUBLE_BOOKED": "Another arrival is planned onto the same stand for part "
                           "of the same ground time.",
    "REMOTE_STAND_FOR_WIDEBODY": "A wide body is planned onto a remote stand, which "
                                 "means buses for a full load of passengers.",
    "GROUND_TIME_BELOW_MINIMUM": "Less time on stand is planned than the aircraft "
                                 "type needs to turn round.",
    "TOWING_REQUIRED_NOT_PLANNED": "The aircraft is on stand long enough that it "
                                   "should be towed off, and no tow is planned.",
    "RUNWAY_MODE_MISMATCH": "The movement is planned onto a runway not declared for "
                            "its stream.",
    "DECLARED_CAPACITY_EXCEEDED": "The quarter hour the movement lands in is over the "
                                  "runway's declared capacity shared out over it.",
}

SEVERITY_OF_FLAG = {
    "WAKE_SEPARATION_INFRINGED": "CRITICAL",
    "DEPARTURE_SEPARATION_INFRINGED": "CRITICAL",
    "RADAR_SEPARATION_INFRINGED": "CRITICAL",
    "RUNWAY_OCCUPANCY_CONFLICT": "CRITICAL",
    "STAND_CODE_INCOMPATIBLE": "CRITICAL",
    "STAND_WINGSPAN_EXCEEDED": "CRITICAL",
    "RUNWAY_MODE_MISMATCH": "CRITICAL",
    "WAKE_CATEGORY_MISDECLARED": "HIGH",
    "CTOT_ABSENT_WHILE_REGULATED": "HIGH",
    "CTOT_WINDOW_MISSED": "HIGH",
    "STAND_BORDER_MISMATCH": "HIGH",
    "STAND_DOUBLE_BOOKED": "HIGH",
    "GROUND_TIME_BELOW_MINIMUM": "HIGH",
    "DECLARED_CAPACITY_EXCEEDED": "HIGH",
    "TSAT_BEFORE_TOBT": "MEDIUM",
    "TOBT_BEFORE_ESTIMATED_OFF_BLOCK": "MEDIUM",
    "TAXI_TIME_IMPLAUSIBLE": "MEDIUM",
    "ADJACENT_STAND_BLOCKED": "MEDIUM",
    "TOWING_REQUIRED_NOT_PLANNED": "MEDIUM",
    "CAPACITY_WASTED_BY_SEQUENCE": "LOW",
    "DIVERGENT_DEPARTURE_CREDIT_APPLIED": "LOW",
    "REMOTE_STAND_FOR_WIDEBODY": "LOW",
}
SEVERITY_RANK = {"CRITICAL": 4, "HIGH": 3, "MEDIUM": 2, "LOW": 1}

# A pair separated below one of these is separated below a minimum, not merely
# planned inefficiently.
INFRINGEMENT_FLAGS = ("WAKE_SEPARATION_INFRINGED", "DEPARTURE_SEPARATION_INFRINGED",
                      "RADAR_SEPARATION_INFRINGED", "RUNWAY_OCCUPANCY_CONFLICT")

CODE_LETTER_ORDER = {"A": 1, "B": 2, "C": 3, "D": 4, "E": 5, "F": 6}
CATEGORIES = ("A", "B", "C", "D", "E", "F")


# =========================================================================== #
# Dataset models                                                              #
# =========================================================================== #
class Policy(StrictModel):
    name: str
    standard: str
    as_of_utc: datetime
    operational_day: date
    minimum_radar_separation_nm: float = Field(gt=0)
    reduced_minimum_on_final_nm: float = Field(gt=0)
    divergent_departure_credit_seconds: int = Field(ge=0)
    divergent_track_degrees: float = Field(gt=0, le=180)
    ctot_window_early_minutes: int = Field(ge=0)
    ctot_window_late_minutes: int = Field(ge=0)
    taxi_time_tolerance_minutes: int = Field(ge=0)
    capacity_bin_minutes: int = Field(ge=1, le=60)
    wasted_gap_seconds: int = Field(ge=0)
    towing_threshold_minutes: int = Field(ge=1)
    remote_widebody_seats: int = Field(ge=1)
    tsat_window_minutes: int = Field(ge=0)
    arrival_separation_nm: dict[str, dict[str, float | None]]
    departure_separation_seconds: dict[str, dict[str, int | None]]
    code_letter_wingspan_m: dict[str, float]
    notes: str

    @field_validator("as_of_utc")
    @classmethod
    def _aware(cls, value: datetime) -> datetime:
        return require_aware(value, "as_of_utc")


class WakeCategory(StrictModel):
    category: Literal["A", "B", "C", "D", "E", "F"]
    name: str
    mtow_from_tonnes: float | None = None
    mtow_to_tonnes: float | None = None
    wingspan_from_m: float | None = None
    wingspan_to_m: float | None = None
    named_types: list[str]
    landing_occupancy_seconds: int = Field(gt=0)
    departure_occupancy_seconds: int = Field(gt=0)
    approach_speed_knots: float = Field(gt=0)
    note: str


class AircraftType(StrictModel):
    aircraft_type: str
    name: str
    mtow_tonnes: float = Field(gt=0)
    wingspan_m: float = Field(gt=0)
    seats: int = Field(gt=0)
    declared_wake_category: Literal["A", "B", "C", "D", "E", "F"]
    code_letter: Literal["A", "B", "C", "D", "E", "F"]
    landing_occupancy_seconds: int = Field(gt=0)
    departure_occupancy_seconds: int = Field(gt=0)
    approach_speed_knots: float = Field(gt=0)
    minimum_ground_minutes: int = Field(gt=0)
    note: str


class Airport(StrictModel):
    icao: str
    iata: str
    name: str
    city: str
    runway_count: int = Field(ge=1)
    stand_count: int = Field(gt=0)
    wide_body_stands: int = Field(ge=0)
    remote_stands: int = Field(ge=0)
    external_border_share: float = Field(ge=0, le=1)
    note: str


class Runway(StrictModel):
    runway_id: str
    airport_icao: str
    designator: str
    length_m: int = Field(gt=0)
    mode: Literal["ARRIVAL", "DEPARTURE", "MIXED"]
    declared_movements_per_hour: int = Field(gt=0)
    initial_track_degrees: int = Field(ge=0, le=360)
    note: str


class Stand(StrictModel):
    stand_id: str
    airport_icao: str
    code_letter: Literal["A", "B", "C", "D", "E", "F"]
    max_wingspan_m: float = Field(gt=0)
    contact: bool
    border_regime: Literal["INTERNAL", "EXTERNAL", "BOTH"]
    multi_aircraft_ramp: bool
    adjacent_stand_ids: list[str]
    nominal_taxi_minutes: int = Field(gt=0)
    note: str


class Airline(StrictModel):
    airline_id: str
    name: str
    designator: str
    business_model: str
    note: str


class Movement(StrictModel):
    movement_id: str
    airport_icao: str
    airline_id: str
    flight_number: str
    movement: Literal["ARR", "DEP"]
    aircraft_type: str
    declared_wake_category: Literal["A", "B", "C", "D", "E", "F"]
    runway_id: str
    scheduled_utc: datetime
    departure_track_degrees: int = Field(ge=0, le=480)
    stand_id: str
    border_regime: Literal["INTERNAL", "EXTERNAL"]
    seats: int = Field(gt=0)
    planned_ground_minutes: int = Field(gt=0)
    towing_planned: bool
    regulated: bool
    estimated_off_block_utc: datetime | None = None
    target_off_block_utc: datetime | None = None
    target_start_up_utc: datetime | None = None
    target_take_off_utc: datetime | None = None
    calculated_take_off_utc: datetime | None = None
    taxi_out_minutes: int | None = None
    synthetic_scenario: str
    synthetic_expected_flags: list[str]

    @field_validator("scheduled_utc", "estimated_off_block_utc",
                     "target_off_block_utc", "target_start_up_utc",
                     "target_take_off_utc", "calculated_take_off_utc")
    @classmethod
    def _aware(cls, value: datetime | None) -> datetime | None:
        return require_aware(value, "a movement timestamp")


# =========================================================================== #
# The separation rules                                                        #
# =========================================================================== #
def distance_to_seconds(distance_nm: float, approach_speed_knots: float) -> float:
    """A distance minimum is flown, so what a controller works to is a time.

    The follower's approach speed is what turns one into the other, which is why the
    same pair of categories costs more runway time behind a slow aeroplane than
    behind a fast one.
    """
    return distance_nm / approach_speed_knots * 3600.0


def track_divergence(first: int, second: int) -> float:
    """The angle between two departure tracks, which is never more than 180."""
    difference = abs(first - second) % 360
    return float(difference if difference <= 180 else 360 - difference)


def derived_wake_category(kind: AircraftType,
                          categories: list[WakeCategory]) -> str:
    """The category the scheme's own bounds put an aircraft in.

    RECAT-EU is not a lookup table of type designators. Two types are named
    outright; everything else falls out of a mass bound and a wingspan bound, and
    the bounds travel in the dataset so that a revision to the scheme is a change to
    the data rather than to this function.
    """
    for row in categories:
        if kind.aircraft_type in row.named_types:
            return row.category
    for row in categories:
        if row.mtow_from_tonnes is not None \
                and kind.mtow_tonnes < row.mtow_from_tonnes:
            continue
        if row.mtow_to_tonnes is not None \
                and kind.mtow_tonnes >= row.mtow_to_tonnes:
            continue
        if row.wingspan_from_m is not None \
                and kind.wingspan_m <= row.wingspan_from_m:
            continue
        if row.wingspan_to_m is not None and kind.wingspan_m > row.wingspan_to_m:
            continue
        return row.category
    return kind.declared_wake_category


def wake_gap_seconds(policy: Policy, leader_category: str, follower_category: str,
                     stream: str, follower_speed_knots: float,
                     divergent: bool) -> float:
    """What the wake minimum alone costs in seconds, or zero where none applies.

    Most pairs of medium aircraft have no wake minimum between them at all, and the
    matrices say so with a blank rather than with a small number. Reading a blank as
    a zero distance would be the same arithmetic and a different claim: that the
    constraint exists and happens to be free.
    """
    if stream == "ARR":
        wake_nm = policy.arrival_separation_nm[leader_category][follower_category]
        return (distance_to_seconds(wake_nm, follower_speed_knots)
                if wake_nm is not None else 0.0)
    seconds = policy.departure_separation_seconds[leader_category][
        follower_category]
    if seconds is None:
        return 0.0
    value = float(seconds)
    if divergent:
        value = max(0.0, value - policy.divergent_departure_credit_seconds)
    return value


def required_gap_seconds(policy: Policy, leader_category: str,
                         follower_category: str, stream: str,
                         leader_occupancy_seconds: float,
                         follower_speed_knots: float,
                         divergent: bool) -> tuple[float, str]:
    """What the sequence owes between two movements, and which rule sets it.

    Three constraints run in parallel and the largest wins. The wake minimum is read
    off the declared categories, because a declaration is what a controller works
    to; the radar minimum and the runway occupancy are read off the aircraft
    themselves, because no amount of paperwork changes how fast one flies or how
    long it takes to vacate.
    """
    wake = wake_gap_seconds(policy, leader_category, follower_category, stream,
                            follower_speed_knots, divergent)
    occupancy = float(leader_occupancy_seconds)
    radar = (distance_to_seconds(policy.minimum_radar_separation_nm,
                                 follower_speed_knots)
             if stream == "ARR" else 0.0)
    best = max(wake, occupancy, radar)
    if wake > 0.0 and wake >= best:
        return best, "WAKE"
    if radar > 0.0 and radar >= best:
        return best, "RADAR"
    return best, "OCCUPANCY"


def declared_headway_seconds(runway: Runway, stream: str) -> float | None:
    """The headway one stream of this runway is declared to deliver.

    A declared hourly capacity is a statement about headway: forty-six movements an
    hour is a movement every seventy-eight seconds, which at a hundred and
    thirty-five knots is very nearly the three-mile radar minimum. On a mixed-mode
    runway the declaration covers arrivals and departures together, so one stream's
    share of it is half.

    A runway not declared for the stream at all has no headway for it. That is why a
    wrong-mode movement is reported as a mode error and not also as capacity lost in
    a stream the runway was never going to serve.
    """
    if (stream == "ARR" and runway.mode == "DEPARTURE") \
            or (stream == "DEP" and runway.mode == "ARRIVAL"):
        return None
    share = 2.0 if runway.mode == "MIXED" else 1.0
    return 3600.0 / runway.declared_movements_per_hour * share


def bin_limit(runway: Runway, policy: Policy) -> float:
    """The declared capacity shared out over one capacity bin."""
    return (runway.declared_movements_per_hour * policy.capacity_bin_minutes
            / 60.0)


def mode_matches(runway: Runway, stream: str) -> bool:
    return not ((stream == "ARR" and runway.mode == "DEPARTURE")
                or (stream == "DEP" and runway.mode == "ARRIVAL"))


# =========================================================================== #
# Response models                                                             #
# =========================================================================== #
class WakeView(BaseModel):
    declared_category: str
    derived_category: str
    category_consistent: bool
    leader_movement_id: str | None
    leader_category: str | None
    leader_aircraft_type: str | None
    gap_seconds: float | None
    required_seconds: float | None
    binding_constraint: str | None
    deficit_seconds: float | None
    wake_required_seconds: float
    wake_distance_nm: float | None
    radar_required_seconds: float
    leader_occupancy_seconds: float | None
    track_divergence_degrees: float | None
    divergent_credit_applied: bool


class MilestoneView(BaseModel):
    regulated: bool
    estimated_off_block_utc: datetime | None
    target_off_block_utc: datetime | None
    target_start_up_utc: datetime | None
    target_take_off_utc: datetime | None
    calculated_take_off_utc: datetime | None
    ctot_deviation_minutes: float | None
    window_early_minutes: int
    window_late_minutes: int
    within_ctot_window: bool | None
    taxi_out_minutes: int | None
    nominal_taxi_minutes: int
    taxi_deviation_minutes: int | None


class StandView(BaseModel):
    stand_id: str
    stand_code_letter: str
    aircraft_code_letter: str
    stand_max_wingspan_m: float
    aircraft_wingspan_m: float
    stand_border_regime: str
    flight_border_regime: str
    contact: bool
    multi_aircraft_ramp: bool
    adjacent_stand_ids: list[str]
    clash_with: str | None
    adjacent_clash_with: str | None
    planned_ground_minutes: int
    minimum_ground_minutes: int
    towing_threshold_minutes: int
    towing_planned: bool


class CapacityBinView(BaseModel):
    bin_start_utc: datetime
    bin_minutes: int
    demand: int
    limit: float
    declared_movements_per_hour: int
    within_capacity: bool


class MovementRow(BaseModel):
    movement_id: str
    airport_icao: str
    airport_name: str
    runway_id: str
    runway_designator: str
    runway_mode: str
    mode_matches_stream: bool
    airline_id: str
    airline_name: str
    designator: str
    flight_number: str
    movement: str
    aircraft_type: str
    aircraft_name: str
    seats: int
    scheduled_utc: datetime
    departure_track_degrees: int
    wake: WakeView
    milestones: MilestoneView
    stand: StandView
    capacity_bin: CapacityBinView
    severity: str | None
    flags: list[str]
    flag_notes: list[str]


class MovementPage(BaseModel):
    as_of_utc: datetime
    standard: str
    operational_day: date
    data: list[MovementRow]
    pagination: PageMeta
    summary: dict[str, Any]


class SequenceRequest(StrictModel):
    request_id: uuid.UUID
    mode: Literal["SIMULATE", "COMMIT"] = "SIMULATE"
    sequence_id: str = Field(pattern=r"^SEQ-[A-Z0-9-]{3,24}$")
    sequence_name: str = Field(min_length=3, max_length=160)
    requested_by: str = Field(min_length=2, max_length=80)
    runway_id: str = Field(min_length=3, max_length=24)
    stream: Literal["ARR", "DEP"]
    window_start_utc: datetime | None = None
    window_end_utc: datetime | None = None
    max_position_shift: int = Field(default=2, ge=0, le=6)
    respect_ctot: bool = True
    frozen_movement_ids: list[str] = Field(default_factory=list, max_length=500)
    note: str | None = Field(default=None, max_length=500)

    @field_validator("window_start_utc", "window_end_utc")
    @classmethod
    def _aware(cls, value: datetime | None) -> datetime | None:
        return require_aware(value, "a sequence window bound")

    @model_validator(mode="after")
    def _ordered(self) -> "SequenceRequest":
        if self.window_start_utc and self.window_end_utc \
                and self.window_end_utc <= self.window_start_utc:
            raise ValueError("window_end_utc must be after window_start_utc")
        return self


class SequenceRow(BaseModel):
    movement_id: str
    flight_number: str
    aircraft_type: str
    declared_category: str
    planned_position: int
    sequenced_position: int
    position_shift: int
    frozen: bool
    scheduled_utc: datetime
    sequenced_utc: datetime
    move_seconds: float
    gap_before_seconds: float | None
    required_before_seconds: float | None
    binding_constraint: str | None
    ctot_deviation_minutes: float | None
    within_ctot_window: bool | None


class SequenceResponse(BaseModel):
    request_id: uuid.UUID
    idempotent_replay: bool
    mode: str
    committed: bool
    sequence_id: str
    sequence_name: str
    requested_by: str
    decided_at: datetime
    runway_id: str
    airport_icao: str
    stream: str
    window_start_utc: datetime
    window_end_utc: datetime
    movements_in_scope: int
    max_position_shift: int
    frozen_movements: int
    ctot_release_times_applied: int
    idle_seconds_from_ctot: float
    planned_elapsed_seconds: float
    planned_minimum_seconds: float
    sequenced_elapsed_seconds: float
    seconds_saved: float
    planned_throughput_per_hour: float
    sequenced_throughput_per_hour: float
    declared_movements_per_hour: int
    movements_moved: int
    largest_shift: int
    planned_infringements: int
    sequenced_infringements: int
    planned_wasted_seconds: float
    sequenced_wasted_seconds: float
    ctot_breaches_before: int
    ctot_breaches_after: int
    rows: list[SequenceRow]
    warnings: list[str]


class RunwayCapacityRow(BaseModel):
    runway_id: str
    airport_icao: str
    airport_name: str
    designator: str
    mode: str
    stream: str
    declared_movements_per_hour: int
    declared_headway_seconds: float | None
    bin_minutes: int
    bin_limit: float
    movements: int
    peak_bin_demand: int
    bins_over_limit: int
    busiest_bin_start_utc: datetime | None
    first_movement_utc: datetime | None
    last_movement_utc: datetime | None
    mean_gap_seconds: float | None
    mean_required_seconds: float | None
    achievable_movements_per_hour: float | None
    achieved_movements_per_hour: float | None
    utilisation_pct: float | None
    wasted_seconds: float
    wasted_movements_equivalent: float
    infringements: int
    binding_mix: dict[str, int]
    oversubscribed: bool
    note: str


class RunwayCapacityPage(BaseModel):
    as_of_utc: datetime
    standard: str
    operational_day: date
    data: list[RunwayCapacityRow]
    pagination: PageMeta
    summary: dict[str, Any]


# =========================================================================== #
# Engine                                                                      #
# =========================================================================== #
class Engine:
    """Everything a movement has to be judged against, computed once at boot.

    A movement is not assessable on its own. It needs the movement in front of it in
    its own runway stream, the other aircraft planned onto its stand, and the
    quarter hour it lands in -- so the service builds those three indexes first and
    then evaluates each record against them.
    """

    def __init__(self, raw: dict[str, Any]) -> None:
        self.metadata = raw.get("metadata", {})
        self.policy = Policy.model_validate(raw["policy"])
        self.categories = parse_rows(WakeCategory, raw, "wake_categories")
        self.aircraft = {t.aircraft_type: t
                         for t in parse_rows(AircraftType, raw, "aircraft_types")}
        self.airports = {a.icao: a for a in parse_rows(Airport, raw, "airports")}
        self.runways = {r.runway_id: r for r in parse_rows(Runway, raw, "runways")}
        self.stands = {s.stand_id: s for s in parse_rows(Stand, raw, "stands")}
        self.airlines = {a.airline_id: a
                         for a in parse_rows(Airline, raw, "airlines")}
        self.movements = {m.movement_id: m
                          for m in parse_rows(Movement, raw, "movements")}
        self.derived_category = {
            code: derived_wake_category(kind, self.categories)
            for code, kind in self.aircraft.items()}
        self.as_of = self.policy.as_of_utc
        self.lock = threading.RLock()
        self.committed: dict[str, dict[str, Any]] = {}
        self.idempotency = IdempotencyCache()
        self._index()
        self.views = {mid: self._evaluate(mv) for mid, mv in self.movements.items()}
        self.flags = {mid: self._flags(self.movements[mid], view)
                      for mid, view in self.views.items()}
        self.rows = {mid: self._row(mv) for mid, mv in self.movements.items()}

    # -- indexes ----------------------------------------------------------- #
    def _index(self) -> None:
        streams: dict[tuple[str, str], list[Movement]] = defaultdict(list)
        for movement in self.movements.values():
            streams[(movement.runway_id, movement.movement)].append(movement)
        for owned in streams.values():
            owned.sort(key=lambda mv: (mv.scheduled_utc, mv.movement_id))
        self.streams = {key: [mv.movement_id for mv in owned]
                        for key, owned in streams.items()}
        self.predecessor: dict[str, str | None] = {}
        for owned in streams.values():
            previous: str | None = None
            for movement in owned:
                self.predecessor[movement.movement_id] = previous
                previous = movement.movement_id

        occupancy: dict[str, list[tuple[datetime, datetime, str]]] = defaultdict(list)
        for movement in self.movements.values():
            if movement.movement != "ARR":
                continue
            start = movement.scheduled_utc
            end = start + timedelta(minutes=movement.planned_ground_minutes)
            occupancy[movement.stand_id].append((start, end, movement.movement_id))
        for entries in occupancy.values():
            entries.sort()
        self.occupancy = occupancy

        bins: dict[tuple[str, int], int] = defaultdict(int)
        for movement in self.movements.values():
            bins[(movement.runway_id, self.bucket(movement.scheduled_utc))] += 1
        self.bins = bins

    def bucket(self, moment: datetime) -> int:
        return ((moment.hour * 60 + moment.minute)
                // self.policy.capacity_bin_minutes)

    def bucket_start(self, moment: datetime) -> datetime:
        minutes = self.bucket(moment) * self.policy.capacity_bin_minutes
        return moment.replace(hour=minutes // 60, minute=minutes % 60, second=0,
                              microsecond=0)

    # -- evaluation -------------------------------------------------------- #
    def _evaluate(self, movement: Movement) -> dict[str, Any]:
        policy = self.policy
        kind = self.aircraft[movement.aircraft_type]
        stand = self.stands[movement.stand_id]
        runway = self.runways[movement.runway_id]
        declared = movement.declared_wake_category
        radar_seconds = distance_to_seconds(policy.minimum_radar_separation_nm,
                                            kind.approach_speed_knots)

        leader_id = self.predecessor[movement.movement_id]
        leader = self.movements[leader_id] if leader_id else None
        gap: float | None = None
        required: float | None = None
        binding: str | None = None
        divergent = False
        divergence: float | None = None
        wake_nm: float | None = None
        wake_required = 0.0
        leader_occupancy: float | None = None
        if leader is not None:
            leader_kind = self.aircraft[leader.aircraft_type]
            leader_declared = leader.declared_wake_category
            gap = (movement.scheduled_utc - leader.scheduled_utc).total_seconds()
            if movement.movement == "DEP":
                divergence = track_divergence(leader.departure_track_degrees,
                                              movement.departure_track_degrees)
                divergent = divergence >= policy.divergent_track_degrees
                leader_occupancy = float(leader_kind.departure_occupancy_seconds)
            else:
                leader_occupancy = float(leader_kind.landing_occupancy_seconds)
                wake_nm = policy.arrival_separation_nm[leader_declared][declared]
            wake_required = wake_gap_seconds(policy, leader_declared, declared,
                                             movement.movement,
                                             kind.approach_speed_knots, divergent)
            required, binding = required_gap_seconds(
                policy, leader_declared, declared, movement.movement,
                leader_occupancy, kind.approach_speed_knots, divergent)

        clash: str | None = None
        adjacent_clash: str | None = None
        if movement.movement == "ARR":
            start = movement.scheduled_utc
            end = start + timedelta(minutes=movement.planned_ground_minutes)
            for other_start, other_end, other_id in self.occupancy[
                    movement.stand_id]:
                if other_id == movement.movement_id:
                    continue
                if start < other_end and other_start < end:
                    clash = other_id
                    break
            if CODE_LETTER_ORDER[kind.code_letter] >= 5 \
                    and stand.multi_aircraft_ramp:
                for neighbour in stand.adjacent_stand_ids:
                    for other_start, other_end, other_id in self.occupancy[
                            neighbour]:
                        if start < other_end and other_start < end:
                            adjacent_clash = other_id
                            break
                    if adjacent_clash:
                        break

        ctot_deviation: float | None = None
        if movement.calculated_take_off_utc and movement.target_take_off_utc:
            ctot_deviation = (movement.target_take_off_utc
                              - movement.calculated_take_off_utc
                              ).total_seconds() / 60.0

        return {
            "declared_category": declared,
            "derived_category": self.derived_category[movement.aircraft_type],
            "leader_movement_id": leader_id,
            "leader_category": leader.declared_wake_category if leader else None,
            "leader_aircraft_type": leader.aircraft_type if leader else None,
            "gap_seconds": gap,
            "required_seconds": required,
            "binding_constraint": binding,
            "wake_required_seconds": wake_required,
            "wake_distance_nm": wake_nm,
            "radar_required_seconds": radar_seconds,
            "leader_occupancy_seconds": leader_occupancy,
            "track_divergence_degrees": divergence,
            "divergent_credit_applied": divergent and wake_required > 0,
            "declared_headway_seconds": declared_headway_seconds(
                runway, movement.movement),
            "stand_clash_with": clash,
            "adjacent_clash_with": adjacent_clash,
            "bin_demand": self.bins[(movement.runway_id,
                                     self.bucket(movement.scheduled_utc))],
            "bin_limit": bin_limit(runway, policy),
            "ctot_deviation_minutes": ctot_deviation,
            "nominal_taxi_minutes": stand.nominal_taxi_minutes,
            "minimum_ground_minutes": kind.minimum_ground_minutes,
            "runway_mode": runway.mode,
        }

    def _flags(self, movement: Movement, view: dict[str, Any]) -> list[str]:
        policy = self.policy
        kind = self.aircraft[movement.aircraft_type]
        stand = self.stands[movement.stand_id]
        flags: list[str] = []
        if view["declared_category"] != view["derived_category"]:
            flags.append("WAKE_CATEGORY_MISDECLARED")
        if view["gap_seconds"] is not None:
            if view["wake_required_seconds"] > 0 \
                    and view["gap_seconds"] < view["wake_required_seconds"] - 1e-9:
                flags.append("WAKE_SEPARATION_INFRINGED"
                             if movement.movement == "ARR"
                             else "DEPARTURE_SEPARATION_INFRINGED")
            if movement.movement == "ARR" \
                    and view["gap_seconds"] < view["radar_required_seconds"] - 1e-9:
                flags.append("RADAR_SEPARATION_INFRINGED")
            if view["leader_occupancy_seconds"] is not None \
                    and view["gap_seconds"] \
                    < view["leader_occupancy_seconds"] - 1e-9:
                flags.append("RUNWAY_OCCUPANCY_CONFLICT")
            if view["required_seconds"] is not None \
                    and view["declared_headway_seconds"] is not None \
                    and view["gap_seconds"] > max(
                        view["required_seconds"],
                        view["declared_headway_seconds"]) \
                    + policy.wasted_gap_seconds:
                flags.append("CAPACITY_WASTED_BY_SEQUENCE")
        if view["divergent_credit_applied"]:
            flags.append("DIVERGENT_DEPARTURE_CREDIT_APPLIED")
        if movement.regulated and movement.calculated_take_off_utc is None:
            flags.append("CTOT_ABSENT_WHILE_REGULATED")
        if view["ctot_deviation_minutes"] is not None \
                and not (-policy.ctot_window_early_minutes
                         <= view["ctot_deviation_minutes"]
                         <= policy.ctot_window_late_minutes):
            flags.append("CTOT_WINDOW_MISSED")
        if movement.target_start_up_utc and movement.target_off_block_utc \
                and movement.target_start_up_utc < movement.target_off_block_utc:
            flags.append("TSAT_BEFORE_TOBT")
        if movement.target_off_block_utc and movement.estimated_off_block_utc \
                and movement.target_off_block_utc \
                < movement.estimated_off_block_utc:
            flags.append("TOBT_BEFORE_ESTIMATED_OFF_BLOCK")
        if movement.taxi_out_minutes is not None \
                and abs(movement.taxi_out_minutes - view["nominal_taxi_minutes"]) \
                > policy.taxi_time_tolerance_minutes:
            flags.append("TAXI_TIME_IMPLAUSIBLE")
        if CODE_LETTER_ORDER[kind.code_letter] \
                > CODE_LETTER_ORDER[stand.code_letter]:
            flags.append("STAND_CODE_INCOMPATIBLE")
        if kind.wingspan_m > stand.max_wingspan_m:
            flags.append("STAND_WINGSPAN_EXCEEDED")
        if view["adjacent_clash_with"] is not None:
            flags.append("ADJACENT_STAND_BLOCKED")
        if stand.border_regime not in (movement.border_regime, "BOTH"):
            flags.append("STAND_BORDER_MISMATCH")
        if view["stand_clash_with"] is not None:
            flags.append("STAND_DOUBLE_BOOKED")
        if movement.movement == "ARR" and not stand.contact \
                and movement.seats >= policy.remote_widebody_seats:
            flags.append("REMOTE_STAND_FOR_WIDEBODY")
        if movement.movement == "ARR" \
                and movement.planned_ground_minutes \
                < view["minimum_ground_minutes"]:
            flags.append("GROUND_TIME_BELOW_MINIMUM")
        if movement.movement == "ARR" \
                and movement.planned_ground_minutes \
                > policy.towing_threshold_minutes \
                and not movement.towing_planned:
            flags.append("TOWING_REQUIRED_NOT_PLANNED")
        if not mode_matches(self.runways[movement.runway_id], movement.movement):
            flags.append("RUNWAY_MODE_MISMATCH")
        if view["bin_demand"] > view["bin_limit"]:
            flags.append("DECLARED_CAPACITY_EXCEEDED")
        return sorted(set(flags))

    # -- row building ------------------------------------------------------ #
    def _row(self, movement: Movement) -> MovementRow:
        view = self.views[movement.movement_id]
        flags = self.flags[movement.movement_id]
        policy = self.policy
        kind = self.aircraft[movement.aircraft_type]
        stand = self.stands[movement.stand_id]
        runway = self.runways[movement.runway_id]
        airport = self.airports[movement.airport_icao]
        airline = self.airlines[movement.airline_id]
        severity = max((SEVERITY_OF_FLAG[f] for f in flags),
                       key=lambda name: SEVERITY_RANK[name], default=None)
        deficit = None
        if view["gap_seconds"] is not None and view["required_seconds"] is not None:
            deficit = round(view["required_seconds"] - view["gap_seconds"], 2)
        within_window = None
        if view["ctot_deviation_minutes"] is not None:
            within_window = (-policy.ctot_window_early_minutes
                             <= view["ctot_deviation_minutes"]
                             <= policy.ctot_window_late_minutes)
        taxi_deviation = (movement.taxi_out_minutes - stand.nominal_taxi_minutes
                          if movement.taxi_out_minutes is not None else None)
        return MovementRow(
            movement_id=movement.movement_id, airport_icao=movement.airport_icao,
            airport_name=airport.name, runway_id=movement.runway_id,
            runway_designator=runway.designator, runway_mode=runway.mode,
            mode_matches_stream=mode_matches(runway, movement.movement),
            airline_id=movement.airline_id, airline_name=airline.name,
            designator=airline.designator, flight_number=movement.flight_number,
            movement=movement.movement, aircraft_type=movement.aircraft_type,
            aircraft_name=kind.name, seats=movement.seats,
            scheduled_utc=movement.scheduled_utc,
            departure_track_degrees=movement.departure_track_degrees,
            wake=WakeView(
                declared_category=view["declared_category"],
                derived_category=view["derived_category"],
                category_consistent=view["declared_category"]
                == view["derived_category"],
                leader_movement_id=view["leader_movement_id"],
                leader_category=view["leader_category"],
                leader_aircraft_type=view["leader_aircraft_type"],
                gap_seconds=(round(view["gap_seconds"], 2)
                             if view["gap_seconds"] is not None else None),
                required_seconds=(round(view["required_seconds"], 2)
                                  if view["required_seconds"] is not None else None),
                binding_constraint=view["binding_constraint"],
                deficit_seconds=deficit,
                wake_required_seconds=round(view["wake_required_seconds"], 2),
                wake_distance_nm=view["wake_distance_nm"],
                radar_required_seconds=round(view["radar_required_seconds"], 2),
                leader_occupancy_seconds=view["leader_occupancy_seconds"],
                track_divergence_degrees=view["track_divergence_degrees"],
                divergent_credit_applied=view["divergent_credit_applied"]),
            milestones=MilestoneView(
                regulated=movement.regulated,
                estimated_off_block_utc=movement.estimated_off_block_utc,
                target_off_block_utc=movement.target_off_block_utc,
                target_start_up_utc=movement.target_start_up_utc,
                target_take_off_utc=movement.target_take_off_utc,
                calculated_take_off_utc=movement.calculated_take_off_utc,
                ctot_deviation_minutes=(
                    round(view["ctot_deviation_minutes"], 2)
                    if view["ctot_deviation_minutes"] is not None else None),
                window_early_minutes=policy.ctot_window_early_minutes,
                window_late_minutes=policy.ctot_window_late_minutes,
                within_ctot_window=within_window,
                taxi_out_minutes=movement.taxi_out_minutes,
                nominal_taxi_minutes=stand.nominal_taxi_minutes,
                taxi_deviation_minutes=taxi_deviation),
            stand=StandView(
                stand_id=stand.stand_id, stand_code_letter=stand.code_letter,
                aircraft_code_letter=kind.code_letter,
                stand_max_wingspan_m=stand.max_wingspan_m,
                aircraft_wingspan_m=kind.wingspan_m,
                stand_border_regime=stand.border_regime,
                flight_border_regime=movement.border_regime,
                contact=stand.contact,
                multi_aircraft_ramp=stand.multi_aircraft_ramp,
                adjacent_stand_ids=list(stand.adjacent_stand_ids),
                clash_with=view["stand_clash_with"],
                adjacent_clash_with=view["adjacent_clash_with"],
                planned_ground_minutes=movement.planned_ground_minutes,
                minimum_ground_minutes=kind.minimum_ground_minutes,
                towing_threshold_minutes=policy.towing_threshold_minutes,
                towing_planned=movement.towing_planned),
            capacity_bin=CapacityBinView(
                bin_start_utc=self.bucket_start(movement.scheduled_utc),
                bin_minutes=policy.capacity_bin_minutes,
                demand=view["bin_demand"], limit=round(view["bin_limit"], 2),
                declared_movements_per_hour=runway.declared_movements_per_hour,
                within_capacity=view["bin_demand"] <= view["bin_limit"]),
            severity=severity, flags=flags,
            flag_notes=[FLAGS[f] for f in flags])


# =========================================================================== #
# Resequencing under a constrained position shift                             #
# =========================================================================== #
def shift_budget(count: int, shift: int) -> int:
    """How much work the exact resequencing of this many movements would take.

    The search is exact rather than greedy, and its cost grows as two to the power
    of the window width, so the service measures the work before starting it and
    refuses rather than hanging. A narrower window or a smaller shift brings it back
    inside the budget.
    """
    width = 2 * shift + 1
    return count * (2 ** width) * (width + 1) * width


SHIFT_BUDGET_LIMIT = 6_000_000


def constrained_position_shift(count: int, shift: int, frozen: set[int],
                               cost: list[list[float]]) -> list[int]:
    """The order that owes the least separation, with nobody moving far.

    Resequencing a runway is not a free hand. A controller will accept an aircraft
    being taken a couple of places out of turn and will not accept one being taken
    twenty, because the crews are briefed, the stands are planned and the arrival
    streams are already established -- so the classic formulation bounds how far any
    movement may travel from where it was planned and optimises inside that bound.

    The search is exact. At each output position only the movements within the shift
    of it can be taken, and every movement more than the shift behind must already
    have been taken, so the live state is which of a narrow window of movements have
    gone and which went last. That is a few hundred states per position rather than
    a factorial, and it returns the best order and not merely a good one.

    Returns the planned indices in sequenced order. A solution always exists,
    whatever is frozen: the planned order itself moves nobody and therefore satisfies
    both the bound and every frozen position, so the search can only improve on it.
    """
    if count == 0:
        return []
    if shift == 0:
        return list(range(count))
    width = 2 * shift + 1
    # bit m of the mask is the movement at planned index (position - shift + m);
    # indices before the start count as already taken.
    states: dict[tuple[int, int], tuple[float, int, tuple[int, int] | None]] = {}
    initial_mask = (1 << shift) - 1
    states[(initial_mask, -1)] = (0.0, -1, None)
    history: list[dict[tuple[int, int], tuple[float, int, tuple[int, int] | None]]] = []

    for position in range(count):
        following: dict[tuple[int, int],
                        tuple[float, int, tuple[int, int] | None]] = {}
        low = position - shift
        for (mask, last), (total, _, _) in states.items():
            for offset in range(width):
                index = low + offset
                if index < 0 or index >= count:
                    continue
                if mask & (1 << offset):
                    continue
                if index in frozen and index != position:
                    continue
                if position in frozen and index != position:
                    continue
                filled = mask | (1 << offset)
                if not filled & 1:
                    continue  # the movement that must go now has not gone
                spent = total + (cost[last][index] if last >= 0 else 0.0)
                key = (filled >> 1, index)
                current = following.get(key)
                if current is None or spent < current[0] - 1e-12:
                    following[key] = (spent, index, (mask, last))
        history.append(following)
        states = following

    # Only the states in which every movement has been taken can end the sequence.
    final = (1 << shift) - 1
    complete = sorted((total, key) for key, (total, _, _) in states.items()
                      if key[0] & final == final)
    key = complete[0][1]
    order: list[int] = []
    for position in range(count - 1, -1, -1):
        _, index, previous = history[position][key]
        order.append(index)
        if previous is None:
            break
        key = previous
    order.reverse()
    return order


class Sequencer:
    """Builds the separation cost matrix for one runway stream and resequences it."""

    def __init__(self, engine: Engine, runway: Runway, stream: str,
                 movements: list[Movement]) -> None:
        self.engine = engine
        self.runway = runway
        self.stream = stream
        self.movements = movements
        policy = engine.policy
        count = len(movements)
        self.cost = [[0.0] * count for _ in range(count)]
        self.binding = [["NONE"] * count for _ in range(count)]
        for leader in range(count):
            leader_movement = movements[leader]
            leader_kind = engine.aircraft[leader_movement.aircraft_type]
            occupancy = float(leader_kind.departure_occupancy_seconds
                              if stream == "DEP"
                              else leader_kind.landing_occupancy_seconds)
            for follower in range(count):
                if follower == leader:
                    continue
                follower_movement = movements[follower]
                follower_kind = engine.aircraft[follower_movement.aircraft_type]
                divergent = False
                if stream == "DEP":
                    divergent = track_divergence(
                        leader_movement.departure_track_degrees,
                        follower_movement.departure_track_degrees) \
                        >= policy.divergent_track_degrees
                required, binding = required_gap_seconds(
                    policy, leader_movement.declared_wake_category,
                    follower_movement.declared_wake_category, stream, occupancy,
                    follower_kind.approach_speed_knots, divergent)
                self.cost[leader][follower] = required
                self.binding[leader][follower] = binding

    def planned_minimum(self) -> float:
        return sum(self.cost[i][i + 1] for i in range(len(self.movements) - 1))

    def release_time(self, movement: Movement) -> datetime | None:
        """The earliest a regulated departure may be taken.

        A calculated take-off time is a window and not an instant: five minutes
        early to ten minutes late. Compressing a sequence pulls everything earlier,
        so without a release time the resequencing would buy capacity by taking
        regulated departures before the network will accept them -- which is not a
        saving, it is a hold somewhere else.
        """
        if movement.calculated_take_off_utc is None:
            return None
        return movement.calculated_take_off_utc - timedelta(
            minutes=self.engine.policy.ctot_window_early_minutes)

    def lay_down(self, order: list[int], anchor: datetime,
                 respect_ctot: bool) -> tuple[list[datetime], int, float]:
        """Turn an order into times: each movement as early as the rules allow.

        A required gap is a float and a timestamp is whole microseconds, so the gap
        is rounded *up* to the next microsecond rather than to the nearest one. The
        difference is invisible on the clock and decisive in the arithmetic: round
        to nearest and half the pairs in the resequenced plan come out a fraction of
        a microsecond short of their own minimum, which is a rounding artefact that
        reads as an infringement.
        """
        times: list[datetime] = []
        applied = 0
        idle = 0.0
        for place, index in enumerate(order):
            movement = self.movements[index]
            if place == 0:
                moment = anchor
            else:
                previous = order[place - 1]
                moment = times[place - 1] + timedelta(
                    microseconds=math.ceil(self.cost[previous][index] * 1e6))
            if respect_ctot:
                release = self.release_time(movement)
                if release is not None and release > moment:
                    idle += (release - moment).total_seconds()
                    moment = release
                    applied += 1
            times.append(moment)
        return times, applied, idle


# =========================================================================== #
# Runway capacity                                                             #
# =========================================================================== #
def capacity_rows(engine: Engine) -> list[RunwayCapacityRow]:
    """One row per runway and stream: what it is declared to do and what it does."""
    rows: list[RunwayCapacityRow] = []
    policy = engine.policy
    for (runway_id, stream), ids in sorted(engine.streams.items()):
        runway = engine.runways[runway_id]
        airport = engine.airports[runway.airport_icao]
        movements = [engine.movements[mid] for mid in ids]
        headway = declared_headway_seconds(runway, stream)
        limit = bin_limit(runway, policy)
        buckets: dict[int, int] = defaultdict(int)
        for movement in movements:
            buckets[engine.bucket(movement.scheduled_utc)] += 1
        peak = max(buckets.values()) if buckets else 0
        over = sum(1 for count in buckets.values() if count > limit)
        busiest = None
        if buckets:
            index = max(sorted(buckets), key=lambda key: buckets[key])
            minutes = index * policy.capacity_bin_minutes
            busiest = movements[0].scheduled_utc.replace(
                hour=minutes // 60, minute=minutes % 60, second=0, microsecond=0)
        gaps: list[float] = []
        requirements: list[float] = []
        wasted = 0.0
        infringements = 0
        mix: dict[str, int] = defaultdict(int)
        for mid in ids:
            view = engine.views[mid]
            if view["gap_seconds"] is None:
                continue
            gaps.append(view["gap_seconds"])
            requirements.append(view["required_seconds"])
            mix[view["binding_constraint"]] += 1
            if any(flag in INFRINGEMENT_FLAGS for flag in engine.flags[mid]):
                infringements += 1
            floor = view["required_seconds"]
            if headway is not None:
                floor = max(floor, headway)
            if view["gap_seconds"] > floor:
                wasted += view["gap_seconds"] - floor
        mean_gap = statistics.fmean(gaps) if gaps else None
        mean_required = statistics.fmean(requirements) if requirements else None
        achievable = 3600.0 / mean_required if mean_required else None
        achieved = 3600.0 / mean_gap if mean_gap else None
        utilisation = (achieved / runway.declared_movements_per_hour * 100.0
                       if achieved is not None else None)
        rows.append(RunwayCapacityRow(
            runway_id=runway_id, airport_icao=runway.airport_icao,
            airport_name=airport.name, designator=runway.designator,
            mode=runway.mode, stream=stream,
            declared_movements_per_hour=runway.declared_movements_per_hour,
            declared_headway_seconds=(round(headway, 2)
                                      if headway is not None else None),
            bin_minutes=policy.capacity_bin_minutes, bin_limit=round(limit, 2),
            movements=len(ids), peak_bin_demand=peak, bins_over_limit=over,
            busiest_bin_start_utc=busiest,
            first_movement_utc=movements[0].scheduled_utc if movements else None,
            last_movement_utc=movements[-1].scheduled_utc if movements else None,
            mean_gap_seconds=round(mean_gap, 2) if mean_gap is not None else None,
            mean_required_seconds=(round(mean_required, 2)
                                   if mean_required is not None else None),
            achievable_movements_per_hour=(round(achievable, 2)
                                           if achievable is not None else None),
            achieved_movements_per_hour=(round(achieved, 2)
                                         if achieved is not None else None),
            utilisation_pct=(round(utilisation, 2)
                             if utilisation is not None else None),
            wasted_seconds=round(wasted, 2),
            wasted_movements_equivalent=(round(wasted / mean_required, 2)
                                         if mean_required else 0.0),
            infringements=infringements, binding_mix=dict(sorted(mix.items())),
            oversubscribed=over > 0,
            note=f"{runway.designator} at {runway.airport_icao}, {stream} stream: "
                 f"{len(ids)} movements, declared {runway.declared_movements_per_hour}"
                 f" an hour"
                 + ("" if mode_matches(runway, stream)
                    else " -- and not declared for this stream at all")
                 + "."))
    return rows


# =========================================================================== #
# App wiring                                                                  #
# =========================================================================== #
class AppState:
    engine: Engine
    capacity: list[RunwayCapacityRow]
    idempotency: IdempotencyCache
    payloads: dict[str, str]
    started_at: datetime


state = AppState()


@asynccontextmanager
async def lifespan(_: FastAPI):
    raw = load_dataset(settings.dataset_path)
    state.engine = Engine(raw)
    state.capacity = capacity_rows(state.engine)
    state.idempotency = IdempotencyCache()
    state.payloads = {}
    state.started_at = utcnow()
    logger.info("Loaded %d movements on %d runways at %d airports for %s",
                len(state.engine.movements), len(state.engine.runways),
                len(state.engine.airports),
                state.engine.policy.operational_day.isoformat())
    if settings.require_api_key and DEV_API_KEY in settings.api_keys:
        logger.warning("Default development API key is active -- set "
                       "AIRSIDE_API_KEYS.")
    yield


app = FastAPI(title=settings.app_name, version=settings.app_version,
              lifespan=lifespan,
              responses={401: {"model": ErrorEnvelope},
                         404: {"model": ErrorEnvelope},
                         409: {"model": ErrorEnvelope},
                         413: {"model": ErrorEnvelope},
                         422: {"model": ErrorEnvelope},
                         429: {"model": ErrorEnvelope}})
install_infra(app)


@app.get("/health", tags=["ops"])
def health() -> dict[str, Any]:
    engine = state.engine
    return {"status": "ok", "version": settings.app_version,
            "movements": len(engine.movements), "runways": len(engine.runways),
            "airports": len(engine.airports), "stands": len(engine.stands),
            "aircraft_types": len(engine.aircraft),
            "airlines": len(engine.airlines),
            "wake_categories": len(engine.categories),
            "operational_day": engine.policy.operational_day.isoformat(),
            "as_of_utc": engine.as_of.isoformat(),
            "sequences_recorded": len(engine.committed),
            "uptime_seconds": int((utcnow() - state.started_at).total_seconds())}


def _unknown(values: list[str], known: set[str], code: str, label: str) -> None:
    missing = sorted(set(values) - known)
    if missing:
        raise api_error(404, code, f"Unknown {label}.",
                        {"unknown": missing, "known": sorted(known)[:40]})


@app.get("/api/v1/movements/airside", response_model=MovementPage,
         tags=["movements"])
def movements_airside(
        actor: Annotated[str, Depends(require_api_key)],
        airport_icao: Annotated[list[str] | None, Query()] = None,
        runway_id: Annotated[list[str] | None, Query()] = None,
        airline_id: Annotated[list[str] | None, Query()] = None,
        aircraft_type: Annotated[list[str] | None, Query()] = None,
        flag: Annotated[list[str] | None, Query()] = None,
        severity: Annotated[list[str] | None, Query()] = None,
        movement: Annotated[str | None, Query(pattern="^(ARR|DEP)$")] = None,
        declared_category: Annotated[str | None,
                                     Query(pattern="^[A-F]$")] = None,
        binding_constraint: Annotated[
            str | None, Query(pattern="^(WAKE|RADAR|OCCUPANCY)$")] = None,
        misdeclared: bool | None = None,
        infringed: bool | None = None,
        regulated: bool | None = None,
        within_capacity: bool | None = None,
        min_deficit_seconds: Annotated[float | None, Query(ge=0)] = None,
        sort_by: Annotated[str, Query(pattern="^(time|gap|deficit|required|"
                                      "movement_id)$")] = "time",
        sort_dir: Annotated[str, Query(pattern="^(asc|desc)$")] = "asc",
        page: Annotated[int, Query(ge=1)] = 1,
        page_size: Annotated[int, Query(ge=1, le=200)] = 50) -> MovementPage:
    """Every movement against the separation, milestone and stand rules."""
    engine = state.engine
    if airport_icao:
        _unknown(airport_icao, set(engine.airports), "AIRPORT_NOT_FOUND", "airport")
    if runway_id:
        _unknown(runway_id, set(engine.runways), "RUNWAY_NOT_FOUND", "runway")
    if airline_id:
        _unknown(airline_id, set(engine.airlines), "AIRLINE_NOT_FOUND", "airline")
    if aircraft_type:
        _unknown(aircraft_type, set(engine.aircraft), "AIRCRAFT_TYPE_NOT_FOUND",
                 "aircraft type")
    if flag:
        _unknown(flag, set(FLAGS), "FLAG_NOT_FOUND", "flag")
    if severity:
        _unknown(severity, set(SEVERITY_RANK), "SEVERITY_NOT_FOUND", "severity")

    rows = list(engine.rows.values())
    if airport_icao:
        wanted = set(airport_icao)
        rows = [r for r in rows if r.airport_icao in wanted]
    if runway_id:
        wanted = set(runway_id)
        rows = [r for r in rows if r.runway_id in wanted]
    if airline_id:
        wanted = set(airline_id)
        rows = [r for r in rows if r.airline_id in wanted]
    if aircraft_type:
        wanted = set(aircraft_type)
        rows = [r for r in rows if r.aircraft_type in wanted]
    if movement:
        rows = [r for r in rows if r.movement == movement]
    if declared_category:
        rows = [r for r in rows if r.wake.declared_category == declared_category]
    if binding_constraint:
        rows = [r for r in rows
                if r.wake.binding_constraint == binding_constraint]
    if flag:
        wanted = set(flag)
        rows = [r for r in rows if wanted & set(r.flags)]
    if severity:
        wanted = set(severity)
        rows = [r for r in rows if r.severity in wanted]
    if misdeclared is not None:
        rows = [r for r in rows if r.wake.category_consistent != misdeclared]
    if infringed is not None:
        rows = [r for r in rows
                if bool(set(r.flags) & set(INFRINGEMENT_FLAGS)) == infringed]
    if regulated is not None:
        rows = [r for r in rows if r.milestones.regulated == regulated]
    if within_capacity is not None:
        rows = [r for r in rows
                if r.capacity_bin.within_capacity == within_capacity]
    if min_deficit_seconds is not None:
        rows = [r for r in rows if r.wake.deficit_seconds is not None
                and r.wake.deficit_seconds >= min_deficit_seconds]

    keys = {
        "time": lambda r: (r.scheduled_utc, r.movement_id),
        "gap": lambda r: (r.wake.gap_seconds if r.wake.gap_seconds is not None
                          else -1.0, r.movement_id),
        "deficit": lambda r: (r.wake.deficit_seconds
                              if r.wake.deficit_seconds is not None
                              else -1e9, r.movement_id),
        "required": lambda r: (r.wake.required_seconds
                               if r.wake.required_seconds is not None
                               else -1.0, r.movement_id),
        "movement_id": lambda r: r.movement_id,
    }
    rows.sort(key=keys[sort_by], reverse=sort_dir == "desc")
    page_rows, meta = paginate(rows, page, page_size)

    flag_counts: dict[str, int] = defaultdict(int)
    severity_counts: dict[str, int] = defaultdict(int)
    binding: dict[str, int] = defaultdict(int)
    for row in rows:
        for name in row.flags:
            flag_counts[name] += 1
        if row.severity:
            severity_counts[row.severity] += 1
        if row.wake.binding_constraint:
            binding[row.wake.binding_constraint] += 1
    gaps = [r.wake.gap_seconds for r in rows if r.wake.gap_seconds is not None]
    summary = {
        "movements": len(rows),
        "arrivals": sum(1 for r in rows if r.movement == "ARR"),
        "departures": sum(1 for r in rows if r.movement == "DEP"),
        "with_findings": sum(1 for r in rows if r.flags),
        "infringements": sum(1 for r in rows
                             if set(r.flags) & set(INFRINGEMENT_FLAGS)),
        "misdeclared_categories": sum(1 for r in rows
                                      if not r.wake.category_consistent),
        "over_declared_capacity": sum(1 for r in rows
                                      if not r.capacity_bin.within_capacity),
        "mean_gap_seconds": round(statistics.fmean(gaps), 2) if gaps else None,
        "by_flag": dict(sorted(flag_counts.items())),
        "by_severity": dict(sorted(severity_counts.items())),
        "binding_mix": dict(sorted(binding.items())),
    }
    return MovementPage(as_of_utc=engine.as_of, standard=engine.policy.standard,
                        operational_day=engine.policy.operational_day,
                        data=page_rows, pagination=meta, summary=summary)


@app.post("/api/v1/sequence/optimise", response_model=SequenceResponse,
          tags=["sequencing"])
def sequence_optimise(req: SequenceRequest,
                      actor: Annotated[str, Depends(require_api_key)]
                      ) -> SequenceResponse:
    """Resequence one runway stream under a constrained position shift.

    The order of a runway stream is a capacity decision in its own right: behind a
    heavy aircraft a light follower costs eight miles and a heavy follower three, so
    the same set of movements can clear the runway in materially different times
    depending only on the order they are taken in.
    """
    engine = state.engine
    key = str(req.request_id)
    fingerprint = hashlib.sha256(
        req.model_dump_json(exclude={"request_id"}).encode()).hexdigest()
    cached = state.idempotency.get(key)
    if cached is not None:
        if state.payloads.get(key) != fingerprint:
            raise api_error(409, "IDEMPOTENCY_KEY_REUSED",
                            "This request_id was used with a different payload.",
                            {"request_id": key})
        return cached.model_copy(update={"idempotent_replay": True})

    runway = engine.runways.get(req.runway_id)
    if runway is None:
        raise api_error(404, "RUNWAY_NOT_FOUND", "Unknown runway.",
                        {"unknown": [req.runway_id],
                         "known": sorted(engine.runways)})
    if req.max_position_shift > settings.max_position_shift_limit:
        raise api_error(422, "POSITION_SHIFT_TOO_LARGE",
                        "The position shift is larger than this service allows.",
                        {"requested": req.max_position_shift,
                         "limit": settings.max_position_shift_limit})

    with engine.lock:
        if req.mode == "COMMIT" and req.sequence_id in engine.committed:
            previous = engine.committed[req.sequence_id]
            raise api_error(409, "SEQUENCE_ALREADY_COMMITTED",
                            "This sequence has already been committed.",
                            {"sequence_id": req.sequence_id,
                             "decided_at": previous["decided_at"]})

        ids = engine.streams.get((req.runway_id, req.stream), [])
        scope = [engine.movements[mid] for mid in ids]
        if req.window_start_utc:
            scope = [mv for mv in scope
                     if mv.scheduled_utc >= req.window_start_utc]
        if req.window_end_utc:
            scope = [mv for mv in scope if mv.scheduled_utc <= req.window_end_utc]
        if len(scope) < 2:
            raise api_error(422, "NO_MOVEMENTS_IN_SCOPE",
                            "Fewer than two movements are planned on this runway "
                            "stream in the window, so there is nothing to "
                            "resequence.",
                            {"runway_id": req.runway_id, "stream": req.stream,
                             "in_scope": len(scope)})
        if len(scope) > settings.max_sequence_movements:
            raise api_error(413, "TOO_MANY_MOVEMENTS",
                            f"At most {settings.max_sequence_movements} movements "
                            "in one resequencing run; narrow the window.",
                            {"in_scope": len(scope)})
        budget = shift_budget(len(scope), req.max_position_shift)
        if budget > SHIFT_BUDGET_LIMIT:
            raise api_error(413, "SEQUENCE_SEARCH_TOO_LARGE",
                            "An exact search over this many movements at this "
                            "position shift is beyond the service's budget; "
                            "narrow the window or reduce the shift.",
                            {"in_scope": len(scope),
                             "max_position_shift": req.max_position_shift,
                             "work": budget, "budget": SHIFT_BUDGET_LIMIT})

        positions = {mv.movement_id: index for index, mv in enumerate(scope)}
        unknown = sorted(set(req.frozen_movement_ids) - set(positions))
        if unknown:
            raise api_error(404, "MOVEMENT_NOT_IN_SCOPE",
                            "A frozen movement is not in the window being "
                            "resequenced.", {"unknown": unknown})
        frozen = {positions[mid] for mid in req.frozen_movement_ids}

        sequencer = Sequencer(engine, runway, req.stream, scope)
        order = constrained_position_shift(len(scope), req.max_position_shift,
                                           frozen, sequencer.cost)
        anchor = scope[0].scheduled_utc
        times, applied, idle = sequencer.lay_down(order, anchor, req.respect_ctot)
        planned_minimum = sequencer.planned_minimum()
        planned_elapsed = (scope[-1].scheduled_utc
                           - scope[0].scheduled_utc).total_seconds()
        sequenced_elapsed = (times[-1] - times[0]).total_seconds()
        headway = declared_headway_seconds(runway, req.stream)

        planned_wasted = 0.0
        planned_infringements = 0
        for index in range(1, len(scope)):
            gap = (scope[index].scheduled_utc
                   - scope[index - 1].scheduled_utc).total_seconds()
            required = sequencer.cost[index - 1][index]
            floor = required if headway is None else max(required, headway)
            if gap > floor:
                planned_wasted += gap - floor
            if gap < required - 1e-9:
                planned_infringements += 1

        sequenced_wasted = 0.0
        sequenced_infringements = 0
        rows: list[SequenceRow] = []
        before_breaches = 0
        after_breaches = 0
        early = engine.policy.ctot_window_early_minutes
        late = engine.policy.ctot_window_late_minutes
        for place, index in enumerate(order):
            movement = scope[index]
            gap = None
            required = None
            binding = None
            if place > 0:
                previous = order[place - 1]
                gap = (times[place] - times[place - 1]).total_seconds()
                required = sequencer.cost[previous][index]
                binding = sequencer.binding[previous][index]
                floor = required if headway is None else max(required, headway)
                if gap > floor:
                    sequenced_wasted += gap - floor
                if gap < required - 1e-9:
                    sequenced_infringements += 1
            deviation = None
            within = None
            if movement.calculated_take_off_utc is not None:
                planned_deviation = engine.views[movement.movement_id][
                    "ctot_deviation_minutes"]
                if planned_deviation is not None \
                        and not (-early <= planned_deviation <= late):
                    before_breaches += 1
                shift_seconds = (times[place] - movement.scheduled_utc
                                 ).total_seconds()
                target = movement.target_take_off_utc
                if target is not None:
                    moved_target = target + timedelta(seconds=shift_seconds)
                    deviation = (moved_target - movement.calculated_take_off_utc
                                 ).total_seconds() / 60.0
                    within = -early <= deviation <= late
                    if not within:
                        after_breaches += 1
            rows.append(SequenceRow(
                movement_id=movement.movement_id,
                flight_number=movement.flight_number,
                aircraft_type=movement.aircraft_type,
                declared_category=movement.declared_wake_category,
                planned_position=index, sequenced_position=place,
                position_shift=place - index, frozen=index in frozen,
                scheduled_utc=movement.scheduled_utc,
                sequenced_utc=times[place],
                move_seconds=round((times[place] - movement.scheduled_utc
                                    ).total_seconds(), 2),
                gap_before_seconds=round(gap, 2) if gap is not None else None,
                required_before_seconds=(round(required, 2)
                                         if required is not None else None),
                binding_constraint=binding,
                ctot_deviation_minutes=(round(deviation, 2)
                                        if deviation is not None else None),
                within_ctot_window=within))

        sequenced_minimum = sum(
            sequencer.cost[order[i - 1]][order[i]] for i in range(1, len(order)))
        pairs = max(1, len(scope) - 1)
        warnings: list[str] = []
        if req.max_position_shift == 0:
            warnings.append("A position shift of zero leaves the planned order "
                            "untouched, so the run measures the plan rather than "
                            "improving it.")
        if sequenced_minimum >= planned_minimum - 1e-6:
            warnings.append("The planned order already owes the least separation "
                            "available inside this position shift; a wider shift "
                            "is the only way to find more.")
        if applied:
            warnings.append(f"{applied} regulated departures were held to their "
                            "calculated take-off window, so the sequence carries "
                            f"{idle:.0f} seconds of deliberate idle runway.")
        if planned_infringements:
            warnings.append(f"{planned_infringements} planned pairs are separated "
                            "below a minimum; the resequenced order separates every "
                            "pair at or above it.")
        if not req.respect_ctot:
            warnings.append("Calculated take-off windows were ignored, so the "
                            "saving shown may be a hold moved into the network "
                            "rather than capacity gained.")

        response = SequenceResponse(
            request_id=req.request_id, idempotent_replay=False, mode=req.mode,
            committed=req.mode == "COMMIT", sequence_id=req.sequence_id,
            sequence_name=req.sequence_name, requested_by=req.requested_by,
            decided_at=utcnow(), runway_id=req.runway_id,
            airport_icao=runway.airport_icao, stream=req.stream,
            window_start_utc=scope[0].scheduled_utc,
            window_end_utc=scope[-1].scheduled_utc,
            movements_in_scope=len(scope),
            max_position_shift=req.max_position_shift,
            frozen_movements=len(frozen),
            ctot_release_times_applied=applied,
            idle_seconds_from_ctot=round(idle, 2),
            planned_elapsed_seconds=round(planned_elapsed, 2),
            planned_minimum_seconds=round(planned_minimum, 2),
            sequenced_elapsed_seconds=round(sequenced_elapsed, 2),
            seconds_saved=round(planned_minimum - sequenced_minimum, 2),
            planned_throughput_per_hour=round(pairs / planned_minimum * 3600.0, 2)
            if planned_minimum else 0.0,
            sequenced_throughput_per_hour=round(
                pairs / sequenced_minimum * 3600.0, 2) if sequenced_minimum
            else 0.0,
            declared_movements_per_hour=runway.declared_movements_per_hour,
            movements_moved=sum(1 for row in rows if row.position_shift != 0),
            largest_shift=max((abs(row.position_shift) for row in rows),
                              default=0),
            planned_infringements=planned_infringements,
            sequenced_infringements=sequenced_infringements,
            planned_wasted_seconds=round(planned_wasted, 2),
            sequenced_wasted_seconds=round(sequenced_wasted, 2),
            ctot_breaches_before=before_breaches,
            ctot_breaches_after=after_breaches,
            rows=rows, warnings=warnings)

        if req.mode == "COMMIT":
            engine.committed[req.sequence_id] = {
                "decided_at": response.decided_at.isoformat(),
                "requested_by": req.requested_by,
                "runway_id": req.runway_id, "stream": req.stream,
                "movements": len(scope),
                "seconds_saved": response.seconds_saved,
            }

    state.idempotency.put(key, response)
    state.payloads[key] = fingerprint
    return response


@app.get("/api/v1/runways/capacity", response_model=RunwayCapacityPage,
         tags=["capacity"])
def runways_capacity(
        actor: Annotated[str, Depends(require_api_key)],
        airport_icao: Annotated[list[str] | None, Query()] = None,
        runway_id: Annotated[list[str] | None, Query()] = None,
        stream: Annotated[str | None, Query(pattern="^(ARR|DEP)$")] = None,
        mode: Annotated[str | None,
                        Query(pattern="^(ARRIVAL|DEPARTURE|MIXED)$")] = None,
        oversubscribed: bool | None = None,
        declared_for_stream: bool | None = None,
        min_utilisation_pct: Annotated[float | None, Query(ge=0)] = None,
        sort_by: Annotated[str, Query(pattern="^(utilisation|peak|wasted|"
                                      "movements|runway)$")] = "utilisation",
        sort_dir: Annotated[str, Query(pattern="^(asc|desc)$")] = "desc",
        page: Annotated[int, Query(ge=1)] = 1,
        page_size: Annotated[int, Query(ge=1, le=200)] = 50
        ) -> RunwayCapacityPage:
    """Declared capacity against planned demand, runway by runway and stream."""
    engine = state.engine
    if airport_icao:
        _unknown(airport_icao, set(engine.airports), "AIRPORT_NOT_FOUND", "airport")
    if runway_id:
        _unknown(runway_id, set(engine.runways), "RUNWAY_NOT_FOUND", "runway")

    rows = list(state.capacity)
    if airport_icao:
        wanted = set(airport_icao)
        rows = [r for r in rows if r.airport_icao in wanted]
    if runway_id:
        wanted = set(runway_id)
        rows = [r for r in rows if r.runway_id in wanted]
    if stream:
        rows = [r for r in rows if r.stream == stream]
    if mode:
        rows = [r for r in rows if r.mode == mode]
    if oversubscribed is not None:
        rows = [r for r in rows if r.oversubscribed == oversubscribed]
    if declared_for_stream is not None:
        rows = [r for r in rows
                if (r.declared_headway_seconds is not None) == declared_for_stream]
    if min_utilisation_pct is not None:
        rows = [r for r in rows if r.utilisation_pct is not None
                and r.utilisation_pct >= min_utilisation_pct]

    keys = {
        "utilisation": lambda r: (r.utilisation_pct
                                  if r.utilisation_pct is not None else -1.0,
                                  r.runway_id, r.stream),
        "peak": lambda r: (r.peak_bin_demand, r.runway_id, r.stream),
        "wasted": lambda r: (r.wasted_seconds, r.runway_id, r.stream),
        "movements": lambda r: (r.movements, r.runway_id, r.stream),
        "runway": lambda r: (r.runway_id, r.stream),
    }
    rows.sort(key=keys[sort_by], reverse=sort_dir == "desc")
    page_rows, meta = paginate(rows, page, page_size)
    summary = {
        "streams": len(rows),
        "movements": sum(r.movements for r in rows),
        "oversubscribed_streams": sum(1 for r in rows if r.oversubscribed),
        "bins_over_limit": sum(r.bins_over_limit for r in rows),
        "infringements": sum(r.infringements for r in rows),
        "wasted_seconds": round(sum(r.wasted_seconds for r in rows), 2),
        "wasted_movements_equivalent": round(
            sum(r.wasted_movements_equivalent for r in rows), 2),
        "streams_not_declared_for_their_traffic": sum(
            1 for r in rows if r.declared_headway_seconds is None),
    }
    return RunwayCapacityPage(as_of_utc=engine.as_of,
                              standard=engine.policy.standard,
                              operational_day=engine.policy.operational_day,
                              data=page_rows, pagination=meta, summary=summary)
