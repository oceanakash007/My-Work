"""
app.py -- Operating Room Scheduling & Turnover
==============================================

FastAPI + Pydantic v2 perioperative scheduling engine. It takes a surgical
waiting list, a block schedule and the hospital's perioperative resources, and
produces a room-by-room day (or week) schedule that respects every hard
constraint a real OR board has to respect.

* **Duration fitting.** Case duration is modelled log-normally, the
  distribution the surgical-duration literature consistently fits (Strum et
  al., *Anesthesiology* 1998/2000). The procedure's historical samples give
  ``mu_proc`` and ``sigma_proc`` on the log scale; the surgeon's own history
  for that procedure gives a log-mean offset and log standard deviation, and
  the two are blended by a credibility weight ``w = n / (n + k)`` so a surgeon
  with four logged cases is shrunk almost entirely to the procedure mean. The
  fitted ``p50 = exp(mu)`` and ``p90 = exp(mu + 1.2816 * sigma)`` drive both
  the schedule and the risk reporting; the surgeon's own estimate is reported
  but never used.
* **Overrun probability.** The scheduled in-room time of a case is
  ``setup + p50``. The probability that a room runs past its block end is
  computed from the *sum* of the log-normal durations of every case placed in
  that room, approximated by a log-normal through moment matching
  (Fenton-Wilkinson), with setup, turnover and idle time treated as a
  deterministic shift.
* **Turnover as a resource.** Turnover minutes come from the case class plus a
  terminal-clean allowance for contaminated and infected wounds, and they are
  booked against environmental-services crews with shift windows, one
  turnover per crew at a time -- so a room cannot be turned over faster than
  the crews allow.
* **Hard constraints.** Room capability, block ownership with the release
  rule, surgeon / anaesthesia / nursing availability with no double-booking,
  instrument-tray instances with sterilisation turnaround, the
  clean-before-clean-contaminated-before-contaminated-before-infected
  sequencing rule (AORN guidance on case sequencing), PACU bay occupancy hour
  by hour, ICU beds for cases that need one, staffed-hours limits with
  overtime flagged and costed, and a reserve held back for emergent cases.
* **Metrics.** Utilisation is reported against *staffed* hours (raw = in-room
  time, adjusted = in-room plus turnover), not wall-clock hours, and
  first-case on-time start is reported as the headline sequencing metric.

Endpoints
---------
GET  /api/v1/cases/backlog     Backlog and block picture with fitted durations and blocking constraints.
POST /api/v1/schedule/build    Build a day's or week's OR schedule (PLAN, or COMMIT under a lock).
GET  /health                   Liveness and readiness.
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
from enum import Enum
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from starlette.exceptions import HTTPException as StarletteHTTPException

BASE_DIR = Path(__file__).resolve().parent

# =========================================================================== #
# Service infrastructure: settings base, errors, security, dataset IO         #
# =========================================================================== #
DEV_API_KEY = "dev-orsched-key-change-me"
CENT = Decimal("0.01")


class ServiceSettings(BaseSettings):
    """Common runtime settings. Every field can be overridden with ``ORSCHED_<FIELD_NAME>``."""

    model_config = SettingsConfigDict(env_prefix="ORSCHED_", env_file=".env", extra="ignore")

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
        logging.getLogger("security").warning("Default development API key is active -- set ORSCHED_API_KEYS.")


class Settings(ServiceSettings):
    app_name: str = "Operating Room Scheduling & Turnover"
    dataset_path: Path = BASE_DIR / "surgical_cases.json"
    credibility_cases: int = Field(default=12, ge=1, le=500)
    p90_z: float = Field(default=1.2815515655446004, gt=0, le=4)
    overrun_alert_probability: float = Field(default=0.15, gt=0, lt=1)
    emergent_reserve_minutes: int = Field(default=90, ge=0, le=480)
    max_overtime_minutes: int = Field(default=120, ge=0, le=480)
    overtime_cost_per_minute: Decimal = Field(default=Decimal("14.50"), gt=0, max_digits=8, decimal_places=2)
    projection_horizon_days: int = Field(default=120, ge=14, le=400)
    max_schedule_days: int = Field(default=7, ge=1, le=14)
    slot_search_steps: int = Field(default=60, ge=5, le=400)
    max_bump_candidates: int = Field(default=12, ge=0, le=100)


settings = Settings()
logger = configure_logging("orsched")
NORMAL = statistics.NormalDist()

PRIORITY_RANK = {"EMERGENT": 0, "URGENT_24H": 1, "ELECTIVE": 2}
SCHEDULABLE_STATUSES = ("UNSCHEDULED", "BUMPED")
FAR_FUTURE = date(9999, 12, 31)


class Priority(str, Enum):
    EMERGENT = "EMERGENT"
    URGENT_24H = "URGENT_24H"
    ELECTIVE = "ELECTIVE"


class CaseStatus(str, Enum):
    UNSCHEDULED = "UNSCHEDULED"
    SCHEDULED = "SCHEDULED"
    BUMPED = "BUMPED"


class Constraint(str, Enum):
    """Stable codes for everything that can stop a case being scheduled."""

    NO_CAPABLE_ROOM = "NO_CAPABLE_ROOM"
    NO_BLOCK_ON_DATE = "NO_BLOCK_ON_DATE"
    BLOCK_NOT_RELEASED = "BLOCK_NOT_RELEASED"
    BLOCK_TIME_INSUFFICIENT = "BLOCK_TIME_INSUFFICIENT"
    BLOCK_OVERRUN_RISK = "BLOCK_OVERRUN_RISK"
    SURGEON_UNAVAILABLE_ON_DATE = "SURGEON_UNAVAILABLE_ON_DATE"
    SURGEON_CAPACITY_EXCEEDED = "SURGEON_CAPACITY_EXCEEDED"
    SURGEON_BUSY = "SURGEON_BUSY"
    NO_QUALIFIED_ANAESTHESIOLOGIST = "NO_QUALIFIED_ANAESTHESIOLOGIST"
    ANAESTHESIA_BUSY = "ANAESTHESIA_BUSY"
    NURSING_TEAM_UNAVAILABLE = "NURSING_TEAM_UNAVAILABLE"
    TRAY_UNAVAILABLE = "TRAY_UNAVAILABLE"
    TRAY_CONTENTION = "TRAY_CONTENTION"
    TURNOVER_CREW_UNAVAILABLE = "TURNOVER_CREW_UNAVAILABLE"
    PACU_CAPACITY_RISK = "PACU_CAPACITY_RISK"
    PACU_CAPACITY_FULL = "PACU_CAPACITY_FULL"
    NO_ICU_BED = "NO_ICU_BED"
    SEQUENCING_RESTRICTED = "SEQUENCING_RESTRICTED"
    SEQUENCING_CONFLICT = "SEQUENCING_CONFLICT"
    DEADLINE_AT_RISK = "DEADLINE_AT_RISK"
    EMERGENT_REQUIRES_BUMP = "EMERGENT_REQUIRES_BUMP"
    OUT_OF_SCHEDULING_SCOPE = "OUT_OF_SCHEDULING_SCOPE"


# Severity order used to pick the single binding constraint reported per case.
BINDING_ORDER = [
    Constraint.NO_CAPABLE_ROOM, Constraint.NO_BLOCK_ON_DATE, Constraint.NO_ICU_BED,
    Constraint.NO_QUALIFIED_ANAESTHESIOLOGIST, Constraint.TRAY_UNAVAILABLE,
    Constraint.SURGEON_UNAVAILABLE_ON_DATE, Constraint.NURSING_TEAM_UNAVAILABLE,
    Constraint.BLOCK_NOT_RELEASED, Constraint.SEQUENCING_CONFLICT, Constraint.TRAY_CONTENTION,
    Constraint.SURGEON_BUSY, Constraint.ANAESTHESIA_BUSY, Constraint.TURNOVER_CREW_UNAVAILABLE,
    Constraint.PACU_CAPACITY_FULL, Constraint.BLOCK_TIME_INSUFFICIENT,
]


# =========================================================================== #
# Dataset models                                                              #
# =========================================================================== #
class Room(StrictModel):
    room_id: str = Field(pattern=r"^OR-\d{2}$")
    capabilities: list[str]
    staffed_start_minute: int = Field(ge=0, le=1440)
    staffed_end_minute: int = Field(gt=0, le=1680)
    weekdays_staffed: list[int]

    @model_validator(mode="after")
    def _window(self) -> "Room":
        if self.staffed_end_minute <= self.staffed_start_minute:
            raise ValueError("staffed_end_minute must be after staffed_start_minute")
        return self


class Block(StrictModel):
    block_id: str = Field(pattern=r"^BLK-\d{3}$")
    room_id: str
    weekday: int = Field(ge=0, le=6)
    service_line: str
    start_minute: int = Field(ge=0, le=1440)
    end_minute: int = Field(gt=0, le=1680)
    release_hours: int = Field(ge=0, le=720)

    @property
    def minutes(self) -> int:
        return self.end_minute - self.start_minute


class TurnoverCrew(StrictModel):
    crew_id: str
    shift_start_minute: int = Field(ge=0, le=1440)
    shift_end_minute: int = Field(gt=0, le=1680)
    max_concurrent_turnovers: int = Field(ge=1, le=10)
    weekdays: list[int]


class Procedure(StrictModel):
    procedure_code: str = Field(pattern=r"^\d{5}$")
    name: str
    service_line: str
    case_class: Literal["MINOR", "INTERMEDIATE", "MAJOR", "COMPLEX"]
    duration_samples_minutes: list[int] = Field(min_length=8)
    setup_minutes: int = Field(ge=0, le=240)
    turnover_minutes: int = Field(ge=0, le=240)
    required_equipment: list[str]
    required_trays: list[str]
    anaesthesia_type: str
    wound_class: str
    expected_pacu_minutes: int = Field(ge=0, le=1440)
    icu_probability: float = Field(ge=0, le=1)
    max_wait_days: int | None = Field(default=None, ge=1, le=400)


class SurgeonHistory(StrictModel):
    procedure_code: str
    cases: int = Field(ge=0, le=5000)
    log_mean_offset: float = Field(ge=-2, le=2)
    log_sd: float = Field(gt=0, le=2)


class Surgeon(StrictModel):
    surgeon_id: str = Field(pattern=r"^SUR-\d{4}$")
    name: str
    service_line: str
    duration_multiplier: float = Field(gt=0, le=4)
    available_weekdays: list[int]
    block_minutes_by_weekday: list[int] = Field(min_length=5, max_length=5)
    owned_block_ids: list[str]
    procedure_history: list[SurgeonHistory]


class Anaesthesiologist(StrictModel):
    anaesthesiologist_id: str = Field(pattern=r"^ANS-\d{2}$")
    credentials: list[str]
    weekdays: list[int]
    shift_start_minute: int = Field(ge=0, le=1440)
    shift_end_minute: int = Field(gt=0, le=1680)


class NursingTeam(StrictModel):
    team_id: str = Field(pattern=r"^NT-\d{2}$")
    service_lines: list[str]
    weekdays: list[int]
    shift_start_minute: int = Field(ge=0, le=1440)
    shift_end_minute: int = Field(gt=0, le=1680)


class Tray(StrictModel):
    tray_id: str = Field(pattern=r"^TRY-\d{2}$")
    name: str
    instances: int = Field(ge=1, le=40)
    sterilisation_minutes: int = Field(ge=0, le=1440)
    out_of_service_dates: list[date]


class PacuConfig(StrictModel):
    bays_by_hour: list[int] = Field(min_length=24, max_length=24)
    reduced_capacity_dates: list[date]
    reduced_capacity_factor: float = Field(gt=0, le=1)
    long_stay_threshold_minutes: int = Field(ge=15, le=1440)


class IcuConfig(StrictModel):
    beds_by_date: dict[date, int]


class TimingConfig(StrictModel):
    by_case_class: dict[str, dict[str, int]]
    terminal_clean_extra_minutes: dict[str, int]
    wound_class_rank: dict[str, int]


class CaseRequest(StrictModel):
    case_id: str = Field(pattern=r"^CASE-\d{5}$")
    patient_ref: str = Field(pattern=r"^PT-\d{6}$")
    procedure_code: str
    procedure_name: str
    service_line: str
    case_class: str
    surgeon_id: str
    priority: Priority
    status: CaseStatus
    requested_date: date
    created_date: date
    deadline_date: date | None = None
    surgeon_estimate_minutes: int = Field(gt=0, le=1440)
    patient_age: int = Field(ge=0, le=120)
    asa_physical_status: int = Field(ge=1, le=5)
    body_mass_index: float = Field(gt=5, le=90)
    wound_class: str
    isolation_required: bool
    isolation_type: str | None = None
    anaesthesia_type: str
    required_equipment: list[str]
    required_trays: list[str]
    requires_icu_bed: bool
    expected_pacu_minutes: int = Field(ge=0, le=1440)
    setup_minutes: int = Field(ge=0, le=240)
    turnover_minutes: int = Field(ge=0, le=240)
    synthetic_scenario: str


# =========================================================================== #
# Output models                                                               #
# =========================================================================== #
class DurationFit(BaseModel):
    mu_log: float
    sigma_log: float
    p50_minutes: float
    p90_minutes: float
    procedure_p50_minutes: float
    procedure_sigma_log: float
    surgeon_cases: int
    credibility_weight: float


class Booking(BaseModel):
    case_id: str
    schedule_id: str
    room_id: str
    block_id: str
    service_line: str
    surgeon_id: str
    priority: Priority
    case_date: date
    sequence_position: int
    start_minute: int
    start_utc: datetime
    setup_minutes: int
    in_room_minutes: int
    procedure_p50_minutes: float
    procedure_p90_minutes: float
    predicted_end_minute_p50: int
    predicted_end_minute_p90: int
    predicted_end_p50_utc: datetime
    turnover_minutes: int
    turnover_crew_id: str
    anaesthesiologist_id: str | None
    nursing_team_id: str
    tray_instances: list[str]
    wound_class: str
    wound_class_rank: int
    pacu_minutes: int
    pacu_start_minute: int
    requires_icu_bed: bool
    block_start_minute: int
    block_end_minute: int
    staffed_start_minute: int
    staffed_end_minute: int
    probability_past_block: float
    beyond_block: bool
    overtime_minutes: int
    overtime_cost: Decimal
    first_case: bool
    used_emergent_reserve: bool
    released_block_used: bool
    newly_scheduled: bool = True


class CaseView(BaseModel):
    case_id: str
    patient_ref: str
    procedure_code: str
    procedure_name: str
    service_line: str
    case_class: str
    surgeon_id: str
    surgeon_name: str
    priority: Priority
    status: CaseStatus
    requested_date: date
    created_date: date
    deadline_date: date | None
    wait_days: int
    days_to_deadline: int | None
    surgeon_estimate_minutes: int
    fit: DurationFit
    in_room_minutes_p50: int
    in_room_minutes_p90: int
    turnover_minutes: int
    wound_class: str
    wound_class_rank: int
    isolation_required: bool
    anaesthesia_type: str
    required_credential: str
    required_equipment: list[str]
    required_trays: list[str]
    requires_icu_bed: bool
    expected_pacu_minutes: int
    patient_age: int
    asa_physical_status: int
    target_block_id: str | None
    target_block_room_id: str | None
    target_block_minutes: int | None
    block_release_hours: int | None
    block_released: bool
    candidate_room_ids: list[str]
    single_case_overrun_probability: float
    projected_feasible_date: date | None
    deadline_risk: bool
    blocking_constraints: list[Constraint]
    booking: Booking | None


class BacklogPage(BaseModel):
    as_of: datetime
    horizon_dates: list[date]
    data: list[CaseView]
    pagination: PageMeta
    summary: dict[str, Any]


class ScheduleRequest(StrictModel):
    request_id: uuid.UUID
    mode: Literal["PLAN", "COMMIT"] = "PLAN"
    date_from: date
    date_to: date | None = None
    service_lines: list[str] | None = Field(default=None, max_length=20)
    room_ids: list[str] | None = Field(default=None, max_length=40)
    case_ids: list[str] | None = Field(default=None, max_length=500)
    priorities: list[Priority] | None = Field(default=None, max_length=3)
    emergent_reserve_minutes: int | None = Field(default=None, ge=0, le=480)
    allow_overtime: bool = False
    allow_bump: bool = False
    max_cases: int = Field(default=200, ge=1, le=500)

    @model_validator(mode="after")
    def _range(self) -> "ScheduleRequest":
        if self.date_to is None:
            self.date_to = self.date_from
        if self.date_to < self.date_from:
            raise ValueError("date_to must not precede date_from")
        if (self.date_to - self.date_from).days + 1 > settings.max_schedule_days:
            raise ValueError(f"at most {settings.max_schedule_days} calendar days per request")
        return self


class UnscheduledCase(BaseModel):
    case_id: str
    priority: Priority
    service_line: str
    surgeon_id: str
    requested_date: date
    deadline_date: date | None
    in_room_minutes_p50: int
    binding_constraint: Constraint
    constraint_counts: dict[str, int]
    rooms_considered: int


class BumpRecord(BaseModel):
    bumped_case_id: str
    bumped_priority: Priority
    bumped_from_room_id: str
    bumped_from_date: date
    bumped_from_start_minute: int
    displaced_by_case_id: str
    displaced_by_priority: Priority
    reason: str


class ScheduleResponse(BaseModel):
    request_id: uuid.UUID
    idempotent_replay: bool
    mode: Literal["PLAN", "COMMIT"]
    committed: bool
    schedule_id: str
    dates: list[date]
    assignments: list[Booking]
    unscheduled: list[UnscheduledCase]
    bumps: list[BumpRecord]
    summary: dict[str, Any]


# =========================================================================== #
# Log-normal helpers                                                          #
# =========================================================================== #
def fit_lognormal(samples: list[int], offset: float, log_sd: float, cases: int) -> tuple[float, float, float, float]:
    """Credibility-weighted log-normal fit.

    ``mu = mu_proc + w * offset`` and ``var = (1 - w) * var_proc + w * sd_surgeon^2``
    with ``w = n / (n + k)``: a surgeon with few logged cases is shrunk to the
    procedure mean (Buhlmann credibility).
    """
    logs = [math.log(max(value, 1)) for value in samples]
    mu_proc = statistics.fmean(logs)
    var_proc = statistics.variance(logs) if len(logs) > 1 else log_sd ** 2
    weight = cases / (cases + settings.credibility_cases)
    mu = mu_proc + weight * offset
    var = (1 - weight) * var_proc + weight * (log_sd ** 2)
    return mu, math.sqrt(max(var, 1e-6)), mu_proc, math.sqrt(max(var_proc, 1e-6))


def lognormal_sum(params: list[tuple[float, float]]) -> tuple[float, float]:
    """Fenton-Wilkinson: approximate a sum of log-normals by a log-normal (moment matching)."""
    mean = sum(math.exp(mu + sigma ** 2 / 2) for mu, sigma in params)
    variance = sum((math.exp(sigma ** 2) - 1) * math.exp(2 * mu + sigma ** 2) for mu, sigma in params)
    if mean <= 0:
        return 0.0, 1e-3
    sigma2 = math.log(1 + variance / (mean ** 2))
    return math.log(mean) - sigma2 / 2, math.sqrt(max(sigma2, 1e-6))


def exceedance(mu: float, sigma: float, limit_minutes: float) -> float:
    """P(X > limit) for X log-normal(mu, sigma)."""
    if limit_minutes <= 0:
        return 1.0
    return round(1.0 - NORMAL.cdf((math.log(limit_minutes) - mu) / sigma), 6)


def interval_conflict_end(intervals: list[tuple[int, int]], start: int, end: int) -> int | None:
    """End of the last interval overlapping [start, end), or None when the window is free."""
    latest: int | None = None
    for from_minute, to_minute in intervals:
        if from_minute < end and start < to_minute:
            latest = to_minute if latest is None else max(latest, to_minute)
    return latest


def minutes_to_utc(day: date, minute: int) -> datetime:
    return datetime(day.year, day.month, day.day, tzinfo=timezone.utc) + timedelta(minutes=minute)


# =========================================================================== #
# Resource state used while building a schedule                               #
# =========================================================================== #
class ResourceState:
    """Mutable timelines for one build: rooms, people, trays, turnover crews, PACU and ICU."""

    def __init__(self) -> None:
        self.room_seq: dict[tuple[str, date], list[Booking]] = defaultdict(list)
        self.busy: dict[tuple[str, str, date], list[tuple[int, int]]] = defaultdict(list)
        self.tray_busy: dict[tuple[str, date], list[tuple[int, int]]] = defaultdict(list)
        self.pacu: dict[tuple[date, int], int] = defaultdict(int)
        self.icu: dict[date, int] = defaultdict(int)

    def add(self, booking: Booking, sterilisation: dict[str, int]) -> None:
        day = booking.case_date
        self.room_seq[(booking.room_id, day)].append(booking)
        window = (booking.start_minute, booking.predicted_end_minute_p50)
        self.busy[("room", booking.room_id, day)].append(window)
        self.busy[("surgeon", booking.surgeon_id, day)].append(window)
        if booking.anaesthesiologist_id:
            self.busy[("anaes", booking.anaesthesiologist_id, day)].append(window)
        self.busy[("nurse", booking.nursing_team_id, day)].append(window)
        self.busy[("crew", booking.turnover_crew_id, day)].append(
            (booking.predicted_end_minute_p50, booking.predicted_end_minute_p50 + booking.turnover_minutes))
        for instance in booking.tray_instances:
            tray_id = instance.rsplit("#", 1)[0]
            self.tray_busy[(instance, day)].append(
                (booking.start_minute, booking.predicted_end_minute_p50 + sterilisation.get(tray_id, 0)))
        for hour in pacu_hours(booking.pacu_start_minute, booking.pacu_minutes):
            self.pacu[(day, hour)] += 1
        if booking.requires_icu_bed:
            self.icu[day] += 1

    def remove(self, booking: Booking, sterilisation: dict[str, int]) -> None:
        day = booking.case_date
        sequence = self.room_seq[(booking.room_id, day)]
        if booking in sequence:
            sequence.remove(booking)
        window = (booking.start_minute, booking.predicted_end_minute_p50)
        for key in (("room", booking.room_id, day), ("surgeon", booking.surgeon_id, day),
                    ("nurse", booking.nursing_team_id, day)):
            if window in self.busy[key]:
                self.busy[key].remove(window)
        if booking.anaesthesiologist_id:
            key = ("anaes", booking.anaesthesiologist_id, day)
            if window in self.busy[key]:
                self.busy[key].remove(window)
        crew_window = (booking.predicted_end_minute_p50,
                       booking.predicted_end_minute_p50 + booking.turnover_minutes)
        crew_key = ("crew", booking.turnover_crew_id, day)
        if crew_window in self.busy[crew_key]:
            self.busy[crew_key].remove(crew_window)
        for instance in booking.tray_instances:
            tray_id = instance.rsplit("#", 1)[0]
            tray_window = (booking.start_minute,
                           booking.predicted_end_minute_p50 + sterilisation.get(tray_id, 0))
            if tray_window in self.tray_busy[(instance, day)]:
                self.tray_busy[(instance, day)].remove(tray_window)
        for hour in pacu_hours(booking.pacu_start_minute, booking.pacu_minutes):
            self.pacu[(day, hour)] = max(0, self.pacu[(day, hour)] - 1)
        if booking.requires_icu_bed:
            self.icu[day] = max(0, self.icu[day] - 1)


def pacu_hours(start_minute: int, minutes: int) -> list[int]:
    """Hour buckets a PACU stay occupies (empty when the case bypasses recovery)."""
    if minutes <= 0:
        return []
    first = start_minute // 60
    last = (start_minute + minutes - 1) // 60
    return [hour for hour in range(first, last + 1) if 0 <= hour <= 23]


# =========================================================================== #
# Engine                                                                      #
# =========================================================================== #
class Engine:
    def __init__(self, raw: dict[str, Any]) -> None:
        self.metadata: dict[str, Any] = raw.get("metadata", {})
        self.rooms = {r.room_id: r for r in parse_rows(Room, raw, "rooms")}
        self.blocks = parse_rows(Block, raw, "blocks")
        self.crews = parse_rows(TurnoverCrew, raw, "turnover_crews")
        self.procedures = {p.procedure_code: p for p in parse_rows(Procedure, raw, "procedures")}
        self.surgeons = {s.surgeon_id: s for s in parse_rows(Surgeon, raw, "surgeons")}
        self.anaesthesiologists = parse_rows(Anaesthesiologist, raw, "anaesthesiologists")
        self.nursing_teams = parse_rows(NursingTeam, raw, "nursing_teams")
        self.trays = {t.tray_id: t for t in parse_rows(Tray, raw, "instrument_trays")}
        self.pacu = PacuConfig.model_validate(raw.get("pacu", {}))
        self.icu = IcuConfig.model_validate(raw.get("icu", {}))
        self.timing = TimingConfig.model_validate(raw.get("case_class_timing", {}))
        self.credential_map: dict[str, str] = dict(raw.get("anaesthesia_credentials", {}))
        self.cases = {c.case_id: c for c in parse_rows(CaseRequest, raw, "cases")}
        self.horizon = [date.fromisoformat(d) for d in self.metadata.get("horizon_dates", [])] \
            or sorted(self.icu.beds_by_date)
        self.block_by_room_weekday: dict[tuple[str, int], Block] = {}
        self.blocks_by_line_weekday: dict[tuple[str, int], list[Block]] = defaultdict(list)
        for block in self.blocks:
            if block.room_id not in self.rooms:
                raise ValueError(f"{block.block_id}: unknown room {block.room_id}")
            self.block_by_room_weekday[(block.room_id, block.weekday)] = block
            self.blocks_by_line_weekday[(block.service_line, block.weekday)].append(block)
        self.sterilisation = {tid: tray.sterilisation_minutes for tid, tray in self.trays.items()}
        self.status: dict[str, CaseStatus] = {}
        for case in self.cases.values():
            if case.procedure_code not in self.procedures:
                raise ValueError(f"{case.case_id}: unknown procedure {case.procedure_code}")
            if case.surgeon_id not in self.surgeons:
                raise ValueError(f"{case.case_id}: unknown surgeon {case.surgeon_id}")
            for tray_id in case.required_trays:
                if tray_id not in self.trays:
                    raise ValueError(f"{case.case_id}: unknown tray {tray_id}")
            self.status[case.case_id] = case.status
        self.bookings: dict[str, Booking] = {}
        self.bumps: list[BumpRecord] = []
        self.schedules: dict[str, dict[str, Any]] = {}
        self.lock = threading.RLock()
        self._fits: dict[tuple[str, str], DurationFit] = {}
        self._version = 0
        self._analysis: tuple[int, date, dict[str, CaseView]] | None = None

    # -- reference lookups -------------------------------------------------- #
    def wound_rank(self, wound_class: str) -> int:
        return self.timing.wound_class_rank.get(wound_class, 1)

    def credential(self, anaesthesia_type: str) -> str:
        return self.credential_map.get(anaesthesia_type, "GENERAL")

    def pacu_capacity(self, day: date, hour: int) -> int:
        bays = self.pacu.bays_by_hour[hour]
        if day in self.pacu.reduced_capacity_dates:
            return int(math.floor(bays * self.pacu.reduced_capacity_factor))
        return bays

    def pacu_supply_bay_hours(self, day: date) -> float:
        return sum(self.pacu_capacity(day, hour) for hour in range(24))

    def icu_beds(self, day: date) -> int:
        return self.icu.beds_by_date.get(day, 0)

    def block_released(self, block: Block, day: date, as_of: datetime) -> bool:
        """Unused block time is released to other service lines release_hours before it starts."""
        return minutes_to_utc(day, block.start_minute) - as_of <= timedelta(hours=block.release_hours)

    def fit(self, case: CaseRequest) -> DurationFit:
        key = (case.surgeon_id, case.procedure_code)
        cached = self._fits.get(key)
        if cached is not None:
            return cached
        procedure = self.procedures[case.procedure_code]
        surgeon = self.surgeons[case.surgeon_id]
        entry = next((h for h in surgeon.procedure_history if h.procedure_code == case.procedure_code), None)
        offset = entry.log_mean_offset if entry else 0.0
        log_sd = entry.log_sd if entry else 0.3
        cases = entry.cases if entry else 0
        mu, sigma, mu_proc, sigma_proc = fit_lognormal(procedure.duration_samples_minutes, offset, log_sd, cases)
        fitted = DurationFit(mu_log=round(mu, 6), sigma_log=round(sigma, 6),
                             p50_minutes=round(math.exp(mu), 1),
                             p90_minutes=round(math.exp(mu + settings.p90_z * sigma), 1),
                             procedure_p50_minutes=round(math.exp(mu_proc), 1),
                             procedure_sigma_log=round(sigma_proc, 6), surgeon_cases=cases,
                             credibility_weight=round(cases / (cases + settings.credibility_cases), 4))
        self._fits[key] = fitted
        return fitted

    def in_room_minutes(self, case: CaseRequest, fitted: DurationFit | None = None) -> int:
        fitted = fitted or self.fit(case)
        return case.setup_minutes + int(round(fitted.p50_minutes))

    def target_block(self, case: CaseRequest, day: date) -> Block | None:
        """The block the case would consume: the longest block its service line owns that weekday."""
        candidates = self.blocks_by_line_weekday.get((case.service_line, day.weekday()), [])
        if not candidates:
            return None
        need = set(case.required_equipment)
        capable = [b for b in candidates if need.issubset(set(self.rooms[b.room_id].capabilities))]
        return max(capable or candidates, key=lambda b: b.minutes)

    # -- backlog analysis --------------------------------------------------- #
    def analyse(self, as_of: datetime) -> dict[str, CaseView]:
        with self.lock:
            cached = self._analysis
            if cached is not None and cached[0] == self._version and cached[1] == as_of.date():
                return cached[2]
            views = self._analyse(as_of)
            self._analysis = (self._version, as_of.date(), views)
            return views

    def _analyse(self, as_of: datetime) -> dict[str, CaseView]:
        today = as_of.date()
        open_cases = [c for c in self.cases.values() if self.status[c.case_id] != CaseStatus.SCHEDULED]
        surgeon_load: dict[tuple[str, date], int] = defaultdict(int)
        pacu_demand: dict[date, float] = defaultdict(float)
        date_demand: dict[date, int] = defaultdict(int)
        for case in open_cases:
            fitted = self.fit(case)
            minutes = self.in_room_minutes(case, fitted) + case.turnover_minutes
            surgeon_load[(case.surgeon_id, case.requested_date)] += minutes
            pacu_demand[case.requested_date] += case.expected_pacu_minutes / 60.0
            date_demand[case.requested_date] += minutes
        committed_line_minutes: dict[tuple[str, date], int] = defaultdict(int)
        committed_date_minutes: dict[date, int] = defaultdict(int)
        for booking in self.bookings.values():
            minutes = booking.in_room_minutes + booking.turnover_minutes
            committed_line_minutes[(booking.service_line, booking.case_date)] += minutes
            committed_date_minutes[booking.case_date] += minutes
        projected = self._project(open_cases, today, committed_line_minutes)
        views: dict[str, CaseView] = {}
        for case in self.cases.values():
            views[case.case_id] = self._view(case, as_of, surgeon_load, pacu_demand, date_demand,
                                             committed_date_minutes, projected)
        return views

    def _line_minutes_on(self, service_line: str, day: date) -> int:
        return sum(b.minutes for b in self.blocks_by_line_weekday.get((service_line, day.weekday()), []))

    def _project(self, open_cases: list[CaseRequest], today: date,
                 committed: dict[tuple[str, date], int]) -> dict[str, date | None]:
        """Earliest date each case can realistically reach, from cumulative service-line block capacity.

        Cases are queued per service line by priority then chronologically by
        request date, and the queue is drained against the block minutes the
        line owns on each future weekday, net of minutes already committed.
        """
        by_line: dict[str, list[CaseRequest]] = defaultdict(list)
        for case in open_cases:
            by_line[case.service_line].append(case)
        projected: dict[str, date | None] = {}
        start = max(today, self.horizon[0]) if self.horizon else today
        for service_line, queue in by_line.items():
            queue.sort(key=lambda c: (PRIORITY_RANK[c.priority.value], c.requested_date,
                                      c.deadline_date or FAR_FUTURE, c.case_id))
            day = start
            capacity = 0
            demand = 0
            index = 0
            for _step in range(settings.projection_horizon_days):
                capacity += max(0, self._line_minutes_on(service_line, day) - committed.get((service_line, day), 0))
                while index < len(queue):
                    case = queue[index]
                    need = self.in_room_minutes(case) + case.turnover_minutes
                    if demand + need > capacity:
                        break
                    demand += need
                    projected[case.case_id] = max(day, case.requested_date)
                    index += 1
                if index >= len(queue):
                    break
                day += timedelta(days=1)
            for case in queue[index:]:
                projected[case.case_id] = None
        return projected

    def _view(self, case: CaseRequest, as_of: datetime, surgeon_load: dict[tuple[str, date], int],
              pacu_demand: dict[date, float], date_demand: dict[date, int],
              committed_date_minutes: dict[date, int], projected: dict[str, date | None]) -> CaseView:
        today = as_of.date()
        fitted = self.fit(case)
        surgeon = self.surgeons[case.surgeon_id]
        weekday = case.requested_date.weekday()
        need = set(case.required_equipment)
        candidate_rooms = sorted(rid for rid, room in self.rooms.items()
                                 if need.issubset(set(room.capabilities)))
        block = self.target_block(case, case.requested_date)
        released = bool(block and self.block_released(block, case.requested_date, as_of))
        in_room = self.in_room_minutes(case, fitted)
        in_room_p90 = case.setup_minutes + int(round(fitted.p90_minutes))
        constraints: list[Constraint] = []
        if not candidate_rooms:
            constraints.append(Constraint.NO_CAPABLE_ROOM)
        if block is None:
            constraints.append(Constraint.NO_BLOCK_ON_DATE)
        overrun = 0.0
        if block is not None:
            overrun = exceedance(fitted.mu_log, fitted.sigma_log,
                                 block.minutes - case.setup_minutes - case.turnover_minutes)
            if candidate_rooms and overrun >= settings.overrun_alert_probability:
                constraints.append(Constraint.BLOCK_OVERRUN_RISK)
        capacity = surgeon.block_minutes_by_weekday[weekday] if weekday < 5 else 0
        if capacity <= 0:
            constraints.append(Constraint.SURGEON_UNAVAILABLE_ON_DATE)
        elif surgeon_load.get((case.surgeon_id, case.requested_date), 0) > capacity:
            constraints.append(Constraint.SURGEON_CAPACITY_EXCEEDED)
        credential = self.credential(case.anaesthesia_type)
        if credential != "NONE" and not any(credential in doctor.credentials and weekday in doctor.weekdays
                                            for doctor in self.anaesthesiologists):
            constraints.append(Constraint.NO_QUALIFIED_ANAESTHESIOLOGIST)
        if any(case.requested_date in self.trays[t].out_of_service_dates for t in case.required_trays):
            constraints.append(Constraint.TRAY_UNAVAILABLE)
        if case.requires_icu_bed and self.icu_beds(case.requested_date) <= 0:
            constraints.append(Constraint.NO_ICU_BED)
        if case.expected_pacu_minutes >= self.pacu.long_stay_threshold_minutes and \
                pacu_demand.get(case.requested_date, 0.0) > self.pacu_supply_bay_hours(case.requested_date):
            constraints.append(Constraint.PACU_CAPACITY_RISK)
        if self.wound_rank(case.wound_class) >= 3:
            constraints.append(Constraint.SEQUENCING_RESTRICTED)
        projection = projected.get(case.case_id)
        deadline_risk = case.deadline_date is not None and self.status[case.case_id] != CaseStatus.SCHEDULED and \
            (projection is None or projection > case.deadline_date)
        if deadline_risk:
            constraints.append(Constraint.DEADLINE_AT_RISK)
        if case.priority == Priority.EMERGENT and self.status[case.case_id] != CaseStatus.SCHEDULED:
            day_capacity = sum(b.minutes for b in self.blocks if b.weekday == weekday
                               and b.room_id in candidate_rooms)
            reserve = settings.emergent_reserve_minutes * max(1, len(candidate_rooms))
            free = day_capacity - committed_date_minutes.get(case.requested_date, 0) - reserve
            if date_demand.get(case.requested_date, 0) > max(free, 0):
                constraints.append(Constraint.EMERGENT_REQUIRES_BUMP)
        return CaseView(
            case_id=case.case_id, patient_ref=case.patient_ref, procedure_code=case.procedure_code,
            procedure_name=case.procedure_name, service_line=case.service_line, case_class=case.case_class,
            surgeon_id=case.surgeon_id, surgeon_name=surgeon.name, priority=case.priority,
            status=self.status[case.case_id], requested_date=case.requested_date, created_date=case.created_date,
            deadline_date=case.deadline_date, wait_days=max(0, (today - case.created_date).days),
            days_to_deadline=(case.deadline_date - today).days if case.deadline_date else None,
            surgeon_estimate_minutes=case.surgeon_estimate_minutes, fit=fitted, in_room_minutes_p50=in_room,
            in_room_minutes_p90=in_room_p90, turnover_minutes=case.turnover_minutes,
            wound_class=case.wound_class, wound_class_rank=self.wound_rank(case.wound_class),
            isolation_required=case.isolation_required, anaesthesia_type=case.anaesthesia_type,
            required_credential=credential, required_equipment=case.required_equipment,
            required_trays=case.required_trays, requires_icu_bed=case.requires_icu_bed,
            expected_pacu_minutes=case.expected_pacu_minutes, patient_age=case.patient_age,
            asa_physical_status=case.asa_physical_status,
            target_block_id=block.block_id if block else None,
            target_block_room_id=block.room_id if block else None,
            target_block_minutes=block.minutes if block else None,
            block_release_hours=block.release_hours if block else None, block_released=released,
            candidate_room_ids=candidate_rooms, single_case_overrun_probability=overrun,
            projected_feasible_date=projection, deadline_risk=deadline_risk, blocking_constraints=constraints,
            booking=self.bookings.get(case.case_id))

    # -- scheduling --------------------------------------------------------- #
    def seed_state(self, dates: list[date]) -> ResourceState:
        state = ResourceState()
        wanted = set(dates)
        for booking in self.bookings.values():
            if booking.case_date in wanted:
                state.add(booking.model_copy(update={"newly_scheduled": False}), self.sterilisation)
        for sequence in state.room_seq.values():
            sequence.sort(key=lambda b: b.start_minute)
        return state

    def _free_resource(self, candidates: list[tuple[str, int, int]], kind: str, day: date,
                       start: int, end: int, state: ResourceState) -> tuple[str | None, int | None, bool]:
        """Pick a free resource. Returns (id, retry_minute, any_shift_covers)."""
        retry: int | None = None
        covered = False
        for resource_id, shift_start, shift_end in candidates:
            if shift_start > start or shift_end < end:
                continue
            covered = True
            clash = interval_conflict_end(state.busy[(kind, resource_id, day)], start, end)
            if clash is None:
                return resource_id, None, True
            retry = clash if retry is None else min(retry, clash)
        return None, retry, covered

    def _free_trays(self, case: CaseRequest, day: date, start: int, end: int,
                    state: ResourceState) -> tuple[list[str] | None, int | None]:
        chosen: list[str] = []
        retry: int | None = None
        for tray_id in case.required_trays:
            tray = self.trays[tray_id]
            found: str | None = None
            tray_retry: int | None = None
            for instance in range(1, tray.instances + 1):
                key = f"{tray_id}#{instance}"
                clash = interval_conflict_end(state.tray_busy[(key, day)], start,
                                              end + tray.sterilisation_minutes)
                if clash is None:
                    found = key
                    break
                tray_retry = clash if tray_retry is None else min(tray_retry, clash)
            if found is None:
                retry = tray_retry if retry is None else max(retry, tray_retry or retry)
                return None, retry
            chosen.append(found)
        return chosen, None

    def _pacu_fits(self, day: date, pacu_start: int, pacu_minutes: int, state: ResourceState) -> bool:
        for hour in pacu_hours(pacu_start, pacu_minutes):
            if state.pacu[(day, hour)] + 1 > self.pacu_capacity(day, hour):
                return False
        return True

    def _try_room(self, case: CaseRequest, day: date, room: Room, block: Block, state: ResourceState,
                  reserve: int, allow_overtime: bool, as_of: datetime,
                  reasons: dict[str, int]) -> dict[str, Any] | None:
        fitted = self.fit(case)
        in_room = self.in_room_minutes(case, fitted)
        weekday = day.weekday()
        if not set(case.required_equipment).issubset(set(room.capabilities)):
            reasons[Constraint.NO_CAPABLE_ROOM.value] += 1
            return None
        if weekday not in room.weekdays_staffed:
            reasons[Constraint.NO_BLOCK_ON_DATE.value] += 1
            return None
        released = self.block_released(block, day, as_of)
        if block.service_line != case.service_line and not released:
            reasons[Constraint.BLOCK_NOT_RELEASED.value] += 1
            return None
        surgeon = self.surgeons[case.surgeon_id]
        if weekday >= 5 or surgeon.block_minutes_by_weekday[weekday] <= 0:
            reasons[Constraint.SURGEON_UNAVAILABLE_ON_DATE.value] += 1
            return None
        sequence = state.room_seq[(room.room_id, day)]
        if sequence and self.wound_rank(sequence[-1].wound_class) > self.wound_rank(case.wound_class):
            reasons[Constraint.SEQUENCING_CONFLICT.value] += 1
            return None
        if any(day in self.trays[t].out_of_service_dates for t in case.required_trays):
            reasons[Constraint.TRAY_UNAVAILABLE.value] += 1
            return None
        credential = self.credential(case.anaesthesia_type)
        doctors = [(d.anaesthesiologist_id, d.shift_start_minute, d.shift_end_minute)
                   for d in self.anaesthesiologists
                   if weekday in d.weekdays and credential in d.credentials] if credential != "NONE" else []
        if credential != "NONE" and not doctors:
            reasons[Constraint.NO_QUALIFIED_ANAESTHESIOLOGIST.value] += 1
            return None
        teams = [(t.team_id, t.shift_start_minute, t.shift_end_minute) for t in self.nursing_teams
                 if weekday in t.weekdays and case.service_line in t.service_lines]
        if not teams:
            reasons[Constraint.NURSING_TEAM_UNAVAILABLE.value] += 1
            return None
        crews = [(c.crew_id, c.shift_start_minute, c.shift_end_minute) for c in self.crews
                 if weekday in c.weekdays]
        if case.requires_icu_bed and state.icu[day] >= self.icu_beds(day):
            reasons[Constraint.NO_ICU_BED.value] += 1
            return None
        start = max(block.start_minute, room.staffed_start_minute)
        if sequence:
            last = sequence[-1]
            start = max(start, last.predicted_end_minute_p50 + last.turnover_minutes)
        # Electives must finish before the emergent reserve at the end of the block; urgent and
        # emergent cases may eat into it. Overtime, when authorised, extends the limit past the
        # staffed-hours end and is flagged and costed on the booking.
        reserve_line = block.end_minute - reserve
        soft_end = reserve_line if case.priority == Priority.ELECTIVE else block.end_minute
        hard_end = max(soft_end, room.staffed_end_minute + settings.max_overtime_minutes) \
            if allow_overtime else soft_end
        failure = Constraint.BLOCK_TIME_INSUFFICIENT.value
        for _step in range(settings.slot_search_steps):
            end = start + in_room
            if end > hard_end:
                reasons[failure] += 1
                return None
            clash = interval_conflict_end(state.busy[("room", room.room_id, day)], start, end)
            if clash is not None:
                start = clash
                continue
            clash = interval_conflict_end(state.busy[("surgeon", case.surgeon_id, day)], start, end)
            if clash is not None:
                start = clash
                failure = Constraint.SURGEON_BUSY.value
                continue
            doctor_id: str | None = None
            if credential != "NONE":
                doctor_id, retry, covered = self._free_resource(doctors, "anaes", day, start, end, state)
                if doctor_id is None:
                    if not covered or retry is None:
                        reasons[Constraint.ANAESTHESIA_BUSY.value] += 1
                        return None
                    start = retry
                    failure = Constraint.ANAESTHESIA_BUSY.value
                    continue
            team_id, retry, covered = self._free_resource(teams, "nurse", day, start, end, state)
            if team_id is None:
                if not covered or retry is None:
                    reasons[Constraint.NURSING_TEAM_UNAVAILABLE.value] += 1
                    return None
                start = retry
                failure = Constraint.NURSING_TEAM_UNAVAILABLE.value
                continue
            instances, retry = self._free_trays(case, day, start, end, state)
            if instances is None:
                if retry is None:
                    reasons[Constraint.TRAY_CONTENTION.value] += 1
                    return None
                start = retry
                failure = Constraint.TRAY_CONTENTION.value
                continue
            crew_id, retry, covered = self._free_resource(crews, "crew", day, end, end + case.turnover_minutes,
                                                          state)
            if crew_id is None:
                if not covered or retry is None:
                    reasons[Constraint.TURNOVER_CREW_UNAVAILABLE.value] += 1
                    return None
                start = max(start + 15, retry - in_room)
                failure = Constraint.TURNOVER_CREW_UNAVAILABLE.value
                continue
            if not self._pacu_fits(day, end, case.expected_pacu_minutes, state):
                start = start + 30
                failure = Constraint.PACU_CAPACITY_FULL.value
                continue
            return {"room": room, "block": block, "start": start, "in_room": in_room, "end": end,
                    "doctor_id": doctor_id, "team_id": team_id, "crew_id": crew_id, "trays": instances,
                    "released": released, "soft_end": soft_end, "fit": fitted,
                    "first_case": not sequence, "sequence_position": len(sequence) + 1}
        reasons[failure] += 1
        return None

    def _make_booking(self, case: CaseRequest, day: date, slot: dict[str, Any], schedule_id: str,
                      state: ResourceState) -> Booking:
        room: Room = slot["room"]
        block: Block = slot["block"]
        fitted: DurationFit = slot["fit"]
        sequence = state.room_seq[(room.room_id, day)]
        end_p50 = slot["end"]
        end_p90 = slot["start"] + case.setup_minutes + int(round(fitted.p90_minutes))
        # Fenton-Wilkinson over every case in this room up to and including this one.
        params = [(self.fit(self.cases[b.case_id]).mu_log, self.fit(self.cases[b.case_id]).sigma_log)
                  for b in sequence] + [(fitted.mu_log, fitted.sigma_log)]
        previous_p50 = sum(int(round(self.fit(self.cases[b.case_id]).p50_minutes)) for b in sequence)
        deterministic = slot["start"] - block.start_minute + case.setup_minutes - previous_p50
        mu_sum, sigma_sum = lognormal_sum(params)
        probability = exceedance(mu_sum, sigma_sum, block.minutes - deterministic)
        overtime = max(0, end_p50 - room.staffed_end_minute)
        return Booking(
            case_id=case.case_id, schedule_id=schedule_id, room_id=room.room_id, block_id=block.block_id,
            service_line=case.service_line, surgeon_id=case.surgeon_id, priority=case.priority, case_date=day,
            sequence_position=slot["sequence_position"], start_minute=slot["start"],
            start_utc=minutes_to_utc(day, slot["start"]), setup_minutes=case.setup_minutes,
            in_room_minutes=slot["in_room"], procedure_p50_minutes=fitted.p50_minutes,
            procedure_p90_minutes=fitted.p90_minutes, predicted_end_minute_p50=end_p50,
            predicted_end_minute_p90=end_p90, predicted_end_p50_utc=minutes_to_utc(day, end_p50),
            turnover_minutes=case.turnover_minutes, turnover_crew_id=slot["crew_id"],
            anaesthesiologist_id=slot["doctor_id"], nursing_team_id=slot["team_id"],
            tray_instances=slot["trays"], wound_class=case.wound_class,
            wound_class_rank=self.wound_rank(case.wound_class), pacu_minutes=case.expected_pacu_minutes,
            pacu_start_minute=end_p50, requires_icu_bed=case.requires_icu_bed,
            block_start_minute=block.start_minute, block_end_minute=block.end_minute,
            staffed_start_minute=room.staffed_start_minute, staffed_end_minute=room.staffed_end_minute,
            probability_past_block=probability, beyond_block=end_p50 > block.end_minute,
            overtime_minutes=overtime, overtime_cost=money(Decimal(overtime) * settings.overtime_cost_per_minute),
            first_case=slot["first_case"], used_emergent_reserve=end_p50 > slot["soft_end"],
            released_block_used=slot["released"] and block.service_line != case.service_line)

    def _place(self, case: CaseRequest, day: date, state: ResourceState, rooms: list[Room], reserve: int,
               allow_overtime: bool, as_of: datetime, schedule_id: str) -> tuple[Booking | None, dict[str, int], int]:
        reasons: dict[str, int] = defaultdict(int)
        considered = 0
        best: dict[str, Any] | None = None
        for room in rooms:
            block = self.block_by_room_weekday.get((room.room_id, day.weekday()))
            if block is None:
                reasons[Constraint.NO_BLOCK_ON_DATE.value] += 1
                continue
            considered += 1
            slot = self._try_room(case, day, room, block, state, reserve, allow_overtime, as_of, reasons)
            if slot is None:
                continue
            if best is None or (slot["start"], len(room.capabilities)) < (best["start"],
                                                                         len(best["room"].capabilities)):
                best = slot
        if best is None:
            return None, dict(reasons), considered
        booking = self._make_booking(case, day, best, schedule_id, state)
        state.add(booking, self.sterilisation)
        return booking, dict(reasons), considered

    def _bump_for(self, case: CaseRequest, day: date, state: ResourceState, rooms: list[Room], reserve: int,
                  allow_overtime: bool, as_of: datetime,
                  schedule_id: str) -> tuple[Booking | None, BumpRecord | None]:
        """Bump the lowest-priority, latest-starting elective case so an emergent case can run."""
        need = set(case.required_equipment)
        victims: list[Booking] = []
        for room in rooms:
            if not need.issubset(set(self.rooms[room.room_id].capabilities)):
                continue
            sequence = state.room_seq[(room.room_id, day)]
            if not sequence:
                continue
            last = sequence[-1]
            if PRIORITY_RANK[last.priority.value] > PRIORITY_RANK[case.priority.value]:
                victims.append(last)
        victims.sort(key=lambda b: (-PRIORITY_RANK[b.priority.value], -b.start_minute))
        for victim in victims[:settings.max_bump_candidates]:
            state.remove(victim, self.sterilisation)
            booking, _reasons, _considered = self._place(case, day, state, rooms, reserve, allow_overtime,
                                                         as_of, schedule_id)
            if booking is not None:
                return booking, BumpRecord(
                    bumped_case_id=victim.case_id, bumped_priority=victim.priority,
                    bumped_from_room_id=victim.room_id, bumped_from_date=victim.case_date,
                    bumped_from_start_minute=victim.start_minute, displaced_by_case_id=case.case_id,
                    displaced_by_priority=case.priority,
                    reason="EMERGENT_CASE_REQUIRES_ROOM")
            state.add(victim, self.sterilisation)
        return None, None

    def build(self, req: ScheduleRequest, actor: str, as_of: datetime) -> ScheduleResponse:
        dates = [req.date_from + timedelta(days=offset)
                 for offset in range(((req.date_to or req.date_from) - req.date_from).days + 1)]
        working = [day for day in dates if day.weekday() < 5]
        rooms = [self.rooms[rid] for rid in sorted(self.rooms)]
        if req.room_ids:
            unknown = [rid for rid in req.room_ids if rid not in self.rooms]
            if unknown:
                raise api_error(404, "ROOM_NOT_FOUND", "Unknown room ids.", {"unknown": unknown})
            wanted = set(req.room_ids)
            rooms = [room for room in rooms if room.room_id in wanted]
        if req.case_ids:
            unknown = [cid for cid in req.case_ids if cid not in self.cases]
            if unknown:
                raise api_error(404, "CASE_NOT_FOUND", "Unknown case ids.", {"unknown": unknown[:20]})
        known_lines = {block.service_line for block in self.blocks}
        if req.service_lines:
            unknown = [line for line in req.service_lines if line not in known_lines]
            if unknown:
                raise api_error(404, "SERVICE_LINE_NOT_FOUND", "Unknown service lines.",
                                {"unknown": unknown, "allowed": sorted(known_lines)})
        if not working:
            raise api_error(422, "NO_WORKING_DAYS", "The requested range contains no staffed weekday.",
                            {"date_from": req.date_from.isoformat(), "date_to": str(req.date_to)})
        reserve = req.emergent_reserve_minutes if req.emergent_reserve_minutes is not None \
            else settings.emergent_reserve_minutes
        schedule_id = f"ORS-{uuid.uuid4().hex[:10].upper()}"
        selection = self._selection(req, working)
        if not selection:
            raise api_error(404, "NO_ELIGIBLE_CASES", "No schedulable case matches the request scope.",
                            {"dates": [d.isoformat() for d in working]})
        state = self.seed_state(working)
        placed: dict[str, Booking] = {}
        bumps: list[BumpRecord] = []
        failures: dict[str, tuple[dict[str, int], int]] = {}
        for day in working:
            if len(placed) >= req.max_cases:
                break
            queue = [c for c in selection if c.case_id not in placed and c.requested_date <= day
                     and (c.deadline_date is None or c.deadline_date >= day)]
            queue.sort(key=lambda c: (PRIORITY_RANK[c.priority.value],
                                      (c.deadline_date or FAR_FUTURE),
                                      -self.fit(c).p90_minutes, c.requested_date, c.case_id))
            for case in queue:
                if len(placed) >= req.max_cases:
                    break
                booking, reasons, considered = self._place(case, day, state, rooms, reserve,
                                                           req.allow_overtime, as_of, schedule_id)
                if booking is None and req.allow_bump and case.priority == Priority.EMERGENT:
                    booking, record = self._bump_for(case, day, state, rooms, reserve, req.allow_overtime,
                                                     as_of, schedule_id)
                    if booking is not None and record is not None:
                        bumps.append(record)
                        placed.pop(record.bumped_case_id, None)
                if booking is None:
                    failures[case.case_id] = (reasons, considered)
                else:
                    placed[case.case_id] = booking
                    failures.pop(case.case_id, None)
        assignments = sorted((b for sequence in state.room_seq.values() for b in sequence),
                             key=lambda b: (b.case_date, b.room_id, b.start_minute))
        unscheduled = [self._unscheduled(self.cases[cid], reasons, considered)
                       for cid, (reasons, considered) in failures.items()]
        unscheduled.sort(key=lambda u: (PRIORITY_RANK[u.priority.value], u.requested_date, u.case_id))
        summary = self._summary(working, rooms, assignments, unscheduled, bumps, reserve, placed)
        committed = req.mode == "COMMIT"
        if committed:
            self._commit(schedule_id, placed, bumps, assignments, actor)
        return ScheduleResponse(request_id=req.request_id, idempotent_replay=False, mode=req.mode,
                                committed=committed, schedule_id=schedule_id, dates=working,
                                assignments=assignments, unscheduled=unscheduled, bumps=bumps, summary=summary)

    def _selection(self, req: ScheduleRequest, working: list[date]) -> list[CaseRequest]:
        lines = set(req.service_lines) if req.service_lines else None
        priorities = {p.value for p in req.priorities} if req.priorities else None
        wanted = set(req.case_ids) if req.case_ids else None
        last = working[-1]
        out: list[CaseRequest] = []
        for case in self.cases.values():
            if self.status[case.case_id].value not in SCHEDULABLE_STATUSES:
                continue
            if wanted is not None and case.case_id not in wanted:
                continue
            if lines is not None and case.service_line not in lines:
                continue
            if priorities is not None and case.priority.value not in priorities:
                continue
            if case.requested_date > last:
                continue
            out.append(case)
        return out

    def _unscheduled(self, case: CaseRequest, reasons: dict[str, int], considered: int) -> UnscheduledCase:
        binding = Constraint.OUT_OF_SCHEDULING_SCOPE
        for code in BINDING_ORDER:
            if reasons.get(code.value):
                binding = code
                break
        return UnscheduledCase(case_id=case.case_id, priority=case.priority, service_line=case.service_line,
                               surgeon_id=case.surgeon_id, requested_date=case.requested_date,
                               deadline_date=case.deadline_date, in_room_minutes_p50=self.in_room_minutes(case),
                               binding_constraint=binding, constraint_counts=dict(sorted(reasons.items())),
                               rooms_considered=considered)

    def _summary(self, dates: list[date], rooms: list[Room], assignments: list[Booking],
                 unscheduled: list[UnscheduledCase], bumps: list[BumpRecord], reserve: int,
                 placed: dict[str, Booking]) -> dict[str, Any]:
        staffed = sum(room.staffed_end_minute - room.staffed_start_minute for room in rooms
                      for day in dates if day.weekday() in room.weekdays_staffed)
        block_minutes = 0
        blocks_open = 0
        for room in rooms:
            for day in dates:
                block = self.block_by_room_weekday.get((room.room_id, day.weekday()))
                if block is not None:
                    block_minutes += block.minutes
                    blocks_open += 1
        in_room = sum(b.in_room_minutes for b in assignments)
        turnover = sum(b.turnover_minutes for b in assignments)
        first_cases = [b for b in assignments if b.first_case]
        on_time = [b for b in first_cases if b.start_minute <= b.block_start_minute]
        overtime = sum(b.overtime_minutes for b in assignments)
        by_priority: dict[str, int] = defaultdict(int)
        for booking in assignments:
            by_priority[booking.priority.value] += 1
        by_constraint: dict[str, int] = defaultdict(int)
        for row in unscheduled:
            by_constraint[row.binding_constraint.value] += 1
        return {
            "cases_newly_scheduled": len(placed),
            "cases_on_schedule": len(assignments),
            "cases_unscheduled": len(unscheduled),
            "scheduled_by_priority": dict(sorted(by_priority.items())),
            "unscheduled_by_binding_constraint": dict(sorted(by_constraint.items())),
            "staffed_minutes": staffed,
            "block_minutes": block_minutes,
            "in_room_minutes": in_room,
            "turnover_minutes": turnover,
            "raw_utilisation_vs_staffed": round(in_room / staffed, 4) if staffed else 0.0,
            "adjusted_utilisation_vs_staffed": round((in_room + turnover) / staffed, 4) if staffed else 0.0,
            "block_utilisation": round((in_room + turnover) / block_minutes, 4) if block_minutes else 0.0,
            "first_case_on_time": {"rooms_with_a_first_case": len(first_cases), "blocks_open": blocks_open,
                                   "on_time_starts": len(on_time),
                                   "rate": round(len(on_time) / len(first_cases), 4) if first_cases else 0.0},
            "overtime_minutes": overtime,
            "overtime_cost": str(money(Decimal(overtime) * settings.overtime_cost_per_minute)),
            "cases_beyond_block": sum(1 for b in assignments if b.beyond_block),
            "emergent_reserve_minutes_per_room": reserve,
            "reserve_consumed_cases": sum(1 for b in assignments if b.used_emergent_reserve),
            "released_block_cases": sum(1 for b in assignments if b.released_block_used),
            "mean_probability_past_block": round(
                statistics.fmean([b.probability_past_block for b in assignments]), 4) if assignments else 0.0,
            "rooms_over_20pct_overrun_risk": len({(b.room_id, b.case_date) for b in assignments
                                                  if b.probability_past_block >= 0.2}),
            "bumped_cases": len(bumps),
        }

    def _commit(self, schedule_id: str, placed: dict[str, Booking], bumps: list[BumpRecord],
                assignments: list[Booking], actor: str) -> None:
        with self.lock:
            # Re-check every hard resource conflict against the live ledger before booking.
            for case_id, booking in placed.items():
                existing = self.bookings.get(case_id)
                if existing is not None:
                    raise api_error(409, "CASE_ALREADY_SCHEDULED", "A case in this plan is already booked.",
                                    {"case_id": case_id, "schedule_id": existing.schedule_id})
            bumped = {record.bumped_case_id for record in bumps}
            ledger = {cid: b for cid, b in self.bookings.items() if cid not in bumped}
            ledger.update(placed)
            self._assert_no_conflicts(ledger)
            for case_id in bumped:
                self.bookings.pop(case_id, None)
                self.status[case_id] = CaseStatus.BUMPED
            for case_id, booking in placed.items():
                self.bookings[case_id] = booking
                self.status[case_id] = CaseStatus.SCHEDULED
            self.bumps.extend(bumps)
            self.schedules[schedule_id] = {"schedule_id": schedule_id, "actor": actor,
                                           "committed_at": iso_minute(utcnow()),
                                           "cases": sorted(placed), "bumped": sorted(bumped),
                                           "dates": sorted({b.case_date.isoformat() for b in assignments})}
            self._version += 1
            self._analysis = None

    def _assert_no_conflicts(self, ledger: dict[str, Booking]) -> None:
        """Belt-and-braces check that the committed ledger double-books nothing."""
        seen: dict[tuple[str, str, date], list[tuple[int, int]]] = defaultdict(list)
        pacu: dict[tuple[date, int], int] = defaultdict(int)
        icu: dict[date, int] = defaultdict(int)
        for booking in ledger.values():
            window = (booking.start_minute, booking.predicted_end_minute_p50)
            keys = [("room", booking.room_id, booking.case_date),
                    ("surgeon", booking.surgeon_id, booking.case_date),
                    ("nurse", booking.nursing_team_id, booking.case_date)]
            if booking.anaesthesiologist_id:
                keys.append(("anaes", booking.anaesthesiologist_id, booking.case_date))
            for key in keys:
                if interval_conflict_end(seen[key], *window) is not None:
                    raise api_error(409, "RESOURCE_DOUBLE_BOOKED",
                                    "Committing this schedule would double-book a resource.",
                                    {"resource": f"{key[0]}:{key[1]}", "date": key[2].isoformat(),
                                     "case_id": booking.case_id})
                seen[key].append(window)
            for instance in booking.tray_instances:
                tray_id = instance.rsplit("#", 1)[0]
                tray_window = (booking.start_minute, booking.predicted_end_minute_p50
                               + self.sterilisation.get(tray_id, 0))
                key = ("tray", instance, booking.case_date)
                if interval_conflict_end(seen[key], *tray_window) is not None:
                    raise api_error(409, "TRAY_DOUBLE_BOOKED",
                                    "Committing this schedule would reuse a tray before sterilisation.",
                                    {"tray_instance": instance, "date": booking.case_date.isoformat(),
                                     "case_id": booking.case_id})
                seen[key].append(tray_window)
            crew_window = (booking.predicted_end_minute_p50,
                           booking.predicted_end_minute_p50 + booking.turnover_minutes)
            crew_key = ("crew", booking.turnover_crew_id, booking.case_date)
            if interval_conflict_end(seen[crew_key], *crew_window) is not None:
                raise api_error(409, "TURNOVER_CREW_DOUBLE_BOOKED",
                                "Committing this schedule would double-book a turnover crew.",
                                {"crew_id": booking.turnover_crew_id, "case_id": booking.case_id})
            seen[crew_key].append(crew_window)
            for hour in pacu_hours(booking.pacu_start_minute, booking.pacu_minutes):
                pacu[(booking.case_date, hour)] += 1
            if booking.requires_icu_bed:
                icu[booking.case_date] += 1
        for (day, hour), count in pacu.items():
            if count > self.pacu_capacity(day, hour):
                raise api_error(409, "PACU_OVER_CAPACITY", "Committing this schedule would overfill the PACU.",
                                {"date": day.isoformat(), "hour": hour, "occupancy": count,
                                 "capacity": self.pacu_capacity(day, hour)})
        for day, count in icu.items():
            if count > self.icu_beds(day):
                raise api_error(409, "ICU_OVER_CAPACITY", "Committing this schedule would oversubscribe the ICU.",
                                {"date": day.isoformat(), "requested": count, "beds": self.icu_beds(day)})

    # -- aggregate reporting ------------------------------------------------ #
    def bottleneck(self, views: list[CaseView]) -> dict[str, Any]:
        """Demand / supply ratio for every perioperative resource over the horizon."""
        dates = self.horizon or sorted(self.icu.beds_by_date)
        weekdays = [d for d in dates if d.weekday() < 5]
        open_views = [v for v in views if v.status != CaseStatus.SCHEDULED]
        case_minutes = sum(v.in_room_minutes_p50 + v.turnover_minutes for v in open_views)
        block_supply = sum(block.minutes for day in weekdays for block in self.blocks if block.weekday == day.weekday())
        surgeon_supply = sum(s.block_minutes_by_weekday[day.weekday()] for s in self.surgeons.values()
                             for day in weekdays)
        pacu_demand = sum(v.expected_pacu_minutes for v in open_views) / 60.0
        pacu_supply = sum(self.pacu_supply_bay_hours(day) for day in weekdays)
        icu_demand = sum(1 for v in open_views if v.requires_icu_bed)
        icu_supply = sum(self.icu_beds(day) for day in weekdays)
        anaes_demand = sum(v.in_room_minutes_p50 for v in open_views if v.required_credential != "NONE")
        anaes_supply = sum(d.shift_end_minute - d.shift_start_minute for d in self.anaesthesiologists
                           for day in weekdays if day.weekday() in d.weekdays)
        crew_demand = sum(v.turnover_minutes for v in open_views)
        crew_supply = sum((c.shift_end_minute - c.shift_start_minute) * c.max_concurrent_turnovers
                          for c in self.crews for day in weekdays if day.weekday() in c.weekdays)
        tray_demand = 0
        for view in open_views:
            for tray_id in view.required_trays:
                tray_demand += view.in_room_minutes_p50 + self.sterilisation.get(tray_id, 0)
        tray_supply = sum(tray.instances * 660 for tray in self.trays.values()) * len(weekdays)
        ratios = {
            "OR_BLOCK_MINUTES": _ratio(case_minutes, block_supply),
            "SURGEON_BLOCK_MINUTES": _ratio(case_minutes, surgeon_supply),
            "PACU_BAY_HOURS": _ratio(pacu_demand, pacu_supply),
            "ICU_BEDS": _ratio(icu_demand, icu_supply),
            "ANAESTHESIA_SESSION_MINUTES": _ratio(anaes_demand, anaes_supply),
            "TURNOVER_CREW_MINUTES": _ratio(crew_demand, crew_supply),
            "INSTRUMENT_TRAY_MINUTES": _ratio(tray_demand, tray_supply),
        }
        worst = max(ratios, key=lambda key: ratios[key])
        return {"resource": worst, "demand_supply_ratio": ratios[worst], "ratios": ratios,
                "horizon_weekdays": len(weekdays)}

    def block_picture(self, views: list[CaseView], as_of: datetime) -> dict[str, Any]:
        dates = [d for d in (self.horizon or sorted(self.icu.beds_by_date)) if d.weekday() < 5]
        out: dict[str, Any] = {}
        lines = sorted({block.service_line for block in self.blocks})
        for line in lines:
            block_minutes = 0
            released = 0
            for day in dates:
                for block in self.blocks_by_line_weekday.get((line, day.weekday()), []):
                    block_minutes += block.minutes
                    if self.block_released(block, day, as_of):
                        released += block.minutes
            requested = sum(v.in_room_minutes_p50 + v.turnover_minutes for v in views
                            if v.service_line == line and v.status != CaseStatus.SCHEDULED)
            scheduled = sum(b.in_room_minutes + b.turnover_minutes for b in self.bookings.values()
                            if b.service_line == line and b.case_date in dates)
            out[line] = {"block_minutes": block_minutes, "released_minutes": released,
                         "requested_minutes": requested, "scheduled_minutes": scheduled,
                         "demand_ratio": _ratio(requested, block_minutes),
                         "utilisation": _ratio(scheduled, block_minutes),
                         "release_hours": next((b.release_hours for b in self.blocks
                                                if b.service_line == line), None)}
        return out

    def first_case_potential(self, views: dict[str, CaseView]) -> dict[str, Any]:
        """Share of horizon blocks with a ready first case: no blocking constraint and a clean wound."""
        dates = [d for d in (self.horizon or sorted(self.icu.beds_by_date)) if d.weekday() < 5]
        ready_by_line_day: dict[tuple[str, date], int] = defaultdict(int)
        for view in views.values():
            if view.status == CaseStatus.SCHEDULED or view.blocking_constraints or view.wound_class_rank > 2:
                continue
            ready_by_line_day[(view.service_line, view.requested_date)] += 1
        blocks_open = 0
        ready = 0
        for day in dates:
            for block in self.blocks:
                if block.weekday != day.weekday():
                    continue
                blocks_open += 1
                if any(ready_by_line_day.get((block.service_line, earlier), 0) > 0
                       for earlier in dates if earlier <= day):
                    ready += 1
        return {"blocks_in_horizon": blocks_open, "blocks_with_a_ready_first_case": ready,
                "potential_rate": round(ready / blocks_open, 4) if blocks_open else 0.0}


def _ratio(demand: float, supply: float) -> float:
    if supply <= 0:
        return 999.0 if demand > 0 else 0.0
    return round(demand / supply, 4)


def iso_minute(value: datetime) -> str:
    return value.replace(microsecond=0).isoformat().replace("+00:00", "Z")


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
    state.engine = Engine(raw)
    state.idempotency = IdempotencyCache()
    state.started_at = utcnow()
    logger.info("Loaded %d cases, %d rooms, %d blocks, %d surgeons", len(state.engine.cases),
                len(state.engine.rooms), len(state.engine.blocks), len(state.engine.surgeons))
    yield


app = FastAPI(title=settings.app_name, version=settings.app_version, lifespan=lifespan,
              responses={401: {"model": ErrorEnvelope}, 422: {"model": ErrorEnvelope},
                         429: {"model": ErrorEnvelope}})
install_infra(app)


def data_age_hours() -> float | None:
    anchor = state.engine.metadata.get("anchor_utc")
    if not anchor:
        return None
    parsed = datetime.fromisoformat(str(anchor).replace("Z", "+00:00"))
    return round((utcnow() - parsed).total_seconds() / 3600, 2)


@app.get("/health", tags=["ops"])
def health() -> dict[str, Any]:
    engine = state.engine
    return {"status": "ok", "version": settings.app_version, "cases": len(engine.cases),
            "rooms": len(engine.rooms), "blocks": len(engine.blocks), "surgeons": len(engine.surgeons),
            "booked_cases": len(engine.bookings), "bumped_cases": len(engine.bumps),
            "horizon_start_date": engine.horizon[0].isoformat() if engine.horizon else None,
            "horizon_end_date": engine.horizon[-1].isoformat() if engine.horizon else None,
            "data_age_hours": data_age_hours(), "idempotency_entries": len(state.idempotency),
            "uptime_seconds": int((utcnow() - state.started_at).total_seconds())}


@app.get("/api/v1/cases/backlog", response_model=BacklogPage, tags=["cases"])
def cases_backlog(
    _: Annotated[str, Depends(require_api_key)],
    service_line: Annotated[list[str] | None, Query()] = None,
    surgeon_id: Annotated[str | None, Query(max_length=16)] = None,
    priority: Annotated[list[Priority] | None, Query()] = None,
    room_capability: Annotated[list[str] | None, Query()] = None,
    status: Annotated[list[CaseStatus] | None, Query()] = None,
    constraint: Annotated[list[Constraint] | None, Query()] = None,
    deadline_risk: Annotated[bool | None, Query()] = None,
    requires_icu_bed: Annotated[bool | None, Query()] = None,
    unconstrained_only: Annotated[bool, Query()] = False,
    date_from: Annotated[date | None, Query()] = None,
    date_to: Annotated[date | None, Query()] = None,
    min_p50_minutes: Annotated[int | None, Query(ge=0, le=1440)] = None,
    sort_by: Annotated[Literal["priority", "deadline", "wait_days", "p50_minutes", "overrun_probability",
                               "requested_date"], Query()] = "priority",
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=200)] = 50,
) -> BacklogPage:
    engine = state.engine
    as_of = utcnow()
    if date_from and date_to and date_to < date_from:
        raise api_error(422, "BAD_DATE_RANGE", "date_to must not precede date_from.",
                        {"date_from": date_from.isoformat(), "date_to": date_to.isoformat()})
    known_lines = {block.service_line for block in engine.blocks}
    if service_line:
        unknown = [line for line in service_line if line.upper() not in known_lines]
        if unknown:
            raise api_error(404, "SERVICE_LINE_NOT_FOUND", "Unknown service lines.",
                            {"unknown": unknown, "allowed": sorted(known_lines)})
    if surgeon_id and surgeon_id not in engine.surgeons:
        raise api_error(404, "SURGEON_NOT_FOUND", "Unknown surgeon id.", {"surgeon_id": surgeon_id})
    views = engine.analyse(as_of)
    lines = {line.upper() for line in service_line} if service_line else None
    caps = {cap.upper() for cap in room_capability} if room_capability else None
    priorities = set(priority) if priority else None
    statuses = set(status) if status else None
    wanted_constraints = {c.value for c in constraint} if constraint else None
    rows: list[CaseView] = []
    for view in views.values():
        if lines and view.service_line not in lines:
            continue
        if surgeon_id and view.surgeon_id != surgeon_id:
            continue
        if priorities and view.priority not in priorities:
            continue
        if statuses and view.status not in statuses:
            continue
        if caps and not caps.issubset(set(view.required_equipment)):
            continue
        if deadline_risk is not None and view.deadline_risk != deadline_risk:
            continue
        if requires_icu_bed is not None and view.requires_icu_bed != requires_icu_bed:
            continue
        if wanted_constraints and not wanted_constraints.intersection({c.value for c in view.blocking_constraints}):
            continue
        if unconstrained_only and view.blocking_constraints:
            continue
        if date_from and view.requested_date < date_from:
            continue
        if date_to and view.requested_date > date_to:
            continue
        if min_p50_minutes is not None and view.in_room_minutes_p50 < min_p50_minutes:
            continue
        rows.append(view)
    keys: dict[str, Any] = {
        "priority": lambda v: (PRIORITY_RANK[v.priority.value], v.deadline_date or FAR_FUTURE,
                               -v.in_room_minutes_p90, v.case_id),
        "deadline": lambda v: (v.deadline_date or FAR_FUTURE, PRIORITY_RANK[v.priority.value], v.case_id),
        "wait_days": lambda v: (-v.wait_days, v.case_id),
        "p50_minutes": lambda v: (-v.in_room_minutes_p50, v.case_id),
        "overrun_probability": lambda v: (-v.single_case_overrun_probability, v.case_id),
        "requested_date": lambda v: (v.requested_date, PRIORITY_RANK[v.priority.value], v.case_id),
    }
    rows.sort(key=keys[sort_by])
    window, meta = paginate(rows, page, page_size)
    by_line: dict[str, int] = defaultdict(int)
    by_priority: dict[str, int] = defaultdict(int)
    minutes_by_line: dict[str, int] = defaultdict(int)
    by_constraint: dict[str, int] = defaultdict(int)
    for view in rows:
        if view.status != CaseStatus.SCHEDULED:
            by_line[view.service_line] += 1
            by_priority[view.priority.value] += 1
            minutes_by_line[view.service_line] += view.in_room_minutes_p50 + view.turnover_minutes
        for code in view.blocking_constraints:
            by_constraint[code.value] += 1
    summary = {
        "cases_matched": len(rows),
        "backlog_by_service_line": dict(sorted(by_line.items())),
        "backlog_by_priority": dict(sorted(by_priority.items())),
        "backlog_minutes_by_service_line": dict(sorted(minutes_by_line.items())),
        "by_constraint": dict(sorted(by_constraint.items())),
        "unconstrained_cases": sum(1 for v in rows if not v.blocking_constraints),
        "cases_at_deadline_risk": sum(1 for v in rows if v.deadline_risk),
        "cases_scheduled": sum(1 for v in rows if v.status == CaseStatus.SCHEDULED),
        "cases_bumped": sum(1 for v in rows if v.status == CaseStatus.BUMPED),
        "block_utilisation": engine.block_picture(list(views.values()), as_of),
        "first_case_on_time_potential": engine.first_case_potential(views),
        "bottleneck_resource": engine.bottleneck(list(views.values())),
    }
    return BacklogPage(as_of=as_of, horizon_dates=engine.horizon, data=window, pagination=meta, summary=summary)


@app.post("/api/v1/schedule/build", response_model=ScheduleResponse, tags=["schedule"])
def schedule_build(req: ScheduleRequest, actor: Annotated[str, Depends(require_api_key)]) -> ScheduleResponse:
    key = str(req.request_id)
    payload = req.model_dump(mode="json", exclude={"request_id"})
    fingerprint = hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()
    cached = state.idempotency.get(key)
    if cached is not None:
        if cached["fingerprint"] != fingerprint:
            raise api_error(409, "IDEMPOTENCY_KEY_REUSED", "This request id was used with a different payload.",
                            {"request_id": key})
        return cached["response"].model_copy(update={"idempotent_replay": True})
    engine = state.engine
    as_of = utcnow()
    with engine.lock:
        response = engine.build(req, actor, as_of)
    state.idempotency.put(key, {"fingerprint": fingerprint, "response": response})
    logger.info("schedule %s key=%s mode=%s dates=%s placed=%d unscheduled=%d bumps=%d "
                "adjusted_utilisation=%s overtime_min=%d actor=%s", response.schedule_id, key, req.mode,
                [d.isoformat() for d in response.dates], response.summary["cases_newly_scheduled"],
                len(response.unscheduled), len(response.bumps),
                response.summary["adjusted_utilisation_vs_staffed"], response.summary["overtime_minutes"], actor)
    return response


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000)
