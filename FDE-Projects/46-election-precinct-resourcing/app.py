"""
app.py -- Election Precinct Resourcing & Queue Modelling
=========================================================

FastAPI + Pydantic v2 service for a fictional county election office. It models
the queue at every polling place half-hour by half-hour, and it allocates the
warehouse's spare machines, poll books, scanners and standby workers to the
precincts where they remove the most waiting.

* **Demand.** Registered voters, less the mail and early-voting shares, times
  the expected turnout, spread over the poll day by the county's measured
  arrival profile. Arrivals are a non-homogeneous Poisson process, so each
  half-hour interval is modelled at its own rate rather than at a day average.

* **Service.** A polling place is a tandem of three stations: check-in at the
  poll book, marking the ballot at a booth, and scanning. Booth service time
  grows with the ballot -- a base, a term per contest and a term per extra page
  -- and voters needing assistance, a provisional ballot or same-day
  registration take measurably longer. Each station is an **M/G/c** queue
  evaluated with **Erlang C** and the **Allen-Cunneen** correction for
  service-time variability:

  ```
  offered load A = lambda / mu                 utilisation rho = A / c
  Erlang C       = (A^c / c! . c/(c-A)) / (sum_{k<c} A^k/k! + A^c/c! . c/(c-A))
  Wq (M/M/c)     = C / (c.mu - lambda)
  Wq (M/G/c)     = Wq(M/M/c) . (ca^2 + cs^2) / 2
  P(Wq > t)      = C . exp(-(c.mu - lambda) t)   so the 90th percentile follows
  ```

* **Saturation.** When utilisation reaches one the steady-state formulas stop
  meaning anything, so the model switches to a deterministic queue-accumulation
  (fluid) pass that carries the queue forward across intervals:
  ``queue_end = max(0, queue_start + arrivals - capacity)``. That is what
  produces the two numbers an election official actually needs: the longest
  queue of the day, and how many voters are still in line when the polls close
  -- who must still be allowed to vote.

* **Standards.** The 30-minute wait standard of the Presidential Commission on
  Election Administration, the state's minimum ratios of machines, poll books,
  scanners and workers per registered voter, at least one accessible voting
  system per polling place under Help America Vote Act section 301(a)(3), and
  bilingual support where Voting Rights Act section 203 applies.

* **Allocation.** A greedy marginal-benefit pass gives the next unit to the
  precinct where it removes the most expected waiting-voter-minutes, followed
  by a local-improvement pass. Statutory floors, equipment compatibility,
  accessibility and worker availability are hard constraints: the allocator
  never hands out more than the warehouse holds and never books a worker twice.

Endpoints
---------
GET  /api/v1/precincts/wait-times  Queue model and wait-time risk per precinct.
POST /api/v1/resources/allocate    Allocate machines, poll books and workers (PLAN/COMMIT).
GET  /health                       Liveness and readiness.
"""

import hashlib
import heapq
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
DEV_API_KEY = "dev-election-key-change-me"
CENT = Decimal("0.01")


class ServiceSettings(BaseSettings):
    """Common runtime settings. Every field can be overridden with ``ELECTION_<FIELD_NAME>``."""

    model_config = SettingsConfigDict(env_prefix="ELECTION_", env_file=".env", extra="ignore")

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
        logging.getLogger("security").warning("Default development API key is active -- set ELECTION_API_KEYS.")


class Settings(ServiceSettings):
    app_name: str = "Election Precinct Resourcing & Queue Modelling"
    dataset_path: Path = BASE_DIR / "polling_places.json"
    arrival_cv_squared: float = Field(default=1.0, gt=0, le=10)
    wait_percentile: float = Field(default=0.90, gt=0.5, lt=1)
    saturation_rho: float = Field(default=0.995, gt=0.5, le=1)
    max_servers: int = Field(default=400, ge=1, le=5000)
    workers_off_check_in: int = Field(default=2, ge=0, le=20)
    max_allocation_units: int = Field(default=4000, ge=1, le=100_000)
    equity_group_minimum: int = Field(default=12, ge=2, le=500)


settings = Settings()
logger = configure_logging("election")

STATIONS = ("CHECK_IN", "BOOTH", "SCANNER")
FLAGS = {
    "WAIT_EXCEEDS_STANDARD": "The modelled wait at the busiest station passes the county standard.",
    "SATURATED": "Demand outran service capacity in at least one half-hour, so the queue had to "
                 "be carried forward rather than solved in steady state.",
    "VOTERS_IN_LINE_AT_CLOSE": "A queue is still standing when the polls close.",
    "BELOW_MACHINE_MINIMUM": "Fewer voting booths than the statutory ratio requires.",
    "BELOW_POLL_BOOK_MINIMUM": "Fewer poll books than the statutory ratio requires.",
    "BELOW_SCANNER_MINIMUM": "Fewer scanners than the statutory ratio requires.",
    "BELOW_STAFFING_MINIMUM": "Fewer poll workers than the statutory minimum.",
    "NO_ACCESSIBLE_SYSTEM": "No accessible voting system at the polling place.",
    "NO_ACCESSIBLE_ENTRANCE": "The building has no wheelchair-accessible entrance.",
    "LANGUAGE_SUPPORT_MISSING": "A required minority language has no certified worker on site.",
    "BALLOT_SHORTAGE_RISK": "Ballots ordered fall short of expected turnout plus the contingency.",
    "EQUIPMENT_DOWN": "Equipment is out of service and the model runs on what is left.",
}
RISK_BANDS = ("LOW", "MODERATE", "HIGH", "SEVERE")


# =========================================================================== #
# Dataset models                                                              #
# =========================================================================== #
class ServiceStandards(StrictModel):
    booth_base_seconds: float = Field(gt=0)
    booth_seconds_per_contest: float = Field(ge=0)
    booth_seconds_per_extra_page: float = Field(ge=0)
    assistance_multiplier: float = Field(ge=1, le=10)
    provisional_extra_seconds: float = Field(ge=0)
    same_day_registration_extra_seconds: float = Field(ge=0)


class StatutoryMinimums(StrictModel):
    registered_per_booth: int = Field(gt=0)
    registered_per_poll_book: int = Field(gt=0)
    registered_per_scanner: int = Field(gt=0)
    minimum_poll_workers: int = Field(ge=0)
    poll_workers_per_1000_registered: float = Field(ge=0)
    accessible_systems_required: int = Field(ge=0)
    accessible_authority: str
    language_authority: str


class Election(StrictModel):
    election_id: str
    name: str
    election_date: date
    contest_type: str
    poll_open_local: str
    poll_close_local: str
    interval_minutes: int = Field(gt=0, le=240)
    intervals: int = Field(gt=0, le=200)
    arrival_profile: list[float] = Field(min_length=1)
    wait_standard_minutes: float = Field(gt=0, le=600)
    wait_standard_source: str
    service_standards: ServiceStandards
    statutory_minimums: StatutoryMinimums
    ballot_contingency_pct: float = Field(ge=0, le=100)
    notes: str


class JurisdictionRow(StrictModel):
    jurisdiction: str = Field(pattern=r"^JUR-\d{2}$")
    name: str
    time_zone: str
    section_203_language: str | None = None


class BallotStyle(StrictModel):
    ballot_style: str
    contest_count: int = Field(gt=0, le=200)
    page_count: int = Field(gt=0, le=20)
    estimated_marking_seconds: float = Field(gt=0)
    compatible_booth_models: list[str] = Field(min_length=1)
    compatible_scanner_models: list[str] = Field(min_length=1)


class EquipmentModel(StrictModel):
    model: str
    kind: Literal["BALLOT_MARKING_DEVICE", "SCANNER", "ELECTRONIC_POLL_BOOK"]
    mean_service_seconds: float = Field(ge=0)
    service_time_cv: float = Field(ge=0, le=5)
    failure_probability: float = Field(ge=0, le=1)
    accessible: bool


class Inventory(StrictModel):
    spare_booths: int = Field(ge=0)
    spare_accessible_booths: int = Field(ge=0)
    spare_poll_books: int = Field(ge=0)
    spare_scanners: int = Field(ge=0)
    reserve_workers: list[str]
    note: str


class PollWorker(StrictModel):
    worker_id: str = Field(pattern=r"^PW-\d{5}$")
    name: str
    home_jurisdiction: str
    shift: Literal["FULL_DAY", "MORNING", "AFTERNOON"]
    role: str
    languages: list[str]
    years_experience: int = Field(ge=0, le=80)
    max_travel_minutes: int = Field(ge=0, le=240)


class Precinct(StrictModel):
    precinct_id: str = Field(pattern=r"^PCT-\d{4}$")
    name: str
    jurisdiction: str
    district: str
    registered_voters: int = Field(ge=0)
    mail_ballot_share: float = Field(ge=0, le=1)
    early_voting_share: float = Field(ge=0, le=1)
    expected_turnout_rate: float = Field(ge=0, le=1)
    expected_in_person_voters: int = Field(ge=0)
    ballot_style: str
    check_in_model: str
    booth_model: str
    scanner_model: str
    booths_allocated: int = Field(ge=0)
    accessible_booths_allocated: int = Field(ge=0)
    booths_out_of_service: int = Field(ge=0)
    poll_books_allocated: int = Field(ge=0)
    scanners_allocated: int = Field(ge=0)
    poll_workers_assigned: list[str]
    languages_required: list[str]
    ballots_ordered: int = Field(ge=0)
    provisional_rate: float = Field(ge=0, le=1)
    same_day_registration_rate: float = Field(ge=0, le=1)
    assistance_rate: float = Field(ge=0, le=1)
    wheelchair_accessible_entrance: bool
    parking_spaces: int = Field(ge=0)
    synthetic_scenario: str
    synthetic_expected_flags: list[str]


# =========================================================================== #
# Response models                                                             #
# =========================================================================== #
class StationModel(BaseModel):
    station: str
    servers: int
    mean_service_seconds: float
    service_rate_per_minute: float
    service_time_cv: float
    peak_arrival_rate_per_minute: float
    offered_load_erlangs: float
    peak_utilisation: float
    probability_of_waiting: float | None
    mean_wait_minutes: float | None
    percentile_wait_minutes: float | None
    saturated: bool


class IntervalRow(BaseModel):
    interval: int
    clock: str
    share_of_day: float
    arrivals: float
    binding_station: str
    capacity: float
    utilisation: float
    queue_start: float
    queue_end: float
    wait_minutes: float


class PrecinctRow(BaseModel):
    precinct_id: str
    name: str
    jurisdiction: str
    jurisdiction_name: str
    district: str
    registered_voters: int
    expected_in_person_voters: int
    ballot_style: str
    contest_count: int
    page_count: int
    booths_in_service: int
    accessible_booths: int
    poll_books: int
    scanners: int
    poll_workers: int
    stations: list[StationModel]
    binding_station: str
    peak_utilisation: float
    mean_wait_minutes: float
    peak_wait_minutes: float
    worst_interval_wait_minutes: float
    worst_interval_clock: str
    max_queue_length: float
    overloaded_intervals: int
    sustained_overload_intervals: int
    queue_clears_at: str | None
    voters_in_line_at_close: float
    voters_waiting_over_standard: float
    total_waiting_voter_minutes: float
    meets_standard: bool
    risk_band: str
    statutory_minimums: dict[str, int]
    ballots_required: int
    ballots_ordered: int
    languages_required: list[str]
    languages_covered: list[str]
    flags: list[str]
    flag_notes: list[str]
    allocated: dict[str, int]


class WaitTimePage(BaseModel):
    election_id: str
    election_date: date
    wait_standard_minutes: float
    wait_standard_source: str
    data: list[PrecinctRow]
    pagination: PageMeta
    summary: dict[str, Any]


class AllocateRequest(StrictModel):
    request_id: uuid.UUID
    mode: Literal["PLAN", "COMMIT"] = "PLAN"
    plan_name: str = Field(min_length=3, max_length=120)
    jurisdictions: list[str] | None = Field(default=None, max_length=12)
    precinct_ids: list[str] | None = Field(default=None, max_length=500)
    max_booths: int | None = Field(default=None, ge=0, le=20_000)
    max_poll_books: int | None = Field(default=None, ge=0, le=20_000)
    max_scanners: int | None = Field(default=None, ge=0, le=20_000)
    max_workers: int | None = Field(default=None, ge=0, le=20_000)
    wait_standard_minutes: float | None = Field(default=None, gt=0, le=600)
    improvement_passes: int = Field(default=2, ge=0, le=10)
    note: str | None = Field(default=None, max_length=500)

    @field_validator("jurisdictions", "precinct_ids")
    @classmethod
    def _non_empty(cls, value: list[str] | None) -> list[str] | None:
        if value is not None and not value:
            raise ValueError("list must not be empty when provided")
        return value


class AllocationLine(BaseModel):
    precinct_id: str
    name: str
    jurisdiction: str
    booths_added: int
    accessible_booths_added: int
    poll_books_added: int
    scanners_added: int
    workers_added: list[str]
    binding_station_before: str
    binding_station_after: str
    wait_before_minutes: float
    wait_after_minutes: float
    wait_saved_minutes: float
    waiting_voter_minutes_saved: float
    meets_standard_before: bool
    meets_standard_after: bool
    reason: str


class UnresolvedPrecinct(BaseModel):
    precinct_id: str
    name: str
    binding_constraint: str
    detail: str
    wait_minutes: float
    shortfall_units: int


class AllocateResponse(BaseModel):
    request_id: uuid.UUID
    idempotent_replay: bool
    mode: str
    committed: bool
    plan_id: str
    plan_name: str
    election_id: str
    evaluated_at: datetime
    wait_standard_minutes: float
    inventory_available: dict[str, int]
    inventory_used: dict[str, int]
    inventory_remaining: dict[str, int]
    allocations: list[AllocationLine]
    unresolved: list[UnresolvedPrecinct]
    metrics: dict[str, Any]
    equity: dict[str, Any]
    warnings: list[str]


# =========================================================================== #
# Queueing                                                                    #
# =========================================================================== #
_ERLANG_CACHE: dict[tuple[int, int], float] = {}


def erlang_c(servers: int, offered: float) -> float:
    """Probability that an arriving voter has to wait at all (Erlang's C formula)."""
    if servers <= 0:
        return 1.0
    if offered <= 0:
        return 0.0
    if offered >= servers:
        return 1.0
    key = (servers, int(offered * 100_000))
    cached = _ERLANG_CACHE.get(key)
    if cached is not None:
        return cached
    # Iterative form of Erlang B, then B -> C; stable for large server counts.
    inverse_b = 1.0
    for index in range(1, servers + 1):
        inverse_b = 1.0 + inverse_b * index / offered
    blocking = 1.0 / inverse_b
    utilisation = offered / servers
    denominator = 1.0 - utilisation * (1.0 - blocking)
    if denominator <= 0:
        return 1.0
    value = min(1.0, blocking / denominator)
    if len(_ERLANG_CACHE) > 500_000:
        _ERLANG_CACHE.clear()
    _ERLANG_CACHE[key] = value
    return value


def station_metrics(servers: int, arrival_rate: float, service_seconds: float, cv: float,
                    percentile: float) -> dict[str, float | bool | None]:
    """M/G/c waiting time by Erlang C with the Allen-Cunneen variability correction."""
    if service_seconds <= 0 or servers <= 0:
        return {"offered": 0.0, "rho": 0.0, "probability": 0.0, "mean_wait": 0.0,
                "percentile_wait": 0.0, "saturated": False}
    service_rate = 60.0 / service_seconds
    offered = arrival_rate / service_rate
    rho = offered / servers
    if rho >= settings.saturation_rho:
        return {"offered": round(offered, 6), "rho": round(rho, 6), "probability": 1.0,
                "mean_wait": None, "percentile_wait": None, "saturated": True}
    probability = erlang_c(servers, offered)
    drain = servers * service_rate - arrival_rate
    mean_wait = probability / drain if drain > 0 else None
    correction = (settings.arrival_cv_squared + cv * cv) / 2.0
    mean_wait = mean_wait * correction if mean_wait is not None else None
    percentile_wait = 0.0
    if mean_wait is not None and probability > (1.0 - percentile) and drain > 0:
        percentile_wait = math.log(probability / (1.0 - percentile)) / drain * correction
    return {"offered": round(offered, 6), "rho": round(rho, 6),
            "probability": round(probability, 6),
            "mean_wait": None if mean_wait is None else round(mean_wait, 6),
            "percentile_wait": None if mean_wait is None else round(max(0.0, percentile_wait), 6),
            "saturated": False}


# =========================================================================== #
# Engine                                                                      #
# =========================================================================== #
class Engine:
    def __init__(self, raw: dict[str, Any]) -> None:
        self.metadata = raw.get("metadata", {})
        self.election = Election.model_validate(raw["election"])
        self.jurisdictions = {j.jurisdiction: j for j in parse_rows(JurisdictionRow, raw,
                                                                     "jurisdictions")}
        self.styles = {s.ballot_style: s for s in parse_rows(BallotStyle, raw, "ballot_styles")}
        self.models = {m.model: m for m in parse_rows(EquipmentModel, raw, "equipment_models")}
        self.inventory = Inventory.model_validate(raw["inventory"])
        self.workers = {w.worker_id: w for w in parse_rows(PollWorker, raw, "poll_workers")}
        self.precincts = {p.precinct_id: p for p in parse_rows(Precinct, raw, "precincts")}
        self.lock = threading.RLock()
        self.allocations: dict[str, dict[str, Any]] = {}
        self.committed_plan: dict[str, Any] | None = None
        self.version = 0
        self._rows: dict[str, PrecinctRow] = {}
        self._model_cache: dict[tuple, dict[str, Any]] = {}
        for precinct in self.precincts.values():
            if precinct.jurisdiction not in self.jurisdictions:
                raise ValueError(f"{precinct.precinct_id}: unknown jurisdiction")
            if precinct.ballot_style not in self.styles:
                raise ValueError(f"{precinct.precinct_id}: unknown ballot style")
            for field in ("check_in_model", "booth_model", "scanner_model"):
                if getattr(precinct, field) not in self.models:
                    raise ValueError(f"{precinct.precinct_id}: unknown {field}")
            for worker in precinct.poll_workers_assigned:
                if worker not in self.workers:
                    raise ValueError(f"{precinct.precinct_id}: unknown worker {worker}")

    # ------------------------------------------------------------------ #
    def booth_seconds(self, precinct: Precinct) -> float:
        """Marking time for this ballot, loaded for assistance, provisionals and registrations."""
        style = self.styles[precinct.ballot_style]
        standards = self.election.service_standards
        base = (standards.booth_base_seconds
                + standards.booth_seconds_per_contest * style.contest_count
                + standards.booth_seconds_per_extra_page * max(0, style.page_count - 1))
        loaded = base * (1.0 + precinct.assistance_rate * (standards.assistance_multiplier - 1.0))
        loaded += precinct.provisional_rate * standards.provisional_extra_seconds
        loaded += precinct.same_day_registration_rate * standards.same_day_registration_extra_seconds
        return round(loaded, 4)

    def check_in_seconds(self, precinct: Precinct) -> float:
        standards = self.election.service_standards
        base = self.models[precinct.check_in_model].mean_service_seconds
        return round(base + precinct.same_day_registration_rate
                     * standards.same_day_registration_extra_seconds * 0.5, 4)

    def servers(self, precinct: Precinct, extra: dict[str, int] | None = None) -> dict[str, int]:
        added = extra or {}
        booths = max(0, precinct.booths_allocated - precinct.booths_out_of_service) \
            + precinct.accessible_booths_allocated + added.get("booths", 0) \
            + added.get("accessible_booths", 0)
        books = precinct.poll_books_allocated + added.get("poll_books", 0)
        # A poll book no one is standing at is not a server: the crew bounds the check-in line,
        # less the people running the door, the ballot table and the scanner.
        crew = len(precinct.poll_workers_assigned) + len(added.get("workers", []) or [])
        staffed = max(1, crew - settings.workers_off_check_in)
        return {"CHECK_IN": max(1, min(books, staffed)),
                "BOOTH": booths,
                "SCANNER": precinct.scanners_allocated + added.get("scanners", 0)}

    def service(self, precinct: Precinct) -> dict[str, tuple[float, float]]:
        return {"CHECK_IN": (self.check_in_seconds(precinct),
                             self.models[precinct.check_in_model].service_time_cv),
                "BOOTH": (self.booth_seconds(precinct),
                          self.models[precinct.booth_model].service_time_cv),
                "SCANNER": (self.models[precinct.scanner_model].mean_service_seconds,
                            self.models[precinct.scanner_model].service_time_cv)}

    def clock(self, interval: int) -> str:
        minutes = interval * self.election.interval_minutes
        hour = int(self.election.poll_open_local.split(":")[0]) + minutes // 60
        return f"{hour:02d}:{minutes % 60:02d}"

    # ------------------------------------------------------------------ #
    def model_cached(self, precinct: Precinct, extra: dict[str, int]) -> dict[str, Any]:
        """The queue model for one precinct and one resourcing, memoised for the search."""
        key = (precinct.precinct_id, extra.get("booths", 0), extra.get("accessible_booths", 0),
               extra.get("poll_books", 0), extra.get("scanners", 0),
               len(extra.get("workers", []) or []))
        hit = self._model_cache.get(key)
        if hit is None:
            if len(self._model_cache) > 200_000:
                self._model_cache.clear()
            hit = self.model_precinct(precinct, extra)
            self._model_cache[key] = hit
        return hit

    def units_to_standard(self, precinct: Precinct, held: dict[str, int], unit: str,
                          standard: float, cap: int = 48) -> int | None:
        """Fewest extra units of one kind that bring the modelled wait under the standard."""
        probe = dict(held)
        probe[unit] = held.get(unit, 0) + cap
        if self.model_cached(precinct, probe)["percentile_wait"] > standard:
            return None
        low, high = 1, cap
        while low < high:
            middle = (low + high) // 2
            probe = dict(held)
            probe[unit] = held.get(unit, 0) + middle
            if self.model_cached(precinct, probe)["percentile_wait"] <= standard:
                high = middle
            else:
                low = middle + 1
        return low

    def model_precinct(self, precinct: Precinct,
                       extra: dict[str, int] | None = None) -> dict[str, Any]:
        """Half-hour by half-hour: steady state where it holds, fluid where it does not."""
        profile = self.election.arrival_profile
        minutes = float(self.election.interval_minutes)
        voters = float(precinct.expected_in_person_voters)
        servers = self.servers(precinct, extra)
        service = self.service(precinct)
        rates = {station: (60.0 / seconds if seconds > 0 else 0.0)
                 for station, (seconds, _cv) in service.items()}
        capacity = {station: servers[station] * rates[station] * minutes for station in STATIONS}

        peak_share = max(profile)
        peak_rate = voters * peak_share / minutes
        stations: list[StationModel] = []
        for station in STATIONS:
            seconds, cv = service[station]
            metrics = station_metrics(servers[station], peak_rate, seconds, cv,
                                      settings.wait_percentile)
            stations.append(StationModel(
                station=station, servers=servers[station], mean_service_seconds=seconds,
                service_rate_per_minute=round(rates[station], 6), service_time_cv=cv,
                peak_arrival_rate_per_minute=round(peak_rate, 6),
                offered_load_erlangs=metrics["offered"], peak_utilisation=metrics["rho"],
                probability_of_waiting=metrics["probability"], mean_wait_minutes=metrics["mean_wait"],
                percentile_wait_minutes=metrics["percentile_wait"], saturated=metrics["saturated"]))
        binding = max(stations, key=lambda s: s.peak_utilisation)

        queues = {station: 0.0 for station in STATIONS}
        rows: list[IntervalRow] = []
        max_queue = 0.0
        overloaded = 0
        sustained = 0
        clears_at: str | None = None
        waiting_minutes = 0.0
        over_standard = 0.0
        worst_wait = 0.0
        worst_clock = self.clock(0)
        standard = self.election.wait_standard_minutes
        saturated_any = False
        for index, share in enumerate(profile):
            arrivals = voters * share
            interval_rate = arrivals / minutes
            interval_wait = 0.0
            interval_binding = binding.station
            interval_rho = 0.0
            start_total = sum(queues.values())
            for station in STATIONS:
                opening = queues[station]
                room = capacity[station]
                closing = max(0.0, opening + arrivals - room)
                rho = (opening + arrivals) / room if room > 0 else 9.99
                if rho >= 1.0:
                    saturated_any = True
                if room <= 0:
                    wait = minutes
                else:
                    served_per_minute = room / minutes
                    # Little's law over the interval: the mean queue standing, over the
                    # service rate, is the wait the voters in it experience.
                    fluid = (opening + closing) / 2.0 / served_per_minute
                    # Nobody can wait longer than it takes to serve everybody who is already
                    # here plus everybody who turns up in this half-hour. That bound is what
                    # keeps a stationary formula honest as utilisation approaches one: the
                    # peak lasts thirty minutes, not forever.
                    upper = (opening + arrivals) / served_per_minute
                    wait = fluid
                    if rho >= 0.5:
                        seconds, cv = service[station]
                        point = station_metrics(servers[station], interval_rate, seconds, cv,
                                                settings.wait_percentile)
                        tail = point["percentile_wait"]
                        wait = max(fluid, min(upper, tail if tail is not None else upper))
                queues[station] = closing
                if wait > interval_wait:
                    interval_wait = wait
                    interval_binding = station
                if rho > interval_rho:
                    interval_rho = rho
                if rho >= 1.0 and station == binding.station:
                    overloaded += 1
                    if closing > room:
                        sustained += 1
            if queues[binding.station] <= 0.0001 and start_total > 0.0001 and clears_at is None:
                clears_at = self.clock(index + 1)
            waiting_minutes += arrivals * interval_wait
            if interval_wait > standard:
                over_standard += arrivals
            if interval_wait > worst_wait:
                worst_wait = interval_wait
                worst_clock = self.clock(index)
            total_queue = sum(queues.values())
            max_queue = max(max_queue, total_queue)
            rows.append(IntervalRow(interval=index, clock=self.clock(index),
                                    share_of_day=share, arrivals=round(arrivals, 4),
                                    binding_station=interval_binding,
                                    capacity=round(capacity[interval_binding], 4),
                                    utilisation=round(interval_rho, 6),
                                    queue_start=round(start_total, 4),
                                    queue_end=round(total_queue, 4),
                                    wait_minutes=round(interval_wait, 4)))
        in_line = sum(queues.values())
        # A saturated station has no steady-state wait at all, so it falls back to the
        # fluid model's worst interval rather than to a number the formula cannot give.
        mean_values = [s.mean_wait_minutes for s in stations if s.mean_wait_minutes is not None]
        mean_wait = min(max(mean_values) if mean_values else worst_wait, worst_wait) \
            if worst_wait > 0 else (max(mean_values) if mean_values else 0.0)
        percentile_wait = worst_wait
        return {"stations": stations, "binding": binding, "intervals": rows,
                "overloaded": overloaded, "sustained": sustained,
                "max_queue": round(max_queue, 4), "clears_at": clears_at,
                "in_line": round(in_line, 4), "waiting_minutes": round(waiting_minutes, 4),
                "over_standard": round(over_standard, 4), "worst_wait": round(worst_wait, 4),
                "worst_clock": worst_clock, "mean_wait": round(mean_wait, 4),
                "percentile_wait": round(percentile_wait, 4), "saturated": saturated_any,
                "servers": servers}

    # ------------------------------------------------------------------ #
    def row(self, precinct: Precinct) -> PrecinctRow:
        with self.lock:
            cached = self._rows.get(precinct.precinct_id)
            if cached is None:
                cached = self._build_row(precinct)
                self._rows[precinct.precinct_id] = cached
            return cached

    def statutory(self, precinct: Precinct) -> dict[str, int]:
        minimums = self.election.statutory_minimums
        return {
            "booths": max(1, math.ceil(precinct.registered_voters / minimums.registered_per_booth)),
            "poll_books": max(1, math.ceil(precinct.registered_voters
                                           / minimums.registered_per_poll_book)),
            "scanners": max(1, math.ceil(precinct.registered_voters
                                         / minimums.registered_per_scanner)),
            "poll_workers": max(minimums.minimum_poll_workers,
                                math.ceil(precinct.registered_voters / 1000.0
                                          * minimums.poll_workers_per_1000_registered)),
            "accessible_systems": minimums.accessible_systems_required,
        }

    def _build_row(self, precinct: Precinct) -> PrecinctRow:
        extra = self.allocations.get(precinct.precinct_id)
        result = self.model_precinct(precinct, extra)
        style = self.styles[precinct.ballot_style]
        minimums = self.statutory(precinct)
        standard = self.election.wait_standard_minutes
        added_workers = list(extra.get("workers", [])) if extra else []
        worker_ids = list(precinct.poll_workers_assigned) + added_workers
        covered = sorted({language for worker in worker_ids
                          for language in self.workers[worker].languages
                          if language in precinct.languages_required})
        required_ballots = int(math.ceil(precinct.expected_in_person_voters
                                         * (1.0 + self.election.ballot_contingency_pct / 100.0)))
        flags: list[str] = []
        notes: list[str] = []

        def flag(code: str, note: str) -> None:
            if code not in flags:
                flags.append(code)
                notes.append(f"{code}: {note}")

        booths_total = result["servers"]["BOOTH"]
        if booths_total < minimums["booths"]:
            flag("BELOW_MACHINE_MINIMUM",
                 f"{booths_total} booths in service against a statutory {minimums['booths']} for "
                 f"{precinct.registered_voters} registered voters")
        books_held = precinct.poll_books_allocated + (extra or {}).get("poll_books", 0)
        if books_held < minimums["poll_books"]:
            flag("BELOW_POLL_BOOK_MINIMUM",
                 f"{books_held} poll books against a statutory {minimums['poll_books']}")
        if result["servers"]["SCANNER"] < minimums["scanners"]:
            flag("BELOW_SCANNER_MINIMUM",
                 f"{result['servers']['SCANNER']} scanners against {minimums['scanners']}")
        if len(worker_ids) < minimums["poll_workers"]:
            flag("BELOW_STAFFING_MINIMUM",
                 f"{len(worker_ids)} workers against a statutory {minimums['poll_workers']}")
        accessible = precinct.accessible_booths_allocated + (extra or {}).get("accessible_booths", 0)
        if accessible < minimums["accessible_systems"]:
            flag("NO_ACCESSIBLE_SYSTEM",
                 f"{self.election.statutory_minimums.accessible_authority} requires at least "
                 f"{minimums['accessible_systems']} accessible voting system")
        if not precinct.wheelchair_accessible_entrance:
            flag("NO_ACCESSIBLE_ENTRANCE", "the building has no wheelchair-accessible entrance")
        missing = sorted(set(precinct.languages_required) - set(covered))
        if missing:
            flag("LANGUAGE_SUPPORT_MISSING",
                 f"{self.election.statutory_minimums.language_authority} requires "
                 f"{', '.join(missing)} support and no assigned worker is certified in it")
        if precinct.ballots_ordered < required_ballots:
            flag("BALLOT_SHORTAGE_RISK",
                 f"{precinct.ballots_ordered} ballots ordered against {required_ballots} needed "
                 f"({precinct.expected_in_person_voters} expected plus "
                 f"{self.election.ballot_contingency_pct} per cent contingency)")
        if precinct.booths_out_of_service > 0:
            flag("EQUIPMENT_DOWN",
                 f"{precinct.booths_out_of_service} booths are out of service; the model runs on "
                 f"the {booths_total} that are left")
        if result["saturated"]:
            flag("SATURATED", f"arrivals outrun capacity at the {result['binding'].station} station")
        if result["percentile_wait"] > standard:
            flag("WAIT_EXCEEDS_STANDARD",
                 f"the modelled wait reaches {result['percentile_wait']:.1f} minutes against a "
                 f"{standard:.0f} minute standard")
        if result["in_line"] > 0.5:
            flag("VOTERS_IN_LINE_AT_CLOSE",
                 f"about {result['in_line']:.0f} voters are still in line at "
                 f"{self.election.poll_close_local}")

        wait = result["percentile_wait"]
        if wait <= standard * 0.5:
            band = "LOW"
        elif wait <= standard:
            band = "MODERATE"
        elif wait <= standard * 2:
            band = "HIGH"
        else:
            band = "SEVERE"
        return PrecinctRow(
            precinct_id=precinct.precinct_id, name=precinct.name,
            jurisdiction=precinct.jurisdiction,
            jurisdiction_name=self.jurisdictions[precinct.jurisdiction].name,
            district=precinct.district, registered_voters=precinct.registered_voters,
            expected_in_person_voters=precinct.expected_in_person_voters,
            ballot_style=precinct.ballot_style, contest_count=style.contest_count,
            page_count=style.page_count, booths_in_service=booths_total,
            accessible_booths=accessible, poll_books=result["servers"]["CHECK_IN"],
            scanners=result["servers"]["SCANNER"], poll_workers=len(worker_ids),
            stations=result["stations"], binding_station=result["binding"].station,
            peak_utilisation=result["binding"].peak_utilisation,
            mean_wait_minutes=result["mean_wait"], peak_wait_minutes=result["percentile_wait"],
            worst_interval_wait_minutes=result["worst_wait"], worst_interval_clock=result["worst_clock"],
            max_queue_length=result["max_queue"], overloaded_intervals=result["overloaded"],
            sustained_overload_intervals=result["sustained"], queue_clears_at=result["clears_at"],
            voters_in_line_at_close=result["in_line"],
            voters_waiting_over_standard=result["over_standard"],
            total_waiting_voter_minutes=result["waiting_minutes"],
            meets_standard=result["percentile_wait"] <= standard, risk_band=band,
            statutory_minimums=minimums, ballots_required=required_ballots,
            ballots_ordered=precinct.ballots_ordered,
            languages_required=precinct.languages_required, languages_covered=covered,
            flags=flags, flag_notes=notes,
            allocated={"booths": (extra or {}).get("booths", 0),
                       "accessible_booths": (extra or {}).get("accessible_booths", 0),
                       "poll_books": (extra or {}).get("poll_books", 0),
                       "scanners": (extra or {}).get("scanners", 0),
                       "workers": len(added_workers)})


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
    logger.info("Loaded %d precincts and %d poll workers", len(state.engine.precincts),
                len(state.engine.workers))
    yield


app = FastAPI(title=settings.app_name, version=settings.app_version, lifespan=lifespan,
              responses={401: {"model": ErrorEnvelope}, 422: {"model": ErrorEnvelope},
                         429: {"model": ErrorEnvelope}})
install_infra(app)


@app.get("/health", tags=["ops"])
def health() -> dict[str, Any]:
    engine = state.engine
    return {"status": "ok", "version": settings.app_version, "precincts": len(engine.precincts),
            "poll_workers": len(engine.workers), "jurisdictions": len(engine.jurisdictions),
            "ballot_styles": len(engine.styles),
            "election_date": engine.election.election_date.isoformat(),
            "wait_standard_minutes": engine.election.wait_standard_minutes,
            "committed_plan": None if engine.committed_plan is None
            else engine.committed_plan["plan_id"],
            "precincts_with_allocation": len(engine.allocations),
            "uptime_seconds": int((utcnow() - state.started_at).total_seconds())}


@app.get("/api/v1/precincts/wait-times", response_model=WaitTimePage, tags=["queues"])
def precincts_wait_times(
    _: Annotated[str, Depends(require_api_key)],
    jurisdiction: Annotated[list[str] | None, Query(max_length=12)] = None,
    district: Annotated[list[str] | None, Query(max_length=12)] = None,
    risk_band: Annotated[list[Literal["LOW", "MODERATE", "HIGH", "SEVERE"]] | None, Query()] = None,
    binding_station: Annotated[Literal["CHECK_IN", "BOOTH", "SCANNER"] | None, Query()] = None,
    flag: Annotated[list[str] | None, Query(max_length=16)] = None,
    meets_standard: Annotated[bool | None, Query()] = None,
    saturated: Annotated[bool | None, Query()] = None,
    allocated: Annotated[bool | None, Query()] = None,
    min_wait_minutes: Annotated[float | None, Query(ge=0)] = None,
    min_registered: Annotated[int | None, Query(ge=0)] = None,
    sort_by: Annotated[Literal["wait", "waiting_voter_minutes", "utilisation", "registered",
                               "voters_in_line", "precinct_id"], Query()] = "wait",
    sort_dir: Annotated[Literal["asc", "desc"], Query()] = "desc",
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=200)] = 50,
) -> WaitTimePage:
    engine = state.engine
    if jurisdiction:
        unknown = sorted(set(jurisdiction) - set(engine.jurisdictions))
        if unknown:
            raise api_error(404, "JURISDICTION_NOT_FOUND", "Unknown jurisdiction.",
                            {"unknown": unknown, "known": sorted(engine.jurisdictions)})
    if flag:
        unknown_flag = sorted(set(flag) - set(FLAGS))
        if unknown_flag:
            raise api_error(404, "FLAG_NOT_FOUND", "Unknown flag.",
                            {"unknown": unknown_flag, "known": sorted(FLAGS)})
    districts = {p.district for p in engine.precincts.values()}
    if district:
        unknown_district = sorted(set(district) - districts)
        if unknown_district:
            raise api_error(404, "DISTRICT_NOT_FOUND", "Unknown district.",
                            {"unknown": unknown_district, "known": sorted(districts)})

    rows = [engine.row(p) for p in engine.precincts.values()]
    all_rows = list(rows)
    if jurisdiction:
        rows = [r for r in rows if r.jurisdiction in set(jurisdiction)]
    if district:
        rows = [r for r in rows if r.district in set(district)]
    if risk_band:
        rows = [r for r in rows if r.risk_band in set(risk_band)]
    if binding_station:
        rows = [r for r in rows if r.binding_station == binding_station]
    if flag:
        wanted = set(flag)
        rows = [r for r in rows if wanted & set(r.flags)]
    if meets_standard is not None:
        rows = [r for r in rows if r.meets_standard is meets_standard]
    if saturated is not None:
        rows = [r for r in rows if ("SATURATED" in r.flags) is saturated]
    if allocated is not None:
        rows = [r for r in rows if (sum(v for k, v in r.allocated.items()) > 0) is allocated]
    if min_wait_minutes is not None:
        rows = [r for r in rows if r.peak_wait_minutes >= min_wait_minutes]
    if min_registered is not None:
        rows = [r for r in rows if r.registered_voters >= min_registered]

    keys = {
        "wait": lambda r: (r.peak_wait_minutes,),
        "waiting_voter_minutes": lambda r: (r.total_waiting_voter_minutes,),
        "utilisation": lambda r: (r.peak_utilisation,),
        "registered": lambda r: (float(r.registered_voters),),
        "voters_in_line": lambda r: (r.voters_in_line_at_close,),
        "precinct_id": lambda r: (0.0,),
    }
    rows.sort(key=lambda r: r.precinct_id)
    if sort_by != "precinct_id":
        rows.sort(key=keys[sort_by], reverse=(sort_dir == "desc"))
    elif sort_dir == "desc":
        rows.reverse()
    window, meta = paginate(rows, page, page_size)
    return WaitTimePage(election_id=engine.election.election_id,
                        election_date=engine.election.election_date,
                        wait_standard_minutes=engine.election.wait_standard_minutes,
                        wait_standard_source=engine.election.wait_standard_source,
                        data=window, pagination=meta,
                        summary=build_summary(engine, rows, all_rows))


def equity_report(engine: Engine, rows: list[PrecinctRow]) -> dict[str, Any]:
    """Unequal waits are the real failure mode, so report who is waiting, not just how long."""
    by_jurisdiction: dict[str, list[float]] = defaultdict(list)
    by_size: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        by_jurisdiction[row.jurisdiction].append(row.peak_wait_minutes)
        band = "LARGE" if row.registered_voters >= 2500 else (
            "MEDIUM" if row.registered_voters >= 1200 else "SMALL")
        by_size[band].append(row.peak_wait_minutes)

    def describe(groups: dict[str, list[float]]) -> dict[str, Any]:
        out = {}
        for name, values in sorted(groups.items()):
            if len(values) < settings.equity_group_minimum:
                continue
            ordered = sorted(values)
            out[name] = {"precincts": len(values),
                         "median_wait_minutes": round(statistics.median(ordered), 4),
                         "p90_wait_minutes": round(ordered[min(len(ordered) - 1,
                                                                int(0.9 * len(ordered)))], 4),
                         "share_over_standard": round(
                             sum(1 for v in values
                                 if v > engine.election.wait_standard_minutes) / len(values), 6)}
        return out

    jur = describe(by_jurisdiction)
    size = describe(by_size)
    spread = None
    if len(jur) >= 2:
        medians = [v["median_wait_minutes"] for v in jur.values()]
        spread = round(max(medians) - min(medians), 4)
    return {"by_jurisdiction": jur, "by_precinct_size": size,
            "jurisdiction_median_spread_minutes": spread,
            "note": "A county can hit its average and still fail the voters who wait longest; the "
                    "spread between groups is the number to watch."}


def build_summary(engine: Engine, rows: list[PrecinctRow],
                  all_rows: list[PrecinctRow]) -> dict[str, Any]:
    flag_counts: dict[str, int] = defaultdict(int)
    band_counts = {band: 0 for band in RISK_BANDS}
    station_counts: dict[str, int] = defaultdict(int)
    voters_at_risk = 0.0
    in_line = 0.0
    waiting_minutes = 0.0
    for row in rows:
        for code in row.flags:
            flag_counts[code] += 1
        band_counts[row.risk_band] += 1
        station_counts[row.binding_station] += 1
        voters_at_risk += row.voters_waiting_over_standard
        in_line += row.voters_in_line_at_close
        waiting_minutes += row.total_waiting_voter_minutes
    waits = sorted(r.peak_wait_minutes for r in rows)
    worst = sorted(rows, key=lambda r: -r.peak_wait_minutes)[:10]
    return {
        "precincts": len(rows),
        "precincts_before_filters": len(all_rows),
        "flags": dict(sorted(flag_counts.items())),
        "risk_bands": band_counts,
        "binding_station": dict(sorted(station_counts.items())),
        "precincts_meeting_standard": sum(1 for r in rows if r.meets_standard),
        "precincts_over_standard": sum(1 for r in rows if not r.meets_standard),
        "expected_in_person_voters": sum(r.expected_in_person_voters for r in rows),
        "voters_waiting_over_standard": round(voters_at_risk, 2),
        "voters_in_line_at_close": round(in_line, 2),
        "total_waiting_voter_minutes": round(waiting_minutes, 2),
        "wait_distribution_minutes": {
            "median": round(statistics.median(waits), 4) if waits else None,
            "p75": round(waits[min(len(waits) - 1, int(0.75 * len(waits)))], 4) if waits else None,
            "p90": round(waits[min(len(waits) - 1, int(0.90 * len(waits)))], 4) if waits else None,
            "max": round(waits[-1], 4) if waits else None},
        "worst_precincts": [{"precinct_id": r.precinct_id, "name": r.name,
                             "wait_minutes": r.peak_wait_minutes,
                             "binding_station": r.binding_station} for r in worst],
        "inventory": {"spare_booths": engine.inventory.spare_booths,
                      "spare_accessible_booths": engine.inventory.spare_accessible_booths,
                      "spare_poll_books": engine.inventory.spare_poll_books,
                      "spare_scanners": engine.inventory.spare_scanners,
                      "reserve_workers": len(engine.inventory.reserve_workers)},
        "committed_plan": engine.committed_plan,
        "precincts_with_allocation": len(engine.allocations),
        "equity": equity_report(engine, rows),
        "flag_catalogue": dict(sorted(FLAGS.items())),
    }


# --------------------------------------------------------------------------- #
# Allocation                                                                  #
# --------------------------------------------------------------------------- #
UNIT_KINDS = ("booths", "accessible_booths", "poll_books", "scanners")
STATION_FOR_UNIT = {"booths": "BOOTH", "accessible_booths": "BOOTH", "poll_books": "CHECK_IN",
                    "scanners": "SCANNER"}


@app.post("/api/v1/resources/allocate", response_model=AllocateResponse, tags=["allocation"])
def resources_allocate(req: AllocateRequest,
                       actor: Annotated[str, Depends(require_api_key)]) -> AllocateResponse:
    engine = state.engine
    key = str(req.request_id)
    fingerprint = hashlib.sha256(req.model_dump_json(exclude={"request_id"}).encode()).hexdigest()
    cached = state.idempotency.get(key)
    if cached is not None:
        if state.payloads.get(key) != fingerprint:
            raise api_error(409, "IDEMPOTENCY_KEY_REUSED",
                            "This request_id was used with a different payload.", {"request_id": key})
        return cached.model_copy(update={"idempotent_replay": True})

    if req.jurisdictions:
        unknown = sorted(set(req.jurisdictions) - set(engine.jurisdictions))
        if unknown:
            raise api_error(404, "JURISDICTION_NOT_FOUND", "Unknown jurisdiction.",
                            {"unknown": unknown})
    if req.precinct_ids:
        unknown_precincts = sorted(set(req.precinct_ids) - set(engine.precincts))
        if unknown_precincts:
            raise api_error(404, "PRECINCT_NOT_FOUND", "Unknown precinct.",
                            {"unknown": unknown_precincts})

    with engine.lock:
        if req.mode == "COMMIT" and engine.committed_plan is not None:
            raise api_error(409, "PLAN_ALREADY_COMMITTED",
                            "A resourcing plan is already committed for this election.",
                            {"plan_id": engine.committed_plan["plan_id"],
                             "committed_at": engine.committed_plan["committed_at"]})
        standard = req.wait_standard_minutes or engine.election.wait_standard_minutes
        scope = [p for p in engine.precincts.values()
                 if (not req.jurisdictions or p.jurisdiction in set(req.jurisdictions))
                 and (not req.precinct_ids or p.precinct_id in set(req.precinct_ids))]
        if not scope:
            raise api_error(404, "NO_PRECINCTS_IN_SCOPE", "No precinct matches the request.",
                            {"jurisdictions": req.jurisdictions, "precinct_ids": req.precinct_ids})
        available = {
            "booths": min(engine.inventory.spare_booths,
                          req.max_booths if req.max_booths is not None
                          else engine.inventory.spare_booths),
            "accessible_booths": engine.inventory.spare_accessible_booths,
            "poll_books": min(engine.inventory.spare_poll_books,
                              req.max_poll_books if req.max_poll_books is not None
                              else engine.inventory.spare_poll_books),
            "scanners": min(engine.inventory.spare_scanners,
                            req.max_scanners if req.max_scanners is not None
                            else engine.inventory.spare_scanners),
        }
        worker_cap = req.max_workers if req.max_workers is not None \
            else len(engine.inventory.reserve_workers)
        if sum(available.values()) > settings.max_allocation_units:
            raise api_error(413, "TOO_MANY_UNITS",
                            f"At most {settings.max_allocation_units} units may be allocated in "
                            "one plan.", {"requested": sum(available.values())})

        added: dict[str, dict[str, int]] = {p.precinct_id: {k: 0 for k in UNIT_KINDS}
                                            for p in scope}
        baseline: dict[str, dict[str, Any]] = {}
        current: dict[str, dict[str, Any]] = {}
        for precinct in scope:
            held = dict(engine.allocations.get(precinct.precinct_id, {}))
            held.pop("workers", None)
            result = engine.model_cached(precinct, held)
            baseline[precinct.precinct_id] = result
            current[precinct.precinct_id] = result

        def combined(precinct: Precinct) -> dict[str, int]:
            base = dict(engine.allocations.get(precinct.precinct_id, {}))
            base.pop("workers", None)
            out = {k: int(base.get(k, 0)) + added[precinct.precinct_id][k] for k in UNIT_KINDS}
            return out

        # ---- hard floors first: accessibility, then the statutory minimums ----
        for precinct in scope:
            minimums = engine.statutory(precinct)
            held = combined(precinct)
            accessible = precinct.accessible_booths_allocated + held["accessible_booths"]
            while accessible < minimums["accessible_systems"] and available["accessible_booths"] > 0:
                added[precinct.precinct_id]["accessible_booths"] += 1
                available["accessible_booths"] -= 1
                accessible += 1
            for unit, key_name in (("booths", "booths"), ("poll_books", "poll_books"),
                                   ("scanners", "scanners")):
                have = engine.servers(precinct, combined(precinct))[STATION_FOR_UNIT[unit]]
                if unit == "booths":
                    have = engine.servers(precinct, combined(precinct))["BOOTH"]
                need = minimums[key_name]
                while have < need and available[unit] > 0:
                    added[precinct.precinct_id][unit] += 1
                    available[unit] -= 1
                    have += 1
            current[precinct.precinct_id] = engine.model_cached(precinct, combined(precinct))

        def unit_for(precinct: Precinct) -> str:
            station = current[precinct.precinct_id]["binding"].station
            return next(u for u in ("booths", "poll_books", "scanners")
                        if STATION_FOR_UNIT[u] == station)

        # ---- phase one: buy compliance where it is cheapest ------------------
        # The objective is the number of precincts over the standard, so the first pass
        # funds the precincts that can be rescued for the fewest units, not the ones that
        # would absorb the most.
        candidates: list[tuple[int, float, str, str]] = []
        for precinct in scope:
            state_now = current[precinct.precinct_id]
            if state_now["percentile_wait"] <= standard:
                continue
            unit = unit_for(precinct)
            need = engine.units_to_standard(precinct, combined(precinct), unit, standard)
            if need is None:
                continue
            candidates.append((need, -state_now["waiting_minutes"], precinct.precinct_id, unit))
        for need, _weight, precinct_id, unit in sorted(candidates):
            if available[unit] < need:
                continue
            precinct = engine.precincts[precinct_id]
            added[precinct_id][unit] += need
            available[unit] -= need
            current[precinct_id] = engine.model_cached(precinct, combined(precinct))

        # ---- phase two: spend the rest on waiting-voter-minutes ---------------
        heap: list[tuple[float, int, str, str]] = []
        counter = 0

        def push(precinct: Precinct) -> None:
            nonlocal counter
            before = current[precinct.precinct_id]
            if before["percentile_wait"] <= standard * 0.5 and before["in_line"] <= 0.5:
                return
            for unit in ("booths", "poll_books", "scanners"):
                if available[unit] <= 0 or STATION_FOR_UNIT[unit] != before["binding"].station:
                    continue
                trial = combined(precinct)
                trial[unit] += 1
                gain = before["waiting_minutes"] \
                    - engine.model_cached(precinct, trial)["waiting_minutes"]
                if gain > 1e-6:
                    counter += 1
                    heapq.heappush(heap, (-gain, counter, precinct.precinct_id, unit))

        for precinct in scope:
            push(precinct)
        placed = 0
        while heap and any(available[u] > 0 for u in ("booths", "poll_books", "scanners")):
            negative, _seq, precinct_id, unit = heapq.heappop(heap)
            if available[unit] <= 0:
                continue
            precinct = engine.precincts[precinct_id]
            before = current[precinct_id]
            trial = combined(precinct)
            trial[unit] += 1
            after = engine.model_cached(precinct, trial)
            gain = before["waiting_minutes"] - after["waiting_minutes"]
            if gain <= 1e-6:
                continue
            # Lazy greedy: a stale entry is re-queued at its true value rather than trusted.
            if gain < -negative - 1e-6:
                counter += 1
                heapq.heappush(heap, (-gain, counter, precinct_id, unit))
                continue
            added[precinct_id][unit] += 1
            available[unit] -= 1
            current[precinct_id] = after
            placed += 1
            push(precinct)
            if placed > settings.max_allocation_units:
                break

        # ---- local improvement: move a unit to the station that now binds ----
        for _pass in range(req.improvement_passes):
            moved = False
            for precinct in scope:
                before = current[precinct.precinct_id]
                if before["percentile_wait"] <= standard:
                    continue
                target = unit_for(precinct)
                for donor in ("booths", "poll_books", "scanners"):
                    if donor == target or added[precinct.precinct_id][donor] == 0:
                        continue
                    trial = combined(precinct)
                    trial[donor] -= 1
                    trial[target] += 1
                    after = engine.model_cached(precinct, trial)
                    if after["waiting_minutes"] < before["waiting_minutes"] - 1e-6:
                        added[precinct.precinct_id][donor] -= 1
                        added[precinct.precinct_id][target] += 1
                        current[precinct.precinct_id] = after
                        moved = True
                        break
            if not moved:
                break

        # ---- workers: statutory floors and language cover, from the standby list ----
        reserve = [w for w in engine.inventory.reserve_workers][:worker_cap]
        already = {w for p in engine.precincts.values() for w in p.poll_workers_assigned}
        already |= {w for alloc in engine.allocations.values() for w in alloc.get("workers", [])}
        pool = [w for w in reserve if w not in already]
        worker_added: dict[str, list[str]] = {p.precinct_id: [] for p in scope}
        for precinct in sorted(scope, key=lambda p: -p.registered_voters):
            minimums = engine.statutory(precinct)
            have = list(precinct.poll_workers_assigned) \
                + list(engine.allocations.get(precinct.precinct_id, {}).get("workers", []))
            missing = sorted(set(precinct.languages_required)
                             - {language for worker in have
                                for language in engine.workers[worker].languages})
            for language in missing:
                candidate = next((w for w in pool
                                  if language in engine.workers[w].languages
                                  and engine.workers[w].home_jurisdiction == precinct.jurisdiction),
                                 None)
                if candidate is None:
                    candidate = next((w for w in pool if language in engine.workers[w].languages),
                                     None)
                if candidate is not None:
                    pool.remove(candidate)
                    worker_added[precinct.precinct_id].append(candidate)
                    have.append(candidate)
            while len(have) < minimums["poll_workers"] and pool:
                candidate = next((w for w in pool
                                  if engine.workers[w].home_jurisdiction == precinct.jurisdiction),
                                 pool[0])
                pool.remove(candidate)
                worker_added[precinct.precinct_id].append(candidate)
                have.append(candidate)

        # ---- results ---------------------------------------------------------
        lines: list[AllocationLine] = []
        unresolved: list[UnresolvedPrecinct] = []
        for precinct in scope:
            units = added[precinct.precinct_id]
            workers = worker_added[precinct.precinct_id]
            before = baseline[precinct.precinct_id]
            after = current[precinct.precinct_id]
            if any(units.values()) or workers:
                reasons = []
                if any(units.values()):
                    reasons.append("capacity at the " + before["binding"].station.lower()
                                   + " station")
                if workers:
                    reasons.append("staffing and language cover")
                lines.append(AllocationLine(
                    precinct_id=precinct.precinct_id, name=precinct.name,
                    jurisdiction=precinct.jurisdiction, booths_added=units["booths"],
                    accessible_booths_added=units["accessible_booths"],
                    poll_books_added=units["poll_books"], scanners_added=units["scanners"],
                    workers_added=sorted(workers),
                    binding_station_before=before["binding"].station,
                    binding_station_after=after["binding"].station,
                    wait_before_minutes=before["percentile_wait"],
                    wait_after_minutes=after["percentile_wait"],
                    wait_saved_minutes=round(before["percentile_wait"] - after["percentile_wait"], 4),
                    waiting_voter_minutes_saved=round(before["waiting_minutes"]
                                                      - after["waiting_minutes"], 4),
                    meets_standard_before=before["percentile_wait"] <= standard,
                    meets_standard_after=after["percentile_wait"] <= standard,
                    reason="Allocated for " + " and ".join(reasons) + "."))
            if after["percentile_wait"] > standard:
                station = after["binding"].station
                unit = next(u for u in ("booths", "poll_books", "scanners")
                            if STATION_FOR_UNIT[u] == station)
                constraint = "INVENTORY_EXHAUSTED" if available[unit] <= 0 else "NO_FURTHER_BENEFIT"
                need = engine.units_to_standard(precinct, combined(precinct), unit, standard)
                shortfall = need if need is not None else 48
                unresolved.append(UnresolvedPrecinct(
                    precinct_id=precinct.precinct_id, name=precinct.name,
                    binding_constraint=constraint,
                    detail=f"The {station.lower()} station still binds; at least {shortfall} more "
                           f"{unit.replace('_', ' ')} would bring the wait under {standard:.0f} "
                           "minutes.",
                    wait_minutes=after["percentile_wait"], shortfall_units=shortfall))

        used = {unit: sum(added[p.precinct_id][unit] for p in scope) for unit in UNIT_KINDS}
        used_workers = sum(len(worker_added[p.precinct_id]) for p in scope)
        before_over = sum(1 for p in scope if baseline[p.precinct_id]["percentile_wait"] > standard)
        after_over = sum(1 for p in scope if current[p.precinct_id]["percentile_wait"] > standard)
        before_minutes = sum(baseline[p.precinct_id]["waiting_minutes"] for p in scope)
        after_minutes = sum(current[p.precinct_id]["waiting_minutes"] for p in scope)
        worst_before = max((baseline[p.precinct_id]["percentile_wait"] for p in scope), default=0.0)
        worst_after = max((current[p.precinct_id]["percentile_wait"] for p in scope), default=0.0)
        warnings: list[str] = []
        if after_over:
            warnings.append(f"{after_over} precincts remain over the {standard:.0f} minute standard "
                            "after everything in the warehouse has been placed.")
        if not pool and any(len(worker_added[p.precinct_id]) for p in scope):
            warnings.append("The standby worker list is exhausted.")

        plan_id = "ALLOC-" + uuid.uuid5(uuid.NAMESPACE_URL, key).hex[:10].upper()
        response = AllocateResponse(
            request_id=req.request_id, idempotent_replay=False, mode=req.mode,
            committed=req.mode == "COMMIT", plan_id=plan_id, plan_name=req.plan_name,
            election_id=engine.election.election_id, evaluated_at=utcnow(),
            wait_standard_minutes=standard,
            inventory_available={**{unit: available[unit] + used[unit] for unit in UNIT_KINDS},
                                 "workers": worker_cap},
            inventory_used={**used, "workers": used_workers},
            inventory_remaining={**available, "workers": max(0, worker_cap - used_workers)},
            allocations=sorted(lines, key=lambda line: -line.waiting_voter_minutes_saved),
            unresolved=sorted(unresolved, key=lambda u: -u.wait_minutes),
            metrics={
                "precincts_in_scope": len(scope),
                "precincts_over_standard_before": before_over,
                "precincts_over_standard_after": after_over,
                "precincts_brought_under_standard": before_over - after_over,
                "worst_wait_before_minutes": round(worst_before, 4),
                "worst_wait_after_minutes": round(worst_after, 4),
                "waiting_voter_minutes_before": round(before_minutes, 2),
                "waiting_voter_minutes_after": round(after_minutes, 2),
                "waiting_voter_minutes_saved": round(before_minutes - after_minutes, 2),
                "voters_in_line_at_close_before": round(
                    sum(baseline[p.precinct_id]["in_line"] for p in scope), 2),
                "voters_in_line_at_close_after": round(
                    sum(current[p.precinct_id]["in_line"] for p in scope), 2),
                "precincts_receiving_units": len(lines),
                "objective": "minimise the number of precincts over the standard, then the "
                             "expected waiting-voter-minutes, then the worst wait",
            },
            equity=equity_report(engine, [engine.row(p) for p in scope]),
            warnings=warnings)
        if req.mode == "COMMIT":
            for precinct in scope:
                units = added[precinct.precinct_id]
                workers = worker_added[precinct.precinct_id]
                if not any(units.values()) and not workers:
                    continue
                existing = engine.allocations.setdefault(
                    precinct.precinct_id, {k: 0 for k in UNIT_KINDS} | {"workers": []})
                for unit in UNIT_KINDS:
                    existing[unit] = existing.get(unit, 0) + units[unit]
                existing["workers"] = sorted(set(existing.get("workers", [])) | set(workers))
            engine.committed_plan = {"plan_id": plan_id, "plan_name": req.plan_name,
                                     "committed_at": utcnow().isoformat(), "actor": actor,
                                     "precincts": len(lines), "request_id": key}
            engine.version += 1
            engine._rows.clear()

    state.idempotency.put(key, response)
    state.payloads[key] = fingerprint
    logger.info("allocate %s plan=%s mode=%s scope=%d placed=%d workers=%d over_after=%d actor=%s",
                key, plan_id, req.mode, len(scope), sum(used.values()), used_workers, after_over,
                actor)
    return response


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000)
