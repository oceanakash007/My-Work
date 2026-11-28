"""
app.py -- Field Service Technician Dispatch & SLA
=================================================

FastAPI + Pydantic v2 dispatch engine for field-service operations (HVAC,
elevators, POS terminals, fibre and standby generators).

* **SLA-aware queue.** Every open ticket carries response and resolution
  deadlines from a customer-tier x priority matrix. The queue ranks tickets by
  dispatch urgency and flags ON_TRACK, AT_RISK and BREACHED.
* **Constraint-based assignment.** For a ticket, every technician is checked
  against hard constraints: on shift (or overtime allowed), required skill
  levels, unexpired certifications, daily job capacity, the customer access
  window, end of shift, and parts availability (van stock, else a warehouse
  pickup detour). Feasible technicians are ranked by a transparent cost:
  travel time, overtime, SLA breach penalty weighted by tier, workload
  balance, overqualification and rating.
* **Assignment.** In ASSIGN mode the job is inserted into the technician's
  route under a lock and the customer gets an ETA window. P1 tickets with no
  feasible technician get an escalation recommendation.

Endpoints
---------
GET  /api/v1/tickets/queue        Open tickets with SLA countdown, ranked by dispatch urgency.
POST /api/v1/dispatch/assign      Recommend or assign the best technician for a ticket.
GET  /health                      Liveness and readiness.
"""

import hashlib
import hmac
import json
import logging
import math
import re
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
DEV_API_KEY = "dev-fsm-key-change-me"
CENT = Decimal("0.01")


class ServiceSettings(BaseSettings):
    """Common runtime settings. Every field can be overridden with ``FSM_<FIELD_NAME>``."""

    model_config = SettingsConfigDict(env_prefix="FSM_", env_file=".env", extra="ignore")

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
        logging.getLogger("security").warning("Default development API key is active -- set FSM_API_KEYS.")


class Settings(ServiceSettings):
    app_name: str = "Field Service Technician Dispatch & SLA"
    dataset_path: Path = BASE_DIR / "field_service_tickets.json"
    avg_speed_kmh: float = Field(default=38.0, gt=5, le=120)
    road_circuity: float = Field(default=1.35, ge=1.0, le=2.5)
    parts_pickup_minutes: int = Field(default=35, ge=0, le=240)
    max_overtime_minutes: int = Field(default=120, ge=0, le=480)
    at_risk_buffer_minutes: int = Field(default=90, ge=0)
    eta_window_half_minutes: int = Field(default=30, ge=5, le=120)
    max_candidates: int = Field(default=5, ge=1, le=20)


settings = Settings()
logger = configure_logging("fsm")
TIER_PENALTY_PER_MIN = {"PLATINUM": Decimal("10"), "GOLD": Decimal("5"), "STANDARD": Decimal("2")}
PRIORITY_WEIGHT = {"P1": 1000, "P2": 500, "P3": 200, "P4": 50}
TIER_WEIGHT = {"PLATINUM": 150, "GOLD": 75, "STANDARD": 0}


# =========================================================================== #
# Models                                                                      #
# =========================================================================== #
class GeoPoint(StrictModel):
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)


class Located(GeoPoint):
    at: datetime


class Certification(StrictModel):
    code: str
    expires_on: date


class Window(StrictModel):
    start: datetime
    end: datetime

    @model_validator(mode="after")
    def _order(self) -> "Window":
        if self.end <= self.start:
            raise ValueError("window end must be after start")
        return self


class PlannedJob(StrictModel):
    ticket_id: str
    start: datetime
    end: datetime
    lat: float
    lon: float


class Technician(StrictModel):
    tech_id: str = Field(pattern=r"^TECH-\d{3}$")
    display_name: str
    home_base: GeoPoint
    last_location: Located
    skills: dict[str, int]
    certifications: list[Certification]
    shift: Window
    van_stock: dict[str, int]
    planned_jobs: list[PlannedJob]
    max_jobs_per_day: int = Field(ge=1, le=20)
    overtime_allowed: bool
    hourly_cost: Decimal = Field(gt=0)
    rating: float = Field(ge=0, le=5)
    status: Literal["ON_SHIFT", "OFF_SHIFT", "ON_BREAK"]

    @field_validator("skills")
    @classmethod
    def _levels(cls, v: dict[str, int]) -> dict[str, int]:
        if any(not 1 <= lvl <= 3 for lvl in v.values()):
            raise ValueError("skill levels must be 1-3")
        return v


class Part(StrictModel):
    part_no: str
    description: str
    unit_cost: Decimal = Field(ge=0)
    warehouse_stock: int = Field(ge=0)


class Customer(StrictModel):
    customer_id: str
    tier: Literal["PLATINUM", "GOLD", "STANDARD"]
    site_name: str
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    contact_phone_hash: str


class AssetRef(StrictModel):
    asset_type: Literal["HVAC", "ELEVATOR", "POS_TERMINAL", "FIBER", "GENERATOR"]
    model: str
    serial: str


class PartNeed(StrictModel):
    part_no: str
    quantity: int = Field(ge=1)


class SLA(StrictModel):
    response_due_at: datetime
    resolution_due_at: datetime


class Ticket(StrictModel):
    ticket_id: str = Field(pattern=r"^TCK-\d{6}$")
    customer: Customer
    asset: AssetRef
    problem_code: str
    priority: Literal["P1", "P2", "P3", "P4"]
    required_skills: dict[str, int]
    required_certifications: list[str]
    estimated_duration_minutes: int = Field(ge=5, le=1440)
    parts_required: list[PartNeed]
    created_at: datetime
    access_window: Window
    sla: SLA
    status: Literal["NEW", "ASSIGNED", "EN_ROUTE", "ON_SITE", "COMPLETED", "CANCELLED"]
    assigned_tech_id: str | None
    planned_start: datetime | None


OPEN_STATUSES = {"NEW", "ASSIGNED", "EN_ROUTE", "ON_SITE"}


class QueueItem(BaseModel):
    ticket_id: str
    priority: str
    customer_tier: str
    site_name: str
    asset_type: str
    problem_code: str
    status: str
    assigned_tech_id: str | None
    planned_start: datetime | None
    response_due_at: datetime
    minutes_to_response_due: int
    sla_state: Literal["ON_TRACK", "AT_RISK", "BREACHED", "MET"]
    dispatch_urgency: int
    required_skills: dict[str, int]
    estimated_duration_minutes: int


class QueuePage(BaseModel):
    evaluated_at: datetime
    data: list[QueueItem]
    pagination: PageMeta
    summary: dict[str, Any]


class AssignRequest(StrictModel):
    dispatch_request_id: uuid.UUID
    ticket_id: str = Field(pattern=r"^TCK-\d{6}$")
    mode: Literal["RECOMMEND", "ASSIGN"] = "RECOMMEND"
    preferred_tech_id: str | None = Field(default=None, pattern=r"^TECH-\d{3}$")
    allow_overtime: bool = False
    reassign: bool = False


class CostBreakdown(BaseModel):
    travel_cost: Decimal
    overtime_cost: Decimal
    sla_penalty: Decimal
    workload_penalty: Decimal
    overqualification_penalty: Decimal
    rating_bonus: Decimal
    total: Decimal


class Candidate(BaseModel):
    tech_id: str
    display_name: str
    feasible: bool
    infeasible_reasons: list[str]
    travel_km: float | None
    travel_minutes: int | None
    available_from: datetime | None
    eta: datetime | None
    finish_at: datetime | None
    parts_pickup_required: bool
    overtime_minutes: int
    sla_meets_response: bool | None
    minutes_late: int
    cost: CostBreakdown | None


class AssignResponse(BaseModel):
    dispatch_request_id: uuid.UUID
    idempotent_replay: bool
    ticket_id: str
    mode: str
    outcome: Literal["RECOMMENDED", "ASSIGNED", "NO_FEASIBLE_TECHNICIAN"]
    chosen: Candidate | None
    candidates: list[Candidate]
    infeasibility_summary: dict[str, int]
    customer_eta_window: dict[str, datetime] | None
    escalation: str | None


# =========================================================================== #
# Domain engine                                                               #
# =========================================================================== #
def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 2 * 6371.0088 * math.asin(min(1.0, math.sqrt(a)))


class DispatchStore:
    def __init__(self, techs: list[Technician], parts: list[Part], tickets: list[Ticket], metadata: dict[str, Any]) -> None:
        self.metadata = metadata
        self.techs = {t.tech_id: t for t in techs}
        self.parts = {p.part_no: p for p in parts}
        self.tickets = {t.ticket_id: t for t in tickets}
        self.lock = threading.RLock()
        for t in tickets:
            if t.assigned_tech_id and t.assigned_tech_id not in self.techs:
                raise ValueError(f"{t.ticket_id}: unknown technician {t.assigned_tech_id}")


def sla_state(ticket: Ticket, now: datetime) -> tuple[str, int]:
    minutes = int((ticket.sla.response_due_at - now).total_seconds() // 60)
    if ticket.status in ("ON_SITE", "COMPLETED"):
        return "MET", minutes
    if minutes < 0:
        return "BREACHED", minutes
    buffer = settings.at_risk_buffer_minutes if ticket.priority != "P1" else max(30, settings.at_risk_buffer_minutes // 2)
    if minutes <= buffer or (ticket.status == "ASSIGNED" and ticket.planned_start and ticket.planned_start > ticket.sla.response_due_at):
        return "AT_RISK", minutes
    return "ON_TRACK", minutes


def urgency(ticket: Ticket, minutes_left: int) -> int:
    return PRIORITY_WEIGHT[ticket.priority] + TIER_WEIGHT[ticket.customer.tier] + max(0, 600 - max(minutes_left, -600))


def evaluate_tech(tech: Technician, ticket: Ticket, store: DispatchStore, now: datetime, allow_overtime: bool) -> Candidate:
    reasons: list[str] = []
    for skill, level in ticket.required_skills.items():
        have = tech.skills.get(skill, 0)
        if have < level:
            reasons.append(f"SKILL_{skill}_LEVEL_{have}_BELOW_{level}")
    certs = {c.code: c.expires_on for c in tech.certifications}
    for code in ticket.required_certifications:
        if code not in certs:
            reasons.append(f"MISSING_CERT_{code}")
        elif certs[code] < now.date():
            reasons.append(f"EXPIRED_CERT_{code}")
    active_jobs = [j for j in tech.planned_jobs if j.end > now]
    if len(tech.planned_jobs) >= tech.max_jobs_per_day:
        reasons.append("DAILY_CAPACITY_REACHED")
    overtime_ok = allow_overtime and tech.overtime_allowed
    if tech.status != "ON_SHIFT" and not (overtime_ok and tech.shift.start - now <= timedelta(minutes=settings.max_overtime_minutes)):
        reasons.append("OFF_SHIFT")
    # Where and when the technician becomes free.
    if active_jobs:
        last = max(active_jobs, key=lambda j: j.end)
        free_at, origin = max(now, last.end), (last.lat, last.lon)
    else:
        free_at, origin = max(now, tech.shift.start), (tech.last_location.lat, tech.last_location.lon)
    missing_parts = [p for p in ticket.parts_required if tech.van_stock.get(p.part_no, 0) < p.quantity]
    pickup = bool(missing_parts)
    for p in missing_parts:
        part = store.parts.get(p.part_no)
        if part is None or part.warehouse_stock < p.quantity:
            reasons.append(f"PART_UNAVAILABLE_{p.part_no}")
    km = haversine_km(origin[0], origin[1], ticket.customer.lat, ticket.customer.lon) * settings.road_circuity
    travel_min = int(math.ceil(km / settings.avg_speed_kmh * 60)) + (settings.parts_pickup_minutes if pickup else 0)
    eta = max(free_at + timedelta(minutes=travel_min), ticket.access_window.start)
    finish = eta + timedelta(minutes=ticket.estimated_duration_minutes)
    if finish > ticket.access_window.end:
        reasons.append("OUTSIDE_CUSTOMER_ACCESS_WINDOW")
    shift_limit = tech.shift.end + (timedelta(minutes=settings.max_overtime_minutes) if overtime_ok else timedelta(0))
    if finish > shift_limit:
        reasons.append("EXCEEDS_SHIFT" if not overtime_ok else "EXCEEDS_SHIFT_PLUS_OVERTIME")
    overtime = max(0, int((finish - tech.shift.end).total_seconds() // 60))
    late = max(0, int((eta - ticket.sla.response_due_at).total_seconds() // 60))
    feasible = not reasons
    cost = None
    if feasible:
        per_min = tech.hourly_cost / Decimal(60)
        travel_cost = money(per_min * travel_min)
        ot_cost = money(per_min * Decimal("1.5") * overtime)
        sla_pen = money(TIER_PENALTY_PER_MIN[ticket.customer.tier] * late * (3 if ticket.priority == "P1" else 1))
        workload = money(Decimal(8) * len(active_jobs))
        overq = money(Decimal(5) * sum(max(0, tech.skills.get(s, 0) - lvl) for s, lvl in ticket.required_skills.items()))
        bonus = money(Decimal(str(round((tech.rating - 4.0) * 20, 2))))
        cost = CostBreakdown(travel_cost=travel_cost, overtime_cost=ot_cost, sla_penalty=sla_pen, workload_penalty=workload,
                             overqualification_penalty=overq, rating_bonus=bonus,
                             total=money(travel_cost + ot_cost + sla_pen + workload + overq - bonus))
    return Candidate(tech_id=tech.tech_id, display_name=tech.display_name, feasible=feasible, infeasible_reasons=reasons,
                     travel_km=round(km, 2), travel_minutes=travel_min, available_from=free_at, eta=eta, finish_at=finish,
                     parts_pickup_required=pickup, overtime_minutes=overtime if feasible else 0,
                     sla_meets_response=late == 0, minutes_late=late, cost=cost)


# =========================================================================== #
# App wiring                                                                  #
# =========================================================================== #
class AppState:
    store: DispatchStore
    idempotency: IdempotencyCache
    started_at: datetime


state = AppState()


@asynccontextmanager
async def lifespan(_: FastAPI):
    raw = load_dataset(settings.dataset_path)
    state.store = DispatchStore(parse_rows(Technician, raw, "technicians"), parse_rows(Part, raw, "parts_catalog"),
                                parse_rows(Ticket, raw, "tickets"), raw.get("metadata", {}))
    state.idempotency = IdempotencyCache()
    state.started_at = utcnow()
    logger.info("Loaded %d tickets, %d technicians", len(state.store.tickets), len(state.store.techs))
    yield


app = FastAPI(title=settings.app_name, version=settings.app_version, lifespan=lifespan,
              responses={401: {"model": ErrorEnvelope}, 422: {"model": ErrorEnvelope}, 429: {"model": ErrorEnvelope}})
install_infra(app)


@app.get("/health", tags=["ops"])
def health() -> dict[str, Any]:
    with state.store.lock:
        open_count = sum(1 for t in state.store.tickets.values() if t.status in OPEN_STATUSES)
        on_shift = sum(1 for t in state.store.techs.values() if t.status == "ON_SHIFT")
    return {"status": "ok", "version": settings.app_version, "tickets": len(state.store.tickets),
            "open_tickets": open_count, "technicians_on_shift": on_shift,
            "uptime_seconds": int((utcnow() - state.started_at).total_seconds())}


@app.get("/api/v1/tickets/queue", response_model=QueuePage, tags=["tickets"])
def ticket_queue(
    _: Annotated[str, Depends(require_api_key)],
    priority: Annotated[list[Literal["P1", "P2", "P3", "P4"]] | None, Query()] = None,
    status: Annotated[list[Literal["NEW", "ASSIGNED", "EN_ROUTE", "ON_SITE"]] | None, Query()] = None,
    sla_state_filter: Annotated[list[Literal["ON_TRACK", "AT_RISK", "BREACHED"]] | None, Query(alias="sla_state")] = None,
    asset_type: Annotated[list[str] | None, Query()] = None,
    skill: Annotated[str | None, Query(max_length=40)] = None,
    customer_tier: Annotated[list[Literal["PLATINUM", "GOLD", "STANDARD"]] | None, Query()] = None,
    unassigned_only: Annotated[bool, Query()] = False,
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=200)] = 50,
) -> QueuePage:
    now = utcnow()
    pri = set(priority) if priority else None
    sts = set(status) if status else None
    slas = set(sla_state_filter) if sla_state_filter else None
    assets = {a.upper() for a in asset_type} if asset_type else None
    tiers = set(customer_tier) if customer_tier else None
    rows: list[QueueItem] = []
    with state.store.lock:
        for t in state.store.tickets.values():
            if t.status not in OPEN_STATUSES:
                continue
            if pri and t.priority not in pri:
                continue
            if sts and t.status not in sts:
                continue
            if assets and t.asset.asset_type not in assets:
                continue
            if tiers and t.customer.tier not in tiers:
                continue
            if skill and skill.upper() not in t.required_skills:
                continue
            if unassigned_only and t.assigned_tech_id:
                continue
            st, minutes = sla_state(t, now)
            if slas and st not in slas:
                continue
            rows.append(QueueItem(ticket_id=t.ticket_id, priority=t.priority, customer_tier=t.customer.tier,
                                  site_name=t.customer.site_name, asset_type=t.asset.asset_type, problem_code=t.problem_code,
                                  status=t.status, assigned_tech_id=t.assigned_tech_id, planned_start=t.planned_start,
                                  response_due_at=t.sla.response_due_at, minutes_to_response_due=minutes,
                                  sla_state=st, dispatch_urgency=urgency(t, minutes),  # type: ignore[arg-type]
                                  required_skills=t.required_skills, estimated_duration_minutes=t.estimated_duration_minutes))
    rows.sort(key=lambda r: (-r.dispatch_urgency, r.response_due_at))
    summary = {"by_sla_state": {s: sum(r.sla_state == s for r in rows) for s in ("ON_TRACK", "AT_RISK", "BREACHED")},
               "by_priority": {p: sum(r.priority == p for r in rows) for p in ("P1", "P2", "P3", "P4")},
               "unassigned": sum(1 for r in rows if not r.assigned_tech_id)}
    window, meta = paginate(rows, page, page_size)
    return QueuePage(evaluated_at=now, data=window, pagination=meta, summary=summary)


@app.post("/api/v1/dispatch/assign", response_model=AssignResponse, tags=["dispatch"])
def dispatch_assign(req: AssignRequest, actor: Annotated[str, Depends(require_api_key)]) -> AssignResponse:
    cached = state.idempotency.get(str(req.dispatch_request_id))
    if cached is not None:
        return cached.model_copy(update={"idempotent_replay": True})
    now = utcnow()
    with state.store.lock:
        ticket = state.store.tickets.get(req.ticket_id)
        if ticket is None:
            raise api_error(404, "TICKET_NOT_FOUND", f"Unknown ticket {req.ticket_id}")
        if ticket.status not in ("NEW", "ASSIGNED"):
            raise api_error(409, "TICKET_NOT_DISPATCHABLE", f"Ticket is {ticket.status}.")
        if ticket.status == "ASSIGNED" and not req.reassign and req.mode == "ASSIGN":
            raise api_error(409, "ALREADY_ASSIGNED", f"Ticket already assigned to {ticket.assigned_tech_id}; set "
                                                     "reassign=true to move it.")
        if req.preferred_tech_id and req.preferred_tech_id not in state.store.techs:
            raise api_error(404, "TECHNICIAN_NOT_FOUND", f"Unknown technician {req.preferred_tech_id}")
        evaluated = []
        for tech in state.store.techs.values():
            if ticket.assigned_tech_id == tech.tech_id and req.reassign:
                tech = tech.model_copy(update={"planned_jobs": [j for j in tech.planned_jobs if j.ticket_id != ticket.ticket_id]})
            evaluated.append(evaluate_tech(tech, ticket, state.store, now, req.allow_overtime))
        feasible = sorted((c for c in evaluated if c.feasible), key=lambda c: (c.cost.total, c.eta))  # type: ignore[union-attr]
        summary: dict[str, int] = defaultdict(int)
        for c in evaluated:
            for r in c.infeasible_reasons:
                summary[re.sub(r"_LEVEL_\d+_BELOW_\d+", "_LEVEL_TOO_LOW", r)] += 1
        chosen = None
        if req.preferred_tech_id:
            chosen = next((c for c in feasible if c.tech_id == req.preferred_tech_id), None)
            if chosen is None:
                pref = next(c for c in evaluated if c.tech_id == req.preferred_tech_id)
                raise api_error(409, "PREFERRED_TECH_INFEASIBLE", "Preferred technician cannot take this job.",
                                {"reasons": pref.infeasible_reasons})
        elif feasible:
            chosen = feasible[0]
        escalation = None
        if chosen is None:
            if ticket.priority == "P1":
                escalation = ("No in-house technician can meet this P1. Dispatch an approved subcontractor and notify "
                              "the account manager; consider allow_overtime=true.")
            response = AssignResponse(dispatch_request_id=req.dispatch_request_id, idempotent_replay=False,
                                      ticket_id=ticket.ticket_id, mode=req.mode, outcome="NO_FEASIBLE_TECHNICIAN",
                                      chosen=None, candidates=[], infeasibility_summary=dict(summary),
                                      customer_eta_window=None, escalation=escalation)
            state.idempotency.put(str(req.dispatch_request_id), response)
            return response
        eta_window = {"start": chosen.eta - timedelta(minutes=settings.eta_window_half_minutes),  # type: ignore[operator]
                      "end": chosen.eta + timedelta(minutes=settings.eta_window_half_minutes)}  # type: ignore[operator]
        outcome = "RECOMMENDED"
        if req.mode == "ASSIGN":
            if ticket.assigned_tech_id and ticket.assigned_tech_id != chosen.tech_id:
                old = state.store.techs[ticket.assigned_tech_id]
                state.store.techs[old.tech_id] = old.model_copy(update={
                    "planned_jobs": [j for j in old.planned_jobs if j.ticket_id != ticket.ticket_id]})
            tech = state.store.techs[chosen.tech_id]
            jobs = [j for j in tech.planned_jobs if j.ticket_id != ticket.ticket_id]
            jobs.append(PlannedJob(ticket_id=ticket.ticket_id, start=chosen.eta, end=chosen.finish_at,  # type: ignore[arg-type]
                                   lat=ticket.customer.lat, lon=ticket.customer.lon))
            state.store.techs[tech.tech_id] = tech.model_copy(update={"planned_jobs": sorted(jobs, key=lambda j: j.start)})
            state.store.tickets[ticket.ticket_id] = ticket.model_copy(update={
                "status": "ASSIGNED", "assigned_tech_id": chosen.tech_id, "planned_start": chosen.eta})
            outcome = "ASSIGNED"
        if not chosen.sla_meets_response:
            escalation = f"Best option arrives {chosen.minutes_late} min after the SLA response deadline; notify the customer."
    response = AssignResponse(dispatch_request_id=req.dispatch_request_id, idempotent_replay=False,
                              ticket_id=ticket.ticket_id, mode=req.mode, outcome=outcome,  # type: ignore[arg-type]
                              chosen=chosen, candidates=feasible[: settings.max_candidates],
                              infeasibility_summary=dict(summary), customer_eta_window=eta_window, escalation=escalation)
    state.idempotency.put(str(req.dispatch_request_id), response)
    logger.info("dispatch %s ticket=%s outcome=%s tech=%s actor=%s", req.dispatch_request_id, ticket.ticket_id, outcome,
                chosen.tech_id, actor)
    return response


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000)
