"""
app.py -- SLO Error Budgets & Incident Escalation
===================================================

FastAPI + Pydantic v2 service for a fictional platform organisation running 500
service-level objectives. It reports each budget's position and alert state, and
it runs an escalation against the on-call rota and the error-budget policy.

* **The budget.** For a window of ``valid`` events at objective ``O`` the budget
  is ``(1 - O) x valid`` bad events. Consumed is the bad events, remaining is
  the rest, and the **burn rate** is the observed error ratio over ``1 - O``: a
  burn rate of one spends the budget exactly over the window, and a burn rate of
  fourteen spends it in two days.

* **Multiwindow, multi-burn-rate alerting**, exactly as the *SRE Workbook*
  specifies. Each condition pairs a long window with a short confirmation
  window, and both must be burning:

  | Long window | Confirmation | Burn rate | Severity | Budget at the threshold |
  |---|---|---|---|---|
  | 1 hour | 5 minutes | 14.4x | page | 2 % |
  | 6 hours | 30 minutes | 6x | page | 5 % |
  | 1 day | 2 hours | 3x | ticket | 10 % |
  | 3 days | 6 hours | 1x | ticket | 10 % |

  The budget consumed at a threshold is ``burn rate x long window / period``,
  which reproduces the Workbook's own table. The service reports, for each
  condition, whether it fires, the detection time at the observed burn rate,
  the budget consumed before detection, and the reset time -- and the short
  window is what stops a five-minute spike from paging anyone.

* **Time to exhaustion** is the remaining budget share over the current burn
  rate, in hours.

* **Dependencies.** An SLO cannot be more available than the services it sits
  on. Serial dependencies multiply; redundant ones use the binomial complement
  ``P(at least k of n up)``. An objective above that ceiling is
  ``UNACHIEVABLE_TARGET`` -- a very common and rarely noticed failure.

* **Journeys.** A critical user journey rolls its component SLOs up by request
  share, so the number the business cares about is reported beside the
  components.

* **Escalation.** Severity comes from the burn rate, the tier and the number of
  SLOs affected. Responders are drawn only from engineers **actually on shift**
  who are not already paged, the acknowledgement chain escalates primary to
  secondary to incident commander, deduplication and suppression keep one
  incident from paging five people, and alert fatigue is measured as pages per
  shift and the share that were actionable. A release freeze is a consequence
  of an **exhausted** budget; asking for one over a budget that is not
  exhausted is refused.

Endpoints
---------
GET  /api/v1/slos/budget         Error-budget state, burn rates and alert status per SLO.
POST /api/v1/incidents/escalate  Page, escalate and apply the budget policy (SIMULATE/COMMIT).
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
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from starlette.exceptions import HTTPException as StarletteHTTPException

BASE_DIR = Path(__file__).resolve().parent

# =========================================================================== #
# Service infrastructure: settings base, errors, security, dataset IO         #
# =========================================================================== #
DEV_API_KEY = "dev-slo-key-change-me"
CENT = Decimal("0.01")


class ServiceSettings(BaseSettings):
    """Common runtime settings. Every field can be overridden with ``SLO_<FIELD_NAME>``."""

    model_config = SettingsConfigDict(env_prefix="SLO_", env_file=".env", extra="ignore")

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
        logging.getLogger("security").warning("Default development API key is active -- set SLO_API_KEYS.")


class Settings(ServiceSettings):
    app_name: str = "SLO Error Budgets & Incident Escalation"
    dataset_path: Path = BASE_DIR / "service_slos.json"
    dependency_depth: int = Field(default=4, ge=1, le=12)
    unachievable_margin: float = Field(default=1e-9, ge=0, le=0.01)
    max_affected_slos: int = Field(default=200, ge=1, le=2000)
    max_responders: int = Field(default=12, ge=1, le=60)


settings = Settings()
logger = configure_logging("slo")

ALERT_STATES = ("OK", "TICKET", "PAGE")

FLAGS = {
    "FAST_BURN_PAGE": "A fast-burn condition is firing: this one pages.",
    "SLOW_BURN_TICKET": "A slow-burn condition is firing: this one raises a ticket.",
    "BUDGET_EXHAUSTED": "The error budget for the window is spent.",
    "BUDGET_AT_RISK": "Less of the budget remains than the policy's at-risk threshold.",
    "UNACHIEVABLE_TARGET": "The objective is above what the dependencies can deliver.",
    "NOISY_SLO": "The short window screams while the long window is quiet, or the pages this "
                 "SLO raised were mostly not actionable.",
    "DEPENDENCY_DEGRADED": "A service this SLO depends on is itself burning its budget.",
    "MEASUREMENT_GAP": "The indicator stopped reporting for longer than the tolerance.",
    "MAINTENANCE_EXCLUDED": "Approved maintenance is excluded from the denominator.",
    "RELEASE_FREEZE_REQUIRED": "The budget policy's freeze consequence applies.",
}


# =========================================================================== #
# Dataset models                                                              #
# =========================================================================== #
class AlertCondition(StrictModel):
    condition_id: str
    long_window_hours: float = Field(gt=0, le=2000)
    short_window_hours: float = Field(gt=0, le=2000)
    burn_rate: float = Field(gt=0, le=10_000)
    severity: Literal["PAGE", "TICKET"]
    budget_consumed_at_threshold: float = Field(gt=0, le=1)
    note: str


class BudgetPolicy(StrictModel):
    exhausted_consequences: list[str] = Field(min_length=1)
    at_risk_threshold_pct: float = Field(ge=0, le=100)
    reliability_work_allocation_pct: float = Field(ge=0, le=100)
    silver_bullets_per_quarter: int = Field(ge=0, le=20)
    restoration_grounds: list[str]
    note: str


class PagingPolicy(StrictModel):
    deduplication_window_minutes: int = Field(ge=0, le=1440)
    suppression_on_parent_incident: bool
    max_pages_per_incident: int = Field(ge=1, le=50)
    acknowledgement_escalation_steps: list[str] = Field(min_length=1)
    required_roles_by_severity: dict[str, list[str]]
    alert_fatigue_actionable_floor_pct: float = Field(ge=0, le=100)
    alert_fatigue_min_pages: int = Field(ge=1, le=100)


class Organisation(StrictModel):
    name: str
    standard: str
    window_days: int = Field(gt=0, le=365)
    period_hours: int = Field(gt=0)
    alert_conditions: list[AlertCondition] = Field(min_length=1)
    budget_policy: BudgetPolicy
    paging_policy: PagingPolicy
    measurement_gap_tolerance_minutes: int = Field(ge=0, le=10_000)
    as_of_utc: datetime
    notes: str


class Team(StrictModel):
    team: str
    escalation_policy: str
    acknowledgement_timeout_minutes: int = Field(gt=0, le=240)
    page_budget_per_shift: int = Field(ge=0, le=100)
    follow_the_sun: bool


class Dependency(StrictModel):
    service_id: str
    relationship: Literal["SERIAL", "REDUNDANT"]
    instances: int = Field(ge=1, le=20)
    required_instances: int = Field(ge=1, le=20)
    note: str


class Service(StrictModel):
    service_id: str
    name: str
    team: str
    tier: str
    tier_objective: float = Field(gt=0, lt=1)
    dependencies: list[Dependency]


class Journey(StrictModel):
    journey_id: str
    name: str
    description: str
    slo_ids: list[str]
    request_share: dict[str, float]
    objective: float = Field(gt=0, lt=1)


class Shift(StrictModel):
    start_utc: datetime
    end_utc: datetime


class Engineer(StrictModel):
    engineer_id: str = Field(pattern=r"^ENG-\d{4}$")
    name: str
    team: str
    time_zone: str
    roles: list[str]
    shifts: list[Shift]
    pages_received_in_window: int = Field(ge=0)


class HistoricalAlert(StrictModel):
    alert_id: str
    slo_id: str
    team: str
    fired_at_utc: datetime
    condition: str
    severity: str
    acknowledged_minutes: float = Field(ge=0)
    actionable: bool


class MaintenanceExclusion(StrictModel):
    window_id: str
    start_utc: datetime
    end_utc: datetime
    approved_by: str
    reason: str
    excluded_valid_events: int = Field(ge=0)
    excluded_bad_events: int = Field(ge=0)


class AlertWindow(StrictModel):
    window_hours: float = Field(gt=0, le=2000)
    valid_events: int = Field(gt=0)
    good_events: int = Field(ge=0)


class Slo(StrictModel):
    slo_id: str = Field(pattern=r"^SLO-\d{5}$")
    name: str
    service_id: str
    team: str
    tier: str
    sli_type: Literal["AVAILABILITY", "LATENCY", "QUALITY", "FRESHNESS", "THROUGHPUT"]
    sli_specification: str
    latency_threshold_ms: int | None = Field(default=None, gt=0)
    freshness_bound_seconds: int | None = Field(default=None, gt=0)
    objective: float = Field(gt=0, lt=1)
    window_days: int = Field(gt=0, le=365)
    window_type: str
    valid_events: int = Field(gt=0)
    good_events: int = Field(ge=0)
    alert_windows: list[AlertWindow] = Field(min_length=1)
    maintenance_exclusions: list[MaintenanceExclusion]
    measurement_gap_minutes: int = Field(ge=0)
    journey_index: int | None = Field(default=None, ge=0)
    journey_weight: float = Field(ge=0, le=1)
    synthetic_scenario: str
    synthetic_expected_flags: list[str]


# =========================================================================== #
# Response models                                                             #
# =========================================================================== #
class WindowBurn(BaseModel):
    window_hours: float
    valid_events: int
    bad_events: int
    error_ratio: float
    burn_rate: float


class ConditionState(BaseModel):
    condition_id: str
    severity: str
    burn_rate_threshold: float
    long_window_hours: float
    short_window_hours: float
    long_window_burn_rate: float
    short_window_burn_rate: float
    firing: bool
    long_window_breached: bool
    short_window_confirms: bool
    budget_consumed_at_threshold_pct: float
    detection_time_hours: float | None
    budget_consumed_before_detection_pct: float | None
    reset_time_hours: float
    reason: str


class BudgetView(BaseModel):
    objective: float
    window_days: int
    valid_events: int
    good_events: int
    bad_events: int
    achieved_ratio: float
    budget_events: float
    consumed_events: int
    remaining_events: float
    consumed_pct: float
    remaining_pct: float
    exhausted: bool
    at_risk: bool
    current_burn_rate: float
    hours_to_exhaustion: float | None
    excluded_valid_events: int
    excluded_bad_events: int


class DependencyView(BaseModel):
    service_id: str
    relationship: str
    instances: int
    required_instances: int
    objective: float
    effective_availability: float
    note: str


class AchievabilityView(BaseModel):
    dependency_count: int
    dependencies: list[DependencyView]
    max_achievable: float
    objective: float
    achievable: bool
    shortfall: float
    explanation: str


class FatigueView(BaseModel):
    pages_in_window: int
    actionable_pages: int
    actionable_share_pct: float | None
    pages_per_on_call_shift: float | None
    below_actionable_floor: bool


class SloRow(BaseModel):
    slo_id: str
    name: str
    service_id: str
    service_name: str
    team: str
    tier: str
    sli_type: str
    sli_specification: str
    objective: float
    journey_id: str | None
    journey_name: str | None
    journey_request_share: float | None
    budget: BudgetView
    windows: list[WindowBurn]
    conditions: list[ConditionState]
    alert_state: str
    firing_conditions: list[str]
    achievability: AchievabilityView
    fatigue: FatigueView
    degraded_dependencies: list[str]
    measurement_gap_minutes: int
    policy_consequences: list[str]
    flags: list[str]
    flag_notes: list[str]
    incident_id: str | None


class BudgetPage(BaseModel):
    as_of_utc: datetime
    window_days: int
    standard: str
    data: list[SloRow]
    pagination: PageMeta
    summary: dict[str, Any]


class EscalateRequest(StrictModel):
    request_id: uuid.UUID
    mode: Literal["SIMULATE", "COMMIT"] = "SIMULATE"
    incident_id: str = Field(pattern=r"^INC-[A-Z0-9-]{3,24}$")
    title: str = Field(min_length=3, max_length=160)
    slo_ids: list[str] = Field(min_length=1, max_length=2000)
    declared_by: str = Field(min_length=2, max_length=80)
    severity_override: Literal["SEV1", "SEV2", "SEV3", "SEV4"] | None = None
    apply_release_freeze: bool = False
    parent_incident_id: str | None = Field(default=None, pattern=r"^INC-[A-Z0-9-]{3,24}$")
    acknowledgement_delay_minutes: float | None = Field(default=None, ge=0, le=600)
    note: str | None = Field(default=None, max_length=500)

    @model_validator(mode="after")
    def _coherent(self) -> "EscalateRequest":
        if len(set(self.slo_ids)) != len(self.slo_ids):
            raise ValueError("slo_ids must be distinct")
        if self.parent_incident_id == self.incident_id:
            raise ValueError("an incident cannot be its own parent")
        return self


class PageTarget(BaseModel):
    engineer_id: str
    name: str
    team: str
    time_zone: str
    role: str
    step: int
    shift_start_utc: datetime
    shift_end_utc: datetime
    paged: bool
    reason: str


class SuppressedAlert(BaseModel):
    slo_id: str
    reason: str


class EscalateResponse(BaseModel):
    request_id: uuid.UUID
    idempotent_replay: bool
    mode: str
    committed: bool
    incident_id: str
    title: str
    declared_by: str
    declared_at: datetime
    severity: str
    severity_basis: str
    affected_slos: list[str]
    worst_burn_rate: float
    firing_conditions: dict[str, int]
    budget_impact: dict[str, Any]
    required_roles: list[str]
    roles_filled: dict[str, str | None]
    responders: list[PageTarget]
    escalation_chain: list[str]
    pages_sent: int
    suppressed: list[SuppressedAlert]
    release_freeze_applied: bool
    policy_consequences: list[str]
    fatigue: dict[str, Any]
    warnings: list[str]


# =========================================================================== #
# Engine                                                                      #
# =========================================================================== #
def binomial_at_least(objective: float, instances: int, required: int) -> float:
    """P(at least `required` of `instances` independent replicas are up)."""
    total = 0.0
    for up in range(required, instances + 1):
        total += (math.comb(instances, up) * objective ** up
                  * (1.0 - objective) ** (instances - up))
    return min(1.0, total)


class Engine:
    def __init__(self, raw: dict[str, Any]) -> None:
        self.metadata = raw.get("metadata", {})
        self.organisation = Organisation.model_validate(raw["organisation"])
        self.teams = {t.team: t for t in parse_rows(Team, raw, "teams")}
        self.services = {s.service_id: s for s in parse_rows(Service, raw, "services")}
        self.journeys = {j.journey_id: j for j in parse_rows(Journey, raw, "journeys")}
        self.engineers = {e.engineer_id: e for e in parse_rows(Engineer, raw, "on_call")}
        self.history = parse_rows(HistoricalAlert, raw, "alert_history")
        self.slos = {s.slo_id: s for s in parse_rows(Slo, raw, "slos")}
        self.as_of = self.organisation.as_of_utc
        self.lock = threading.RLock()
        self.incidents: dict[str, dict[str, Any]] = {}
        self.paged: set[str] = set()
        self.version = 0
        self._rows: dict[str, SloRow] = {}
        for slo in self.slos.values():
            if slo.service_id not in self.services:
                raise ValueError(f"{slo.slo_id}: unknown service")
            if slo.team not in self.teams:
                raise ValueError(f"{slo.slo_id}: unknown team")
        self.journey_of = {}
        for journey in self.journeys.values():
            for member in journey.slo_ids:
                self.journey_of[member] = journey
        self.pages_by_slo: dict[str, list[HistoricalAlert]] = defaultdict(list)
        for alert in self.history:
            self.pages_by_slo[alert.slo_id].append(alert)
        self.shifts_by_team: dict[str, int] = defaultdict(int)
        for engineer in self.engineers.values():
            self.shifts_by_team[engineer.team] += len(engineer.shifts)
        # Each service's own worst burn rate, so a dependency can be called degraded.
        self.service_burn: dict[str, float] = {}
        for slo in self.slos.values():
            rate = self.burn_rate(slo.valid_events - slo.good_events, slo.valid_events,
                                  slo.objective)
            self.service_burn[slo.service_id] = max(self.service_burn.get(slo.service_id, 0.0),
                                                     rate)
        self.service_objective: dict[str, float] = {}
        for slo in self.slos.values():
            current = self.service_objective.get(slo.service_id)
            if current is None or slo.objective > current:
                self.service_objective[slo.service_id] = slo.objective

    # ------------------------------------------------------------------ #
    @staticmethod
    def burn_rate(bad: int, valid: int, objective: float) -> float:
        """Observed error ratio over the budget: 1.0 spends the budget exactly over the window."""
        if valid <= 0:
            return 0.0
        budget = 1.0 - objective
        if budget <= 0:
            return 0.0
        return round((bad / valid) / budget, 6)

    def max_achievable(self, service_id: str, depth: int = 0) -> tuple[float, list[DependencyView]]:
        """The ceiling the dependencies put on this service's own availability."""
        service = self.services[service_id]
        views: list[DependencyView] = []
        ceiling = 1.0
        if depth >= settings.dependency_depth:
            return ceiling, views
        for dependency in service.dependencies:
            downstream = self.service_objective.get(dependency.service_id,
                                                    self.services[dependency.service_id]
                                                    .tier_objective)
            deeper, _ = self.max_achievable(dependency.service_id, depth + 1)
            objective = min(downstream, deeper)
            if dependency.relationship == "REDUNDANT" and dependency.instances > 1:
                effective = binomial_at_least(objective, dependency.instances,
                                              dependency.required_instances)
            else:
                effective = objective
            ceiling *= effective
            views.append(DependencyView(
                service_id=dependency.service_id, relationship=dependency.relationship,
                instances=dependency.instances, required_instances=dependency.required_instances,
                objective=round(objective, 9), effective_availability=round(effective, 9),
                note=dependency.note))
        return min(1.0, ceiling), views

    def conditions_for(self, slo: Slo, by_window: dict[float, WindowBurn]) -> list[ConditionState]:
        states: list[ConditionState] = []
        period = float(self.organisation.period_hours)
        for condition in self.organisation.alert_conditions:
            # A five-minute window is a recurring fraction of an hour, which the dataset carries
            # rounded. Both sides are rounded the same way before the lookup, or
            # the confirmation window silently reads as zero and the condition
            # can never fire.
            long_key = round(condition.long_window_hours, 6)
            short_key = round(condition.short_window_hours, 6)
            long_burn = by_window[long_key].burn_rate if long_key in by_window else 0.0
            short_burn = by_window[short_key].burn_rate if short_key in by_window else 0.0
            long_breached = long_burn >= condition.burn_rate
            short_confirms = short_burn >= condition.burn_rate
            firing = long_breached and short_confirms
            # The Workbook's own arithmetic: at the threshold, the long window has eaten
            # burn x window / period of the budget by the time the alert fires.
            consumed_at_threshold = condition.burn_rate * condition.long_window_hours / period
            detection = None
            consumed_before = None
            if long_burn > 0:
                detection = round(condition.long_window_hours * condition.burn_rate / long_burn, 6)
                consumed_before = round(min(1.0, long_burn * detection / period) * 100.0, 6)
            if firing:
                reason = (f"{long_burn:.2f}x over {condition.long_window_hours:g} h, confirmed at "
                          f"{short_burn:.2f}x over {condition.short_window_hours * 60:.0f} min.")
            elif long_breached:
                reason = (f"{long_burn:.2f}x over {condition.long_window_hours:g} h, but the "
                          f"{condition.short_window_hours * 60:.0f} min confirmation window is at "
                          f"{short_burn:.2f}x; the burn has already stopped.")
            elif short_confirms:
                reason = (f"{short_burn:.2f}x over the {condition.short_window_hours * 60:.0f} min "
                          f"window, but only {long_burn:.2f}x over {condition.long_window_hours:g} h; "
                          "too short to be worth waking anyone.")
            else:
                reason = f"{long_burn:.2f}x is below the {condition.burn_rate}x threshold."
            states.append(ConditionState(
                condition_id=condition.condition_id, severity=condition.severity,
                burn_rate_threshold=condition.burn_rate,
                long_window_hours=condition.long_window_hours,
                short_window_hours=condition.short_window_hours,
                long_window_burn_rate=long_burn, short_window_burn_rate=short_burn,
                firing=firing, long_window_breached=long_breached,
                short_window_confirms=short_confirms,
                budget_consumed_at_threshold_pct=round(consumed_at_threshold * 100.0, 6),
                detection_time_hours=detection,
                budget_consumed_before_detection_pct=consumed_before,
                reset_time_hours=condition.short_window_hours, reason=reason))
        return states

    # ------------------------------------------------------------------ #
    def row(self, slo: Slo) -> SloRow:
        with self.lock:
            cached = self._rows.get(slo.slo_id)
            if cached is None:
                cached = self._build_row(slo)
                self._rows[slo.slo_id] = cached
            return cached

    def _build_row(self, slo: Slo) -> SloRow:
        policy = self.organisation.budget_policy
        service = self.services[slo.service_id]
        excluded_valid = sum(x.excluded_valid_events for x in slo.maintenance_exclusions)
        excluded_bad = sum(x.excluded_bad_events for x in slo.maintenance_exclusions)
        # Approved maintenance leaves the denominator, so it cannot spend the budget.
        valid = max(1, slo.valid_events - excluded_valid)
        bad = max(0, (slo.valid_events - slo.good_events) - excluded_bad)
        good = valid - bad
        budget_events = (1.0 - slo.objective) * valid
        remaining = budget_events - bad
        consumed_pct = round(bad / budget_events * 100.0, 6) if budget_events > 0 else 0.0
        remaining_pct = round(100.0 - consumed_pct, 6)
        current_burn = self.burn_rate(bad, valid, slo.objective)
        exhausted = remaining <= 0
        at_risk = (not exhausted) and remaining_pct < policy.at_risk_threshold_pct
        hours_left = None
        if current_burn > 0 and remaining > 0:
            hours_left = round(remaining_pct / 100.0 * self.organisation.period_hours
                               / current_burn, 4)

        windows: list[WindowBurn] = []
        by_window: dict[float, WindowBurn] = {}
        for entry in slo.alert_windows:
            window_bad = entry.valid_events - entry.good_events
            view = WindowBurn(window_hours=entry.window_hours, valid_events=entry.valid_events,
                              bad_events=window_bad,
                              error_ratio=round(window_bad / entry.valid_events, 9),
                              burn_rate=self.burn_rate(window_bad, entry.valid_events,
                                                        slo.objective))
            windows.append(view)
            by_window[round(entry.window_hours, 6)] = view
        conditions = self.conditions_for(slo, by_window)
        firing = [c.condition_id for c in conditions if c.firing]
        if any(c.firing and c.severity == "PAGE" for c in conditions):
            alert_state = "PAGE"
        elif firing:
            alert_state = "TICKET"
        else:
            alert_state = "OK"

        ceiling, dependency_views = self.max_achievable(slo.service_id)
        achievable = slo.objective <= ceiling + settings.unachievable_margin
        achievability = AchievabilityView(
            dependency_count=len(dependency_views), dependencies=dependency_views,
            max_achievable=round(ceiling, 9), objective=slo.objective, achievable=achievable,
            shortfall=round(max(0.0, slo.objective - ceiling), 9),
            explanation="Serial dependencies multiply; a redundant one uses the binomial "
                        "probability that at least the required replicas are up. An objective "
                        "above the product of those cannot be met however well this service "
                        "behaves."
            if dependency_views else "This service has no modelled dependencies, so nothing "
                                     "below it caps the objective.")

        paging = self.organisation.paging_policy
        pages = self.pages_by_slo.get(slo.slo_id, [])
        actionable = sum(1 for p in pages if p.actionable)
        shifts = self.shifts_by_team.get(slo.team, 0)
        fatigue = FatigueView(
            pages_in_window=len(pages), actionable_pages=actionable,
            actionable_share_pct=round(actionable / len(pages) * 100.0, 4) if pages else None,
            pages_per_on_call_shift=round(len(pages) / shifts, 6) if shifts else None,
            below_actionable_floor=len(pages) >= paging.alert_fatigue_min_pages
            and (actionable / len(pages) * 100.0)
            < paging.alert_fatigue_actionable_floor_pct)

        degraded = sorted({d.service_id for d in service.dependencies
                           if self.service_burn.get(d.service_id, 0.0) >= 1.0})

        flags: list[str] = []
        notes: list[str] = []

        def flag(code: str, note: str) -> None:
            if code not in flags:
                flags.append(code)
                notes.append(f"{code}: {note}")

        for condition in conditions:
            if condition.firing and condition.severity == "PAGE":
                flag("FAST_BURN_PAGE", condition.reason)
            elif condition.firing:
                flag("SLOW_BURN_TICKET", condition.reason)
        if exhausted:
            flag("BUDGET_EXHAUSTED",
                 f"{consumed_pct:.0f} per cent of the budget is spent with "
                 f"{self.organisation.window_days} days in the window")
        elif at_risk:
            flag("BUDGET_AT_RISK",
                 f"{remaining_pct:.0f} per cent of the budget remains, below the "
                 f"{policy.at_risk_threshold_pct:.0f} per cent at-risk threshold")
        if not achievable:
            flag("UNACHIEVABLE_TARGET",
                 f"the objective is {slo.objective} but the dependencies cap availability at "
                 f"{ceiling:.6f}")
        # A short window that screams while the long window stays quiet is the
        # noise the confirmation window exists to filter out -- but only when
        # nothing else is firing. If a condition has fired, the burn is real and
        # the short window is reporting it, not inventing it.
        short_only = alert_state == "OK" and any(
            c.short_window_confirms and not c.long_window_breached for c in conditions)
        if short_only or fatigue.below_actionable_floor:
            flag("NOISY_SLO",
                 "the confirmation window is burning while the long window is quiet"
                 if short_only else
                 f"only {fatigue.actionable_share_pct:.0f} per cent of {len(pages)} pages were "
                 "actionable")
        if degraded:
            flag("DEPENDENCY_DEGRADED", "burning downstream: " + ", ".join(degraded))
        if slo.measurement_gap_minutes > self.organisation.measurement_gap_tolerance_minutes:
            flag("MEASUREMENT_GAP",
                 f"the indicator stopped reporting for {slo.measurement_gap_minutes} minutes, "
                 f"above the {self.organisation.measurement_gap_tolerance_minutes} minute "
                 "tolerance")
        if slo.maintenance_exclusions:
            flag("MAINTENANCE_EXCLUDED",
                 f"{excluded_valid} valid and {excluded_bad} bad events in "
                 f"{len(slo.maintenance_exclusions)} approved windows leave the denominator")
        consequences: list[str] = []
        if exhausted:
            consequences = list(policy.exhausted_consequences)
            flag("RELEASE_FREEZE_REQUIRED",
                 "the budget policy applies: " + ", ".join(consequences))

        journey = self.journey_of.get(slo.slo_id)
        incident = next((inc["incident_id"] for inc in self.incidents.values()
                         if slo.slo_id in inc["slo_ids"]), None)
        return SloRow(
            slo_id=slo.slo_id, name=slo.name, service_id=slo.service_id, service_name=service.name,
            team=slo.team, tier=slo.tier, sli_type=slo.sli_type,
            sli_specification=slo.sli_specification, objective=slo.objective,
            journey_id=None if journey is None else journey.journey_id,
            journey_name=None if journey is None else journey.name,
            journey_request_share=None if journey is None
            else journey.request_share.get(slo.slo_id),
            budget=BudgetView(
                objective=slo.objective, window_days=slo.window_days, valid_events=valid,
                good_events=good, bad_events=bad,
                achieved_ratio=round(good / valid, 9), budget_events=round(budget_events, 4),
                consumed_events=bad, remaining_events=round(remaining, 4),
                consumed_pct=consumed_pct, remaining_pct=remaining_pct, exhausted=exhausted,
                at_risk=at_risk, current_burn_rate=current_burn, hours_to_exhaustion=hours_left,
                excluded_valid_events=excluded_valid, excluded_bad_events=excluded_bad),
            windows=windows, conditions=conditions, alert_state=alert_state,
            firing_conditions=firing, achievability=achievability, fatigue=fatigue,
            degraded_dependencies=degraded,
            measurement_gap_minutes=slo.measurement_gap_minutes,
            policy_consequences=consequences, flags=flags, flag_notes=notes,
            incident_id=incident)

    # ------------------------------------------------------------------ #
    def on_shift(self, moment: datetime) -> list[Engineer]:
        out = []
        for engineer in self.engineers.values():
            if any(shift.start_utc <= moment < shift.end_utc for shift in engineer.shifts):
                out.append(engineer)
        return out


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
    logger.info("Loaded %d SLOs over %d services", len(state.engine.slos),
                len(state.engine.services))
    yield


app = FastAPI(title=settings.app_name, version=settings.app_version, lifespan=lifespan,
              responses={401: {"model": ErrorEnvelope}, 422: {"model": ErrorEnvelope},
                         429: {"model": ErrorEnvelope}})
install_infra(app)


@app.get("/health", tags=["ops"])
def health() -> dict[str, Any]:
    engine = state.engine
    return {"status": "ok", "version": settings.app_version, "slos": len(engine.slos),
            "services": len(engine.services), "teams": len(engine.teams),
            "journeys": len(engine.journeys), "engineers": len(engine.engineers),
            "window_days": engine.organisation.window_days,
            "as_of_utc": engine.as_of.isoformat(),
            "incidents_recorded": len(engine.incidents),
            "uptime_seconds": int((utcnow() - state.started_at).total_seconds())}


@app.get("/api/v1/slos/budget", response_model=BudgetPage, tags=["budgets"])
def slos_budget(
    _: Annotated[str, Depends(require_api_key)],
    service_id: Annotated[list[str] | None, Query(max_length=40)] = None,
    team: Annotated[list[str] | None, Query(max_length=24)] = None,
    tier: Annotated[list[str] | None, Query(max_length=8)] = None,
    sli_type: Annotated[list[str] | None, Query(max_length=8)] = None,
    alert_state: Annotated[list[Literal["OK", "TICKET", "PAGE"]] | None, Query()] = None,
    flag: Annotated[list[str] | None, Query(max_length=16)] = None,
    journey_id: Annotated[str | None, Query(max_length=16)] = None,
    min_burn_rate: Annotated[float | None, Query(ge=0)] = None,
    max_remaining_pct: Annotated[float | None, Query(ge=-1000, le=100)] = None,
    achievable: Annotated[bool | None, Query()] = None,
    in_incident: Annotated[bool | None, Query()] = None,
    sort_by: Annotated[Literal["burn_rate", "remaining", "hours_to_exhaustion", "pages",
                               "slo_id"], Query()] = "burn_rate",
    sort_dir: Annotated[Literal["asc", "desc"], Query()] = "desc",
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=200)] = 50,
) -> BudgetPage:
    engine = state.engine
    if service_id:
        unknown = sorted(set(service_id) - set(engine.services))
        if unknown:
            raise api_error(404, "SERVICE_NOT_FOUND", "Unknown service.", {"unknown": unknown})
    if team:
        unknown_team = sorted(set(team) - set(engine.teams))
        if unknown_team:
            raise api_error(404, "TEAM_NOT_FOUND", "Unknown team.",
                            {"unknown": unknown_team, "known": sorted(engine.teams)})
    if flag:
        unknown_flag = sorted(set(flag) - set(FLAGS))
        if unknown_flag:
            raise api_error(404, "FLAG_NOT_FOUND", "Unknown flag.",
                            {"unknown": unknown_flag, "known": sorted(FLAGS)})
    if journey_id and journey_id not in engine.journeys:
        raise api_error(404, "JOURNEY_NOT_FOUND", "Unknown journey.",
                        {"journey_id": journey_id, "known": sorted(engine.journeys)})

    rows = [engine.row(s) for s in engine.slos.values()]
    all_rows = list(rows)
    if service_id:
        rows = [r for r in rows if r.service_id in set(service_id)]
    if team:
        rows = [r for r in rows if r.team in set(team)]
    if tier:
        rows = [r for r in rows if r.tier in set(tier)]
    if sli_type:
        rows = [r for r in rows if r.sli_type in set(sli_type)]
    if alert_state:
        rows = [r for r in rows if r.alert_state in set(alert_state)]
    if flag:
        wanted = set(flag)
        rows = [r for r in rows if wanted & set(r.flags)]
    if journey_id:
        rows = [r for r in rows if r.journey_id == journey_id]
    if min_burn_rate is not None:
        rows = [r for r in rows if r.budget.current_burn_rate >= min_burn_rate]
    if max_remaining_pct is not None:
        rows = [r for r in rows if r.budget.remaining_pct <= max_remaining_pct]
    if achievable is not None:
        rows = [r for r in rows if r.achievability.achievable is achievable]
    if in_incident is not None:
        rows = [r for r in rows if (r.incident_id is not None) is in_incident]

    keys = {
        "burn_rate": lambda r: (r.budget.current_burn_rate,),
        "remaining": lambda r: (r.budget.remaining_pct,),
        "hours_to_exhaustion": lambda r: (r.budget.hours_to_exhaustion
                                          if r.budget.hours_to_exhaustion is not None else 1e12,),
        "pages": lambda r: (float(r.fatigue.pages_in_window),),
        "slo_id": lambda r: (0.0,),
    }
    rows.sort(key=lambda r: r.slo_id)
    if sort_by != "slo_id":
        rows.sort(key=keys[sort_by], reverse=(sort_dir == "desc"))
    elif sort_dir == "desc":
        rows.reverse()
    window, meta = paginate(rows, page, page_size)
    return BudgetPage(as_of_utc=engine.as_of, window_days=engine.organisation.window_days,
                      standard=engine.organisation.standard, data=window, pagination=meta,
                      summary=build_summary(engine, rows, all_rows))


def build_summary(engine: Engine, rows: list[SloRow], all_rows: list[SloRow]) -> dict[str, Any]:
    flag_counts: dict[str, int] = defaultdict(int)
    state_counts = {name: 0 for name in ALERT_STATES}
    by_team: dict[str, int] = defaultdict(int)
    condition_counts: dict[str, int] = defaultdict(int)
    remaining: list[float] = []
    pages = 0
    actionable = 0
    for row in rows:
        for code in row.flags:
            flag_counts[code] += 1
        state_counts[row.alert_state] += 1
        for condition in row.firing_conditions:
            condition_counts[condition] += 1
        if row.alert_state != "OK":
            by_team[row.team] += 1
        remaining.append(row.budget.remaining_pct)
        pages += row.fatigue.pages_in_window
        actionable += row.fatigue.actionable_pages
    remaining.sort()
    by_id = {r.slo_id: r for r in rows}
    journeys = []
    for journey in engine.journeys.values():
        members = [by_id[m] for m in journey.slo_ids if m in by_id]
        if not members:
            continue
        achieved = sum(journey.request_share.get(m.slo_id, 0.0) * m.budget.achieved_ratio
                       for m in members)
        shares = sum(journey.request_share.get(m.slo_id, 0.0) for m in members)
        achieved = achieved / shares if shares > 0 else 0.0
        journeys.append({
            "journey_id": journey.journey_id, "name": journey.name,
            "objective": journey.objective, "slo_count": len(members),
            "composite_achieved": round(achieved, 9),
            "meets_objective": achieved >= journey.objective,
            "worst_component": min(members,
                                   key=lambda m: m.budget.achieved_ratio).slo_id,
            "components_alerting": sum(1 for m in members if m.alert_state != "OK")})
    shifts = sum(len(e.shifts) for e in engine.engineers.values())
    return {
        "slos": len(rows),
        "slos_before_filters": len(all_rows),
        "flags": dict(sorted(flag_counts.items())),
        "alert_states": state_counts,
        "firing_conditions": dict(sorted(condition_counts.items())),
        "pages_that_would_fire_now": state_counts["PAGE"],
        "tickets_that_would_open_now": state_counts["TICKET"],
        "budgets_exhausted": sum(1 for r in rows if r.budget.exhausted),
        "budgets_at_risk": sum(1 for r in rows if r.budget.at_risk),
        "unachievable_targets": sum(1 for r in rows if not r.achievability.achievable),
        "release_freezes_required": sum(1 for r in rows
                                        if "RELEASE_FREEZE_REQUIRED" in r.flags),
        "budget_remaining_distribution_pct": {
            "p10": round(remaining[int(0.10 * (len(remaining) - 1))], 4) if remaining else None,
            "median": round(remaining[len(remaining) // 2], 4) if remaining else None,
            "p90": round(remaining[int(0.90 * (len(remaining) - 1))], 4) if remaining else None,
            "min": round(remaining[0], 4) if remaining else None},
        "alerting_by_team": dict(sorted(by_team.items())),
        "alert_fatigue": {
            "pages_in_window": pages, "actionable_pages": actionable,
            "actionable_share_pct": round(actionable / pages * 100.0, 4) if pages else None,
            "pages_per_shift": round(pages / shifts, 6) if shifts else None,
            "on_call_shifts": shifts,
            "actionable_floor_pct":
                engine.organisation.paging_policy.alert_fatigue_actionable_floor_pct,
            "noisy_slos": sum(1 for r in rows if "NOISY_SLO" in r.flags)},
        "journeys": journeys,
        "alert_policy": [c.model_dump(mode="json")
                         for c in engine.organisation.alert_conditions],
        "budget_policy": engine.organisation.budget_policy.model_dump(mode="json"),
        "incidents_recorded": len(engine.incidents),
        "flag_catalogue": dict(sorted(FLAGS.items())),
    }


def severity_for(worst_burn: float, tiers: set[str], affected: int) -> tuple[str, str]:
    """Severity from how fast the budget is going, what tier it belongs to and how wide it is."""
    if worst_burn >= 14.4 and ("TIER_1" in tiers or affected >= 5):
        return "SEV1", (f"a burn rate of {worst_burn:.1f}x on a tier-one service, across "
                        f"{affected} objectives")
    if worst_burn >= 14.4 or (worst_burn >= 6.0 and "TIER_1" in tiers):
        return "SEV2", f"a burn rate of {worst_burn:.1f}x across {affected} objectives"
    if worst_burn >= 3.0 or affected >= 5:
        return "SEV3", f"a burn rate of {worst_burn:.1f}x across {affected} objectives"
    return "SEV4", f"a burn rate of {worst_burn:.1f}x; no condition is paging"


@app.post("/api/v1/incidents/escalate", response_model=EscalateResponse, tags=["incidents"])
def incidents_escalate(req: EscalateRequest,
                       actor: Annotated[str, Depends(require_api_key)]) -> EscalateResponse:
    engine = state.engine
    key = str(req.request_id)
    fingerprint = hashlib.sha256(req.model_dump_json(exclude={"request_id"}).encode()).hexdigest()
    cached = state.idempotency.get(key)
    if cached is not None:
        if state.payloads.get(key) != fingerprint:
            raise api_error(409, "IDEMPOTENCY_KEY_REUSED",
                            "This request_id was used with a different payload.", {"request_id": key})
        return cached.model_copy(update={"idempotent_replay": True})

    unknown = sorted(set(req.slo_ids) - set(engine.slos))
    if unknown:
        raise api_error(404, "SLO_NOT_FOUND", "Unknown slo_id.", {"unknown": unknown})
    if len(req.slo_ids) > settings.max_affected_slos:
        raise api_error(413, "TOO_MANY_SLOS",
                        f"At most {settings.max_affected_slos} objectives per incident.",
                        {"submitted": len(req.slo_ids)})

    with engine.lock:
        if req.mode == "COMMIT" and req.incident_id in engine.incidents:
            previous = engine.incidents[req.incident_id]
            raise api_error(409, "INCIDENT_ALREADY_ESCALATED",
                            "This incident has already been escalated.",
                            {"incident_id": req.incident_id, "severity": previous["severity"],
                             "declared_at": previous["declared_at"]})
        if req.parent_incident_id and req.parent_incident_id not in engine.incidents:
            raise api_error(404, "PARENT_INCIDENT_NOT_FOUND", "Unknown parent incident.",
                            {"parent_incident_id": req.parent_incident_id})

        rows = [engine.row(engine.slos[s]) for s in req.slo_ids]
        worst = max((r.budget.current_burn_rate for r in rows), default=0.0)
        for row in rows:
            for condition in row.conditions:
                if condition.firing:
                    worst = max(worst, condition.long_window_burn_rate)
        tiers = {r.tier for r in rows}
        severity, basis = severity_for(worst, tiers, len(rows))
        if req.severity_override is not None:
            basis = f"{basis}; overridden to {req.severity_override} by {req.declared_by}"
            severity = req.severity_override
        policy = engine.organisation.paging_policy
        warnings: list[str] = []

        # ---- deduplication and suppression ---------------------------------
        suppressed: list[SuppressedAlert] = []
        active: list[SloRow] = []
        for row in rows:
            if req.parent_incident_id and policy.suppression_on_parent_incident:
                suppressed.append(SuppressedAlert(
                    slo_id=row.slo_id,
                    reason=f"Suppressed under parent incident {req.parent_incident_id}."))
                continue
            if row.incident_id is not None and row.incident_id != req.incident_id:
                suppressed.append(SuppressedAlert(
                    slo_id=row.slo_id,
                    reason=f"Already covered by incident {row.incident_id}."))
                continue
            if row.alert_state == "OK":
                suppressed.append(SuppressedAlert(
                    slo_id=row.slo_id,
                    reason="No condition is firing on this objective; nobody is paged for it."))
                continue
            active.append(row)
        if not active and not req.parent_incident_id:
            warnings.append("No objective in this incident is actually alerting; the escalation "
                            "is informational.")

        # ---- responders: on shift, not already paged, in role ---------------
        moment = engine.as_of
        on_shift = engine.on_shift(moment)
        teams_involved = {r.team for r in rows}
        required = list(policy.required_roles_by_severity.get(severity, []))
        chain = list(policy.acknowledgement_escalation_steps)
        delay = req.acknowledgement_delay_minutes
        responders: list[PageTarget] = []
        roles_filled: dict[str, str | None] = {}
        taken: set[str] = set()
        page_budget = policy.max_pages_per_incident

        def shift_of(engineer: Engineer) -> Shift:
            return next(s for s in engineer.shifts if s.start_utc <= moment < s.end_utc)

        def pick(role: str, prefer_team: bool) -> Engineer | None:
            pool = [e for e in on_shift
                    if role in e.roles and e.engineer_id not in taken
                    and e.engineer_id not in engine.paged
                    and (not prefer_team or e.team in teams_involved)]
            pool.sort(key=lambda e: (e.pages_received_in_window, e.engineer_id))
            return pool[0] if pool else None

        for role in required:
            engineer = pick(role, True) or pick(role, False)
            roles_filled[role] = None if engineer is None else engineer.engineer_id
            if engineer is None:
                warnings.append(f"No engineer on shift can fill the {role.replace('_', ' ').lower()} "
                                f"role that a {severity} requires.")
                continue
            taken.add(engineer.engineer_id)
            shift = shift_of(engineer)
            responders.append(PageTarget(
                engineer_id=engineer.engineer_id, name=engineer.name, team=engineer.team,
                time_zone=engineer.time_zone, role=role, step=0,
                shift_start_utc=shift.start_utc, shift_end_utc=shift.end_utc,
                paged=bool(active) and len(responders) < page_budget,
                reason=f"Required for a {severity} and on shift until "
                       f"{shift.end_utc.isoformat()}."))

        # ---- the acknowledgement chain ---------------------------------------
        timeout = min((engine.teams[t].acknowledgement_timeout_minutes for t in teams_involved),
                      default=10)
        steps_used = 1
        if delay is not None and active:
            steps_used = min(len(chain), int(delay // max(1, timeout)) + 1)
        for step in range(steps_used):
            role = chain[min(step, len(chain) - 1)]
            engineer = pick(role, True) or pick(role, False)
            if engineer is None:
                if step == 0:
                    warnings.append(f"Nobody on shift can take the {role.lower()} page.")
                continue
            taken.add(engineer.engineer_id)
            shift = shift_of(engineer)
            paged = bool(active) and sum(1 for r in responders if r.paged) < page_budget
            responders.append(PageTarget(
                engineer_id=engineer.engineer_id, name=engineer.name, team=engineer.team,
                time_zone=engineer.time_zone, role=role, step=step + 1,
                shift_start_utc=shift.start_utc, shift_end_utc=shift.end_utc, paged=paged,
                reason=f"Escalation step {step + 1} after {step * timeout} minutes without an "
                       "acknowledgement." if step else
                       f"First in the chain; acknowledgement timeout {timeout} minutes."))
        if len(responders) > settings.max_responders:
            responders = responders[:settings.max_responders]
        pages_sent = sum(1 for r in responders if r.paged)
        if pages_sent >= page_budget and len(responders) > page_budget:
            warnings.append(f"The page budget of {page_budget} per incident caps who is woken; "
                            "the rest are notified without a page.")

        # ---- the budget policy ------------------------------------------------
        exhausted = [r for r in rows if r.budget.exhausted]
        consequences: list[str] = []
        freeze = False
        if req.apply_release_freeze:
            if not exhausted:
                raise api_error(422, "BUDGET_NOT_EXHAUSTED",
                                "A release freeze is a consequence of an exhausted error budget; "
                                "none of these objectives has spent its budget.",
                                {"slo_ids": req.slo_ids,
                                 "remaining_pct": {r.slo_id: r.budget.remaining_pct
                                                   for r in rows}})
            freeze = True
            consequences = list(engine.organisation.budget_policy.exhausted_consequences)
        elif exhausted:
            warnings.append(f"{len(exhausted)} of these objectives have spent their budget; the "
                            "policy's freeze has not been applied on this call.")

        total_budget = sum(r.budget.budget_events for r in rows)
        total_consumed = sum(r.budget.consumed_events for r in rows)
        fatigue_pages = sum(r.fatigue.pages_in_window for r in rows)
        fatigue_actionable = sum(r.fatigue.actionable_pages for r in rows)
        response = EscalateResponse(
            request_id=req.request_id, idempotent_replay=False, mode=req.mode,
            committed=req.mode == "COMMIT", incident_id=req.incident_id, title=req.title,
            declared_by=req.declared_by, declared_at=utcnow(), severity=severity,
            severity_basis=basis, affected_slos=[r.slo_id for r in rows],
            worst_burn_rate=round(worst, 6),
            firing_conditions={c: sum(1 for r in rows if c in r.firing_conditions)
                               for c in sorted({c for r in rows for c in r.firing_conditions})},
            budget_impact={"objectives": len(rows), "exhausted": len(exhausted),
                           "at_risk": sum(1 for r in rows if r.budget.at_risk),
                           "budget_events": round(total_budget, 4),
                           "consumed_events": total_consumed,
                           "consumed_pct": round(total_consumed / total_budget * 100.0, 4)
                           if total_budget > 0 else 0.0,
                           "soonest_exhaustion_hours": min(
                               (r.budget.hours_to_exhaustion for r in rows
                                if r.budget.hours_to_exhaustion is not None), default=None)},
            required_roles=required, roles_filled=roles_filled, responders=responders,
            escalation_chain=chain, pages_sent=pages_sent, suppressed=suppressed,
            release_freeze_applied=freeze, policy_consequences=consequences,
            fatigue={"pages_in_window": fatigue_pages, "actionable_pages": fatigue_actionable,
                     "actionable_share_pct": round(fatigue_actionable / fatigue_pages * 100.0, 4)
                     if fatigue_pages else None,
                     "actionable_floor_pct": policy.alert_fatigue_actionable_floor_pct,
                     "noisy_objectives": [r.slo_id for r in rows if "NOISY_SLO" in r.flags]},
            warnings=warnings)
        if req.mode == "COMMIT":
            engine.incidents[req.incident_id] = {
                "incident_id": req.incident_id, "title": req.title, "severity": severity,
                "slo_ids": [r.slo_id for r in rows],
                "responders": [r.engineer_id for r in responders if r.paged],
                "release_freeze": freeze, "declared_by": req.declared_by,
                "declared_at": utcnow().isoformat(), "request_id": key, "actor": actor}
            engine.paged |= {r.engineer_id for r in responders if r.paged}
            engine.version += 1
            engine._rows.clear()

    state.idempotency.put(key, response)
    state.payloads[key] = fingerprint
    logger.info("escalate %s incident=%s mode=%s severity=%s slos=%d pages=%d freeze=%s actor=%s",
                key, req.incident_id, req.mode, severity, len(req.slo_ids), pages_sent, freeze,
                actor)
    return response


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000)
