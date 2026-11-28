"""
app.py -- Fleet Predictive Maintenance
======================================

FastAPI + Pydantic v2 service that turns telematics, inspections and service
history into component-level failure risk and a capacity-aware maintenance
schedule.

* **Wear trends.** Brake lining and tyre tread are fitted by least squares
  against the odometer and projected to the service limit and to the legal
  out-of-service limit (49 CFR 393.47 and 393.75). Remaining useful life is
  reported in miles and in days at the unit's own utilisation, with a
  probability of reaching the limit inside the horizon.
* **Intervals.** Oil, coolant, transmission fluid, PM-A, DPF ash cleaning and
  battery age are tracked on miles, engine hours and calendar days
  (whichever comes first). The annual inspection (49 CFR 396.17) is a
  compliance deadline.
* **Condition signals.** Cranking-voltage decline, DPF soot loading, coolant
  over-temperature days, low oil pressure, and decoded J1939 SPN/FMI fault
  codes, including SCR inducement (imminent engine derate).
* **Scheduling.** Due tasks are bundled per unit with opportunistic add-ons.
  Each job is placed on the earliest day that fits depot bay capacity, parts
  availability (with lead times) and the unit's route commitments.
  Out-of-service units are pulled immediately. Every job reports planned cost
  against expected unplanned (breakdown) cost.

Endpoints
---------
GET  /api/v1/fleet/health            Vehicle and component risk ranking.
POST /api/v1/maintenance/schedule    Plan (or commit) maintenance work orders.
GET  /health                         Liveness and readiness.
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
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from starlette.exceptions import HTTPException as StarletteHTTPException

BASE_DIR = Path(__file__).resolve().parent

# =========================================================================== #
# Service infrastructure: settings base, errors, security, dataset IO         #
# =========================================================================== #
DEV_API_KEY = "dev-fleet-key-change-me"
CENT = Decimal("0.01")


class ServiceSettings(BaseSettings):
    """Common runtime settings. Every field can be overridden with ``FLEET_<FIELD_NAME>``."""

    model_config = SettingsConfigDict(env_prefix="FLEET_", env_file=".env", extra="ignore")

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
        logging.getLogger("security").warning("Default development API key is active -- set FLEET_API_KEYS.")


class Settings(ServiceSettings):
    app_name: str = "Fleet Predictive Maintenance"
    dataset_path: Path = BASE_DIR / "fleet_telematics.json"
    default_horizon_days: int = Field(default=30, ge=7, le=90)
    opportunistic_window_days: int = Field(default=45, ge=0, le=180)
    bundle_setup_savings_hours: float = Field(default=0.5, ge=0, le=4)
    max_schedule_window_days: int = Field(default=30, ge=7, le=44)
    component_report_min_probability: float = Field(default=0.05, ge=0, le=1)


settings = Settings()
logger = configure_logging("fleet")
NORMAL = statistics.NormalDist()

VIN_MAP = {**{str(d): d for d in range(10)}, "A": 1, "B": 2, "C": 3, "D": 4, "E": 5, "F": 6, "G": 7, "H": 8, "J": 1,
           "K": 2, "L": 3, "M": 4, "N": 5, "P": 7, "R": 9, "S": 2, "T": 3, "U": 4, "V": 5, "W": 6, "X": 7, "Y": 8, "Z": 9}
VIN_WEIGHTS = [8, 7, 6, 5, 4, 3, 2, 10, 0, 9, 8, 7, 6, 5, 4, 3, 2]
# J1939 SPN -> (component, description); FMI adjusts severity.
SPN_TABLE = {
    100: ("ENGINE_LUBRICATION", "Engine oil pressure"),
    110: ("COOLING_SYSTEM", "Engine coolant temperature"),
    168: ("BATTERY", "Battery potential / power input"),
    3719: ("DPF", "DPF soot load percent"),
    3251: ("DPF", "DPF differential pressure"),
    4364: ("AFTERTREATMENT_SCR", "SCR conversion efficiency"),
    5246: ("AFTERTREATMENT_SCR", "SCR operator inducement severity"),
    639: ("ELECTRICAL_NETWORK", "J1939 network #1"),
}
FMI_TEXT = {0: "data valid but above normal, most severe", 1: "data valid but below normal, most severe",
            3: "voltage above normal", 4: "voltage below normal", 14: "special instructions",
            15: "above normal, least severe", 16: "above normal, moderately severe",
            18: "below normal, moderately severe", 31: "condition exists"}
FMI_PROBABILITY = {0: 0.55, 1: 0.6, 16: 0.4, 18: 0.4, 15: 0.25, 3: 0.3, 4: 0.3, 14: 0.08, 31: 0.3}


# =========================================================================== #
# Models                                                                      #
# =========================================================================== #
class Depot(StrictModel):
    depot_id: str
    name: str
    city: str
    bays: int = Field(ge=1, le=100)
    bay_hours_per_day: float = Field(gt=0, le=24)
    labor_rate_per_hour: Decimal = Field(gt=0)
    closed_weekdays: list[int] = Field(default_factory=list)
    booked_hours: dict[date, float]
    parts_inventory: dict[str, int]
    parts_lead_time_days: dict[str, int]


class CatalogItem(StrictModel):
    component: str
    name: str
    labor_hours: float = Field(ge=0)
    part_sku: str
    parts_cost: Decimal = Field(ge=0)
    safety_critical: bool
    road_call_and_tow_cost: Decimal = Field(ge=0)
    unplanned_downtime_days: float = Field(ge=0)


class Interval(StrictModel):
    miles: float | None = Field(default=None, gt=0)
    engine_hours: float | None = Field(default=None, gt=0)
    days: int | None = Field(default=None, gt=0)


class LimitPair(StrictModel):
    service: float
    legal: float


class MaintenancePolicy(StrictModel):
    intervals: dict[str, dict[str, Interval]]
    annual_inspection_days: int = Field(ge=30)
    brake_limits_mm: dict[str, LimitPair]
    tread_limits_32nds: dict[str, LimitPair]
    battery_crank_voltage_min: float
    dpf_soot_service_pct: float
    coolant_overheat_c: float
    oil_pressure_low_kpa: float
    downtime_cost_per_day: dict[str, Decimal]
    class_cost_factor: dict[str, float]


class Telemetry(StrictModel):
    date: date
    miles: float = Field(ge=0)
    engine_hours: float = Field(ge=0)
    idle_pct: float = Field(ge=0, le=100)
    max_coolant_c: float | None = None
    min_oil_pressure_kpa: float | None = None
    crank_voltage_min: float | None = None
    dpf_soot_pct: float | None = None
    harsh_brake_events: int = Field(ge=0)


class BrakeInspection(StrictModel):
    date: date
    odometer_mi: int = Field(ge=0)
    min_lining_mm: float = Field(ge=0, le=40)


class TireInspection(StrictModel):
    date: date
    odometer_mi: int = Field(ge=0)
    steer_min_32nds: int = Field(ge=0, le=32)
    other_min_32nds: int = Field(ge=0, le=32)


class ServiceRecord(StrictModel):
    date: date
    odometer_mi: int = Field(ge=0)
    engine_hours: float = Field(ge=0)


class Fault(StrictModel):
    spn: int = Field(ge=0, le=524287)
    fmi: int = Field(ge=0, le=31)
    occurrences: int = Field(ge=1)
    first_seen: date
    last_seen: date


class Vehicle(StrictModel):
    vehicle_id: str = Field(pattern=r"^UNIT-\d{4,6}$")
    vin: str = Field(pattern=r"^[A-HJ-NPR-Z0-9]{17}$")
    vehicle_class: Literal["TRACTOR_CLASS8", "BOX_TRUCK_CLASS6", "CARGO_VAN", "REFUSE_TRUCK", "TRANSIT_BUS"]
    make_model: str
    model_year: int = Field(ge=1990, le=2100)
    depot_id: str
    fuel: Literal["DIESEL", "GASOLINE", "CNG", "ELECTRIC", "HYBRID"]
    brake_type: Literal["DRUM", "DISC"]
    odometer_mi: int = Field(ge=0)
    engine_hours: float = Field(ge=0)
    status: Literal["ACTIVE", "IN_SHOP", "RETIRED"]
    daily_telemetry: list[Telemetry] = Field(min_length=7)
    brake_inspections: list[BrakeInspection]
    tire_inspections: list[TireInspection]
    last_service: dict[str, ServiceRecord]
    active_faults: list[Fault]
    unavailable_dates: list[date]
    synthetic_condition: str | None = None

    @field_validator("vin")
    @classmethod
    def _vin_check(cls, value: str) -> str:
        total = sum(VIN_MAP[c] * w for c, w in zip(value, VIN_WEIGHTS)) % 11
        if value[8] != ("X" if total == 10 else str(total)):
            raise ValueError("VIN check digit (position 9) is invalid")
        return value


class Method(str, Enum):
    WEAR_TREND = "WEAR_TREND"
    INTERVAL = "INTERVAL"
    CONDITION = "CONDITION"
    FAULT_CODE = "FAULT_CODE"
    COMPLIANCE = "COMPLIANCE"


class ComponentAssessment(BaseModel):
    component: str
    method: Method
    metric: str
    current_value: float | None
    service_limit: float | None
    legal_limit: float | None
    rul_miles: int | None
    rul_days: int | None
    failure_probability: float
    out_of_service: bool
    safety_critical: bool
    expected_unplanned_cost: Decimal
    evidence: list[str]


class DecodedFault(BaseModel):
    spn: int
    fmi: int
    component: str
    description: str
    occurrences: int
    last_seen: date


VehicleStatus = Literal["OUT_OF_SERVICE", "CRITICAL", "WARNING", "WATCH", "HEALTHY"]


class VehicleHealth(BaseModel):
    vehicle_id: str
    vin: str
    vehicle_class: str
    make_model: str
    depot_id: str
    odometer_mi: int
    avg_miles_per_day: float
    health_score: int
    status: VehicleStatus
    failure_probability_horizon: float
    expected_unplanned_cost: Decimal
    out_of_service_reasons: list[str]
    components: list[ComponentAssessment]
    active_faults: list[DecodedFault]
    open_work_orders: list[str]


class HealthPage(BaseModel):
    as_of: date
    horizon_days: int
    data: list[VehicleHealth]
    pagination: PageMeta
    summary: dict[str, Any]


class ScheduleRequest(StrictModel):
    request_id: uuid.UUID
    vehicle_ids: list[str] | None = Field(default=None, max_length=500)
    depot_id: str | None = None
    horizon_days: int = Field(default=30, ge=7, le=90)
    min_probability: float = Field(default=0.3, ge=0, le=1)
    include_opportunistic: bool = True
    mode: Literal["PLAN", "COMMIT"] = "PLAN"

    @model_validator(mode="after")
    def _scope(self) -> "ScheduleRequest":
        if not self.vehicle_ids and not self.depot_id:
            raise ValueError("provide vehicle_ids or depot_id")
        return self


class TaskPlan(BaseModel):
    component: str
    reason: Literal["OUT_OF_SERVICE", "COMPLIANCE", "RISK", "DUE_IN_HORIZON", "OPPORTUNISTIC"]
    failure_probability: float
    rul_days: int | None
    labor_hours: float
    part_sku: str
    parts_cost: Decimal
    part_in_stock: bool
    part_available_on: date
    unplanned_cost: Decimal


class WorkOrderPlan(BaseModel):
    work_order_id: str | None
    vehicle_id: str
    depot_id: str
    status: Literal["PULL_FROM_SERVICE", "SCHEDULED", "UNSCHEDULED_CAPACITY", "NOTHING_DUE"]
    scheduled_start: date | None
    scheduled_end: date | None
    tasks: list[TaskPlan]
    labor_hours: float
    planned_cost: Decimal
    expected_unplanned_cost_avoided: Decimal
    risk_before_service: float
    warnings: list[str]


class ScheduleResponse(BaseModel):
    request_id: uuid.UUID
    idempotent_replay: bool
    mode: str
    committed: bool
    as_of: date
    work_orders: list[WorkOrderPlan]
    totals: dict[str, Any]


# =========================================================================== #
# Analytics                                                                   #
# =========================================================================== #
def linear_fit(xs: list[float], ys: list[float]) -> tuple[float, float, float]:
    """Least squares y = a + b x; returns (a, b, residual std)."""
    n = len(xs)
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return my, 0.0, 0.0
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    a = my - b * mx
    res = [y - (a + b * x) for x, y in zip(xs, ys)]
    sd = math.sqrt(sum(r * r for r in res) / (n - 2)) if n > 2 else 0.0
    return a, b, sd


def logistic(x: float) -> float:
    return 1 / (1 + math.exp(-x))


def clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


class Fleet:
    def __init__(self, depots: list[Depot], catalog: list[CatalogItem], policy: MaintenancePolicy,
                 vehicles: list[Vehicle], as_of: date) -> None:
        self.depots = {d.depot_id: d for d in depots}
        self.catalog = {c.component: c for c in catalog}
        self.policy = policy
        self.vehicles: dict[str, Vehicle] = {}
        self.as_of = as_of
        self.lock = threading.RLock()
        self.open_work_orders: dict[str, dict[str, str]] = defaultdict(dict)  # vehicle -> component -> WO id
        self.work_orders: dict[str, WorkOrderPlan] = {}
        for v in vehicles:
            if v.vehicle_id in self.vehicles:
                raise ValueError(f"duplicate vehicle {v.vehicle_id}")
            if v.depot_id not in self.depots:
                raise ValueError(f"{v.vehicle_id}: unknown depot {v.depot_id}")
            self.vehicles[v.vehicle_id] = v

    # ---- cost helpers --------------------------------------------------- #
    def factor(self, v: Vehicle) -> Decimal:
        return Decimal(str(self.policy.class_cost_factor.get(v.vehicle_class, 1.0)))

    def unplanned_cost(self, v: Vehicle, component: str) -> Decimal:
        item = self.catalog.get(component)
        if item is None:
            return Decimal("0.00")
        downtime = self.policy.downtime_cost_per_day.get(v.vehicle_class, Decimal("500"))
        repair = self.planned_cost(v, component) * Decimal("1.6")  # emergency premium on labour and parts
        return money(item.road_call_and_tow_cost * self.factor(v) + downtime * Decimal(str(item.unplanned_downtime_days))
                     + repair)

    def planned_cost(self, v: Vehicle, component: str) -> Decimal:
        item = self.catalog[component]
        rate = self.depots[v.depot_id].labor_rate_per_hour
        return money((Decimal(str(item.labor_hours)) * rate + item.parts_cost) * self.factor(v))

    # ---- assessment ----------------------------------------------------- #
    def assess(self, v: Vehicle, horizon: int, today: date) -> VehicleHealth:
        tel = v.daily_telemetry
        mpd = max(statistics.fmean(t.miles for t in tel), 1.0)
        hpd = max(statistics.fmean(t.engine_hours for t in tel), 0.05)
        horizon_miles = mpd * horizon
        comps: list[ComponentAssessment] = []
        oos: list[str] = []
        p = self.policy

        def add(component: str, method: Method, metric: str, prob: float, evidence: list[str], current: float | None = None,
                service: float | None = None, legal: float | None = None, rul_mi: float | None = None,
                rul_d: float | None = None, is_oos: bool = False) -> None:
            prob = clamp01(prob)
            item = self.catalog.get(component)
            existing = next((c for c in comps if c.component == component), None)
            if existing is not None:
                # Two signals for one component (for example battery age and cranking voltage): combine them.
                combined = 1 - (1 - existing.failure_probability) * (1 - prob)
                lead = existing if existing.failure_probability >= prob else None
                ruls = [r for r in (existing.rul_days, None if rul_d is None else int(math.floor(rul_d))) if r is not None]
                update: dict[str, Any] = {
                    "failure_probability": round(combined, 4), "evidence": existing.evidence + evidence,
                    "out_of_service": existing.out_of_service or is_oos, "rul_days": min(ruls) if ruls else None,
                    "expected_unplanned_cost": money(self.unplanned_cost(v, component) * Decimal(str(round(combined, 4))))}
                if lead is None:
                    update.update({"method": method, "metric": metric,
                                   "current_value": None if current is None else round(current, 2),
                                   "service_limit": service, "legal_limit": legal})
                comps[comps.index(existing)] = existing.model_copy(update=update)
                return
            comps.append(ComponentAssessment(
                component=component, method=method, metric=metric, current_value=None if current is None else round(current, 2),
                service_limit=service, legal_limit=legal,
                rul_miles=None if rul_mi is None else int(max(rul_mi, -999999)),
                rul_days=None if rul_d is None else int(math.floor(rul_d)), failure_probability=round(prob, 4),
                out_of_service=is_oos, safety_critical=bool(item and item.safety_critical),
                expected_unplanned_cost=money(self.unplanned_cost(v, component) * Decimal(str(round(prob, 4)))),
                evidence=evidence))

        # Brakes: wear trend since the last reline (a rise in lining marks a reline).
        limits = p.brake_limits_mm[v.brake_type]
        insp = sorted(v.brake_inspections, key=lambda i: i.odometer_mi)
        seg = insp[:]
        for k in range(1, len(insp)):
            if insp[k].min_lining_mm > insp[k - 1].min_lining_mm + 1.5:
                seg = insp[k:]
        if seg:
            self._wear(add, oos, "BRAKES", "min_lining_mm", [(i.odometer_mi, i.min_lining_mm) for i in seg],
                       v.odometer_mi, limits.service, limits.legal, mpd, horizon_miles,
                       default_rate=-{"DRUM": 0.35, "DISC": 2.0}[v.brake_type] / 10000, unit="mm")
        tins = sorted(v.tire_inspections, key=lambda i: i.odometer_mi)
        seg_t = tins[:]
        for k in range(1, len(tins)):
            if tins[k].steer_min_32nds > tins[k - 1].steer_min_32nds + 2:
                seg_t = tins[k:]
        if seg_t:
            steer = p.tread_limits_32nds["steer"]
            other = p.tread_limits_32nds["other"]
            a = self._wear(None, oos, "TIRES", "steer_min_32nds", [(i.odometer_mi, i.steer_min_32nds) for i in seg_t],
                           v.odometer_mi, steer.service, steer.legal, mpd, horizon_miles, default_rate=-1.0 / 10000,
                           unit="/32 in (steer)")
            b = self._wear(None, oos, "TIRES", "other_min_32nds", [(i.odometer_mi, i.other_min_32nds) for i in seg_t],
                           v.odometer_mi, other.service, other.legal, mpd, horizon_miles, default_rate=-0.8 / 10000,
                           unit="/32 in (drive/trailer)")
            worst = max((a, b), key=lambda r: (r["oos"], r["prob"]))
            add("TIRES", Method.WEAR_TREND, worst["metric"], worst["prob"], a["evidence"] + b["evidence"], worst["current"],
                worst["service"], worst["legal"], worst["rul_mi"], worst["rul_d"], worst["oos"])
            if worst["oos"]:
                oos.append(f"Tyre tread {worst['current']:.0f}/32 in is below the legal minimum {worst['legal']:.0f}/32 "
                           f"({'steer, 49 CFR 393.75(b)' if worst['metric'].startswith('steer') else 'other, 49 CFR 393.75(c)'}).")

        # Interval-based services.
        for comp, iv in p.intervals.get(v.vehicle_class, {}).items():
            rec = v.last_service.get(comp)
            if rec is None:
                add(comp, Method.INTERVAL, "no service record", 0.5, ["No service record on file; treat as due."])
                continue
            fracs: list[tuple[float, float, str]] = []  # (fraction used now, fraction used at horizon end, label)
            rul_candidates: list[float] = []
            if iv.miles:
                used = v.odometer_mi - rec.odometer_mi
                fracs.append((used / iv.miles, (used + horizon_miles) / iv.miles, f"{used:,.0f} of {iv.miles:,.0f} mi"))
                rul_candidates.append((iv.miles - used) / mpd)
            if iv.engine_hours:
                used_h = v.engine_hours - rec.engine_hours
                fracs.append((used_h / iv.engine_hours, (used_h + hpd * horizon) / iv.engine_hours,
                              f"{used_h:,.0f} of {iv.engine_hours:,.0f} engine h"))
                rul_candidates.append((iv.engine_hours - used_h) / hpd)
            if iv.days:
                used_d = (today - rec.date).days
                fracs.append((used_d / iv.days, (used_d + horizon) / iv.days, f"{used_d} of {iv.days} days"))
                rul_candidates.append(iv.days - used_d)
            if not fracs:
                continue
            now_frac, end_frac, label = max(fracs, key=lambda f: f[1])
            # Running past an interval raises failure risk gradually; it is not an immediate failure.
            prob = 0.5 * logistic(8 * (end_frac - 1.4)) if comp != "PM_A" else 0.15 * logistic(6 * (end_frac - 1.3))
            if now_frac > 1 and comp != "PM_A":
                prob = max(prob, 0.25)
            rul_d = min(rul_candidates)
            evidence = [f"Interval used: {label} ({now_frac:.0%} now)."]
            if now_frac > 1:
                evidence.append("OVERDUE")
            add(comp, Method.INTERVAL, "interval fraction used", prob, evidence, now_frac, 1.0, None,
                rul_d * mpd, rul_d)

        # Annual inspection (compliance, not wear).
        rec = v.last_service.get("ANNUAL_DOT")
        if rec is not None:
            due = rec.date + timedelta(days=p.annual_inspection_days)
            days_left = (due - today).days
            overdue = days_left < 0
            if overdue:
                oos.append(f"Annual inspection expired on {due} (49 CFR 396.17).")
            add("ANNUAL_DOT", Method.COMPLIANCE, "days until annual inspection expires",
                1.0 if days_left <= horizon else 0.0, [f"Last inspection {rec.date}; expires {due}."], days_left, 0.0,
                0.0, days_left * mpd, days_left, overdue)

        # Battery: cranking-voltage trend.
        volts = [(i, t.crank_voltage_min) for i, t in enumerate(tel) if t.crank_voltage_min is not None]
        if len(volts) >= 7:
            a, b, sd = linear_fit([x for x, _ in volts], [y for _, y in volts])
            current = a + b * (len(tel) - 1)
            vmin = p.battery_crank_voltage_min
            if current <= vmin:
                prob, rul = 0.85, 0.0
            elif b < -0.002:
                rul = (current - vmin) / -b
                prob = 1 - NORMAL.cdf((rul - horizon) / (0.3 * rul + 3))
            else:
                rul, prob = None, 0.01
            add("BATTERY", Method.CONDITION, "min cranking voltage", prob,
                [f"Cranking voltage {current:.2f} V, trend {b * 7:+.2f} V/week, limit {vmin} V."], current, vmin, None,
                None if rul is None else rul * mpd, rul)
        # DPF soot loading.
        soot = [(i, t.dpf_soot_pct) for i, t in enumerate(tel) if t.dpf_soot_pct is not None]
        if len(soot) >= 7:
            recent = statistics.fmean(s for _, s in soot[-5:])
            a, b, sd = linear_fit([x for x, _ in soot[-14:]], [y for _, y in soot[-14:]])
            limit = p.dpf_soot_service_pct
            # Passive regeneration makes soot a saw-tooth; only a high and rising baseline means the filter is loading.
            if recent >= limit:
                prob, rul = 0.75, 0.0
            elif b > 0.4 and recent >= 0.7 * limit:
                rul = (limit - recent) / b
                prob = 1 - NORMAL.cdf((rul - horizon) / (0.3 * rul + 2))
            else:
                rul, prob = None, 0.02
            add("DPF", Method.CONDITION, "DPF soot load %", prob,
                [f"5-day mean soot {recent:.0f} %, 14-day trend {b:+.1f} %/day, service at {limit:.0f} %."], recent, limit,
                None, None if rul is None else rul * mpd, rul)
        # Cooling: over-temperature days in the last 14 days.
        hot = sum(1 for t in tel[-14:] if t.max_coolant_c is not None and t.max_coolant_c >= p.coolant_overheat_c)
        if hot:
            peak = max(t.max_coolant_c or 0 for t in tel[-14:])
            add("COOLING_SYSTEM", Method.CONDITION, "days >= coolant limit (14 d)", 1 - math.exp(-0.22 * hot),
                [f"{hot} day(s) at or above {p.coolant_overheat_c} C in 14 days; peak {peak} C."], hot, 0, None)
        # Oil pressure.
        lows = [t.min_oil_pressure_kpa for t in tel[-14:] if t.min_oil_pressure_kpa is not None]
        if lows:
            low_days = sum(1 for x in lows if x < p.oil_pressure_low_kpa)
            _, b, _ = linear_fit(list(range(len(lows))), lows)
            if low_days or b < -2.5:
                prob = 1 - math.exp(-0.3 * low_days) if low_days else 0.15
                add("ENGINE_LUBRICATION", Method.CONDITION, "min oil pressure kPa", prob,
                    [f"{low_days} day(s) below {p.oil_pressure_low_kpa} kPa; trend {b:+.1f} kPa/day; latest {lows[-1]} kPa."],
                    lows[-1], p.oil_pressure_low_kpa, None)
        # Fault codes: boost or create component assessments.
        decoded = []
        for f in v.active_faults:
            comp, desc = SPN_TABLE.get(f.spn, ("UNKNOWN", f"SPN {f.spn}"))
            decoded.append(DecodedFault(spn=f.spn, fmi=f.fmi, component=comp, description=f"{desc}: "
                                        f"{FMI_TEXT.get(f.fmi, 'FMI ' + str(f.fmi))}", occurrences=f.occurrences,
                                        last_seen=f.last_seen))
            if comp in ("UNKNOWN", "ELECTRICAL_NETWORK"):
                continue
            base = FMI_PROBABILITY.get(f.fmi, 0.2)
            if f.spn == 5246:
                base = 0.85  # inducement: derate to limp speed is imminent or active
            fault_p = clamp01(1 - (1 - base) ** min(1 + f.occurrences / 5, 3))
            existing = next((c for c in comps if c.component == comp), None)
            note = f"Active fault SPN {f.spn} FMI {f.fmi} ({f.occurrences} occurrence(s), last {f.last_seen})."
            if existing is not None:
                combined = 1 - (1 - existing.failure_probability) * (1 - fault_p)
                idx = comps.index(existing)
                comps[idx] = existing.model_copy(update={
                    "failure_probability": round(combined, 4), "evidence": existing.evidence + [note],
                    "expected_unplanned_cost": money(self.unplanned_cost(v, comp) * Decimal(str(round(combined, 4))))})
            else:
                add(comp, Method.FAULT_CODE, "active J1939 fault", fault_p, [note])
        # Roll up.
        risky = [c for c in comps if c.component != "ANNUAL_DOT"]
        p_any = 1 - math.prod(1 - c.failure_probability for c in risky) if risky else 0.0
        expected = money(sum((c.expected_unplanned_cost for c in risky), Decimal("0")))
        max_p = max((c.failure_probability for c in risky), default=0.0)
        dot_soon = any(c.component == "ANNUAL_DOT" and c.rul_days is not None and c.rul_days <= 14 for c in comps)
        if oos:
            status = "OUT_OF_SERVICE"
        elif max_p >= 0.5:
            status = "CRITICAL"
        elif max_p >= 0.2 or dot_soon:
            status = "WARNING"
        elif max_p >= 0.05:
            status = "WATCH"
        else:
            status = "HEALTHY"
        score = int(round(100 * (1 - p_any))) if not oos else 0
        comps.sort(key=lambda c: (not c.out_of_service, -c.failure_probability))
        return VehicleHealth(
            vehicle_id=v.vehicle_id, vin=v.vin, vehicle_class=v.vehicle_class, make_model=v.make_model,
            depot_id=v.depot_id, odometer_mi=v.odometer_mi, avg_miles_per_day=round(mpd, 1), health_score=score,
            status=status, failure_probability_horizon=round(p_any, 4), expected_unplanned_cost=expected,
            out_of_service_reasons=oos, components=comps, active_faults=decoded,
            open_work_orders=sorted(set(self.open_work_orders.get(v.vehicle_id, {}).values())))

    def _wear(self, add: Any, oos: list[str], component: str, metric: str, points: list[tuple[int, float]], odometer: int,
              service: float, legal: float, mpd: float, horizon_miles: float, default_rate: float, unit: str) -> dict[str, Any]:
        xs = [float(x) for x, _ in points]
        ys = [float(y) for _, y in points]
        if len(points) >= 2 and xs[-1] > xs[0]:
            _, slope, sd = linear_fit(xs, ys)
            if slope >= -1e-7:
                slope = default_rate
        else:
            slope, sd = default_rate, 0.0
        current = ys[-1] + slope * (odometer - xs[-1])
        current = min(current, ys[-1])
        rul_mi = (current - service) / -slope
        sigma = max(0.15 * abs(rul_mi), (sd + 0.25) / -slope, 500.0)
        prob = NORMAL.cdf((horizon_miles - rul_mi) / sigma)
        is_oos = ys[-1] < legal or current < legal
        if is_oos:
            prob = 1.0
        evidence = [f"{metric}: last measured {ys[-1]:g} {unit} at {xs[-1]:,.0f} mi; estimated now {current:.1f}; wear "
                    f"{-slope * 10000:.2f} {unit} per 10k mi; service limit {service:g}, legal {legal:g}."]
        result = {"metric": metric, "prob": prob, "evidence": evidence, "current": current, "service": service,
                  "legal": legal, "rul_mi": rul_mi, "rul_d": rul_mi / mpd, "oos": is_oos}
        if add is not None:
            add(component, Method.WEAR_TREND, metric, prob, evidence, current, service, legal, rul_mi, rul_mi / mpd, is_oos)
            if is_oos:
                cite = "49 CFR 393.47"
                oos.append(f"Brake lining {min(current, ys[-1]):.1f} mm is below the legal minimum {legal} mm ({cite}).")
        return result


# =========================================================================== #
# Scheduling                                                                  #
# =========================================================================== #
def depot_capacity(dep: Depot, day: date) -> float:
    if day.weekday() in dep.closed_weekdays:
        return 0.0
    return dep.bays * dep.bay_hours_per_day - dep.booked_hours.get(day, 0.0)


def find_slot(dep: Depot, hours: float, earliest: date, latest: date, blocked: set[date], ignore_blocked: bool) -> list[tuple[date, float]] | None:
    """Earliest run of consecutive open days that fits the job (at most one bay-day of work per calendar day)."""
    day = earliest
    while day <= latest:
        remaining = hours
        plan: list[tuple[date, float]] = []
        cursor = day
        while remaining > 1e-9 and cursor <= latest + timedelta(days=7):
            if cursor.weekday() in dep.closed_weekdays:
                cursor += timedelta(days=1)
                continue
            if not ignore_blocked and cursor in blocked:
                break
            take = min(remaining, dep.bay_hours_per_day)
            if depot_capacity(dep, cursor) < take:
                break
            plan.append((cursor, take))
            remaining -= take
            cursor += timedelta(days=1)
        if remaining <= 1e-9 and plan:
            return plan
        day += timedelta(days=1)
    return None


# =========================================================================== #
# App wiring                                                                  #
# =========================================================================== #
class AppState:
    fleet: Fleet
    idempotency: IdempotencyCache
    started_at: datetime


state = AppState()


@asynccontextmanager
async def lifespan(_: FastAPI):
    raw = load_dataset(settings.dataset_path)
    try:
        policy = MaintenancePolicy.model_validate(raw["maintenance_policy"])
    except (KeyError, ValidationError) as exc:
        raise RuntimeError(f"Invalid maintenance_policy in {settings.dataset_path}: {exc}") from exc
    state.fleet = Fleet(parse_rows(Depot, raw, "depots"), parse_rows(CatalogItem, raw, "component_catalog"), policy,
                        parse_rows(Vehicle, raw, "vehicles"), utcnow().date())
    state.idempotency = IdempotencyCache()
    state.started_at = utcnow()
    logger.info("Loaded %d vehicles across %d depots", len(state.fleet.vehicles), len(state.fleet.depots))
    yield


app = FastAPI(title=settings.app_name, version=settings.app_version, lifespan=lifespan,
              responses={401: {"model": ErrorEnvelope}, 422: {"model": ErrorEnvelope}, 429: {"model": ErrorEnvelope}})
install_infra(app)


@app.get("/health", tags=["ops"])
def health() -> dict[str, Any]:
    f = state.fleet
    return {"status": "ok", "version": settings.app_version, "vehicles": len(f.vehicles), "depots": len(f.depots),
            "open_work_orders": len(f.work_orders), "uptime_seconds": int((utcnow() - state.started_at).total_seconds())}


@app.get("/api/v1/fleet/health", response_model=HealthPage, tags=["fleet"])
def fleet_health(
    _: Annotated[str, Depends(require_api_key)],
    depot_id: Annotated[str | None, Query(max_length=20)] = None,
    vehicle_class: Annotated[list[Literal["TRACTOR_CLASS8", "BOX_TRUCK_CLASS6", "CARGO_VAN", "REFUSE_TRUCK",
                                          "TRANSIT_BUS"]] | None, Query()] = None,
    status: Annotated[list[Literal["OUT_OF_SERVICE", "CRITICAL", "WARNING", "WATCH", "HEALTHY"]] | None, Query()] = None,
    component: Annotated[str | None, Query(max_length=40, description="Only units where this component is at risk")] = None,
    min_probability: Annotated[float | None, Query(ge=0, le=1)] = None,
    horizon_days: Annotated[int | None, Query(ge=7, le=90)] = None,
    include_all_components: Annotated[bool, Query()] = False,
    sort_by: Annotated[Literal["risk", "health_score", "expected_cost", "rul"], Query()] = "risk",
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=200)] = 50,
) -> HealthPage:
    f = state.fleet
    if depot_id and depot_id not in f.depots:
        raise api_error(404, "DEPOT_NOT_FOUND", f"Unknown depot {depot_id}.")
    horizon = horizon_days or settings.default_horizon_days
    today = utcnow().date()
    classes = set(vehicle_class) if vehicle_class else None
    statuses = set(status) if status else None
    comp = component.upper() if component else None
    floor = settings.component_report_min_probability
    rows: list[VehicleHealth] = []
    with f.lock:
        vehicles = list(f.vehicles.values())
        for v in vehicles:
            if depot_id and v.depot_id != depot_id:
                continue
            if classes and v.vehicle_class not in classes:
                continue
            h = f.assess(v, horizon, today)
            if statuses and h.status not in statuses:
                continue
            if comp and not any(c.component == comp and (c.failure_probability >= floor or c.out_of_service)
                                for c in h.components):
                continue
            if min_probability is not None and h.failure_probability_horizon < min_probability:
                continue
            if not include_all_components:
                h = h.model_copy(update={"components": [c for c in h.components if c.out_of_service
                                                        or c.failure_probability >= floor
                                                        or (c.rul_days is not None and c.rul_days <= horizon * 2)]})
            rows.append(h)
    rank = {"OUT_OF_SERVICE": 0, "CRITICAL": 1, "WARNING": 2, "WATCH": 3, "HEALTHY": 4}

    def min_rul(h: VehicleHealth) -> int:
        return min((c.rul_days for c in h.components if c.rul_days is not None), default=10**6)

    keys = {"risk": lambda h: (rank[h.status], -h.failure_probability_horizon),
            "health_score": lambda h: (h.health_score, rank[h.status]),
            "expected_cost": lambda h: (-h.expected_unplanned_cost, rank[h.status]),
            "rul": lambda h: (min_rul(h), rank[h.status])}
    rows.sort(key=keys[sort_by])
    by_component: dict[str, int] = defaultdict(int)
    for h in rows:
        for c in h.components:
            if c.out_of_service or c.failure_probability >= 0.2:
                by_component[c.component] += 1
    window, meta = paginate(rows, page, page_size)
    return HealthPage(as_of=today, horizon_days=horizon, data=window, pagination=meta, summary={
        "vehicles": len(rows),
        "by_status": {s: sum(1 for h in rows if h.status == s) for s in rank},
        "components_at_risk": dict(sorted(by_component.items(), key=lambda kv: -kv[1])),
        "expected_unplanned_cost": str(money(sum((h.expected_unplanned_cost for h in rows), Decimal("0")))),
        "annual_inspections_due_in_horizon": sum(1 for h in rows for c in h.components
                                                 if c.component == "ANNUAL_DOT" and c.failure_probability >= 1.0),
        "mean_health_score": round(statistics.fmean(h.health_score for h in rows), 1) if rows else None,
    })


@app.post("/api/v1/maintenance/schedule", response_model=ScheduleResponse, tags=["maintenance"])
def schedule_maintenance(req: ScheduleRequest, actor: Annotated[str, Depends(require_api_key)]) -> ScheduleResponse:
    cached = state.idempotency.get(str(req.request_id))
    if cached is not None:
        return cached.model_copy(update={"idempotent_replay": True})
    f = state.fleet
    today = utcnow().date()
    commit = req.mode == "COMMIT"
    with f.lock:
        if req.vehicle_ids:
            unknown = [x for x in req.vehicle_ids if x not in f.vehicles]
            if unknown:
                raise api_error(404, "VEHICLE_NOT_FOUND", "Unknown vehicle ids.", {"unknown": unknown[:20]})
            targets = [f.vehicles[x] for x in dict.fromkeys(req.vehicle_ids)]
            if req.depot_id:
                targets = [v for v in targets if v.depot_id == req.depot_id]
        else:
            if req.depot_id not in f.depots:
                raise api_error(404, "DEPOT_NOT_FOUND", f"Unknown depot {req.depot_id}.")
            targets = [v for v in f.vehicles.values() if v.depot_id == req.depot_id and v.status == "ACTIVE"]
        # Work on copies of depot capacity and inventory; write back only on COMMIT.
        depots = {k: d.model_copy(deep=True) for k, d in f.depots.items()}
        candidates = []
        for v in targets:
            h = f.assess(v, req.horizon_days, today)
            open_wo = f.open_work_orders.get(v.vehicle_id, {})
            tasks: list[tuple[ComponentAssessment, str]] = []
            for c in h.components:
                if c.component in open_wo or c.component not in f.catalog:
                    continue
                if c.out_of_service:
                    reason = "OUT_OF_SERVICE"
                elif c.method == Method.COMPLIANCE and c.failure_probability >= 1.0:
                    reason = "COMPLIANCE"
                elif c.failure_probability >= req.min_probability:
                    reason = "RISK"
                elif c.rul_days is not None and c.rul_days <= req.horizon_days and c.method != Method.COMPLIANCE:
                    reason = "DUE_IN_HORIZON"
                else:
                    continue
                tasks.append((c, reason))
            if tasks and req.include_opportunistic:
                chosen = {c.component for c, _ in tasks}
                for c in h.components:
                    if c.component in chosen or c.component in open_wo or c.component not in f.catalog:
                        continue
                    if (c.rul_days is not None and c.rul_days <= settings.opportunistic_window_days) or c.failure_probability >= 0.1:
                        tasks.append((c, "OPPORTUNISTIC"))
            urgent = any(r == "OUT_OF_SERVICE" for _, r in tasks) or any(
                r == "COMPLIANCE" and (c.rul_days or 0) < 0 for c, r in tasks)
            value = sum((c.expected_unplanned_cost for c, _ in tasks), Decimal("0"))
            candidates.append((0 if urgent else 1, -value, v, h, tasks, urgent))
        candidates.sort(key=lambda x: (x[0], x[1], x[2].vehicle_id))
        plans: list[WorkOrderPlan] = []
        for _, _, v, h, tasks, urgent in candidates:
            dep = depots[v.depot_id]
            if not tasks:
                plans.append(WorkOrderPlan(work_order_id=None, vehicle_id=v.vehicle_id, depot_id=v.depot_id,
                                           status="NOTHING_DUE", scheduled_start=None, scheduled_end=None, tasks=[],
                                           labor_hours=0.0, planned_cost=Decimal("0.00"),
                                           expected_unplanned_cost_avoided=Decimal("0.00"), risk_before_service=0.0,
                                           warnings=[]))
                continue
            factor = float(f.factor(v))
            task_plans: list[TaskPlan] = []
            parts_ready = today
            for c, reason in tasks:
                item = f.catalog[c.component]
                in_stock = item.part_sku == "PRT-NONE" or dep.parts_inventory.get(item.part_sku, 0) > 0
                avail = today if in_stock else today + timedelta(days=dep.parts_lead_time_days.get(item.part_sku, 7))
                parts_ready = max(parts_ready, avail)
                task_plans.append(TaskPlan(component=c.component, reason=reason, failure_probability=c.failure_probability,  # type: ignore[arg-type]
                                           rul_days=c.rul_days, labor_hours=round(item.labor_hours * factor, 2),
                                           part_sku=item.part_sku, parts_cost=money(item.parts_cost * Decimal(str(factor))),
                                           part_in_stock=in_stock, part_available_on=avail,
                                           unplanned_cost=f.unplanned_cost(v, c.component)))
            hours = sum(t.labor_hours for t in task_plans) - settings.bundle_setup_savings_hours * (len(task_plans) - 1)
            hours = round(max(hours, max(t.labor_hours for t in task_plans)), 2)
            earliest = today if urgent else max(today + timedelta(days=1), parts_ready)
            latest = today + timedelta(days=min(req.horizon_days, settings.max_schedule_window_days))
            warnings: list[str] = []
            if urgent and parts_ready > today:
                warnings.append(f"Parts for a safety-critical repair arrive {parts_ready}; unit must stay parked until then.")
                earliest = parts_ready
            slot = find_slot(dep, hours, earliest, max(latest, earliest), set(v.unavailable_dates), ignore_blocked=urgent)
            planned = money(sum((t.parts_cost for t in task_plans), Decimal("0")) +
                            dep.labor_rate_per_hour * Decimal(str(hours)))
            avoided = money(sum((Decimal(str(t.failure_probability)) * max(Decimal("0"), t.unplanned_cost -
                                 f.planned_cost(v, t.component)) for t in task_plans), Decimal("0")))
            if slot is None:
                plans.append(WorkOrderPlan(work_order_id=None, vehicle_id=v.vehicle_id, depot_id=v.depot_id,
                                           status="UNSCHEDULED_CAPACITY", scheduled_start=None, scheduled_end=None,
                                           tasks=task_plans, labor_hours=hours, planned_cost=planned,
                                           expected_unplanned_cost_avoided=avoided,
                                           risk_before_service=h.failure_probability_horizon,
                                           warnings=warnings + ["No depot capacity inside the window; consider an "
                                                                "outside vendor or overtime shift."]))
                continue
            start, end = slot[0][0], slot[-1][0]
            wait = (start - today).days
            risk_before = 1 - math.prod(1 - min(1.0, t.failure_probability * min(1.0, wait / req.horizon_days))
                                        for t in task_plans if t.reason != "COMPLIANCE")
            for t in task_plans:
                item = f.catalog[t.component]
                if (item.safety_critical and t.rul_days is not None and t.rul_days < wait
                        and t.reason not in ("COMPLIANCE", "OUT_OF_SERVICE")):
                    warnings.append(f"{t.component} is predicted to reach its service limit in {t.rul_days} day(s), "
                                    f"before the {start} slot; restrict the unit to short local runs or pull it.")
                if t.reason == "COMPLIANCE" and t.rul_days is not None and t.rul_days < wait:
                    warnings.append(f"Annual inspection expires in {t.rul_days} day(s), before the {start} slot.")
            wo_id = f"WO-{uuid.uuid4().hex[:10].upper()}" if commit else None
            plan = WorkOrderPlan(work_order_id=wo_id, vehicle_id=v.vehicle_id, depot_id=v.depot_id,
                                 status="PULL_FROM_SERVICE" if urgent else "SCHEDULED", scheduled_start=start,
                                 scheduled_end=end, tasks=task_plans, labor_hours=hours, planned_cost=planned,
                                 expected_unplanned_cost_avoided=avoided, risk_before_service=round(risk_before, 4),
                                 warnings=warnings)
            for day, take in slot:
                dep.booked_hours[day] = dep.booked_hours.get(day, 0.0) + take
            for t in task_plans:
                if t.part_in_stock and t.part_sku != "PRT-NONE":
                    dep.parts_inventory[t.part_sku] = dep.parts_inventory.get(t.part_sku, 0) - 1
            plans.append(plan)
        if commit:
            for k, d in depots.items():
                f.depots[k] = d
            for plan in plans:
                if plan.work_order_id:
                    f.work_orders[plan.work_order_id] = plan
                    for t in plan.tasks:
                        f.open_work_orders[plan.vehicle_id][t.component] = plan.work_order_id
    scheduled = [p for p in plans if p.status in ("SCHEDULED", "PULL_FROM_SERVICE")]
    response = ScheduleResponse(
        request_id=req.request_id, idempotent_replay=False, mode=req.mode, committed=commit, as_of=today,
        work_orders=plans, totals={
            "vehicles_considered": len(plans),
            "by_status": {s: sum(1 for p in plans if p.status == s) for s in
                          ("PULL_FROM_SERVICE", "SCHEDULED", "UNSCHEDULED_CAPACITY", "NOTHING_DUE")},
            "labor_hours": round(sum(p.labor_hours for p in scheduled), 2),
            "planned_cost": str(money(sum((p.planned_cost for p in scheduled), Decimal("0")))),
            "expected_unplanned_cost_avoided": str(money(sum((p.expected_unplanned_cost_avoided for p in scheduled),
                                                             Decimal("0")))),
            "tasks": sum(len(p.tasks) for p in scheduled),
        })
    state.idempotency.put(str(req.request_id), response)
    logger.info("schedule %s mode=%s vehicles=%d scheduled=%d actor=%s", req.request_id, req.mode, len(plans),
                len(scheduled), actor)
    return response


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000)
