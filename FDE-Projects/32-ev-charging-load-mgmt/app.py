"""
app.py -- EV Charging Load Management
=====================================

FastAPI + Pydantic v2 smart-charging controller for a workplace car park and
fleet depot that share one utility service.

* **Site capacity.** Import limit = min(transformer kVA x PF,
  sqrt(3) x V x breaker A x 0.8 x PF / 1000) minus a safety margin. The 0.8
  factor is the NEC rule for continuous loads (EV charging is one: the
  breaker must be rated at 125 % of the load). Headroom in each 15-minute
  slot = limit - building base load + solar forecast.
* **Circuit capacity.** Every charger hangs off a named panel or feeder
  whose continuous capacity is sqrt(3) x V x breaker A x 0.8 / 1000. The
  panels are oversubscribed on purpose, which NEC 625.42 allows when an
  energy management system (NEC Article 750) enforces the maximum. Each
  slot therefore has three nested hard limits -- connector, circuit,
  service -- and no allocation may breach any of them.
* **Vehicle model.** Battery acceptance = taper(SOC) x max(DC, AC) rate.
  The power drawn is min(charger limit, vehicle on-board charger or DC
  limit, acceptance), integrated in 3-minute sub-steps; SOC rises by
  kWh x charging efficiency / battery kWh.
* **Smart schedule.** Laxity = time to departure - time needed at full
  power. Sessions are served least-laxity-first, less a priority bonus for
  FLEET and EMPLOYEE. Each session first fills its cheapest slots (solar
  surplus, then TOU price, then the lowest site load) without exceeding the
  billing period's demand peak, then water-fills any remainder into the
  lowest-load slots up to the site limit, so a new peak is raised as little
  as possible. Taper and the 6 A minimum AC pilot current are enforced by
  re-simulating each session and re-allocating clipped energy.
* **Infeasibility.** VEHICLE_LIMITED when full power cannot meet the target
  before departure, CIRCUIT_LIMITED when the charger's panel ran out of
  capacity first, SITE_LIMITED when the service limit did, and
  CHARGER_UNAVAILABLE on a faulted or dead charger (a free compatible
  charger is suggested). Shortfall kWh is reported per session.
* **OCPP output.** OCPP 1.6 SetChargingProfile payloads: TxProfile for a
  running transaction, TxDefaultProfile for a planned arrival, Absolute
  kind, configurable stack level, chargingRateUnit A for AC and W for DC,
  compressed schedule periods.
* **Charger health.** Reported OCPP faults, stale heartbeats, repeated
  zero-energy sessions, and delivered peak power well below what the
  vehicle could accept (derated hardware).
* **Comparison.** Every plan is costed against uncontrolled charging (each
  vehicle at full power from plug-in): peak kW, site-limit violations,
  energy cost and the incremental demand charge.

Endpoints
---------
GET  /api/v1/charging/sessions   Sessions with schedule, risk, history and site and charger summary.
POST /api/v1/charging/schedule   Recompute the smart schedule (PREVIEW, or COMMIT to store the profiles).
GET  /health                     Liveness and readiness.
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
DEV_API_KEY = "dev-evchg-key-change-me"
CENT = Decimal("0.01")


class ServiceSettings(BaseSettings):
    """Common runtime settings. Every field can be overridden with ``EVCHG_<FIELD_NAME>``."""

    model_config = SettingsConfigDict(env_prefix="EVCHG_", env_file=".env", extra="ignore")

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
        logging.getLogger("security").warning("Default development API key is active -- set EVCHG_API_KEYS.")


class Settings(ServiceSettings):
    app_name: str = "EV Charging Load Management"
    dataset_path: Path = BASE_DIR / "ev_charging_site.json"
    safety_margin_kw: float = Field(default=10.0, ge=0)
    continuous_load_factor: float = Field(default=0.8, gt=0, le=1)
    ac_charge_efficiency: float = Field(default=0.90, gt=0.5, le=1)
    dc_charge_efficiency: float = Field(default=0.935, gt=0.5, le=1)
    priority_bonus_fleet_h: float = Field(default=2.0, ge=0, le=24)
    priority_bonus_employee_h: float = Field(default=0.5, ge=0, le=24)
    min_ac_current_a: float = Field(default=6.0, ge=0, le=16)
    solar_export_credit_per_kwh: Decimal = Field(default=Decimal("0.04"), ge=0)
    heartbeat_timeout_minutes: int = Field(default=30, ge=1)
    zero_energy_kwh: float = Field(default=0.1, ge=0)
    zero_energy_window: int = Field(default=6, ge=2, le=50)
    zero_energy_min_count: int = Field(default=3, ge=1)
    derate_ratio_threshold: float = Field(default=0.7, gt=0, lt=1)
    derate_min_sessions: int = Field(default=3, ge=1)
    at_risk_shortfall_kwh: float = Field(default=0.5, ge=0)
    low_laxity_hours: float = Field(default=0.25, ge=0)
    profile_stack_level: int = Field(default=1, ge=0, le=99)
    max_horizon_hours: int = Field(default=48, ge=1, le=168)
    max_topup_rounds: int = Field(default=40, ge=1, le=400)


settings = Settings()
logger = configure_logging("evchg")

SLOT = timedelta(minutes=15)
SLOT_H = 0.25
SUBSTEPS = 5
PRIORITY_RANK = {"FLEET": 0, "EMPLOYEE": 1, "VISITOR": 2}
HEALTH_RANK = {"FAULTED": 0, "NO_OUTPUT": 1, "OFFLINE": 2, "DERATED": 3, "OK": 4}
UNSCHEDULABLE = {"FAULTED", "NO_OUTPUT"}
FEASIBILITY = ("FEASIBLE", "NO_NEED", "VEHICLE_LIMITED", "CIRCUIT_LIMITED", "SITE_LIMITED", "CHARGER_UNAVAILABLE",
               "BEYOND_HORIZON")
Feasibility = Literal["FEASIBLE", "NO_NEED", "VEHICLE_LIMITED", "CIRCUIT_LIMITED", "SITE_LIMITED",
                      "CHARGER_UNAVAILABLE", "BEYOND_HORIZON"]
Connector = Literal["J1772", "CCS1", "NACS", "CHAdeMO"]


# =========================================================================== #
# Models                                                                      #
# =========================================================================== #
class ServiceRating(StrictModel):
    transformer_kva: float = Field(gt=0)
    power_factor: float = Field(gt=0, le=1)
    main_breaker_a: float = Field(gt=0)
    service_voltage_v: float = Field(gt=0)
    phases: Literal[1, 3]


class Circuit(StrictModel):
    """A distribution panel or feeder that a group of chargers hangs off."""

    circuit_id: str = Field(pattern=r"^[A-Z0-9][A-Z0-9-]{2,30}$")
    name: str = Field(min_length=1, max_length=120)
    zone: Literal["WORKPLACE", "FLEET_DEPOT", "PUBLIC"]
    voltage_v: float = Field(gt=0, le=1000)
    phases: Literal[1, 3]
    breaker_a: float = Field(gt=0, le=4000)


class BaseLoad(StrictModel):
    weekday: list[float] = Field(min_length=96, max_length=96)
    weekend: list[float] = Field(min_length=96, max_length=96)


class Solar(StrictModel):
    capacity_kwp: float = Field(ge=0)
    forecast_date: date
    forecast_kw: list[float] = Field(min_length=96, max_length=96)

    @model_validator(mode="after")
    def _bounds(self) -> "Solar":
        if any(v < 0 or v > self.capacity_kwp * 1.1 for v in self.forecast_kw):
            raise ValueError("solar forecast values must be between 0 and 110 % of capacity_kwp")
        return self


def hhmm(value: str) -> int:
    h, m = value.split(":")
    return int(h) * 60 + int(m)


class TariffPeriod(StrictModel):
    name: str = Field(min_length=1, max_length=40)
    day_type: Literal["WEEKDAY", "WEEKEND", "ALL"]
    start: str = Field(pattern=r"^([01]\d|2[0-3]):[0-5]\d$")
    end: str = Field(pattern=r"^([01]\d|2[0-3]):[0-5]\d$|^24:00$")
    price_per_kwh: Decimal = Field(ge=0, le=5)

    @model_validator(mode="after")
    def _order(self) -> "TariffPeriod":
        if hhmm(self.end) <= hhmm(self.start):
            raise ValueError("tariff period end must be after start (split periods that cross midnight)")
        return self


class Tariff(StrictModel):
    name: str
    default_price_per_kwh: Decimal = Field(ge=0, le=5)
    periods: list[TariffPeriod]


class Demand(StrictModel):
    charge_per_kw_month: Decimal = Field(ge=0)
    interval_minutes: int = Field(ge=5, le=60)
    billing_period_start: date
    period_peak_kw: float = Field(ge=0)
    period_peak_at: datetime

    @field_validator("period_peak_at")
    @classmethod
    def _aware(cls, value: datetime) -> datetime:
        return require_aware(value, "period_peak_at")  # type: ignore[return-value]


class Site(StrictModel):
    site_id: str
    name: str
    timezone: str
    currency: str = Field(pattern=r"^[A-Z]{3}$")
    service: ServiceRating
    circuits: list[Circuit] = Field(min_length=1, max_length=200)
    base_load_kw: BaseLoad
    solar: Solar | None = None
    tariff: Tariff
    demand: Demand

    @field_validator("timezone")
    @classmethod
    def _tz(cls, value: str) -> str:
        ZoneInfo(value)
        return value

    @model_validator(mode="after")
    def _circuits_unique(self) -> "Site":
        ids = [c.circuit_id for c in self.circuits]
        if len(set(ids)) != len(ids):
            raise ValueError("circuit_id values must be unique")
        return self


class Charger(StrictModel):
    charger_id: str = Field(pattern=r"^CHG-[A-Z0-9-]{2,30}$")
    zone: Literal["WORKPLACE", "FLEET_DEPOT", "PUBLIC"]
    circuit_id: str = Field(pattern=r"^[A-Z0-9][A-Z0-9-]{2,30}$")
    type: Literal["AC_L2", "DC_FAST"]
    connector: Connector
    max_power_kw: float = Field(gt=0, le=400)
    phases: Literal[1, 3]
    voltage_v: float | None = Field(default=None, gt=0, le=1000)
    max_current_a: float | None = Field(default=None, gt=0, le=500)
    ocpp_status: Literal["Available", "Preparing", "Charging", "SuspendedEVSE", "SuspendedEV", "Finishing",
                         "Reserved", "Unavailable", "Faulted"]
    error_code: Literal["ConnectorLockFailure", "EVCommunicationError", "GroundFailure", "HighTemperature",
                        "InternalError", "LocalListConflict", "NoError", "OtherError", "OverCurrentFailure",
                        "OverVoltage", "PowerMeterFailure", "PowerSwitchFailure", "ReaderFailure", "ResetFailure",
                        "UnderVoltage", "WeakSignal"]
    last_heartbeat: datetime | None = None
    synthetic_fault: str | None = None

    @model_validator(mode="after")
    def _ac(self) -> "Charger":
        require_aware(self.last_heartbeat, "last_heartbeat")
        if self.type == "AC_L2" and (self.voltage_v is None or self.max_power_kw > 22):
            raise ValueError("AC_L2 chargers need voltage_v and at most 22 kW")
        return self


class TaperPoint(StrictModel):
    soc_pct: float = Field(ge=0, le=100)
    fraction: float = Field(ge=0, le=1)


class Vehicle(StrictModel):
    vehicle_id: str
    model: str
    owner_type: Literal["FLEET", "EMPLOYEE", "VISITOR"]
    battery_kwh: float = Field(gt=0, le=300)
    max_ac_kw: float = Field(ge=0, le=22)
    max_dc_kw: float = Field(ge=0, le=400)
    connectors: list[Connector] = Field(min_length=1)
    taper_curve: list[TaperPoint] = Field(min_length=2)

    @model_validator(mode="after")
    def _curve(self) -> "Vehicle":
        socs = [p.soc_pct for p in self.taper_curve]
        if socs[0] != 0 or socs[-1] != 100 or any(b <= a for a, b in zip(socs, socs[1:])):
            raise ValueError("taper_curve must run from 0 to 100 % SOC in increasing order")
        if self.max_ac_kw <= 0 and self.max_dc_kw <= 0:
            raise ValueError("vehicle needs an AC or DC charging rate")
        return self


class Session(StrictModel):
    session_id: str = Field(pattern=r"^SES-[A-Z0-9-]{3,30}$")
    vehicle_id: str
    charger_id: str
    connector_id: int = Field(default=1, ge=1, le=4)
    priority: Literal["FLEET", "EMPLOYEE", "VISITOR"]
    status: Literal["COMPLETED", "PLUGGED_IN", "PLANNED"]
    arrival: datetime
    expected_departure: datetime
    actual_departure: datetime | None = None
    soc_arrival_pct: float = Field(ge=0, le=100)
    target_soc_pct: float | None = Field(default=None, gt=0, le=100)
    energy_requested_kwh: float | None = Field(default=None, gt=0, le=1000)
    energy_delivered_kwh: float | None = Field(default=None, ge=0)
    peak_power_kw: float | None = Field(default=None, ge=0)
    stop_reason: Literal["EmergencyStop", "EVDisconnected", "HardReset", "Local", "Other", "PowerLoss", "Reboot",
                         "Remote", "SoftReset", "UnlockCommand", "DeAuthorized"] | None = None
    ocpp_transaction_id: int | None = Field(default=None, ge=0)
    synthetic_fault_affected: bool | None = None

    @model_validator(mode="after")
    def _rules(self) -> "Session":
        for name in ("arrival", "expected_departure", "actual_departure"):
            require_aware(getattr(self, name), name)
        if self.expected_departure <= self.arrival:
            raise ValueError("expected_departure must be after arrival")
        if (self.target_soc_pct is None) == (self.energy_requested_kwh is None):
            raise ValueError("give exactly one of target_soc_pct or energy_requested_kwh")
        if self.status == "COMPLETED" and (self.actual_departure is None or self.energy_delivered_kwh is None):
            raise ValueError("COMPLETED sessions need actual_departure and energy_delivered_kwh")
        return self


class ChargerHealth(BaseModel):
    charger_id: str
    zone: str
    circuit_id: str
    type: str
    max_power_kw: float
    health: Literal["OK", "DERATED", "OFFLINE", "NO_OUTPUT", "FAULTED"]
    flags: list[str]
    ocpp_status: str
    error_code: str
    heartbeat_age_minutes: float | None
    recent_sessions: int
    zero_energy_recent: int
    power_ratio_median: float | None
    effective_max_kw: float
    schedulable: bool
    detail: list[str]


class ChargingSchedulePeriod(BaseModel):
    startPeriod: int
    limit: float
    numberPhases: int | None = None


class ChargingSchedule(BaseModel):
    duration: int
    startSchedule: datetime
    chargingRateUnit: Literal["A", "W"]
    chargingSchedulePeriod: list[ChargingSchedulePeriod]
    minChargingRate: float | None = None


class CsChargingProfile(BaseModel):
    chargingProfileId: int
    transactionId: int | None
    stackLevel: int
    chargingProfilePurpose: Literal["TxProfile", "TxDefaultProfile"]
    chargingProfileKind: Literal["Absolute"]
    validFrom: datetime
    validTo: datetime
    chargingSchedule: ChargingSchedule


class SetChargingProfile(BaseModel):
    charger_id: str
    session_id: str
    connectorId: int
    csChargingProfiles: CsChargingProfile


class SessionPlan(BaseModel):
    session_id: str
    vehicle_id: str
    charger_id: str
    circuit_id: str
    priority: str
    status: str
    arrival: datetime
    departure: datetime
    soc_now_pct: float
    target_soc_pct: float | None
    energy_needed_kwh: float
    energy_scheduled_kwh: float
    shortfall_kwh: float
    shortfall_vehicle_kwh: float
    shortfall_curtailment_kwh: float
    projected_departure_soc_pct: float
    laxity_hours: float | None
    time_needed_hours: float | None
    deadline_met: bool
    feasibility: Feasibility
    at_risk: bool
    risk_reasons: list[str]
    energy_cost: Decimal
    profile_id: int | None
    suggested_charger_id: str | None


class SlotLoad(BaseModel):
    slot_start: datetime
    local_time: str
    tariff_period: str
    price_per_kwh: Decimal
    base_kw: float
    solar_kw: float
    ev_kw: float
    ev_limit_kw: float
    uncontrollable_ev_kw: float
    net_kw: float
    net_limit_kw: float
    uncontrolled_net_kw: float
    site_limit_kw: float


class CircuitLoad(BaseModel):
    circuit_id: str
    name: str
    zone: str
    voltage_v: float
    phases: int
    breaker_a: float
    limit_kw: float
    nameplate_kw: float
    oversubscription: float
    chargers: int
    peak_kw: float
    peak_at: datetime | None
    utilisation_pct: float
    uncontrolled_peak_kw: float
    uncontrolled_violation_slots: int


class StrategyOutcome(BaseModel):
    strategy: Literal["SMART", "UNCONTROLLED"]
    peak_kw: float
    peak_at: datetime | None
    energy_delivered_kwh: float
    shortfall_kwh: float
    deadlines_met: int
    deadlines_missed: int
    on_peak_price_kwh: float
    energy_cost: Decimal
    demand_charge_increase: Decimal
    total_cost: Decimal
    limit_violation_slots: int
    max_overload_kw: float
    circuit_violation_slots: int
    max_circuit_overload_kw: float


class Comparison(BaseModel):
    smart: StrategyOutcome
    uncontrolled: StrategyOutcome
    peak_reduction_kw: float
    cost_savings: Decimal


class ScheduleResult(BaseModel):
    schedule_id: str
    computed_at: datetime
    site_clock: datetime
    horizon_start: datetime
    horizon_end: datetime
    slot_minutes: int
    site_limit_kw: float
    demand_peak_reference_kw: float
    currency: str
    sessions: list[SessionPlan]
    profiles: list[SetChargingProfile]
    site_load: list[SlotLoad]
    circuits: list[CircuitLoad]
    comparison: Comparison
    warnings: list[str]


class SessionView(BaseModel):
    session_id: str
    vehicle_id: str
    vehicle_model: str
    charger_id: str
    charger_type: str
    zone: str
    circuit_id: str
    priority: str
    status: str
    arrival: datetime
    expected_departure: datetime
    actual_departure: datetime | None
    soc_arrival_pct: float
    target_soc_pct: float | None
    energy_requested_kwh: float | None
    energy_delivered_kwh: float | None
    peak_power_kw: float | None
    stop_reason: str | None
    charger_health: str
    model_expected_kwh: float | None
    delivery_ratio: float | None
    zero_energy: bool | None
    plan: SessionPlan | None


class SessionPage(BaseModel):
    data: list[SessionView]
    pagination: PageMeta
    summary: dict[str, Any]


class SessionOverride(StrictModel):
    session_id: str
    charger_id: str | None = None
    expected_departure: datetime | None = None
    target_soc_pct: float | None = Field(default=None, gt=0, le=100)
    energy_requested_kwh: float | None = Field(default=None, gt=0, le=1000)
    priority: Literal["FLEET", "EMPLOYEE", "VISITOR"] | None = None

    @model_validator(mode="after")
    def _one(self) -> "SessionOverride":
        require_aware(self.expected_departure, "expected_departure")
        if self.target_soc_pct is not None and self.energy_requested_kwh is not None:
            raise ValueError("override either target_soc_pct or energy_requested_kwh, not both")
        return self


class NewSession(StrictModel):
    session_id: str | None = Field(default=None, pattern=r"^SES-[A-Z0-9-]{3,30}$")
    vehicle_id: str
    charger_id: str
    priority: Literal["FLEET", "EMPLOYEE", "VISITOR"]
    arrival: datetime
    expected_departure: datetime
    soc_arrival_pct: float = Field(ge=0, le=100)
    target_soc_pct: float | None = Field(default=None, gt=0, le=100)
    energy_requested_kwh: float | None = Field(default=None, gt=0, le=1000)

    @model_validator(mode="after")
    def _one(self) -> "NewSession":
        require_aware(self.arrival, "arrival")
        require_aware(self.expected_departure, "expected_departure")
        if (self.target_soc_pct is None) == (self.energy_requested_kwh is None):
            raise ValueError("give exactly one of target_soc_pct or energy_requested_kwh")
        return self


class ScheduleRequest(StrictModel):
    request_id: uuid.UUID
    mode: Literal["PREVIEW", "COMMIT"] = "PREVIEW"
    horizon_start: datetime | None = None
    horizon_hours: int | None = Field(default=None, ge=1, le=168)
    site_limit_kw: float | None = Field(default=None, gt=0, description="Temporary lower limit, e.g. a demand-response event")
    overrides: list[SessionOverride] = Field(default_factory=list, max_length=200)
    new_sessions: list[NewSession] = Field(default_factory=list, max_length=50)
    include_profiles: bool = True
    include_site_load: bool = True

    @field_validator("horizon_start")
    @classmethod
    def _aware(cls, value: datetime | None) -> datetime | None:
        return require_aware(value, "horizon_start")


class ScheduleResponse(BaseModel):
    request_id: uuid.UUID
    idempotent_replay: bool
    mode: str
    committed: bool
    result: ScheduleResult


# =========================================================================== #
# Engine                                                                      #
# =========================================================================== #
def floor_slot(dt: datetime) -> datetime:
    """Truncate to the start of the 15-minute metering interval, in UTC."""
    u = dt.astimezone(timezone.utc)
    return u.replace(minute=u.minute - u.minute % 15, second=0, microsecond=0)


class Physics:
    """Charging behaviour of one vehicle on one charger (taper, rate limits, efficiency)."""

    def __init__(self, vehicle: Vehicle, charger: Charger, cap_kw: float) -> None:
        dc = charger.type == "DC_FAST"
        self.curve = [(p.soc_pct, p.fraction) for p in vehicle.taper_curve]
        self.basis = max(vehicle.max_dc_kw, vehicle.max_ac_kw)
        self.battery = vehicle.battery_kwh
        self.eff = settings.dc_charge_efficiency if dc else settings.ac_charge_efficiency
        self.rate = min(cap_kw, vehicle.max_dc_kw if dc else vehicle.max_ac_kw)

    def acceptance(self, soc: float) -> float:
        c = self.curve
        if soc <= c[0][0]:
            return c[0][1] * self.basis
        for (s0, f0), (s1, f1) in zip(c, c[1:]):
            if soc <= s1:
                return (f0 + (f1 - f0) * (soc - s0) / (s1 - s0)) * self.basis
        return c[-1][1] * self.basis

    def run(self, soc: float, limit_kw: float, hours: float, need: float) -> tuple[float, float]:
        """Energy at the meter and SOC after charging for ``hours`` under ``limit_kw``."""
        dt = hours / SUBSTEPS
        energy = 0.0
        for _ in range(SUBSTEPS):
            if soc >= 100 or energy >= need - 1e-9:
                break
            p = min(limit_kw, self.rate, self.acceptance(soc))
            if p <= 0:
                break
            e = min(p * dt, need - energy, (100 - soc) / 100 * self.battery / self.eff)
            energy += e
            soc += e * self.eff / self.battery * 100
        return energy, soc

    def need_kwh(self, soc: float, target: float | None, requested: float | None, delivered: float) -> float:
        room = max(0.0, (100 - soc) / 100 * self.battery / self.eff)
        if target is not None:
            return min(room, max(0.0, (target - soc) / 100 * self.battery / self.eff))
        return min(room, max(0.0, (requested or 0.0) - delivered))

    def absorbable(self, soc: float, need: float, hours: float) -> float:
        """Energy the car can take at the connector limit over ``hours`` of continuous dwell.

        Unlike the planner's own window this is not rounded to whole control intervals, so the
        difference between the two is exactly what the 15-minute control grid costs a short stop.
        """
        got, left = 0.0, hours
        while left > 1e-9 and got < need - 1e-6:
            e, soc = self.run(soc, self.rate, min(SLOT_H, left), need - got)
            if e <= 1e-12:
                break
            got += e
            left -= SLOT_H
        return got

    def time_needed(self, soc: float, need: float, max_hours: float = 72.0) -> float | None:
        hours, got = 0.0, 0.0
        while got < need - 1e-6:
            if hours >= max_hours:
                return None
            e, soc2 = self.run(soc, self.rate, SLOT_H, need - got)
            if e <= 1e-9:
                return None
            full = self.rate * SLOT_H
            hours += SLOT_H * min(1.0, (need - got) / e) if e >= need - got else SLOT_H
            if e < full and e >= need - got:
                hours -= SLOT_H * min(1.0, (need - got) / e) - SLOT_H * min(1.0, e / full)
            got += e
            soc = soc2
        return hours


class Job:
    """Mutable scheduling state for one session in one planning run."""

    def __init__(self, s: Session, v: Vehicle, c: Charger, h: ChargerHealth, start: datetime, n: int) -> None:
        self.s, self.v, self.c, self.h = s, v, c, h
        self.g = c.circuit_id
        self.block = {"CONNECTOR": 0, "CIRCUIT": 0, "SITE": 0}
        self.sat: set[int] = set()
        self.phys = Physics(v, c, h.effective_max_kw)
        delivered = s.energy_delivered_kwh or 0.0 if s.status == "PLUGGED_IN" else 0.0
        self.soc0 = min(100.0, s.soc_arrival_pct + delivered * self.phys.eff / v.battery_kwh * 100)
        self.need = self.phys.need_kwh(self.soc0, s.target_soc_pct, s.energy_requested_kwh, delivered)
        begin = max(s.arrival, start)
        self.a = max(0, math.ceil((begin - start) / SLOT - 1e-9))
        self.b = min(n, int((s.expected_departure - start) // SLOT))
        self.beyond = s.expected_departure > start + SLOT * n
        dwell_h = max(0.0, (s.expected_departure - begin).total_seconds() / 3600)
        self.time_needed = self.phys.time_needed(self.soc0, self.need) if self.need > 0.01 else 0.0
        self.laxity = None if self.time_needed is None else dwell_h - self.time_needed
        if self.c.type == "AC_L2" and self.c.voltage_v:
            self.pmin = settings.min_ac_current_a * self.c.voltage_v * (math.sqrt(3) if self.c.phases == 3 else 1) / 1000
        else:
            self.pmin = 0.0
        self.alloc: dict[int, float] = {}
        self.energy: dict[int, float] = {}
        # Ceiling within the whole 15-minute intervals the controller can command,
        self.max_kwh = self.simulate_full()[0]
        # and over the dwell as the clock measures it, to price the control grid itself.
        self.dwell_kwh = self.phys.absorbable(self.soc0, self.need, dwell_h) if self.need > 0.01 else 0.0

    @property
    def window(self) -> range:
        return range(self.a, max(self.a, self.b))

    def simulate_full(self) -> tuple[float, dict[int, float]]:
        soc, got, per = self.soc0, 0.0, {}
        for t in self.window:
            if got >= self.need - 1e-6:
                break
            e, soc = self.phys.run(soc, self.phys.rate, SLOT_H, self.need - got)
            if e > 0:
                per[t] = e
            got += e
        return got, per

    def effective_laxity(self) -> float:
        bonus = {"FLEET": settings.priority_bonus_fleet_h, "EMPLOYEE": settings.priority_bonus_employee_h}
        lax = self.laxity if self.laxity is not None else -99.0
        return lax - bonus.get(self.s.priority, 0.0)


class ChargingSite:
    def __init__(self, site: Site, chargers: list[Charger], vehicles: list[Vehicle], sessions: list[Session],
                 as_of: datetime) -> None:
        self.site = site
        self.tz = ZoneInfo(site.timezone)
        self.chargers = {c.charger_id: c for c in chargers}
        self.vehicles = {v.vehicle_id: v for v in vehicles}
        self.circuits = {c.circuit_id: c for c in site.circuits}
        self.circuit_limit: dict[str, float] = {}
        self.circuit_nameplate: dict[str, float] = {cid: 0.0 for cid in self.circuits}
        for circ in site.circuits:
            root = math.sqrt(3) if circ.phases == 3 else 1.0
            # NEC 210.20(A)/215.3: a continuous load may draw 80 % of the breaker rating.
            self.circuit_limit[circ.circuit_id] = round(
                root * circ.voltage_v * circ.breaker_a * settings.continuous_load_factor / 1000, 1)
        for c in chargers:
            if c.circuit_id not in self.circuits:
                raise ValueError(f"{c.charger_id}: unknown circuit {c.circuit_id}")
            if c.max_power_kw > self.circuit_limit[c.circuit_id] + 1e-6:
                raise ValueError(f"{c.charger_id}: rating exceeds circuit {c.circuit_id} capacity")
            self.circuit_nameplate[c.circuit_id] += c.max_power_kw
        self.sessions: dict[str, Session] = {}
        self.as_of = as_of
        self.lock = threading.RLock()
        for s in sorted(sessions, key=lambda x: (x.arrival, x.session_id)):
            if s.session_id in self.sessions:
                raise ValueError(f"duplicate session {s.session_id}")
            if s.vehicle_id not in self.vehicles or s.charger_id not in self.chargers:
                raise ValueError(f"{s.session_id}: unknown vehicle or charger")
            self.sessions[s.session_id] = s
        self.predictions: dict[str, tuple[float, float]] = {}
        self.health: dict[str, ChargerHealth] = {}
        self.current: ScheduleResult | None = None
        self.current_source = "BOOT_PREVIEW"
        self.committed_at: datetime | None = None
        self.profile_seq = 1000
        self.profiles: dict[str, SetChargingProfile] = {}
        self.evaluate_history()

    # ---- site ---------------------------------------------------------- #
    def service_limit_kw(self) -> float:
        sv = self.site.service
        transformer = sv.transformer_kva * sv.power_factor
        root = math.sqrt(3) if sv.phases == 3 else 1.0
        breaker = root * sv.service_voltage_v * sv.main_breaker_a * settings.continuous_load_factor * sv.power_factor / 1000
        return round(min(transformer, breaker), 1)

    def slot_inputs(self, t: datetime) -> tuple[float, float, Decimal, str, str]:
        """Base load, solar forecast, energy price, tariff period name and local clock for one slot."""
        local = t.astimezone(self.tz)
        weekend = local.weekday() >= 5
        idx = (local.hour * 60 + local.minute) // 15
        base = (self.site.base_load_kw.weekend if weekend else self.site.base_load_kw.weekday)[idx]
        solar = self.site.solar.forecast_kw[idx] if self.site.solar else 0.0
        minute = local.hour * 60 + local.minute
        price, period = self.site.tariff.default_price_per_kwh, "OFF_PEAK"
        for p in self.site.tariff.periods:
            if p.day_type in ("ALL", "WEEKEND" if weekend else "WEEKDAY") and hhmm(p.start) <= minute < hhmm(p.end):
                price, period = p.price_per_kwh, p.name
                break
        return base, solar, price, period, local.strftime("%a %H:%M")

    # ---- history and health -------------------------------------------- #
    def predict(self, s: Session) -> tuple[float, float]:
        """Uncontrolled energy (kWh) and initial power (kW) the model expects at nameplate rating."""
        v, c = self.vehicles[s.vehicle_id], self.chargers[s.charger_id]
        phys = Physics(v, c, c.max_power_kw)
        need = phys.need_kwh(s.soc_arrival_pct, s.target_soc_pct, s.energy_requested_kwh, 0.0)
        end = s.actual_departure or s.expected_departure
        hours = max(0.0, (end - s.arrival).total_seconds() / 3600)
        soc, got = s.soc_arrival_pct, 0.0
        while hours > 1e-9 and got < need - 1e-6:
            e, soc = phys.run(soc, phys.rate, min(SLOT_H, hours), need - got)
            got += e
            hours -= SLOT_H
        return got, min(phys.rate, phys.acceptance(s.soc_arrival_pct)) if need > 0 else 0.0

    def evaluate_history(self) -> None:
        by_charger: dict[str, list[Session]] = defaultdict(list)
        for s in self.sessions.values():
            if s.status == "COMPLETED":
                self.predictions[s.session_id] = self.predict(s)
                by_charger[s.charger_id].append(s)
        for cid, c in self.chargers.items():
            hist = sorted(by_charger.get(cid, []), key=lambda x: x.arrival)
            relevant = [s for s in hist if self.predictions[s.session_id][0] > 0.5
                        and ((s.actual_departure or s.expected_departure) - s.arrival) >= timedelta(minutes=10)]
            recent = relevant[-settings.zero_energy_window:]
            zeros = sum(1 for s in recent if (s.energy_delivered_kwh or 0.0) < settings.zero_energy_kwh)
            ratios = [s.peak_power_kw / self.predictions[s.session_id][1] for s in relevant[-8:]
                      if (s.energy_delivered_kwh or 0.0) >= 0.5 and s.peak_power_kw and self.predictions[s.session_id][1] > 0]
            median = statistics.median(ratios) if ratios else None
            age = None if c.last_heartbeat is None else (self.as_of - c.last_heartbeat).total_seconds() / 60
            flags, detail = [], []
            if c.ocpp_status == "Faulted":
                flags.append("REPORTED_FAULT")
                detail.append(f"OCPP status Faulted ({c.error_code}).")
            if age is None or age > settings.heartbeat_timeout_minutes or c.ocpp_status == "Unavailable":
                flags.append("OFFLINE")
                detail.append("No heartbeat on record." if age is None else
                              f"Last heartbeat {age:.0f} min ago (timeout {settings.heartbeat_timeout_minutes}); "
                              "profiles cannot be delivered, so its full rating is reserved.")
            if zeros >= settings.zero_energy_min_count:
                flags.append("ZERO_ENERGY_SESSIONS")
                detail.append(f"{zeros} of the last {len(recent)} sessions delivered no energy although the vehicle "
                              "needed charge.")
            effective = c.max_power_kw
            if median is not None and len(ratios) >= settings.derate_min_sessions and median < settings.derate_ratio_threshold:
                flags.append("LOW_POWER_DELIVERY")
                effective = round(c.max_power_kw * median, 2)
                detail.append(f"Median peak power is {median:.0%} of what vehicles could accept; scheduling at "
                              f"{effective} kW.")
            if "REPORTED_FAULT" in flags:
                health = "FAULTED"
            elif "ZERO_ENERGY_SESSIONS" in flags:
                health = "NO_OUTPUT"
            elif "OFFLINE" in flags:
                health = "OFFLINE"
            elif "LOW_POWER_DELIVERY" in flags:
                health = "DERATED"
            else:
                health = "OK"
            self.health[cid] = ChargerHealth(
                charger_id=cid, zone=c.zone, circuit_id=c.circuit_id, type=c.type, max_power_kw=c.max_power_kw,
                health=health, flags=flags,
                ocpp_status=c.ocpp_status, error_code=c.error_code,
                heartbeat_age_minutes=None if age is None else round(age, 1), recent_sessions=len(recent),
                zero_energy_recent=zeros, power_ratio_median=None if median is None else round(median, 3),
                effective_max_kw=effective, schedulable=health not in UNSCHEDULABLE, detail=detail)

    # ---- validation helpers -------------------------------------------- #
    def usable_charger(self, cid: str, vehicle: Vehicle) -> Charger:
        c = self.chargers.get(cid)
        if c is None:
            raise api_error(404, "CHARGER_NOT_FOUND", f"Unknown charger {cid}.")
        h = self.health[cid]
        if not h.schedulable:
            raise api_error(409, "CHARGER_FAULTED", f"{cid} is {h.health} and cannot take sessions.",
                            {"flags": h.flags, "detail": h.detail})
        if c.connector not in vehicle.connectors or (c.type == "DC_FAST" and vehicle.max_dc_kw <= 0):
            raise api_error(422, "CONNECTOR_INCOMPATIBLE", f"{vehicle.vehicle_id} cannot charge on {cid} ({c.type}, {c.connector}).",
                            {"vehicle_connectors": vehicle.connectors})
        return c

    def suggest(self, job: Job, jobs: list[Job], taken: set[str], headroom: dict[str, float]) -> str | None:
        """Nearest free, compatible, healthy charger with the most circuit headroom left."""
        begin, end = max(job.s.arrival, self.as_of), job.s.expected_departure
        busy: dict[str, list[tuple[datetime, datetime]]] = defaultdict(list)
        for other in jobs:
            busy[other.c.charger_id].append((other.s.arrival, other.s.expected_departure))
        options = []
        for c in self.chargers.values():
            h = self.health[c.charger_id]
            if c.charger_id in taken or h.health not in ("OK", "DERATED"):
                continue
            if c.connector not in job.v.connectors or (c.type == "DC_FAST" and job.v.max_dc_kw <= 0):
                continue
            if any(a < end and begin < b for a, b in busy.get(c.charger_id, [])):
                continue
            options.append((c.zone != job.c.zone, c.type != job.c.type,
                            -min(h.effective_max_kw, headroom.get(c.circuit_id, h.effective_max_kw)),
                            -h.effective_max_kw, c.charger_id))
        if not options:
            return None
        best = min(options)[4]
        taken.add(best)
        return best

    # ---- planning ------------------------------------------------------- #
    def plan(self, sessions: dict[str, Session], start: datetime, hours: int | None, limit: float,
             schedule_id: str) -> ScheduleResult:
        start = floor_slot(start)
        active = [s for s in sessions.values() if s.status != "COMPLETED" and s.expected_departure > start]
        if hours is None:
            last = max((s.expected_departure for s in active), default=start + timedelta(hours=1))
            hours = max(1, min(settings.max_horizon_hours, math.ceil((last - start).total_seconds() / 3600)))
        n = hours * 4
        end = start + SLOT * n
        times = [start + SLOT * i for i in range(n)]
        inputs = [self.slot_inputs(t) for t in times]
        base = [x[0] for x in inputs]
        solar = [x[1] for x in inputs]
        price = [x[2] for x in inputs]
        pricef = [float(p) for p in price]
        credit = float(settings.solar_export_credit_per_kwh)
        warnings: list[str] = []
        jobs = [Job(s, self.vehicles[s.vehicle_id], self.chargers[s.charger_id], self.health[s.charger_id], start, n)
                for s in active if s.arrival < end]
        ev = [0.0] * n
        circ = {cid: [0.0] * n for cid in self.circuits}
        climit = self.circuit_limit

        def net(t: int) -> float:
            return base[t] - solar[t] + ev[t]

        def bump(j: Job, t: int, delta: float) -> None:
            """Move ``delta`` kW on or off one slot, keeping site and circuit totals in step."""
            j.alloc[t] = j.alloc.get(t, 0.0) + delta
            ev[t] += delta
            circ[j.g][t] += delta

        demand = self.site.demand
        peak_ref = min(limit, max([demand.period_peak_kw] + [base[t] - solar[t] for t in range(n)]))
        dead = [j for j in jobs if not j.h.schedulable]
        offline = [j for j in jobs if j.h.health == "OFFLINE"]
        smart = sorted([j for j in jobs if j.h.schedulable and j.h.health != "OFFLINE"],
                       key=lambda j: (j.effective_laxity(), PRIORITY_RANK[j.s.priority], j.s.expected_departure, j.s.session_id))
        # A charger we cannot talk to cannot be curtailed: book its uncontrolled draw first.
        unctrl = [0.0] * n
        for j in offline:
            _, per = j.simulate_full()
            for t, e in per.items():
                bump(j, t, e / SLOT_H)
                unctrl[t] += e / SLOT_H
                j.energy[t] = e

        def add_energy(j: Job, cap: dict[int, float], rem: float) -> float:
            nonlocal peak_ref
            peak = min(limit, peak_ref)
            cl = climit[j.g]
            tranches = []
            for t in j.window:
                # Three nested hard limits: the connector/vehicle cap, the panel, the service.
                hard = min(cap.get(t, 0.0) - j.alloc.get(t, 0.0), cl - circ[j.g][t], limit - net(t))
                room = min(hard, peak - net(t))
                if hard <= 1e-6:
                    binder = min((cap.get(t, 0.0) - j.alloc.get(t, 0.0), "CONNECTOR"),
                                 (cl - circ[j.g][t], "CIRCUIT"), (limit - net(t), "SITE"))
                    j.block[binder[1]] += 1
                if room <= 1e-6 or (j.pmin and not j.alloc.get(t) and room < j.pmin):
                    continue
                surplus = max(0.0, solar[t] - base[t] - ev[t])
                cheap = min(room, surplus)
                if cheap > 1e-6:
                    tranches.append((credit, round(net(t) / 5), t, cheap))
                if room - cheap > 1e-6:
                    tranches.append((pricef[t], round(net(t) / 5), t, room - cheap))
            tranches.sort()
            for _, _, t, kw in tranches:
                if rem <= 1e-6:
                    break
                take = min(kw, rem / SLOT_H, cl - circ[j.g][t], limit - net(t))
                # A fresh AC slot has to be commanded at or above the 6 A pilot minimum or not at
                # all, so budget the whole minimum rather than the sliver that is still needed.
                if j.pmin and j.alloc.get(t, 0.0) <= 1e-9 and take < j.pmin:
                    if min(cap.get(t, 0.0), cl - circ[j.g][t], limit - net(t)) < j.pmin - 1e-6:
                        continue
                    take = j.pmin
                if take <= 1e-9:
                    continue
                bump(j, t, take)
                rem -= take * SLOT_H
            if rem > 1e-6:
                def room2(t: int, level: float) -> float:
                    return max(0.0, min(cap.get(t, 0.0) - j.alloc.get(t, 0.0), cl - circ[j.g][t], limit - net(t),
                                        level - net(t)))

                slots = [t for t in j.window if room2(t, limit) > 1e-6
                         and not (j.pmin and not j.alloc.get(t) and room2(t, limit) < j.pmin)]
                if slots:
                    total = sum(room2(t, limit) for t in slots) * SLOT_H
                    level = limit
                    if total > rem:
                        lo, hi = min(net(t) for t in slots), limit
                        for _ in range(50):
                            mid = (lo + hi) / 2
                            if sum(room2(t, mid) for t in slots) * SLOT_H >= rem:
                                hi = mid
                            else:
                                lo = mid
                        level = hi
                    for t in slots:
                        take = min(room2(t, level), rem / SLOT_H)
                        if j.pmin and j.alloc.get(t, 0.0) <= 1e-9 and take < j.pmin:
                            if room2(t, limit) < j.pmin - 1e-6:
                                continue
                            take = j.pmin
                        if take > 1e-9:
                            bump(j, t, take)
                            rem -= take * SLOT_H
                    peak_ref = max(peak_ref, max(net(t) for t in slots))
            return rem

        def resim(j: Job) -> tuple[float, dict[int, float]]:
            """Forward-simulate the commanded limits; hand back what the taper will not take."""
            soc, delivered, per, soc_at = j.soc0, 0.0, {}, {}
            for t in j.window:
                soc_at[t] = soc
                kw = j.alloc.get(t, 0.0)
                if kw <= 1e-9 or delivered >= j.need - 1e-6:
                    continue
                e, soc = j.phys.run(soc, kw, SLOT_H, j.need - delivered)
                if e <= 1e-9:
                    continue
                per[t] = e
                delivered += e
            for t in sorted(j.alloc):
                kw = j.alloc[t]
                taken = per.get(t, 0.0)
                if taken <= 1e-9:
                    bump(j, t, -kw)
                    del j.alloc[t]
                elif taken < kw * SLOT_H - 1e-6:
                    bump(j, t, max(taken / SLOT_H, j.pmin) - kw)
            j.energy = per
            return delivered, soc_at

        def raise_best(j: Job, soc_at: dict[int, float]) -> bool:
            """Raise the cheapest slot that the car can still use, within every hard limit."""
            nonlocal peak_ref
            cl = climit[j.g]
            best: tuple[tuple[float, int, int], int, float] | None = None
            for t in j.window:
                if t in j.sat:
                    continue
                cur = j.alloc.get(t, 0.0)
                hard = min(j.phys.rate - cur, cl - circ[j.g][t], limit - net(t))
                if hard <= 1e-6:
                    if min(cl - circ[j.g][t], limit - net(t)) <= 1e-6:
                        j.block["CIRCUIT" if cl - circ[j.g][t] <= limit - net(t) else "SITE"] += 1
                    continue
                useful = min(j.phys.rate, j.phys.acceptance(soc_at.get(t, j.soc0))) - cur
                if useful <= 1e-6:
                    continue
                add = min(hard, useful)
                if j.pmin and cur <= 1e-9:
                    if hard < j.pmin - 1e-6:
                        continue
                    add = min(hard, max(add, j.pmin))
                surplus = solar[t] - base[t] - ev[t]
                key = (credit if surplus > add else pricef[t], round(net(t) / 5), t)
                if best is None or key < best[0]:
                    best = (key, t, add)
            if best is None:
                return False
            bump(j, best[1], best[2])
            j.sat.add(best[1])
            peak_ref = max(peak_ref, net(best[1]))
            return True

        for j in smart:
            if j.need <= 0.01 or not j.window:
                continue
            add_energy(j, {t: j.phys.rate for t in j.window}, j.need)
            delivered, soc_at = resim(j)
            for _ in range(settings.max_topup_rounds):
                if delivered >= j.need - 0.01 or not raise_best(j, soc_at):
                    break
                delivered, soc_at = resim(j)

        # Uncontrolled baseline: everyone at full power from plug-in, nothing curtailed.
        unc = [0.0] * n
        unc_circ = {cid: [0.0] * n for cid in self.circuits}
        unc_delivered = 0.0
        unc_need = 0.0
        unc_met = 0
        for j in jobs:
            if not j.h.schedulable:
                continue
            got, per = j.simulate_full()
            unc_delivered += got
            unc_need += j.need
            unc_met += 1 if got >= j.need - settings.at_risk_shortfall_kwh else 0
            for t, e in per.items():
                unc[t] += e / SLOT_H
                unc_circ[j.g][t] += e / SLOT_H
        actual = [0.0] * n
        smart_met = 0
        for j in jobs:
            for t, e in j.energy.items():
                actual[t] += e / SLOT_H
            if j.h.schedulable:
                smart_met += 1 if sum(j.energy.values()) >= j.need - settings.at_risk_shortfall_kwh else 0

        def outcome(strategy: str, load: list[float], per_circuit: dict[str, list[float]], delivered: float,
                    needed: float, met: int, total: int) -> StrategyOutcome:
            cost = Decimal("0")
            on_peak = 0.0
            top_price = max(pricef) if pricef else 0.0
            peak_with, peak_at, violations, overload = -1e9, None, 0, 0.0
            cviolations, coverload = 0, 0.0
            for t in range(n):
                site_net = base[t] - solar[t] + load[t]
                grid = max(0.0, site_net) - max(0.0, base[t] - solar[t])
                own = load[t] - grid
                cost += Decimal(str(round(grid * SLOT_H, 4))) * price[t] + Decimal(str(round(own * SLOT_H, 4))) * settings.solar_export_credit_per_kwh
                if pricef[t] >= top_price and top_price > 0:
                    on_peak += load[t] * SLOT_H
                if site_net > peak_with:
                    peak_with, peak_at = site_net, times[t]
                if site_net > limit + 1e-6:
                    violations += 1
                    overload = max(overload, site_net - limit)
                worst = max((per_circuit[cid][t] - climit[cid] for cid in per_circuit), default=0.0)
                if worst > 1e-6:
                    cviolations += 1
                    coverload = max(coverload, worst)
            peak_without = max([base[t] - solar[t] for t in range(n)] or [0.0])
            increase = max(0.0, peak_with - max(demand.period_peak_kw, peak_without))
            dcharge = money(Decimal(str(round(increase, 2))) * demand.charge_per_kw_month)
            return StrategyOutcome(strategy=strategy, peak_kw=round(peak_with, 1), peak_at=peak_at,
                                   energy_delivered_kwh=round(delivered, 1), shortfall_kwh=round(max(0.0, needed - delivered), 1),
                                   deadlines_met=met, deadlines_missed=total - met,
                                   on_peak_price_kwh=round(on_peak, 1), energy_cost=money(cost),
                                   demand_charge_increase=dcharge, total_cost=money(cost) + dcharge,
                                   limit_violation_slots=violations, max_overload_kw=round(overload, 1),
                                   circuit_violation_slots=cviolations, max_circuit_overload_kw=round(coverload, 1))

        schedulable = sum(1 for j in jobs if j.h.schedulable)
        smart_need = sum(j.need for j in jobs if j.h.schedulable)
        smart_out = outcome("SMART", actual, circ, sum(sum(j.energy.values()) for j in jobs), smart_need, smart_met,
                            schedulable)
        unc_out = outcome("UNCONTROLLED", unc, unc_circ, unc_delivered, unc_need, unc_met, schedulable)

        # Per-session results, suggestions and OCPP profiles.
        taken: set[str] = set()
        headroom = {cid: round(climit[cid] - max(circ[cid], default=0.0), 1) for cid in self.circuits}
        plans, profiles = [], []
        seq = self.profile_seq
        for j in sorted(jobs, key=lambda x: (x.s.arrival, x.s.session_id)):
            got = sum(j.energy.values())
            short = max(0.0, j.need - got)
            # Split the shortfall into what the car could never have absorbed in its dwell at the
            # connector limit, and what sharing the circuit and the service took away from it.
            vehicle_gap = max(0.0, min(j.need, j.need - j.max_kwh))
            curtail_gap = max(0.0, min(j.max_kwh, j.need) - got)
            reasons: list[str] = []
            suggestion = None
            capacity = "CIRCUIT_LIMITED" if j.block["CIRCUIT"] > j.block["SITE"] else "SITE_LIMITED"
            if j.need <= 0.01:
                feas = "NO_NEED"
            elif not j.h.schedulable:
                feas = "CHARGER_UNAVAILABLE"
                reasons.append(f"CHARGER_{j.h.health}")
                suggestion = self.suggest(j, jobs, taken, headroom)
            elif short <= 0.1:
                feas = "FEASIBLE"
            elif j.beyond:
                feas = "BEYOND_HORIZON"
            elif curtail_gap > vehicle_gap and (j.block["CIRCUIT"] or j.block["SITE"]):
                feas = capacity
            elif vehicle_gap > 0.1:
                feas = "VEHICLE_LIMITED"
            elif j.block["CIRCUIT"] or j.block["SITE"]:
                feas = capacity
            else:
                feas = "VEHICLE_LIMITED"
            if feas in ("VEHICLE_LIMITED", "CIRCUIT_LIMITED", "SITE_LIMITED"):
                reasons.append(feas)
            if feas == "CIRCUIT_LIMITED":
                reasons.append(f"CIRCUIT_{j.g}_SATURATED")
            if feas in ("CIRCUIT_LIMITED", "SITE_LIMITED") and vehicle_gap > 0.1:
                reasons.append("ALSO_VEHICLE_LIMITED")
            if feas == "VEHICLE_LIMITED" and curtail_gap > 0.1:
                reasons.append("ALSO_CURTAILED_BY_SHARED_CAPACITY")
            if feas in ("VEHICLE_LIMITED", "CIRCUIT_LIMITED", "SITE_LIMITED") and j.dwell_kwh > j.max_kwh + 0.1:
                # Dwell is long enough in clock time but spans too few whole 15-minute control intervals.
                reasons.append("DWELL_SHORTER_THAN_CONTROL_INTERVALS")
            if j.h.health == "OFFLINE":
                reasons.append("CHARGER_OFFLINE_UNCONTROLLED")
            if j.h.health == "DERATED":
                reasons.append("CHARGER_DERATED")
            low = j.need > 0.01 and j.laxity is not None and j.laxity < settings.low_laxity_hours
            if low:
                reasons.append("LOW_LAXITY")
            at_risk = (feas == "CHARGER_UNAVAILABLE" or (short > settings.at_risk_shortfall_kwh and feas != "BEYOND_HORIZON")
                       or low)
            cost = Decimal("0")
            for t, e in j.energy.items():
                grid = max(0.0, base[t] - solar[t] + actual[t]) - max(0.0, base[t] - solar[t])
                frac = min(1.0, grid / actual[t]) if actual[t] > 0 else 1.0
                cost += Decimal(str(round(e * frac, 4))) * price[t] + Decimal(str(round(e * (1 - frac), 4))) * settings.solar_export_credit_per_kwh
            profile_id = None
            if j.alloc and j.h.health != "OFFLINE":
                seq += 1
                profile_id = seq
                profiles.append(self.profile(j, start, profile_id))
            plans.append(SessionPlan(
                session_id=j.s.session_id, vehicle_id=j.v.vehicle_id, charger_id=j.c.charger_id, circuit_id=j.g,
                priority=j.s.priority,
                status=j.s.status, arrival=j.s.arrival, departure=j.s.expected_departure, soc_now_pct=round(j.soc0, 1),
                target_soc_pct=j.s.target_soc_pct, energy_needed_kwh=round(j.need, 2), energy_scheduled_kwh=round(got, 2),
                shortfall_kwh=round(short, 2), shortfall_vehicle_kwh=round(min(vehicle_gap, short), 2),
                shortfall_curtailment_kwh=round(min(curtail_gap, short), 2),
                projected_departure_soc_pct=round(min(100.0, j.soc0 + got * j.phys.eff / j.v.battery_kwh * 100), 1),
                laxity_hours=None if j.laxity is None else round(j.laxity, 2),
                time_needed_hours=None if j.time_needed is None else round(j.time_needed, 2),
                deadline_met=short <= settings.at_risk_shortfall_kwh, feasibility=feas,
                at_risk=at_risk, risk_reasons=reasons, energy_cost=money(cost), profile_id=profile_id,
                suggested_charger_id=suggestion))
        # Delivered power can only equal or undercut the commanded limit; clamp away float noise so
        # the published pair can never contradict itself after rounding.
        served = [min(actual[t], ev[t]) for t in range(n)]
        loads = [SlotLoad(slot_start=times[t], local_time=inputs[t][4], tariff_period=inputs[t][3],
                          price_per_kwh=price[t], base_kw=round(base[t], 1),
                          solar_kw=round(solar[t], 1), ev_kw=round(served[t], 1), ev_limit_kw=round(ev[t], 1),
                          uncontrollable_ev_kw=round(unctrl[t], 1),
                          net_kw=round(base[t] - solar[t] + served[t], 1),
                          net_limit_kw=round(base[t] - solar[t] + ev[t], 1),
                          uncontrolled_net_kw=round(base[t] - solar[t] + unc[t], 1), site_limit_kw=limit)
                 for t in range(n)]
        circuit_rows = []
        for cid, meta in self.circuits.items():
            peak = max(circ[cid]) if n else 0.0
            at = times[circ[cid].index(peak)] if n else None
            cl = climit[cid]
            circuit_rows.append(CircuitLoad(
                circuit_id=cid, name=meta.name, zone=meta.zone, voltage_v=meta.voltage_v, phases=meta.phases,
                breaker_a=meta.breaker_a, limit_kw=cl, nameplate_kw=round(self.circuit_nameplate[cid], 2),
                oversubscription=round(self.circuit_nameplate[cid] / cl, 2),
                chargers=sum(1 for c in self.chargers.values() if c.circuit_id == cid), peak_kw=round(peak, 1),
                peak_at=at if peak > 0 else None, utilisation_pct=round(100 * peak / cl, 1),
                uncontrolled_peak_kw=round(max(unc_circ[cid]) if n else 0.0, 1),
                uncontrolled_violation_slots=sum(1 for t in range(n) if unc_circ[cid][t] > cl + 1e-6)))
        saturated = [r.circuit_id for r in circuit_rows if r.utilisation_pct >= 99.0]
        if saturated:
            warnings.append("Circuit(s) " + ", ".join(saturated) + " reach their continuous capacity in the plan; "
                            "a feeder or panel upgrade buys more throughput than any scheduling change.")
        if dead:
            warnings.append(f"{len(dead)} session(s) are on faulted or dead chargers; see suggested_charger_id.")
        if offline:
            warnings.append(f"{len(offline)} session(s) are on chargers without a heartbeat; their uncontrolled draw "
                            "is booked ahead of every controllable session and is reported as "
                            "uncontrollable_ev_kw, because a charger the controller cannot reach cannot be "
                            "curtailed and may carry the net load past the limit on its own.")
        over = sum(1 for t in range(n) if base[t] - solar[t] > limit)
        if over:
            warnings.append(f"Base load alone exceeds the limit in {over} slot(s).")
        if self.site.solar and times and times[-1].astimezone(self.tz).date() > self.site.solar.forecast_date:
            warnings.append("Horizon extends past the solar forecast date; the forecast profile is repeated.")
        stale = (utcnow() - self.as_of).total_seconds() / 3600
        if stale > 1:
            warnings.append(f"Site clock is the data snapshot time, {stale:.0f} h behind wall-clock time; "
                            "ingest fresh OCPP data before dispatching profiles.")
        return ScheduleResult(
            schedule_id=schedule_id, computed_at=utcnow(), site_clock=self.as_of, horizon_start=start, horizon_end=end,
            slot_minutes=15, site_limit_kw=limit, demand_peak_reference_kw=round(min(limit, max([demand.period_peak_kw] + [base[t] - solar[t] for t in range(n)])), 1),
            currency=self.site.currency, sessions=plans, profiles=profiles, site_load=loads, circuits=circuit_rows,
            comparison=Comparison(smart=smart_out, uncontrolled=unc_out,
                                  peak_reduction_kw=round(unc_out.peak_kw - smart_out.peak_kw, 1),
                                  cost_savings=unc_out.total_cost - smart_out.total_cost),
            warnings=warnings)

    def profile(self, j: Job, start: datetime, profile_id: int) -> SetChargingProfile:
        c = j.c
        first, last = j.a, max(j.a + 1, j.b)
        begin = start + SLOT * first
        ac = c.type == "AC_L2"
        divisor = (c.voltage_v or 1) * (math.sqrt(3) if c.phases == 3 else 1)
        periods: list[ChargingSchedulePeriod] = []
        for t in range(first, last):
            kw = j.alloc.get(t, 0.0)
            if ac:
                amps = round(kw * 1000 / divisor, 1)
                if amps > 0:
                    amps = max(settings.min_ac_current_a, amps)
                limit = min(amps, c.max_current_a or amps)
            else:
                limit = float(round(kw * 1000))
            if not periods or periods[-1].limit != limit:
                periods.append(ChargingSchedulePeriod(startPeriod=int((t - first) * 900), limit=limit,
                                                      numberPhases=c.phases if ac else None))
        running = j.s.status == "PLUGGED_IN" and j.s.ocpp_transaction_id is not None
        return SetChargingProfile(
            charger_id=c.charger_id, session_id=j.s.session_id, connectorId=j.s.connector_id,
            csChargingProfiles=CsChargingProfile(
                chargingProfileId=profile_id, transactionId=j.s.ocpp_transaction_id if running else None,
                stackLevel=settings.profile_stack_level,
                chargingProfilePurpose="TxProfile" if running else "TxDefaultProfile", chargingProfileKind="Absolute",
                validFrom=begin, validTo=start + SLOT * last,
                chargingSchedule=ChargingSchedule(duration=(last - first) * 900, startSchedule=begin,
                                                  chargingRateUnit="A" if ac else "W", chargingSchedulePeriod=periods,
                                                  minChargingRate=settings.min_ac_current_a if ac else None)))


# =========================================================================== #
# App wiring                                                                  #
# =========================================================================== #
class AppState:
    site: ChargingSite
    idempotency: IdempotencyCache
    started_at: datetime


state = AppState()


@asynccontextmanager
async def lifespan(_: FastAPI):
    raw = load_dataset(settings.dataset_path)
    try:
        site = Site.model_validate(raw["site"])
    except (KeyError, ValidationError) as exc:
        raise RuntimeError(f"Invalid site section in {settings.dataset_path}: {exc}") from exc
    meta = raw.get("metadata", {})
    as_of = datetime.fromisoformat(meta["anchor_utc"].replace("Z", "+00:00")) if meta.get("anchor_utc") else utcnow()
    engine = ChargingSite(site, parse_rows(Charger, raw, "chargers"), parse_rows(Vehicle, raw, "vehicles"),
                          parse_rows(Session, raw, "sessions"), as_of)
    limit = round(engine.service_limit_kw() - settings.safety_margin_kw, 1)
    engine.current = engine.plan(engine.sessions, as_of, None, limit, "SCH-BOOT")
    state.site = engine
    state.idempotency = IdempotencyCache()
    state.started_at = utcnow()
    unhealthy = {k: h.health for k, h in engine.health.items() if h.health != "OK"}
    cmp_ = engine.current.comparison
    logger.info("Loaded %d sessions, %d chargers (%s); boot plan peak %.1f kW vs uncontrolled %.1f kW",
                len(engine.sessions), len(engine.chargers), unhealthy, cmp_.smart.peak_kw, cmp_.uncontrolled.peak_kw)
    yield


app = FastAPI(title=settings.app_name, version=settings.app_version, lifespan=lifespan,
              responses={401: {"model": ErrorEnvelope}, 422: {"model": ErrorEnvelope}, 429: {"model": ErrorEnvelope}})
install_infra(app)


@app.get("/health", tags=["ops"])
def health() -> dict[str, Any]:
    e = state.site
    return {"status": "ok", "version": settings.app_version, "sessions": len(e.sessions), "chargers": len(e.chargers),
            "vehicles": len(e.vehicles), "circuits": len(e.circuits),
            "site_limit_kw": round(e.service_limit_kw() - settings.safety_margin_kw, 1),
            "site_clock": e.as_of.isoformat(),
            "data_age_hours": round((utcnow() - e.as_of).total_seconds() / 3600, 2),
            "schedule_id": e.current.schedule_id if e.current else None, "schedule_source": e.current_source,
            "stored_profiles": len(e.profiles), "uptime_seconds": int((utcnow() - state.started_at).total_seconds())}


@app.get("/api/v1/charging/sessions", response_model=SessionPage, tags=["charging"])
def list_sessions(
    _: Annotated[str, Depends(require_api_key)],
    status: Annotated[list[Literal["COMPLETED", "PLUGGED_IN", "PLANNED"]] | None, Query()] = None,
    priority: Annotated[list[Literal["FLEET", "EMPLOYEE", "VISITOR"]] | None, Query()] = None,
    charger_id: Annotated[str | None, Query(max_length=40)] = None,
    zone: Annotated[Literal["WORKPLACE", "FLEET_DEPOT", "PUBLIC"] | None, Query()] = None,
    circuit_id: Annotated[str | None, Query(max_length=40)] = None,
    vehicle_id: Annotated[str | None, Query(max_length=40)] = None,
    at_risk: Annotated[bool | None, Query(description="Only active sessions at risk (true) or not (false)")] = None,
    feasibility: Annotated[list[Feasibility] | None, Query()] = None,
    arrival_from: Annotated[datetime | None, Query()] = None,
    arrival_to: Annotated[datetime | None, Query()] = None,
    sort_by: Annotated[Literal["arrival", "departure", "laxity", "shortfall", "energy_needed", "priority"], Query()] = "arrival",
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=200)] = 50,
) -> SessionPage:
    for label, value in (("arrival_from", arrival_from), ("arrival_to", arrival_to)):
        if value is not None and value.tzinfo is None:
            raise api_error(422, "NAIVE_DATETIME", f"{label} must include a timezone offset.")
    if arrival_from and arrival_to and arrival_to < arrival_from:
        raise api_error(422, "INVALID_RANGE", "arrival_to must be on or after arrival_from.")
    e = state.site
    if circuit_id is not None and circuit_id.upper() not in e.circuits:
        raise api_error(404, "CIRCUIT_NOT_FOUND", f"Unknown circuit {circuit_id}.",
                        {"known_circuits": sorted(e.circuits)})
    with e.lock:
        sessions = list(e.sessions.values())
        current = e.current
        source, committed_at = e.current_source, e.committed_at
        health = dict(e.health)
    plans = {p.session_id: p for p in current.sessions} if current else {}
    statuses, priorities, feas = set(status or []), set(priority or []), set(feasibility or [])
    rows: list[SessionView] = []
    for s in sessions:
        plan = plans.get(s.session_id)
        c, v = e.chargers[s.charger_id], e.vehicles[s.vehicle_id]
        if statuses and s.status not in statuses:
            continue
        if priorities and s.priority not in priorities:
            continue
        if charger_id and s.charger_id != charger_id.upper():
            continue
        if zone and c.zone != zone:
            continue
        if circuit_id and c.circuit_id != circuit_id.upper():
            continue
        if vehicle_id and s.vehicle_id != vehicle_id.upper():
            continue
        if at_risk is not None and (plan is None or plan.at_risk != at_risk):
            continue
        if feas and (plan is None or plan.feasibility not in feas):
            continue
        if (arrival_from and s.arrival < arrival_from) or (arrival_to and s.arrival > arrival_to):
            continue
        pred = e.predictions.get(s.session_id)
        delivered = s.energy_delivered_kwh
        rows.append(SessionView(
            session_id=s.session_id, vehicle_id=s.vehicle_id, vehicle_model=v.model, charger_id=s.charger_id,
            charger_type=c.type, zone=c.zone, circuit_id=c.circuit_id, priority=s.priority, status=s.status,
            arrival=s.arrival,
            expected_departure=s.expected_departure, actual_departure=s.actual_departure,
            soc_arrival_pct=s.soc_arrival_pct, target_soc_pct=s.target_soc_pct,
            energy_requested_kwh=s.energy_requested_kwh, energy_delivered_kwh=delivered, peak_power_kw=s.peak_power_kw,
            stop_reason=s.stop_reason, charger_health=health[s.charger_id].health,
            model_expected_kwh=None if pred is None else round(pred[0], 2),
            delivery_ratio=round(delivered / pred[0], 3) if pred and pred[0] > 0.5 and delivered is not None else None,
            zero_energy=None if s.status != "COMPLETED" else (delivered or 0.0) < settings.zero_energy_kwh and bool(pred and pred[0] > 0.5),
            plan=plan))
    far = datetime.max.replace(tzinfo=timezone.utc)
    keys = {
        "arrival": lambda r: (-r.arrival.timestamp(), r.session_id),
        "departure": lambda r: (r.expected_departure, r.session_id),
        "laxity": lambda r: (r.plan is None or r.plan.laxity_hours is None, r.plan.laxity_hours if r.plan and r.plan.laxity_hours is not None else 0.0, r.session_id),
        "shortfall": lambda r: (-(r.plan.shortfall_kwh if r.plan else -1.0), r.session_id),
        "energy_needed": lambda r: (-(r.plan.energy_needed_kwh if r.plan else (r.energy_delivered_kwh or 0.0)), r.session_id),
        "priority": lambda r: (PRIORITY_RANK[r.priority], r.plan.laxity_hours if r.plan and r.plan.laxity_hours is not None else 99.0,
                               r.expected_departure if r.plan else far),
    }
    rows.sort(key=keys[sort_by])
    window, meta = paginate(rows, page, page_size)
    act = [r.plan for r in rows if r.plan is not None]
    done = [r for r in rows if r.status == "COMPLETED"]
    errs = [abs(r.energy_delivered_kwh - r.model_expected_kwh) / r.model_expected_kwh for r in done
            if r.model_expected_kwh and r.model_expected_kwh > 1 and not r.zero_energy
            and health[r.charger_id].health == "OK" and r.energy_delivered_kwh is not None]
    by_health: dict[str, int] = defaultdict(int)
    for h in health.values():
        by_health[h.health] += 1
    summary: dict[str, Any] = {
        "sessions_matching": len(rows),
        "by_status": {k: sum(1 for r in rows if r.status == k) for k in ("COMPLETED", "PLUGGED_IN", "PLANNED")},
        "by_priority": {k: sum(1 for r in rows if r.priority == k) for k in PRIORITY_RANK},
        "active": {
            "sessions": len(act),
            "energy_requested_kwh": round(sum(p.energy_needed_kwh for p in act), 1),
            "energy_scheduled_kwh": round(sum(p.energy_scheduled_kwh for p in act), 1),
            "shortfall_kwh": round(sum(p.shortfall_kwh for p in act), 1),
            "at_risk": sum(1 for p in act if p.at_risk),
            "deadlines_met": sum(1 for p in act if p.deadline_met),
            "deadlines_missed": sum(1 for p in act if not p.deadline_met),
            "by_feasibility": {k: sum(1 for p in act if p.feasibility == k) for k in FEASIBILITY},
            "energy_cost": str(money(sum((p.energy_cost for p in act), Decimal("0")))),
        },
        "history": {
            "completed": len(done),
            "energy_delivered_kwh": round(sum(r.energy_delivered_kwh or 0.0 for r in done), 1),
            "zero_energy_sessions": sum(1 for r in done if r.zero_energy),
            "model_mean_abs_pct_error": round(100 * statistics.fmean(errs), 2) if errs else None,
            "model_sessions_compared": len(errs),
        },
        "charger_health": {
            "by_health": dict(sorted(by_health.items(), key=lambda kv: HEALTH_RANK[kv[0]])),
            "attention": [{"charger_id": h.charger_id, "health": h.health, "flags": h.flags,
                           "effective_max_kw": h.effective_max_kw, "detail": h.detail}
                          for h in sorted(health.values(), key=lambda x: (HEALTH_RANK[x.health], x.charger_id)) if h.health != "OK"],
        },
    }
    if current:
        cmp_ = current.comparison
        summary["schedule"] = {
            "schedule_id": current.schedule_id, "source": source,
            "committed_at": committed_at.isoformat() if committed_at else None,
            "horizon_start": current.horizon_start.isoformat(), "horizon_end": current.horizon_end.isoformat(),
            "site_limit_kw": current.site_limit_kw, "billing_period_peak_kw": e.site.demand.period_peak_kw,
            "projected_peak_kw": cmp_.smart.peak_kw, "uncontrolled_peak_kw": cmp_.uncontrolled.peak_kw,
            "energy_cost": str(cmp_.smart.energy_cost), "demand_charge_increase": str(cmp_.smart.demand_charge_increase),
            "total_cost": str(cmp_.smart.total_cost), "uncontrolled_total_cost": str(cmp_.uncontrolled.total_cost),
            "currency": current.currency, "profiles": len(current.profiles),
            "deadlines_met": cmp_.smart.deadlines_met, "deadlines_missed": cmp_.smart.deadlines_missed,
            "uncontrolled_deadlines_missed": cmp_.uncontrolled.deadlines_missed,
            "site_limit_violation_slots": cmp_.smart.limit_violation_slots,
            "uncontrolled_site_limit_violation_slots": cmp_.uncontrolled.limit_violation_slots,
            "circuit_violation_slots": cmp_.smart.circuit_violation_slots,
            "uncontrolled_circuit_violation_slots": cmp_.uncontrolled.circuit_violation_slots,
            "circuits": [{"circuit_id": r.circuit_id, "limit_kw": r.limit_kw, "nameplate_kw": r.nameplate_kw,
                          "oversubscription": r.oversubscription, "peak_kw": r.peak_kw,
                          "utilisation_pct": r.utilisation_pct, "uncontrolled_peak_kw": r.uncontrolled_peak_kw}
                         for r in current.circuits],
        }
    return SessionPage(data=window, pagination=meta, summary=summary)


@app.post("/api/v1/charging/schedule", response_model=ScheduleResponse, tags=["charging"])
def schedule_charging(req: ScheduleRequest, actor: Annotated[str, Depends(require_api_key)]) -> ScheduleResponse:
    fingerprint = hashlib.sha256(req.model_dump_json().encode()).hexdigest()
    cached = state.idempotency.get(str(req.request_id))
    if cached is not None:
        prior_fp, prior = cached
        if prior_fp != fingerprint:
            raise api_error(409, "IDEMPOTENCY_KEY_REUSED", "This request_id was used with a different payload.")
        return prior.model_copy(update={"idempotent_replay": True})
    e = state.site
    commit = req.mode == "COMMIT"
    with e.lock:
        rating = round(e.service_limit_kw() - settings.safety_margin_kw, 1)
        limit = rating
        if req.site_limit_kw is not None:
            if req.site_limit_kw > rating:
                raise api_error(422, "LIMIT_ABOVE_SERVICE_RATING",
                                f"site_limit_kw {req.site_limit_kw} exceeds the service rating less margin ({rating} kW).")
            limit = req.site_limit_kw
        if req.horizon_hours is not None and req.horizon_hours > settings.max_horizon_hours:
            raise api_error(422, "HORIZON_TOO_LONG", f"horizon_hours is limited to {settings.max_horizon_hours}.")
        sessions = dict(e.sessions)
        touched: set[str] = set()
        for o in req.overrides:
            s = sessions.get(o.session_id)
            if s is None:
                raise api_error(404, "SESSION_NOT_FOUND", f"Unknown session {o.session_id}.")
            if s.status == "COMPLETED":
                raise api_error(409, "SESSION_NOT_ACTIVE", f"{o.session_id} is already completed.")
            update: dict[str, Any] = {}
            if o.charger_id is not None and o.charger_id != s.charger_id:
                if s.status == "PLUGGED_IN":
                    raise api_error(409, "SESSION_PLUGGED_IN", f"{o.session_id} is plugged in; it cannot move chargers.")
                e.usable_charger(o.charger_id, e.vehicles[s.vehicle_id])
                update["charger_id"] = o.charger_id
                touched.update({o.charger_id, s.charger_id})
            if o.expected_departure is not None:
                if o.expected_departure <= s.arrival:
                    raise api_error(422, "DEPARTURE_BEFORE_ARRIVAL", f"{o.session_id}: departure must be after arrival "
                                    f"({s.arrival.isoformat()}).")
                update["expected_departure"] = o.expected_departure
                touched.add(update.get("charger_id", s.charger_id))
            if o.target_soc_pct is not None:
                update.update(target_soc_pct=o.target_soc_pct, energy_requested_kwh=None)
            if o.energy_requested_kwh is not None:
                update.update(energy_requested_kwh=o.energy_requested_kwh, target_soc_pct=None)
            if o.priority is not None:
                update["priority"] = o.priority
            sessions[o.session_id] = s.model_copy(update=update)
        for k, ns in enumerate(req.new_sessions):
            vehicle = e.vehicles.get(ns.vehicle_id)
            if vehicle is None:
                raise api_error(404, "VEHICLE_NOT_FOUND", f"Unknown vehicle {ns.vehicle_id}.")
            e.usable_charger(ns.charger_id, vehicle)
            if ns.expected_departure <= ns.arrival:
                raise api_error(422, "DEPARTURE_BEFORE_ARRIVAL", f"new_sessions[{k}]: departure must be after arrival.")
            sid = ns.session_id or f"SES-N{uuid.uuid4().hex[:10].upper()}"
            if sid in sessions:
                raise api_error(409, "SESSION_EXISTS", f"{sid} already exists.")
            sessions[sid] = Session(session_id=sid, vehicle_id=ns.vehicle_id, charger_id=ns.charger_id,
                                    priority=ns.priority, status="PLUGGED_IN" if ns.arrival <= e.as_of else "PLANNED",
                                    arrival=ns.arrival, expected_departure=ns.expected_departure,
                                    soc_arrival_pct=ns.soc_arrival_pct, target_soc_pct=ns.target_soc_pct,
                                    energy_requested_kwh=ns.energy_requested_kwh,
                                    energy_delivered_kwh=0.0 if ns.arrival <= e.as_of else None)
            touched.add(ns.charger_id)
        for cid in touched:
            on = sorted((s for s in sessions.values() if s.charger_id == cid and s.status != "COMPLETED"),
                        key=lambda x: x.arrival)
            for a, b in zip(on, on[1:]):
                if b.arrival < a.expected_departure:
                    raise api_error(409, "CHARGER_OCCUPIED", f"{cid}: {b.session_id} overlaps {a.session_id}.",
                                    {"first": a.session_id, "first_departure": a.expected_departure.isoformat(),
                                     "second": b.session_id, "second_arrival": b.arrival.isoformat()})
        schedule_id = f"SCH-{uuid.uuid4().hex[:10].upper()}"
        result = e.plan(sessions, req.horizon_start or e.as_of, req.horizon_hours, limit, schedule_id)
        if commit:
            e.sessions = sessions
            e.current = result
            e.current_source = "COMMITTED"
            e.committed_at = result.computed_at
            e.profile_seq += len(result.profiles)
            e.profiles = {p.session_id: p for p in result.profiles}
    view = result
    if not req.include_profiles or not req.include_site_load:
        view = result.model_copy(update={"profiles": result.profiles if req.include_profiles else [],
                                         "site_load": result.site_load if req.include_site_load else []})
    response = ScheduleResponse(request_id=req.request_id, idempotent_replay=False, mode=req.mode, committed=commit,
                                result=view)
    state.idempotency.put(str(req.request_id), (fingerprint, response))
    cmp_ = result.comparison
    logger.info("schedule %s mode=%s sessions=%d at_risk=%d peak=%.1f/%.1f kW cost=%s/%s actor=%s", schedule_id,
                req.mode, len(result.sessions), sum(1 for p in result.sessions if p.at_risk), cmp_.smart.peak_kw,
                cmp_.uncontrolled.peak_kw, cmp_.smart.total_cost, cmp_.uncontrolled.total_cost, actor)
    return response


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000)
