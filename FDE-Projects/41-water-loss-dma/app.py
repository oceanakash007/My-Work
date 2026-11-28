"""
app.py -- Water Loss & District Metered Area Balance
=====================================================

FastAPI + Pydantic v2 engine for district metered area (DMA) water balance,
leakage analysis and active leakage control planning.

* **Standard water balance.** Every district is reconciled with the IWA/AWWA
  M36 standard water balance: system input volume = authorised consumption
  (billed metered, billed unmetered, unbilled metered, unbilled unmetered)
  + apparent losses (customer meter under-registration, unauthorised
  consumption, systematic data handling errors) + real losses. Real losses
  are the top-down residual, so the balance reconciles to the millilitre by
  construction. Meter under-registration is recovered from the register with
  ``M = B / (1 - e)`` and ``under-registration = M / (1 - u) - M``, where ``B``
  is the billed volume, ``e`` the data handling error rate and ``u`` the
  volume-weighted under-registration of the meter cohorts.

* **Minimum night flow.** MNF is the lowest rolling one-hour mean of net
  inflow inside the 02:00-04:00 window. Legitimate night use (assessed on the
  same hour) is subtracted to give the net night flow, which is converted to a
  daily leakage volume with the night-day factor computed from the zone's own
  pressure series, ``NDF = sum_t (P_t / P_MNF)^N1 * dt``. That bottom-up
  estimate is reported beside the top-down residual and the variance between
  them is the balance's own quality indicator.

* **Performance indicators.** Unavoidable annual real losses follow Lambert et
  al. (1999) / the IWA Water Loss Task Force:
  ``UARL = (18 * Lm + 0.8 * Nc + 25 * Lp) * P`` litres/day. The infrastructure
  leakage index is ``ILI = CARL / UARL``, banded A to D on the World Bank
  Institute scale, and reported with litres/connection/day, litres per
  connection per day per metre of pressure and real losses per km of mains.

* **Economics.** Non-revenue water is valued with real losses at the marginal
  (variable) cost of water and apparent losses at the retail tariff. The
  short-run economic level of leakage uses the economic intervention frequency
  ``T* = sqrt(CI / (182.5 * RR * CV))`` years (Lambert & Fantozzi 2005), giving
  ``ELL = UARL + RR * T* / 2``.

* **Pressure management.** The FAVAD relationship ``L1/L0 = (P1/P0)^N1`` with a
  length-weighted ``N1`` (0.5 for bursts in rigid metallic mains, up to 1.5 for
  background leakage in flexible plastic) prices a PRV set-point reduction, and
  the critical point is never allowed below the minimum service pressure.

* **Detection.** Step changes in MNF, MNF trends, the share of the inlet rise
  explained by billed demand versus by night flow, telemetry completeness,
  pressure step changes and the apparent-loss shares separate bursts, gradual
  leaks, repaired leaks, meter under-registration, unauthorised consumption,
  data gaps, pressure transients, sensor drift and genuine seasonal demand.

Endpoints
---------
GET  /api/v1/dma/balance         Water balance, loss indicators and detections per district.
POST /api/v1/leaks/investigate   Plan (or commit) active leakage control and pressure management.
GET  /health                     Liveness and readiness.
"""

from datetime import time as time_of_day

import hashlib
import hmac
import json
import logging
import math
import re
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
DEV_API_KEY = "dev-water-key-change-me"
CENT = Decimal("0.01")


class ServiceSettings(BaseSettings):
    """Common runtime settings. Every field can be overridden with ``WATER_<FIELD_NAME>``."""

    model_config = SettingsConfigDict(env_prefix="WATER_", env_file=".env", extra="ignore")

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
        logging.getLogger("security").warning("Default development API key is active -- set WATER_API_KEYS.")


class Settings(ServiceSettings):
    app_name: str = "Water Loss & District Metered Area Balance"
    dataset_path: Path = BASE_DIR / "water_network.json"

    # --- night-flow analysis -------------------------------------------- #
    night_window_start_hour: int = Field(default=2, ge=0, le=22)
    night_window_end_hour: int = Field(default=4, ge=1, le=24)
    mnf_averaging_minutes: int = Field(default=60, ge=15, le=240)
    recent_days: int = Field(default=3, ge=1, le=7)
    min_baseline_days: int = Field(default=5, ge=3, le=21)

    # --- detection thresholds -------------------------------------------- #
    step_change_lps: float = Field(default=1.2, gt=0, le=50)
    step_change_fraction: float = Field(default=0.12, gt=0, le=2)
    step_abruptness: float = Field(default=0.45, gt=0, le=1)
    trend_rise_fraction: float = Field(default=0.025, gt=0, le=1)
    demand_explained_fraction: float = Field(default=0.55, gt=0, le=2)
    night_explained_fraction: float = Field(default=0.65, gt=0, le=2)
    under_registration_share: float = Field(default=0.045, gt=0, le=1)
    under_registration_rate: float = Field(default=0.05, gt=0, le=1)
    unauthorised_share: float = Field(default=0.025, gt=0, le=1)
    pressure_step_m: float = Field(default=8.0, gt=0, le=60)
    min_data_completeness: float = Field(default=0.97, gt=0, le=1)

    # --- water balance ---------------------------------------------------- #
    unauthorised_default_fraction: float = Field(default=0.0025, ge=0, le=0.1)
    uarl_min_connection_density: float = Field(default=20.0, gt=0)
    uarl_min_pressure_m: float = Field(default=25.0, gt=0)

    # --- intervention planning -------------------------------------------- #
    min_service_pressure_m: float = Field(default=15.0, ge=0, le=80)
    regulatory_floor_pressure_m: float = Field(default=7.0, ge=0, le=80)
    max_pressure_reduction_m: float = Field(default=15.0, gt=0, le=40)
    min_pressure_reduction_m: float = Field(default=1.0, gt=0, le=10)
    step_test_window_start_hour: int = Field(default=0, ge=0, le=23)
    step_test_window_end_hour: int = Field(default=5, ge=1, le=24)
    scheduling_granularity_minutes: int = Field(default=15, ge=5, le=60)
    benefit_horizon_days: int = Field(default=365, ge=30, le=3650)
    max_districts_per_request: int = Field(default=24, ge=1, le=500)


settings = Settings()
logger = configure_logging("water")

Q3 = Decimal("0.001")
DAY_SECONDS = Decimal("86400")
ILI_BANDS = (("A", 2.0), ("B", 4.0), ("C", 8.0))
LOSS_BANDS = (("LOW", 0.10), ("MODERATE", 0.20), ("HIGH", 0.30))


def q3(value: Decimal | float | int) -> Decimal:
    return Decimal(str(value)).quantize(Q3, rounding=ROUND_HALF_UP)


# =========================================================================== #
# Dataset models                                                              #
# =========================================================================== #
class PipeCohort(StrictModel):
    material: str
    installed_decade: int = Field(ge=1800, le=2100)
    length_km: float = Field(gt=0)
    mean_age_years: int = Field(ge=0, le=200)
    condition_grade: int = Field(ge=1, le=5)


class GroundConditions(StrictModel):
    soil_type: str
    corrosivity: str
    water_table: str
    traffic_loading: str
    ground_movement_risk: str


class District(StrictModel):
    district_id: str = Field(pattern=r"^DMA-\d{2}$")
    name: str
    region: str
    household_connections: int = Field(ge=0)
    commercial_connections: int = Field(ge=0)
    industrial_connections: int = Field(ge=0)
    connections_total: int = Field(gt=0)
    mains_length_km: float = Field(gt=0)
    connection_density_per_km: float = Field(gt=0)
    average_property_line_length_m: float = Field(ge=0)
    private_pipe_length_km: float = Field(ge=0)
    area_km2: float = Field(gt=0)
    pipe_cohorts: list[PipeCohort] = Field(min_length=1)
    n1_exponent: float = Field(ge=0.3, le=1.8)
    mean_condition_grade: float = Field(ge=1, le=5)
    ground_conditions: GroundConditions
    minimum_service_pressure_m: float = Field(ge=0, le=80)
    average_zone_point_static_head_m: float = Field(gt=0, le=200)
    critical_point_static_offset_m: float = Field(ge=0, le=120)
    data_handling_error_rate: float = Field(ge=0, lt=0.5)
    rate_of_rise_m3_per_day_per_year: float = Field(ge=0)
    logger_installed_date: date
    prv_id: str | None = None
    legitimate_night_use_lps: float = Field(ge=0)
    household_night_use_lps: float = Field(ge=0)
    non_household_night_use_lps: float = Field(ge=0)
    household_night_use_l_per_property_hour: float = Field(ge=0)
    night_day_factor_hours_reference: float = Field(gt=0, le=24)
    unauthorised_consumption_estimate_m3_day: float = Field(ge=0)
    synthetic_scenario: str
    synthetic_event_start_utc: datetime | None = None
    synthetic_detail: str = ""


class MeterReading(StrictModel):
    meter_id: str
    direction: Literal["INLET", "OUTLET"]
    accuracy_class: str
    daily_volume_m3: Decimal = Field(ge=0)
    data_completeness: float = Field(ge=0, le=1)
    series_lps: list[float | None] | None = None


class DmaDay(StrictModel):
    record_id: str
    district_id: str = Field(pattern=r"^DMA-\d{2}$")
    date: date
    inlet_meters: list[MeterReading] = Field(min_length=1)
    outlet_meters: list[MeterReading]
    pressure_azp_m: list[float] | None = None
    pressure_cp_m: list[float] | None = None
    azp_mean_m: float
    azp_min_m: float
    azp_max_m: float
    cp_mean_m: float
    cp_min_m: float
    billed_metered_m3: Decimal = Field(ge=0)
    billed_unmetered_m3: Decimal = Field(ge=0)
    unbilled_metered_m3: Decimal = Field(ge=0)
    unbilled_unmetered_m3: Decimal = Field(ge=0)
    mean_temperature_c: float
    rainfall_mm: float = Field(ge=0)
    data_completeness: float = Field(ge=0, le=1)
    data_quality_flags: list[str]
    synthetic_scenario: str
    synthetic_event_active: bool


class RegisterRow(StrictModel):
    district_id: str
    category: Literal["HOUSEHOLD", "COMMERCIAL", "INDUSTRIAL"]
    meter_class: str
    meter_count: int = Field(ge=0)
    mean_age_years: float = Field(ge=0, le=90)
    annual_billed_m3: float = Field(ge=0)
    under_registration_pct: float = Field(ge=0, lt=0.9)


class Prv(StrictModel):
    prv_id: str
    district_id: str
    valve_type: str
    diameter_mm: int = Field(gt=0)
    current_set_point_m: float = Field(gt=0, le=200)
    min_set_point_m: float = Field(ge=0, le=200)
    max_set_point_m: float = Field(gt=0, le=250)
    controllable: bool
    last_adjusted: date


class KnownLeak(StrictModel):
    leak_id: str
    district_id: str
    leak_type: str
    status: Literal["OPEN", "SCHEDULED", "REPAIRED"]
    surface_visible: bool
    reported_utc: datetime
    awareness_days: float = Field(ge=0)
    location_days: float = Field(ge=0)
    repair_days: float = Field(ge=0)
    estimated_flow_lps: float = Field(ge=0)
    estimated_flow_m3_day: float = Field(ge=0)
    repair_cost: Decimal = Field(ge=0)
    repaired_utc: datetime | None = None


class Crew(StrictModel):
    crew_id: str
    name: str
    depot: str
    shift: Literal["DAY", "NIGHT"]
    shift_start_hour: int = Field(ge=0, le=23)
    shift_length_hours: int = Field(gt=0, le=16)
    skills: list[str] = Field(min_length=1)
    hourly_cost: Decimal = Field(ge=0)
    max_hours_per_day: int = Field(gt=0, le=16)
    unavailable_dates: list[date]


class InterventionSpec(StrictModel):
    code: str
    required_skill: str
    crew_hours: float = Field(gt=0, le=24)
    night_only: bool
    fixed_cost: Decimal = Field(ge=0)
    cost_per_km_mains: Decimal = Field(ge=0)
    cost_per_km2_area: Decimal = Field(ge=0)
    find_fraction: float = Field(ge=0, le=1)


# =========================================================================== #
# Output models                                                               #
# =========================================================================== #
class DetectionType(str, Enum):
    BURST = "BURST"
    GRADUAL_LEAK = "GRADUAL_LEAK"
    REPAIRED_LEAK = "REPAIRED_LEAK"
    SENSOR_DRIFT = "SENSOR_DRIFT"
    SEASONAL_DEMAND = "SEASONAL_DEMAND"
    METER_UNDER_REGISTRATION = "METER_UNDER_REGISTRATION"
    UNAUTHORISED_CONSUMPTION = "UNAUTHORISED_CONSUMPTION"
    PRESSURE_TRANSIENT = "PRESSURE_TRANSIENT"
    DATA_GAP = "DATA_GAP"


class Severity(str, Enum):
    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"
    INFO = "INFO"


class AuthorisedConsumption(BaseModel):
    billed_metered_m3: Decimal
    billed_unmetered_m3: Decimal
    unbilled_metered_m3: Decimal
    unbilled_unmetered_m3: Decimal
    total_m3: Decimal


class ApparentLosses(BaseModel):
    customer_meter_under_registration_m3: Decimal
    unauthorised_consumption_m3: Decimal
    systematic_data_handling_errors_m3: Decimal
    total_m3: Decimal


class WaterBalance(BaseModel):
    days: int
    system_input_volume_m3: Decimal
    authorised_consumption: AuthorisedConsumption
    apparent_losses: ApparentLosses
    real_losses_m3: Decimal
    water_losses_m3: Decimal
    revenue_water_m3: Decimal
    non_revenue_water_m3: Decimal
    reconciliation_residual_m3: Decimal
    reconciles: bool
    volume_weighted_under_registration: float
    data_handling_error_rate: float


class NightFlow(BaseModel):
    window: str
    usable_days: int
    mean_mnf_lps: float | None
    baseline_mnf_lps: float | None
    current_mnf_lps: float | None
    mnf_change_lps: float | None
    mnf_change_pct: float | None
    legitimate_night_use_lps: float
    net_night_flow_lps: float | None
    night_day_factor_hours: float | None
    leakage_estimate_m3_day: float | None
    top_down_real_losses_m3_day: float
    bottom_up_variance_pct: float | None
    daily_mnf: list[dict[str, Any]]


class Performance(BaseModel):
    average_operating_pressure_m: float
    uarl_litres_day: float
    carl_litres_day: float
    infrastructure_leakage_index: float
    ili_band: str
    uarl_formula_valid: bool
    uarl_validity_notes: list[str]
    litres_per_connection_per_day: float
    litres_per_connection_per_day_per_m: float
    real_losses_m3_per_km_mains_day: float
    connection_density_per_km: float


class NrwValue(BaseModel):
    non_revenue_water_pct: float
    loss_band: str
    weighted_retail_tariff_per_m3: Decimal
    marginal_cost_per_m3: Decimal
    real_loss_value: Decimal
    apparent_loss_value: Decimal
    unbilled_authorised_value: Decimal
    non_revenue_water_value: Decimal
    non_revenue_water_value_per_year: Decimal


class LeakageEconomics(BaseModel):
    rate_of_rise_m3_day_per_year: float
    intervention_cost: Decimal
    economic_intervention_frequency_months: float
    economic_level_of_leakage_m3_day: float
    real_losses_m3_day: float
    recoverable_losses_m3_day: float
    recoverable_value_per_year: Decimal
    open_leak_flow_m3_day: float


class PressureLeakage(BaseModel):
    n1_exponent: float
    prv_id: str | None
    prv_controllable: bool
    current_set_point_m: float | None
    average_zone_pressure_m: float
    critical_point_min_m: float
    minimum_service_pressure_m: float
    service_pressure_compliant: bool
    feasible_reduction_m: float
    projected_leakage_reduction_pct: float
    projected_saving_m3_day: float
    critical_point_after_m: float


class Detection(BaseModel):
    detection_type: DetectionType
    severity: Severity
    confidence: float
    start_utc: datetime | None
    estimated_flow_lps: float | None
    estimated_volume_m3_day: float | None
    evidence: dict[str, Any]
    recommendation: str


class CommittedAction(BaseModel):
    task_id: str
    request_id: uuid.UUID
    district_id: str
    intervention: str
    crew_id: str
    start_utc: datetime
    end_utc: datetime
    cost: Decimal
    expected_recovery_m3_day: float
    leak_id: str | None = None
    prv_id: str | None = None
    set_point_before_m: float | None = None
    set_point_after_m: float | None = None
    pressure_reduction_m: float = 0.0


class ForwardProjection(BaseModel):
    committed_recovery_m3_day: float
    pressure_reduction_m: float
    real_losses_after_m3_day: float
    critical_point_after_m: float
    service_pressure_compliant_after: bool
    ili_after: float


class DataQuality(BaseModel):
    completeness_pct: float
    days_in_window: int
    days_with_series: int
    days_with_unusable_night_window: int
    flags: list[str]


class DistrictBalance(BaseModel):
    district_id: str
    name: str
    region: str
    date_from: date
    date_to: date
    connections: dict[str, int]
    mains_length_km: float
    private_pipe_length_km: float
    water_balance: WaterBalance
    per_day: dict[str, float]
    night_flow: NightFlow
    performance: Performance
    nrw: NrwValue
    economics: LeakageEconomics
    pressure_leakage: PressureLeakage
    detections: list[Detection]
    data_quality: DataQuality
    committed_actions: list[CommittedAction]
    forward_projection: ForwardProjection


class BalancePage(BaseModel):
    as_of: date
    date_from: date
    date_to: date
    data: list[DistrictBalance]
    pagination: PageMeta
    summary: dict[str, Any]


# =========================================================================== #
# Request / response models for the planner                                   #
# =========================================================================== #
class InvestigateRequest(StrictModel):
    request_id: uuid.UUID
    mode: Literal["PLAN", "COMMIT"] = "PLAN"
    district_ids: list[str] | None = Field(default=None, max_length=64)
    region: str | None = Field(default=None, max_length=24)
    window_start_utc: datetime | None = None
    window_hours: int = Field(default=72, ge=4, le=336)
    budget: Decimal = Field(gt=0, max_digits=12, decimal_places=2)
    max_tasks: int = Field(default=12, ge=1, le=60)
    allow_surveys: bool = True
    allow_pressure_management: bool = True
    allow_repairs: bool = True
    min_service_pressure_m: float | None = Field(default=None, ge=0, le=80)
    water_value_per_m3: Decimal | None = Field(default=None, gt=0, max_digits=8, decimal_places=4)
    max_payback_months: float | None = Field(default=None, gt=0, le=600)
    benefit_horizon_days: int | None = Field(default=None, ge=30, le=3650)

    @field_validator("window_start_utc")
    @classmethod
    def _aware(cls, value: datetime | None) -> datetime | None:
        return require_aware(value, "window_start_utc")

    @field_validator("district_ids")
    @classmethod
    def _ids(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        if not value:
            raise ValueError("district_ids must not be empty when supplied")
        for item in value:
            if not re.fullmatch(r"DMA-\d{2}", item):
                raise ValueError(f"malformed district id {item!r}")
        return list(dict.fromkeys(value))

    @model_validator(mode="after")
    def _bounds(self) -> "InvestigateRequest":
        if self.min_service_pressure_m is not None and \
                self.min_service_pressure_m < settings.regulatory_floor_pressure_m:
            raise ValueError(f"min_service_pressure_m must not fall below the regulatory floor of "
                             f"{settings.regulatory_floor_pressure_m} m")
        return self


class PlannedTask(BaseModel):
    task_id: str
    district_id: str
    district_name: str
    intervention: str
    required_skill: str
    night_only: bool
    crew_id: str
    crew_name: str
    start_utc: datetime
    end_utc: datetime
    duration_hours: float
    cost: Decimal
    expected_recovery_m3_day: float
    expected_recovery_m3_horizon: float
    benefit_value: Decimal
    net_benefit: Decimal
    benefit_cost_ratio: float
    payback_months: float
    rationale: str
    leak_id: str | None = None
    prv_id: str | None = None
    set_point_before_m: float | None = None
    set_point_after_m: float | None = None
    azp_before_m: float | None = None
    azp_after_m: float | None = None
    critical_point_after_m: float | None = None
    minimum_service_pressure_m: float | None = None
    leakage_reduction_factor: float | None = None


class SkippedCandidate(BaseModel):
    district_id: str
    intervention: str
    reason: str
    detail: str


class DistrictOutcome(BaseModel):
    district_id: str
    name: str
    real_losses_m3_day_before: float
    unavoidable_losses_m3_day: float
    economic_level_m3_day: float
    expected_recovery_m3_day: float
    residual_real_losses_m3_day: float
    ili_before: float
    ili_after: float
    tasks: list[str]
    already_committed: bool


class InvestigateResponse(BaseModel):
    request_id: uuid.UUID
    idempotent_replay: bool
    mode: Literal["PLAN", "COMMIT"]
    committed: bool
    window_start_utc: datetime
    window_end_utc: datetime
    budget: Decimal
    total_cost: Decimal
    budget_remaining: Decimal
    water_value_per_m3: Decimal
    benefit_horizon_days: int
    minimum_service_pressure_m: float
    tasks: list[PlannedTask]
    skipped: list[SkippedCandidate]
    district_outcomes: list[DistrictOutcome]
    totals: dict[str, Any]


# =========================================================================== #
# Analysis maths                                                              #
# =========================================================================== #
def half_window_change(values: list[float | None]) -> float:
    """Mean of the later half minus the mean of the earlier half.

    Splitting a 14-day window in halves keeps one of every weekday on each
    side, so the day-of-week demand pattern cancels out of the statistic.
    """
    usable = [(i, v) for i, v in enumerate(values) if v is not None]
    if len(usable) < 4:
        return 0.0
    mid = len(usable) // 2
    early = [v for _, v in usable[:mid]]
    late = [v for _, v in usable[mid:]]
    return statistics.fmean(late) - statistics.fmean(early)


def ili_band(value: float) -> str:
    for label, upper in ILI_BANDS:
        if value <= upper:
            return label
    return "D"


def loss_band(nrw_pct: float) -> str:
    for label, upper in LOSS_BANDS:
        if nrw_pct <= upper:
            return label
    return "SEVERE"


def uarl_litres_day(mains_km: float, connections: int, private_km: float, pressure_m: float) -> float:
    """Lambert et al. (1999): UARL = (18*Lm + 0.8*Nc + 25*Lp) * P litres/day."""
    return (18.0 * mains_km + 0.8 * connections + 25.0 * private_km) * pressure_m


def favad_factor(p1: float, p0: float, n1: float) -> float:
    """FAVAD pressure-leakage relationship: L1/L0 = (P1/P0)^N1."""
    if p0 <= 0:
        return 1.0
    return max(0.0, (max(p1, 0.0) / p0) ** n1)


class DayMetrics(BaseModel):
    day: date
    siv_m3: Decimal
    billed_m3: Decimal
    unbilled_m3: Decimal
    mnf_lps: float | None
    mean_flow_lps: float | None
    night_day_factor: float | None
    completeness: float
    has_series: bool
    azp_mean_m: float
    cp_min_m: float
    max_cp_step_m: float | None
    flags: list[str]


class Network:
    """All dataset state plus the mutable commitments made by COMMIT calls."""

    def __init__(self, raw: dict[str, Any]) -> None:
        self.metadata = raw.get("metadata", {})
        self.utility = raw.get("utility", {})
        self.economics = raw.get("economics", {})
        self.annual_balance = raw.get("water_balance_last_year", {})
        self.lock = threading.RLock()
        self.districts: dict[str, District] = {}
        for item in parse_rows(District, raw, "districts"):
            if item.district_id in self.districts:
                raise ValueError(f"duplicate district {item.district_id}")
            self.districts[item.district_id] = item
        self.prvs: dict[str, Prv] = {p.prv_id: p for p in parse_rows(Prv, raw, "prvs")}
        self.leaks: dict[str, KnownLeak] = {k.leak_id: k for k in parse_rows(KnownLeak, raw, "known_leaks")}
        self.crews: dict[str, Crew] = {c.crew_id: c for c in parse_rows(Crew, raw, "crews")}
        self.interventions: dict[str, InterventionSpec] = {
            i.code: i for i in parse_rows(InterventionSpec, raw, "interventions")}
        self.register: dict[str, list[RegisterRow]] = defaultdict(list)
        for row in parse_rows(RegisterRow, raw, "meter_register"):
            if row.district_id not in self.districts:
                raise ValueError(f"register row for unknown district {row.district_id}")
            self.register[row.district_id].append(row)
        self.days: dict[str, list[DmaDay]] = defaultdict(list)
        self.record_count = 0
        for record in parse_rows(DmaDay, raw, "dma_days"):
            if record.district_id not in self.districts:
                raise ValueError(f"record {record.record_id} for unknown district")
            self.days[record.district_id].append(record)
            self.record_count += 1
        for rows in self.days.values():
            rows.sort(key=lambda r: r.date)
        for dist in self.districts.values():
            if dist.prv_id is not None and dist.prv_id not in self.prvs:
                raise ValueError(f"{dist.district_id}: unknown PRV {dist.prv_id}")

        self.as_of: date = date.fromisoformat(self.utility.get("as_of_date")) \
            if self.utility.get("as_of_date") else max(r.date for rows in self.days.values() for r in rows)
        self.marginal_cost = Decimal(str(self.economics.get("marginal_cost_of_water_per_m3", "0.46")))
        self.tariffs = {k: Decimal(str(v)) for k, v in self.economics.get("retail_tariff_per_m3", {}).items()}
        self.default_horizon = int(self.economics.get("benefit_horizon_days", settings.benefit_horizon_days))

        # Mutable commitment state, guarded by self.lock.
        self.bookings: list[CommittedAction] = []
        self.committed_by_district: dict[str, list[CommittedAction]] = defaultdict(list)
        self.pressure_reduction: dict[str, float] = defaultdict(float)
        self.committed_recovery: dict[str, float] = defaultdict(float)

    # ------------------------------------------------------------------ #
    def window_bounds(self) -> tuple[date, date]:
        all_days = [r.date for rows in self.days.values() for r in rows]
        return min(all_days), max(all_days)

    def under_registration(self, district_id: str) -> float:
        rows = self.register.get(district_id, [])
        volume = sum(r.annual_billed_m3 for r in rows)
        if volume <= 0:
            return 0.0
        return sum(r.annual_billed_m3 * r.under_registration_pct for r in rows) / volume

    def weighted_tariff(self, dist: District) -> Decimal:
        rows = self.register.get(dist.district_id, [])
        volume = sum(r.annual_billed_m3 for r in rows)
        if volume <= 0 or not self.tariffs:
            return Decimal("0")
        total = sum(Decimal(str(r.annual_billed_m3)) * self.tariffs.get(r.category, Decimal("0")) for r in rows)
        return (total / Decimal(str(volume))).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)

    def open_leaks(self, district_id: str) -> list[KnownLeak]:
        return [leak for leak in self.leaks.values()
                if leak.district_id == district_id and leak.status == "OPEN"]

    def repairs_in_window(self, district_id: str, start: date, end: date) -> list[KnownLeak]:
        found = []
        for leak in self.leaks.values():
            if leak.district_id != district_id or leak.repaired_utc is None:
                continue
            if start <= leak.repaired_utc.date() <= end:
                found.append(leak)
        return found


# --------------------------------------------------------------------------- #
# Per-day metrics                                                             #
# --------------------------------------------------------------------------- #
def _night_indices(intervals: int) -> list[int]:
    step = 24.0 / intervals
    return [i for i in range(intervals)
            if settings.night_window_start_hour <= i * step < settings.night_window_end_hour]


def day_metrics(record: DmaDay, dist: District) -> DayMetrics:
    siv = (sum((m.daily_volume_m3 for m in record.inlet_meters), Decimal("0"))
           - sum((m.daily_volume_m3 for m in record.outlet_meters), Decimal("0")))
    inlet_series = [m.series_lps for m in record.inlet_meters if m.series_lps is not None]
    outlet_series = [m.series_lps for m in record.outlet_meters if m.series_lps is not None]
    mnf: float | None = None
    mean_flow: float | None = None
    ndf: float | None = None
    cp_step: float | None = None
    has_series = bool(inlet_series)
    if has_series:
        intervals = len(inlet_series[0])
        net: list[float | None] = []
        for i in range(intervals):
            inflow = [s[i] for s in inlet_series]
            outflow = [s[i] for s in outlet_series]
            if any(v is None for v in inflow) or any(v is None for v in outflow):
                net.append(None)
            else:
                net.append(sum(v for v in inflow if v is not None) - sum(v for v in outflow if v is not None))
        present = [v for v in net if v is not None]
        if present:
            mean_flow = statistics.fmean(present)
        window = _night_indices(intervals)
        span = max(1, int(settings.mnf_averaging_minutes / (1440 / intervals)))
        candidates = []
        for start in range(0, max(1, len(window) - span + 1)):
            chunk = [net[i] for i in window[start:start + span]]
            if len(chunk) == span and all(v is not None for v in chunk):
                candidates.append(statistics.fmean([v for v in chunk if v is not None]))
        if candidates:
            mnf = min(candidates)
        if record.pressure_azp_m:
            azp = record.pressure_azp_m
            night_pressure = statistics.fmean([azp[i] for i in window]) if window else statistics.fmean(azp)
            if night_pressure > 0:
                # Night-day factor: the number of hours at MNF pressure that
                # carry the same leakage volume as the real 24-hour profile.
                ndf = sum(favad_factor(p, night_pressure, dist.n1_exponent) for p in azp) * (24.0 / len(azp))
        if record.pressure_cp_m and len(record.pressure_cp_m) > 1:
            cp = record.pressure_cp_m
            cp_step = max(abs(cp[i] - cp[i - 1]) for i in range(1, len(cp)))
    return DayMetrics(
        day=record.date, siv_m3=siv,
        billed_m3=record.billed_metered_m3 + record.billed_unmetered_m3,
        unbilled_m3=record.unbilled_metered_m3 + record.unbilled_unmetered_m3,
        mnf_lps=mnf, mean_flow_lps=mean_flow, night_day_factor=ndf,
        completeness=record.data_completeness, has_series=has_series,
        azp_mean_m=record.azp_mean_m, cp_min_m=record.cp_min_m, max_cp_step_m=cp_step,
        flags=list(record.data_quality_flags))


# --------------------------------------------------------------------------- #
# Detection                                                                   #
# --------------------------------------------------------------------------- #
def _severity(volume_m3_day: float, siv_per_day: float) -> Severity:
    share = volume_m3_day / siv_per_day if siv_per_day > 0 else 0.0
    if share >= 0.20:
        return Severity.CRITICAL
    if share >= 0.10:
        return Severity.HIGH
    if share >= 0.04:
        return Severity.MEDIUM
    return Severity.LOW


def locate_step_start(records: list[DmaDay], metrics: list[DayMetrics], recent: int,
                      change_lps: float) -> datetime | None:
    """Find the 15-minute interval where the inlet flow stepped up and stayed up."""
    series_records = [r for r in records if r.inlet_meters[0].series_lps is not None]
    if len(series_records) <= recent:
        return None
    baseline_records = series_records[:-recent]
    recent_records = series_records[-recent:]
    intervals = len(series_records[0].inlet_meters[0].series_lps or [])
    if intervals == 0:
        return None

    def net_series(record: DmaDay) -> list[float | None]:
        out: list[float | None] = []
        for i in range(intervals):
            values = [m.series_lps[i] for m in record.inlet_meters if m.series_lps is not None]
            minus = [m.series_lps[i] for m in record.outlet_meters if m.series_lps is not None]
            if any(v is None for v in values) or any(v is None for v in minus):
                out.append(None)
            else:
                out.append(sum(v for v in values if v is not None) - sum(v for v in minus if v is not None))
        return out

    baseline_profiles = [net_series(r) for r in baseline_records]
    profile: list[float | None] = []
    for i in range(intervals):
        column = [p[i] for p in baseline_profiles if p[i] is not None]
        profile.append(statistics.median([v for v in column if v is not None]) if column else None)
    threshold = abs(change_lps) * 0.5
    hold = max(4, intervals // 12)
    minutes = 1440 // intervals
    for record in recent_records:
        current = net_series(record)
        for i in range(intervals):
            if profile[i] is None or current[i] is None:
                continue
            if current[i] - (profile[i] or 0.0) < threshold:
                continue
            ahead = [current[j] - (profile[j] or 0.0) for j in range(i, min(intervals, i + hold))
                     if profile[j] is not None and current[j] is not None]
            if len(ahead) >= min(hold, intervals - i) and all(v >= threshold * 0.8 for v in ahead):
                return datetime.combine(record.date, time_of_day(0, 0), tzinfo=timezone.utc) + \
                    timedelta(minutes=minutes * i)
    return None


def detect(dist: District, records: list[DmaDay], metrics: list[DayMetrics], balance: WaterBalance,
           network: Network, siv_per_day: float, real_per_day: float) -> list[Detection]:
    detections: list[Detection] = []
    series_metrics = [m for m in metrics if m.has_series]
    completeness = statistics.fmean([m.completeness for m in metrics]) if metrics else 1.0
    unusable = sum(1 for m in series_metrics if m.mnf_lps is None)

    # ---- apparent-loss detections (balance based, always evaluated) ----- #
    under_share = float(balance.apparent_losses.customer_meter_under_registration_m3 /
                        balance.system_input_volume_m3) if balance.system_input_volume_m3 > 0 else 0.0
    if under_share >= settings.under_registration_share and \
            balance.volume_weighted_under_registration >= settings.under_registration_rate:
        volume = float(balance.apparent_losses.customer_meter_under_registration_m3) / max(1, balance.days)
        detections.append(Detection(
            detection_type=DetectionType.METER_UNDER_REGISTRATION,
            severity=_severity(volume, siv_per_day),
            confidence=round(min(0.99, under_share / settings.under_registration_share * 0.55), 3),
            start_utc=None, estimated_flow_lps=round(volume / 86.4, 3),
            estimated_volume_m3_day=round(volume, 2),
            evidence={"under_registration_share_of_siv": round(under_share, 4),
                      "volume_weighted_under_registration": round(balance.volume_weighted_under_registration, 4),
                      "old_class_meters": sum(r.meter_count for r in network.register[dist.district_id]
                                              if r.meter_class.startswith("CLASS_A")
                                              or r.meter_class.startswith("CLASS_B"))},
            recommendation="Run a meter accuracy test campaign on the class A/B cohorts and replace them."))

    unauth_share = float(balance.apparent_losses.unauthorised_consumption_m3 /
                         balance.system_input_volume_m3) if balance.system_input_volume_m3 > 0 else 0.0
    if unauth_share >= settings.unauthorised_share:
        volume = float(balance.apparent_losses.unauthorised_consumption_m3) / max(1, balance.days)
        detections.append(Detection(
            detection_type=DetectionType.UNAUTHORISED_CONSUMPTION,
            severity=_severity(volume, siv_per_day),
            confidence=round(min(0.99, unauth_share / settings.unauthorised_share * 0.5), 3),
            start_utc=None, estimated_flow_lps=round(volume / 86.4, 3),
            estimated_volume_m3_day=round(volume, 2),
            evidence={"unauthorised_share_of_siv": round(unauth_share, 4),
                      "enforcement_estimate_m3_day": dist.unauthorised_consumption_estimate_m3_day},
            recommendation="Daytime consumption is unexplained by the register: run a door-to-door "
                           "illegal-connection survey and reconcile the billing round."))

    # ---- pressure transients -------------------------------------------- #
    steps = [m.max_cp_step_m for m in series_metrics if m.max_cp_step_m is not None]
    if steps and max(steps) >= settings.pressure_step_m:
        worst = max(steps)
        when = None
        for record, metric in zip(records, metrics):
            if metric.max_cp_step_m is not None and metric.max_cp_step_m >= settings.pressure_step_m \
                    and record.pressure_cp_m:
                cp = record.pressure_cp_m
                index = max(range(1, len(cp)), key=lambda i: abs(cp[i] - cp[i - 1]))
                when = datetime.combine(record.date, time_of_day(0, 0), tzinfo=timezone.utc) + \
                    timedelta(minutes=(1440 // len(cp)) * index)
                break
        detections.append(Detection(
            detection_type=DetectionType.PRESSURE_TRANSIENT,
            severity=Severity.HIGH if worst >= 2 * settings.pressure_step_m else Severity.MEDIUM,
            confidence=round(min(0.99, worst / (2 * settings.pressure_step_m)), 3),
            start_utc=when, estimated_flow_lps=None, estimated_volume_m3_day=None,
            evidence={"max_15_minute_pressure_step_m": round(worst, 2),
                      "critical_point_min_m": round(min(m.cp_min_m for m in metrics), 2)},
            recommendation="Download the high-speed logger, check pump control and valve operation; "
                           "transients fatigue joints and create new leaks."))

    # ---- telemetry completeness ------------------------------------------ #
    if completeness < settings.min_data_completeness or unusable >= 2:
        when = None
        for record in records:
            for meter in record.inlet_meters:
                if meter.series_lps and any(v is None for v in meter.series_lps):
                    index = next(i for i, v in enumerate(meter.series_lps) if v is None)
                    when = datetime.combine(record.date, time_of_day(0, 0), tzinfo=timezone.utc) + \
                        timedelta(minutes=(1440 // len(meter.series_lps)) * index)
                    break
            if when:
                break
        detections.append(Detection(
            detection_type=DetectionType.DATA_GAP,
            severity=Severity.MEDIUM if completeness < 0.9 else Severity.LOW,
            confidence=round(min(0.99, (1 - completeness) / max(1e-6, 1 - settings.min_data_completeness) * 0.5), 3),
            start_utc=when, estimated_flow_lps=None, estimated_volume_m3_day=None,
            evidence={"completeness": round(completeness, 4),
                      "days_without_a_usable_night_window": unusable},
            recommendation="Flow data is incomplete, so the balance and the night-flow estimate are "
                           "low confidence. Fix the logger or the telemetry link before acting."))
        return detections

    # ---- night-flow step and trend ---------------------------------------- #
    mnf_values = [m.mnf_lps for m in series_metrics]
    usable = [v for v in mnf_values if v is not None]
    if len(usable) < settings.recent_days + settings.min_baseline_days:
        return detections
    current = statistics.median(usable[-settings.recent_days:])
    baseline = statistics.median(usable[:-settings.recent_days])
    change = current - baseline
    threshold = max(settings.step_change_lps, settings.step_change_fraction * baseline)
    jumps = [abs(usable[i] - usable[i - 1]) for i in range(1, len(usable))]
    abruptness = (max(jumps) / abs(change)) if abs(change) > 1e-9 else 0.0
    abrupt_step = abs(change) >= threshold and abruptness >= settings.step_abruptness

    if abrupt_step and change > 0:
        volume = change * 86.4
        start = locate_step_start(records, metrics, settings.recent_days, change)
        detections.append(Detection(
            detection_type=DetectionType.BURST,
            severity=_severity(volume, siv_per_day),
            confidence=round(min(0.99, 0.5 + 0.5 * min(1.0, change / max(threshold, 1e-6) - 1.0)), 3),
            start_utc=start, estimated_flow_lps=round(change, 3), estimated_volume_m3_day=round(volume, 2),
            evidence={"baseline_mnf_lps": round(baseline, 3), "current_mnf_lps": round(current, 3),
                      "step_lps": round(change, 3), "threshold_lps": round(threshold, 3),
                      "abruptness": round(abruptness, 3)},
            recommendation="Unreported burst running overnight: send a correlator or step-test crew now, "
                           "the run time is the cost."))
    elif abrupt_step and change < 0:
        repaired = network.repairs_in_window(dist.district_id, records[0].date, records[-1].date)
        if repaired:
            leak = max(repaired, key=lambda l: l.estimated_flow_m3_day)
            detections.append(Detection(
                detection_type=DetectionType.REPAIRED_LEAK,
                severity=Severity.INFO,
                confidence=round(min(0.99, 0.6 + 0.4 * min(1.0, abs(change) / max(threshold, 1e-6) - 1.0)), 3),
                start_utc=leak.repaired_utc, estimated_flow_lps=round(abs(change), 3),
                estimated_volume_m3_day=round(abs(change) * 86.4, 2),
                evidence={"baseline_mnf_lps": round(baseline, 3), "current_mnf_lps": round(current, 3),
                          "step_lps": round(change, 3), "leak_id": leak.leak_id,
                          "leak_estimated_flow_m3_day": leak.estimated_flow_m3_day},
                recommendation="Night flow fell in step with a logged repair: rebaseline the DMA and "
                               "close the job."))

    if not abrupt_step:
        siv_values = [float(m.siv_m3) for m in series_metrics]
        billed_values = [float(m.billed_m3) for m in series_metrics]
        mnf_volumes: list[float | None] = [None if v is None else v * 86.4 for v in mnf_values]
        mean_siv = statistics.fmean(siv_values) if siv_values else 0.0
        d_siv = half_window_change([float(v) for v in siv_values])
        rise = d_siv / mean_siv if mean_siv > 0 else 0.0
        if rise >= settings.trend_rise_fraction and d_siv > 0:
            d_billed = half_window_change(billed_values)
            d_night = half_window_change(mnf_volumes)
            explained_demand = d_billed / d_siv
            explained_night = d_night / d_siv
            evidence = {"system_input_rise_pct": round(100 * rise, 2),
                        "rise_m3_day": round(d_siv, 1),
                        "explained_by_billed_demand": round(explained_demand, 3),
                        "explained_by_night_flow": round(explained_night, 3),
                        "mnf_change_lps": round(change, 3)}
            if explained_demand >= settings.demand_explained_fraction:
                detections.append(Detection(
                    detection_type=DetectionType.SEASONAL_DEMAND, severity=Severity.INFO,
                    confidence=round(min(0.99, explained_demand), 3), start_utc=None,
                    estimated_flow_lps=round(d_siv / 86.4, 3), estimated_volume_m3_day=round(d_siv, 2),
                    evidence=evidence,
                    recommendation="The inlet rise is matched by billed consumption and the night flow is "
                                   "flat: real demand, not leakage. Do not dispatch a crew."))
            elif explained_night >= settings.night_explained_fraction:
                volume = max(d_siv, d_night)
                detections.append(Detection(
                    detection_type=DetectionType.GRADUAL_LEAK,
                    severity=_severity(volume, siv_per_day),
                    confidence=round(min(0.99, 0.5 + 0.5 * explained_night), 3),
                    start_utc=datetime.combine(series_metrics[0].day, time_of_day(0, 0), tzinfo=timezone.utc),
                    estimated_flow_lps=round(volume / 86.4, 3), estimated_volume_m3_day=round(volume, 2),
                    evidence=evidence,
                    recommendation="Night flow is rising with the inlet: background leakage is growing. "
                                   "Schedule a night-flow sweep or acoustic survey."))
            else:
                detections.append(Detection(
                    detection_type=DetectionType.SENSOR_DRIFT,
                    severity=Severity.MEDIUM, confidence=round(min(0.99, 0.5 + 0.5 * (1 - explained_night)), 3),
                    start_utc=datetime.combine(series_metrics[0].day, time_of_day(0, 0), tzinfo=timezone.utc),
                    estimated_flow_lps=round(d_siv / 86.4, 3), estimated_volume_m3_day=round(d_siv, 2),
                    evidence=evidence,
                    recommendation="The inlet reading is rising proportionally across the whole day while "
                                   "neither billed demand nor night flow moved: verify the inlet meter "
                                   "against a clamp-on or insertion check before trusting the balance."))
        elif change >= threshold:
            detections.append(Detection(
                detection_type=DetectionType.GRADUAL_LEAK,
                severity=_severity(change * 86.4, siv_per_day),
                confidence=round(min(0.99, 0.4 + 0.3 * change / max(threshold, 1e-6)), 3),
                start_utc=datetime.combine(series_metrics[0].day, time_of_day(0, 0), tzinfo=timezone.utc),
                estimated_flow_lps=round(change, 3), estimated_volume_m3_day=round(change * 86.4, 2),
                evidence={"baseline_mnf_lps": round(baseline, 3), "current_mnf_lps": round(current, 3),
                          "step_lps": round(change, 3), "abruptness": round(abruptness, 3)},
                recommendation="Night flow is drifting upward without a step: schedule a night-flow sweep."))
    return detections


# --------------------------------------------------------------------------- #
# District analysis                                                           #
# --------------------------------------------------------------------------- #
def analyse(network: Network, dist: District, records: list[DmaDay]) -> DistrictBalance:
    metrics = [day_metrics(r, dist) for r in records]
    days = len(records)
    siv = sum((m.siv_m3 for m in metrics), Decimal("0"))
    billed_metered = sum((r.billed_metered_m3 for r in records), Decimal("0"))
    billed_unmetered = sum((r.billed_unmetered_m3 for r in records), Decimal("0"))
    unbilled_metered = sum((r.unbilled_metered_m3 for r in records), Decimal("0"))
    unbilled_unmetered = sum((r.unbilled_unmetered_m3 for r in records), Decimal("0"))
    authorised_total = billed_metered + billed_unmetered + unbilled_metered + unbilled_unmetered

    # IWA/AWWA M36 apparent losses.
    error_rate = Decimal(str(dist.data_handling_error_rate))
    under_rate = Decimal(str(network.under_registration(dist.district_id)))
    reading = q3(billed_metered / (Decimal("1") - error_rate)) if error_rate < 1 else billed_metered
    data_errors = q3(reading - billed_metered)
    under_registration = q3(reading / (Decimal("1") - under_rate) - reading) if under_rate < 1 else Decimal("0")
    default_unauth = q3(Decimal(str(settings.unauthorised_default_fraction)) * siv)
    estimate_unauth = q3(Decimal(str(dist.unauthorised_consumption_estimate_m3_day)) * days)
    unauthorised = max(default_unauth, estimate_unauth)
    apparent_total = under_registration + unauthorised + data_errors
    real_losses = siv - authorised_total - apparent_total
    residual = siv - (authorised_total + apparent_total + real_losses)

    balance = WaterBalance(
        days=days, system_input_volume_m3=siv,
        authorised_consumption=AuthorisedConsumption(
            billed_metered_m3=billed_metered, billed_unmetered_m3=billed_unmetered,
            unbilled_metered_m3=unbilled_metered, unbilled_unmetered_m3=unbilled_unmetered,
            total_m3=authorised_total),
        apparent_losses=ApparentLosses(
            customer_meter_under_registration_m3=under_registration,
            unauthorised_consumption_m3=unauthorised,
            systematic_data_handling_errors_m3=data_errors, total_m3=apparent_total),
        real_losses_m3=real_losses, water_losses_m3=apparent_total + real_losses,
        revenue_water_m3=billed_metered + billed_unmetered,
        non_revenue_water_m3=siv - (billed_metered + billed_unmetered),
        reconciliation_residual_m3=residual, reconciles=residual == Decimal("0"),
        volume_weighted_under_registration=round(float(under_rate), 6),
        data_handling_error_rate=dist.data_handling_error_rate)

    siv_per_day = float(siv) / days if days else 0.0
    real_per_day = float(real_losses) / days if days else 0.0

    # ---- night flow ------------------------------------------------------ #
    series_metrics = [m for m in metrics if m.has_series]
    usable = [m.mnf_lps for m in series_metrics if m.mnf_lps is not None]
    ndfs = [m.night_day_factor for m in series_metrics if m.night_day_factor is not None]
    ndf = statistics.fmean(ndfs) if ndfs else None
    mean_mnf = statistics.fmean(usable) if usable else None
    baseline = current = change = change_pct = None
    if len(usable) >= settings.recent_days + settings.min_baseline_days:
        current = statistics.median(usable[-settings.recent_days:])
        baseline = statistics.median(usable[:-settings.recent_days])
        change = current - baseline
        change_pct = 100 * change / baseline if baseline > 0 else None
    net_night = (mean_mnf - dist.legitimate_night_use_lps) if mean_mnf is not None else None
    leakage_estimate = (max(0.0, net_night) * 3.6 * ndf) if (net_night is not None and ndf) else None
    variance = (100 * (leakage_estimate - real_per_day) / real_per_day) \
        if (leakage_estimate is not None and real_per_day > 0) else None

    night = NightFlow(
        window=f"{settings.night_window_start_hour:02d}:00-{settings.night_window_end_hour:02d}:00 UTC",
        usable_days=len(usable),
        mean_mnf_lps=round(mean_mnf, 3) if mean_mnf is not None else None,
        baseline_mnf_lps=round(baseline, 3) if baseline is not None else None,
        current_mnf_lps=round(current, 3) if current is not None else None,
        mnf_change_lps=round(change, 3) if change is not None else None,
        mnf_change_pct=round(change_pct, 2) if change_pct is not None else None,
        legitimate_night_use_lps=dist.legitimate_night_use_lps,
        net_night_flow_lps=round(net_night, 3) if net_night is not None else None,
        night_day_factor_hours=round(ndf, 3) if ndf else None,
        leakage_estimate_m3_day=round(leakage_estimate, 2) if leakage_estimate is not None else None,
        top_down_real_losses_m3_day=round(real_per_day, 2),
        bottom_up_variance_pct=round(variance, 2) if variance is not None else None,
        daily_mnf=[{"date": m.day.isoformat(),
                    "mnf_lps": round(m.mnf_lps, 3) if m.mnf_lps is not None else None}
                   for m in series_metrics])

    # ---- performance indicators ------------------------------------------ #
    pressure = statistics.fmean([m.azp_mean_m for m in metrics]) if metrics else 0.0
    cp_min = min(m.cp_min_m for m in metrics) if metrics else 0.0
    uarl = uarl_litres_day(dist.mains_length_km, dist.connections_total,
                           dist.private_pipe_length_km, pressure)
    carl = real_per_day * 1000.0
    ili = carl / uarl if uarl > 0 else 0.0
    notes: list[str] = []
    if dist.connection_density_per_km < settings.uarl_min_connection_density:
        notes.append(f"connection density {dist.connection_density_per_km}/km is below the "
                     f"{settings.uarl_min_connection_density}/km validity limit of the UARL formula")
    if pressure < settings.uarl_min_pressure_m:
        notes.append(f"average pressure {pressure:.1f} m is below the "
                     f"{settings.uarl_min_pressure_m} m validity limit of the UARL formula")
    performance = Performance(
        average_operating_pressure_m=round(pressure, 2),
        uarl_litres_day=round(uarl, 1), carl_litres_day=round(carl, 1),
        infrastructure_leakage_index=round(ili, 3), ili_band=ili_band(ili),
        uarl_formula_valid=not notes, uarl_validity_notes=notes,
        litres_per_connection_per_day=round(carl / dist.connections_total, 2),
        litres_per_connection_per_day_per_m=round(carl / dist.connections_total / pressure, 4)
        if pressure > 0 else 0.0,
        real_losses_m3_per_km_mains_day=round(real_per_day / dist.mains_length_km, 3),
        connection_density_per_km=dist.connection_density_per_km)

    # ---- value ------------------------------------------------------------ #
    tariff = network.weighted_tariff(dist)
    nrw_volume = balance.non_revenue_water_m3
    nrw_pct = float(nrw_volume / siv) if siv > 0 else 0.0
    real_value = money(real_losses * network.marginal_cost)
    apparent_value = money(apparent_total * tariff)
    unbilled_value = money((unbilled_metered + unbilled_unmetered) * network.marginal_cost)
    nrw_value = money(real_value + apparent_value + unbilled_value)
    nrw = NrwValue(
        non_revenue_water_pct=round(100 * nrw_pct, 2), loss_band=loss_band(nrw_pct),
        weighted_retail_tariff_per_m3=tariff, marginal_cost_per_m3=network.marginal_cost,
        real_loss_value=real_value, apparent_loss_value=apparent_value,
        unbilled_authorised_value=unbilled_value, non_revenue_water_value=nrw_value,
        non_revenue_water_value_per_year=money(nrw_value / Decimal(days) * Decimal("365")) if days else
        Decimal("0.00"))

    # ---- economic level of leakage ---------------------------------------- #
    survey = network.interventions.get("ACOUSTIC_SURVEY")
    intervention_cost = Decimal("0")
    if survey is not None:
        intervention_cost = money(survey.fixed_cost
                                  + survey.cost_per_km_mains * Decimal(str(dist.mains_length_km))
                                  + survey.cost_per_km2_area * Decimal(str(dist.area_km2)))
    rate_of_rise = dist.rate_of_rise_m3_per_day_per_year
    value_per_m3 = float(network.marginal_cost)
    denominator = 182.5 * rate_of_rise * value_per_m3
    eif_years = math.sqrt(float(intervention_cost) / denominator) if denominator > 0 else 0.0
    uarl_m3_day = uarl / 1000.0
    ell = uarl_m3_day + rate_of_rise * eif_years / 2.0
    open_flow = sum(l.estimated_flow_m3_day for l in network.open_leaks(dist.district_id))
    recoverable = max(0.0, real_per_day - ell)
    economics = LeakageEconomics(
        rate_of_rise_m3_day_per_year=rate_of_rise, intervention_cost=intervention_cost,
        economic_intervention_frequency_months=round(eif_years * 12, 1),
        economic_level_of_leakage_m3_day=round(ell, 2), real_losses_m3_day=round(real_per_day, 2),
        recoverable_losses_m3_day=round(recoverable, 2),
        recoverable_value_per_year=money(Decimal(str(recoverable)) * Decimal("365") * network.marginal_cost),
        open_leak_flow_m3_day=round(open_flow, 2))

    # ---- pressure management headroom -------------------------------------- #
    prv = network.prvs.get(dist.prv_id) if dist.prv_id else None
    applied = network.pressure_reduction.get(dist.district_id, 0.0)
    min_service = dist.minimum_service_pressure_m or settings.min_service_pressure_m
    headroom = min(settings.max_pressure_reduction_m, max(0.0, cp_min - applied - min_service))
    if prv is not None and prv.controllable:
        headroom = min(headroom, max(0.0, prv.current_set_point_m - prv.min_set_point_m))
    else:
        headroom = 0.0
    factor = favad_factor(pressure - applied - headroom, pressure - applied, dist.n1_exponent) \
        if headroom >= settings.min_pressure_reduction_m else 1.0
    saving = max(0.0, real_per_day * (1 - factor))
    pressure_block = PressureLeakage(
        n1_exponent=dist.n1_exponent, prv_id=dist.prv_id,
        prv_controllable=bool(prv and prv.controllable),
        current_set_point_m=round(prv.current_set_point_m - applied, 2) if prv else None,
        average_zone_pressure_m=round(pressure - applied, 2),
        critical_point_min_m=round(cp_min - applied, 2), minimum_service_pressure_m=min_service,
        service_pressure_compliant=(cp_min - applied) >= min_service,
        feasible_reduction_m=round(headroom if headroom >= settings.min_pressure_reduction_m else 0.0, 2),
        projected_leakage_reduction_pct=round(100 * (1 - factor), 2),
        projected_saving_m3_day=round(saving, 2),
        critical_point_after_m=round(cp_min - applied - (headroom if headroom >= settings.min_pressure_reduction_m
                                                         else 0.0), 2))

    detections = detect(dist, records, metrics, balance, network, siv_per_day, real_per_day)

    completeness = statistics.fmean([m.completeness for m in metrics]) if metrics else 1.0
    quality = DataQuality(
        completeness_pct=round(100 * completeness, 2), days_in_window=days,
        days_with_series=len(series_metrics),
        days_with_unusable_night_window=sum(1 for m in series_metrics if m.mnf_lps is None),
        flags=sorted({flag for m in metrics for flag in m.flags}))

    committed = list(network.committed_by_district.get(dist.district_id, []))
    recovery = network.committed_recovery.get(dist.district_id, 0.0)
    after = max(uarl_m3_day, real_per_day - recovery)
    projection = ForwardProjection(
        committed_recovery_m3_day=round(recovery, 2), pressure_reduction_m=round(applied, 2),
        real_losses_after_m3_day=round(after, 2),
        critical_point_after_m=round(cp_min - applied, 2),
        service_pressure_compliant_after=(cp_min - applied) >= min_service,
        ili_after=round(after * 1000.0 / uarl, 3) if uarl > 0 else 0.0)

    return DistrictBalance(
        district_id=dist.district_id, name=dist.name, region=dist.region,
        date_from=records[0].date, date_to=records[-1].date,
        connections={"household": dist.household_connections, "commercial": dist.commercial_connections,
                     "industrial": dist.industrial_connections, "total": dist.connections_total},
        mains_length_km=dist.mains_length_km, private_pipe_length_km=dist.private_pipe_length_km,
        water_balance=balance,
        per_day={"system_input_volume_m3": round(siv_per_day, 2),
                 "authorised_consumption_m3": round(float(authorised_total) / days, 2) if days else 0.0,
                 "apparent_losses_m3": round(float(apparent_total) / days, 2) if days else 0.0,
                 "real_losses_m3": round(real_per_day, 2),
                 "non_revenue_water_m3": round(float(nrw_volume) / days, 2) if days else 0.0},
        night_flow=night, performance=performance, nrw=nrw, economics=economics,
        pressure_leakage=pressure_block, detections=detections, data_quality=quality,
        committed_actions=committed, forward_projection=projection)


# --------------------------------------------------------------------------- #
# Crew scheduling                                                             #
# --------------------------------------------------------------------------- #
def crew_windows(crew: Crew, start: datetime, end: datetime, night_only: bool) -> list[tuple[datetime, datetime]]:
    """Shift occurrences for one crew inside the planning window."""
    out: list[tuple[datetime, datetime]] = []
    unavailable = set(crew.unavailable_dates)
    day = (start - timedelta(days=1)).date()
    while day <= end.date():
        if day not in unavailable:
            shift_start = datetime.combine(day, time_of_day(crew.shift_start_hour), tzinfo=timezone.utc)
            shift_end = shift_start + timedelta(hours=crew.shift_length_hours)
            pieces = [(shift_start, shift_end)]
            if night_only:
                pieces = []
                for offset in (0, 1):
                    night_day = day + timedelta(days=offset)
                    night_start = datetime.combine(night_day, time_of_day(settings.step_test_window_start_hour),
                                                   tzinfo=timezone.utc)
                    night_end = datetime.combine(night_day, time_of_day(0), tzinfo=timezone.utc) + \
                        timedelta(hours=settings.step_test_window_end_hour)
                    lo, hi = max(shift_start, night_start), min(shift_end, night_end)
                    if hi > lo:
                        pieces.append((lo, hi))
            for lo, hi in pieces:
                lo, hi = max(lo, start), min(hi, end)
                if hi > lo:
                    out.append((lo, hi))
        day += timedelta(days=1)
    out.sort()
    return out


def earliest_slot(crew: Crew, windows: list[tuple[datetime, datetime]], booked: list[CommittedAction],
                  hours_by_day: dict[date, float], duration: timedelta) -> datetime | None:
    granularity = timedelta(minutes=settings.scheduling_granularity_minutes)
    mine = [b for b in booked if b.crew_id == crew.crew_id]
    for lo, hi in windows:
        cursor = lo
        while cursor + duration <= hi:
            conflicts = [b for b in mine if cursor < b.end_utc and b.start_utc < cursor + duration]
            if conflicts:
                cursor = max(b.end_utc for b in conflicts)
                remainder = (cursor - lo) % granularity
                if remainder:
                    cursor += granularity - remainder
                continue
            used = hours_by_day.get(cursor.date(), 0.0)
            if used + duration.total_seconds() / 3600 > crew.max_hours_per_day + 1e-9:
                break
            return cursor
    return None


# --------------------------------------------------------------------------- #
# Planner                                                                     #
# --------------------------------------------------------------------------- #
class Candidate(BaseModel):
    district_id: str
    code: str
    raw_recovery_m3_day: float
    base_cost: Decimal
    leak_id: str | None = None
    prv_id: str | None = None
    reduction_m: float = 0.0
    azp_before_m: float = 0.0
    cp_before_m: float = 0.0
    min_service_m: float = 0.0
    factor: float = 1.0
    rationale: str = ""


def build_candidates(network: Network, view: DistrictBalance, dist: District, req: InvestigateRequest,
                     min_service: float) -> tuple[list[Candidate], list[SkippedCandidate]]:
    candidates: list[Candidate] = []
    skipped: list[SkippedCandidate] = []
    real_day = view.economics.real_losses_m3_day
    open_leaks = network.open_leaks(dist.district_id)
    known_flow = sum(l.estimated_flow_m3_day for l in open_leaks)
    unreported = max(0.0, view.economics.recoverable_losses_m3_day - known_flow)

    if req.allow_surveys:
        for code, spec in network.interventions.items():
            if code in ("PRESSURE_MANAGEMENT", "DIRECT_REPAIR"):
                continue
            recovery = unreported * spec.find_fraction
            cost = spec.fixed_cost + spec.cost_per_km_mains * Decimal(str(dist.mains_length_km)) + \
                spec.cost_per_km2_area * Decimal(str(dist.area_km2))
            if recovery <= 0.01:
                skipped.append(SkippedCandidate(district_id=dist.district_id, intervention=code,
                                                reason="NO_RECOVERABLE_VOLUME",
                                                detail=f"unreported pool {unreported:.2f} m3/day"))
                continue
            candidates.append(Candidate(
                district_id=dist.district_id, code=code, raw_recovery_m3_day=recovery, base_cost=money(cost),
                rationale=f"locates {int(spec.find_fraction * 100)} % of an unreported pool of "
                          f"{unreported:.1f} m3/day (ILI {view.performance.infrastructure_leakage_index})"))

    if req.allow_pressure_management:
        prv = network.prvs.get(dist.prv_id) if dist.prv_id else None
        spec = network.interventions.get("PRESSURE_MANAGEMENT")
        if spec is None or prv is None:
            skipped.append(SkippedCandidate(district_id=dist.district_id, intervention="PRESSURE_MANAGEMENT",
                                            reason="NO_PRV", detail="the district has no pressure-reducing valve"))
        elif not prv.controllable:
            skipped.append(SkippedCandidate(district_id=dist.district_id, intervention="PRESSURE_MANAGEMENT",
                                            reason="PRV_NOT_CONTROLLABLE", detail=f"{prv.prv_id} is fixed"))
        else:
            applied = network.pressure_reduction.get(dist.district_id, 0.0)
            cp_now = view.pressure_leakage.critical_point_min_m
            azp_now = view.pressure_leakage.average_zone_pressure_m
            headroom = min(settings.max_pressure_reduction_m,
                           max(0.0, cp_now - min_service),
                           max(0.0, prv.current_set_point_m - applied - prv.min_set_point_m))
            if headroom < settings.min_pressure_reduction_m:
                skipped.append(SkippedCandidate(
                    district_id=dist.district_id, intervention="PRESSURE_MANAGEMENT",
                    reason="PRESSURE_CONSTRAINT",
                    detail=f"critical point {cp_now:.1f} m leaves {headroom:.1f} m above the "
                           f"{min_service:.1f} m service minimum"))
            else:
                factor = favad_factor(azp_now - headroom, azp_now, dist.n1_exponent)
                recovery = max(0.0, real_day * (1 - factor))
                cost = spec.fixed_cost
                candidates.append(Candidate(
                    district_id=dist.district_id, code="PRESSURE_MANAGEMENT", raw_recovery_m3_day=recovery,
                    base_cost=money(cost), prv_id=prv.prv_id, reduction_m=round(headroom, 2),
                    azp_before_m=azp_now, cp_before_m=cp_now, min_service_m=min_service, factor=factor,
                    rationale=f"drop {prv.prv_id} by {headroom:.1f} m (N1 = {dist.n1_exponent}), "
                              f"critical point lands at {cp_now - headroom:.1f} m"))

    if req.allow_repairs:
        spec = network.interventions.get("DIRECT_REPAIR")
        for leak in sorted(open_leaks, key=lambda l: -l.estimated_flow_m3_day):
            if spec is None:
                break
            run_time = leak.awareness_days + leak.location_days + leak.repair_days
            candidates.append(Candidate(
                district_id=dist.district_id, code="DIRECT_REPAIR",
                raw_recovery_m3_day=leak.estimated_flow_m3_day,
                base_cost=money(leak.repair_cost + spec.fixed_cost), leak_id=leak.leak_id,
                rationale=f"{leak.leak_type} reported {leak.reported_utc.date().isoformat()}, "
                          f"{leak.estimated_flow_lps} L/s, run time {run_time:.1f} days and counting"))
    return candidates, skipped


def plan_investigation(network: Network, req: InvestigateRequest, actor: str) -> InvestigateResponse:
    window_start = req.window_start_utc or datetime.combine(
        network.as_of + timedelta(days=1), time_of_day(0, 0), tzinfo=timezone.utc)
    window_end = window_start + timedelta(hours=req.window_hours)
    horizon = req.benefit_horizon_days or network.default_horizon
    value_per_m3 = req.water_value_per_m3 or network.marginal_cost
    min_service_override = req.min_service_pressure_m

    if req.district_ids:
        unknown = [d for d in req.district_ids if d not in network.districts]
        if unknown:
            raise api_error(404, "DISTRICT_NOT_FOUND", "Unknown district ids.", {"unknown": unknown})
        scope = [network.districts[d] for d in req.district_ids]
    else:
        scope = [d for d in network.districts.values()
                 if req.region is None or d.region.upper() == req.region.upper()]
        if not scope:
            raise api_error(404, "NO_DISTRICTS_IN_SCOPE", "No districts match the requested scope.",
                            {"region": req.region})
    if len(scope) > settings.max_districts_per_request:
        raise api_error(413, "SCOPE_TOO_LARGE",
                        f"At most {settings.max_districts_per_request} districts per request.",
                        {"requested": len(scope)})

    if req.mode == "COMMIT":
        clash = [d.district_id for d in scope if network.committed_by_district.get(d.district_id)]
        if clash:
            raise api_error(409, "ACTION_ALREADY_COMMITTED",
                            "These districts already carry a committed investigation plan.",
                            {"districts": clash[:20],
                             "task_ids": [a.task_id for d in clash
                                          for a in network.committed_by_district[d]][:20]})

    views: dict[str, DistrictBalance] = {}
    candidates: list[Candidate] = []
    skipped: list[SkippedCandidate] = []
    for dist in scope:
        records = network.days.get(dist.district_id, [])
        if not records:
            skipped.append(SkippedCandidate(district_id=dist.district_id, intervention="ALL",
                                            reason="NO_DATA", detail="no district-day records in the dataset"))
            continue
        view = analyse(network, dist, records)
        views[dist.district_id] = view
        min_service = min_service_override if min_service_override is not None \
            else view.pressure_leakage.minimum_service_pressure_m
        found, missed = build_candidates(network, view, dist, req, min_service)
        candidates.extend(found)
        skipped.extend(missed)

    # Physical ceiling per district: leakage can never be driven below the
    # unavoidable annual real losses.
    remaining: dict[str, float] = {}
    for did, view in views.items():
        uarl_day = view.performance.uarl_litres_day / 1000.0
        remaining[did] = max(0.0, view.economics.real_losses_m3_day - uarl_day)

    bookings = list(network.bookings)
    hours_by_crew_day: dict[tuple[str, date], float] = defaultdict(float)
    for booking in bookings:
        hours_by_crew_day[(booking.crew_id, booking.start_utc.date())] += \
            (booking.end_utc - booking.start_utc).total_seconds() / 3600

    def crew_rate(code: str) -> Decimal:
        spec = network.interventions[code]
        qualified = [c for c in network.crews.values() if spec.required_skill in c.skills]
        return min((c.hourly_cost for c in qualified), default=Decimal("0"))

    ranked: list[tuple[float, float, str, str, Candidate]] = []
    for cand in candidates:
        spec = network.interventions[cand.code]
        cost = money(cand.base_cost + crew_rate(cand.code) * Decimal(str(spec.crew_hours)))
        recovery = min(cand.raw_recovery_m3_day, remaining.get(cand.district_id, 0.0))
        if recovery <= 0.01:
            skipped.append(SkippedCandidate(district_id=cand.district_id, intervention=cand.code,
                                            reason="NO_RECOVERABLE_VOLUME",
                                            detail="leakage is already at the unavoidable level"))
            continue
        benefit = Decimal(str(recovery)) * Decimal(horizon) * value_per_m3
        ratio = float(benefit / cost) if cost > 0 else 0.0
        ranked.append((-ratio, -float(benefit - cost), cand.district_id, cand.code, cand))
    ranked.sort(key=lambda row: (row[0], row[1], row[2], row[3]))

    tasks: list[PlannedTask] = []
    spend = Decimal("0")
    survey_done: set[str] = set()
    pressure_done: set[str] = set()
    repaired: set[str] = set()
    for _, _, _, _, cand in ranked:
        if len(tasks) >= req.max_tasks:
            skipped.append(SkippedCandidate(district_id=cand.district_id, intervention=cand.code,
                                            reason="MAX_TASKS", detail=f"plan is capped at {req.max_tasks} tasks"))
            continue
        if cand.code not in ("PRESSURE_MANAGEMENT", "DIRECT_REPAIR"):
            if cand.district_id in survey_done:
                skipped.append(SkippedCandidate(district_id=cand.district_id, intervention=cand.code,
                                                reason="SUPERSEDED",
                                                detail="a better-value survey is already planned for this district"))
                continue
        if cand.code == "PRESSURE_MANAGEMENT" and cand.district_id in pressure_done:
            continue
        if cand.code == "DIRECT_REPAIR" and cand.leak_id in repaired:
            continue

        recovery = min(cand.raw_recovery_m3_day, remaining.get(cand.district_id, 0.0))
        if recovery <= 0.01:
            skipped.append(SkippedCandidate(district_id=cand.district_id, intervention=cand.code,
                                            reason="NO_RECOVERABLE_VOLUME",
                                            detail="earlier tasks already recover this district's losses"))
            continue
        spec = network.interventions[cand.code]
        duration = timedelta(hours=spec.crew_hours)
        qualified = sorted((c for c in network.crews.values() if spec.required_skill in c.skills),
                           key=lambda c: (c.hourly_cost, c.crew_id))
        if not qualified:
            skipped.append(SkippedCandidate(district_id=cand.district_id, intervention=cand.code,
                                            reason="NO_QUALIFIED_CREW",
                                            detail=f"no crew holds {spec.required_skill}"))
            continue
        best: tuple[datetime, Crew] | None = None
        for crew in qualified:
            windows = crew_windows(crew, window_start, window_end, spec.night_only)
            slot = earliest_slot(crew, windows, bookings,
                                 {d: h for (cid, d), h in hours_by_crew_day.items() if cid == crew.crew_id},
                                 duration)
            if slot is not None and (best is None or slot < best[0]):
                best = (slot, crew)
        if best is None:
            skipped.append(SkippedCandidate(
                district_id=cand.district_id, intervention=cand.code,
                reason="NIGHT_WINDOW" if spec.night_only else "NO_CREW_SLOT",
                detail="no qualified crew has a free slot in the planning window"))
            continue
        start, crew = best
        cost = money(cand.base_cost + crew.hourly_cost * Decimal(str(spec.crew_hours)))
        benefit = money(Decimal(str(recovery)) * Decimal(horizon) * value_per_m3)
        payback = float(cost) / (recovery * 30.44 * float(value_per_m3)) if recovery > 0 and value_per_m3 > 0 \
            else float("inf")
        if req.max_payback_months is not None and payback > req.max_payback_months:
            skipped.append(SkippedCandidate(district_id=cand.district_id, intervention=cand.code,
                                            reason="PAYBACK_TOO_LONG",
                                            detail=f"payback {payback:.1f} months"))
            continue
        if spend + cost > req.budget:
            skipped.append(SkippedCandidate(district_id=cand.district_id, intervention=cand.code,
                                            reason="BUDGET_EXHAUSTED",
                                            detail=f"cost {cost} exceeds the remaining {req.budget - spend}"))
            continue

        task_id = f"WLT-{uuid.uuid5(req.request_id, f'{cand.district_id}:{cand.code}:{cand.leak_id}').hex[:10].upper()}"
        end = start + duration
        booking = CommittedAction(
            task_id=task_id, request_id=req.request_id, district_id=cand.district_id, intervention=cand.code,
            crew_id=crew.crew_id, start_utc=start, end_utc=end, cost=cost,
            expected_recovery_m3_day=round(recovery, 3), leak_id=cand.leak_id, prv_id=cand.prv_id,
            set_point_before_m=round(network.prvs[cand.prv_id].current_set_point_m
                                     - network.pressure_reduction.get(cand.district_id, 0.0), 2)
            if cand.prv_id else None,
            set_point_after_m=round(network.prvs[cand.prv_id].current_set_point_m
                                    - network.pressure_reduction.get(cand.district_id, 0.0) - cand.reduction_m, 2)
            if cand.prv_id else None,
            pressure_reduction_m=cand.reduction_m)
        bookings.append(booking)
        hours_by_crew_day[(crew.crew_id, start.date())] += spec.crew_hours
        spend += cost
        remaining[cand.district_id] = max(0.0, remaining.get(cand.district_id, 0.0) - recovery)
        if cand.code not in ("PRESSURE_MANAGEMENT", "DIRECT_REPAIR"):
            survey_done.add(cand.district_id)
        if cand.code == "PRESSURE_MANAGEMENT":
            pressure_done.add(cand.district_id)
        if cand.leak_id:
            repaired.add(cand.leak_id)
        dist = network.districts[cand.district_id]
        tasks.append(PlannedTask(
            task_id=task_id, district_id=cand.district_id, district_name=dist.name, intervention=cand.code,
            required_skill=spec.required_skill, night_only=spec.night_only, crew_id=crew.crew_id,
            crew_name=crew.name, start_utc=start, end_utc=end, duration_hours=spec.crew_hours, cost=cost,
            expected_recovery_m3_day=round(recovery, 3),
            expected_recovery_m3_horizon=round(recovery * horizon, 1),
            benefit_value=benefit, net_benefit=money(benefit - cost),
            benefit_cost_ratio=round(float(benefit / cost), 3) if cost > 0 else 0.0,
            payback_months=round(payback, 2), rationale=cand.rationale, leak_id=cand.leak_id,
            prv_id=cand.prv_id, set_point_before_m=booking.set_point_before_m,
            set_point_after_m=booking.set_point_after_m,
            azp_before_m=round(cand.azp_before_m, 2) if cand.prv_id else None,
            azp_after_m=round(cand.azp_before_m - cand.reduction_m, 2) if cand.prv_id else None,
            critical_point_after_m=round(cand.cp_before_m - cand.reduction_m, 2) if cand.prv_id else None,
            minimum_service_pressure_m=cand.min_service_m if cand.prv_id else None,
            leakage_reduction_factor=round(cand.factor, 4) if cand.prv_id else None))

    outcomes: list[DistrictOutcome] = []
    for did, view in sorted(views.items()):
        mine = [t for t in tasks if t.district_id == did]
        recovery = sum(t.expected_recovery_m3_day for t in mine)
        uarl_day = view.performance.uarl_litres_day / 1000.0
        residual = max(uarl_day, view.economics.real_losses_m3_day - recovery)
        outcomes.append(DistrictOutcome(
            district_id=did, name=view.name,
            real_losses_m3_day_before=view.economics.real_losses_m3_day,
            unavoidable_losses_m3_day=round(uarl_day, 2),
            economic_level_m3_day=view.economics.economic_level_of_leakage_m3_day,
            expected_recovery_m3_day=round(recovery, 2), residual_real_losses_m3_day=round(residual, 2),
            ili_before=view.performance.infrastructure_leakage_index,
            ili_after=round(residual * 1000.0 / view.performance.uarl_litres_day, 3)
            if view.performance.uarl_litres_day > 0 else 0.0,
            tasks=[t.task_id for t in mine],
            already_committed=bool(network.committed_by_district.get(did))))

    committed = req.mode == "COMMIT"
    if committed:
        network.bookings = bookings
        for task in tasks:
            action = next(b for b in bookings if b.task_id == task.task_id)
            network.committed_by_district[task.district_id].append(action)
            network.committed_recovery[task.district_id] += task.expected_recovery_m3_day
            if task.intervention == "PRESSURE_MANAGEMENT" and task.prv_id:
                network.pressure_reduction[task.district_id] += action.pressure_reduction_m
            if task.intervention == "DIRECT_REPAIR" and task.leak_id:
                leak = network.leaks[task.leak_id]
                network.leaks[task.leak_id] = leak.model_copy(update={"status": "SCHEDULED"})

    total_recovery = sum(t.expected_recovery_m3_day for t in tasks)
    total_before = sum(v.economics.real_losses_m3_day for v in views.values())
    return InvestigateResponse(
        request_id=req.request_id, idempotent_replay=False, mode=req.mode, committed=committed,
        window_start_utc=window_start, window_end_utc=window_end, budget=req.budget,
        total_cost=money(spend), budget_remaining=money(req.budget - spend), water_value_per_m3=value_per_m3,
        benefit_horizon_days=horizon,
        minimum_service_pressure_m=min_service_override if min_service_override is not None
        else settings.min_service_pressure_m,
        tasks=tasks, skipped=sorted(skipped, key=lambda s: (s.district_id, s.intervention)),
        district_outcomes=outcomes,
        totals={"districts_in_scope": len(scope), "tasks_scheduled": len(tasks),
                "expected_recovery_m3_day": round(total_recovery, 2),
                "expected_recovery_m3_horizon": round(total_recovery * horizon, 1),
                "real_losses_before_m3_day": round(total_before, 2),
                "residual_real_losses_m3_day": round(max(0.0, total_before - total_recovery), 2),
                "recovery_share_of_real_losses_pct": round(100 * total_recovery / total_before, 2)
                if total_before > 0 else 0.0,
                "total_benefit_value": str(money(sum((t.benefit_value for t in tasks), Decimal("0")))),
                "net_benefit_value": str(money(sum((t.net_benefit for t in tasks), Decimal("0")))),
                "crews_used": sorted({t.crew_id for t in tasks}),
                "night_tasks": sum(1 for t in tasks if t.night_only),
                "actor": actor})


# =========================================================================== #
# App wiring                                                                  #
# =========================================================================== #
class AppState:
    network: Network
    idempotency: IdempotencyCache
    started_at: datetime


state = AppState()


@asynccontextmanager
async def lifespan(_: FastAPI):
    raw = load_dataset(settings.dataset_path)
    state.network = Network(raw)
    state.idempotency = IdempotencyCache()
    state.started_at = utcnow()
    logger.info("Loaded %d district-days across %d districts", state.network.record_count,
                len(state.network.districts))
    yield


app = FastAPI(title=settings.app_name, version=settings.app_version, lifespan=lifespan,
              responses={401: {"model": ErrorEnvelope}, 422: {"model": ErrorEnvelope},
                         429: {"model": ErrorEnvelope}})
install_infra(app)


@app.get("/health", tags=["ops"])
def health() -> dict[str, Any]:
    first, last = state.network.window_bounds()
    return {"status": "ok", "version": settings.app_version,
            "district_days": state.network.record_count, "districts": len(state.network.districts),
            "crews": len(state.network.crews), "known_leaks": len(state.network.leaks),
            "as_of_date": state.network.as_of.isoformat(),
            "data_window": {"from": first.isoformat(), "to": last.isoformat()},
            "data_age_days": (utcnow().date() - last).days,
            "committed_tasks": len(state.network.bookings),
            "uptime_seconds": int((utcnow() - state.started_at).total_seconds())}


@app.get("/api/v1/dma/balance", response_model=BalancePage, tags=["balance"])
def dma_balance(
    _: Annotated[str, Depends(require_api_key)],
    district_id: Annotated[list[str] | None, Query(max_length=64)] = None,
    region: Annotated[str | None, Query(max_length=24)] = None,
    loss_band: Annotated[list[Literal["LOW", "MODERATE", "HIGH", "SEVERE"]] | None, Query()] = None,
    ili_band_filter: Annotated[list[Literal["A", "B", "C", "D"]] | None, Query(alias="ili_band")] = None,
    detection_type: Annotated[list[DetectionType] | None, Query()] = None,
    has_detections: Annotated[bool | None, Query()] = None,
    has_committed_actions: Annotated[bool | None, Query()] = None,
    min_mnf_change_lps: Annotated[float | None, Query(ge=-1000, le=1000)] = None,
    min_ili: Annotated[float | None, Query(ge=0, le=100)] = None,
    date_from: Annotated[date | None, Query()] = None,
    date_to: Annotated[date | None, Query()] = None,
    sort_by: Annotated[Literal["real_losses", "nrw_pct", "nrw_value", "ili", "litres_per_connection",
                               "mnf_change", "recoverable_value"], Query()] = "real_losses",
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=200)] = 25,
) -> BalancePage:
    network = state.network
    first, last = network.window_bounds()
    start = date_from or first
    end = date_to or last
    if start > end:
        raise api_error(422, "INVALID_DATE_RANGE", "date_from must not be after date_to.",
                        {"date_from": start.isoformat(), "date_to": end.isoformat()})
    wanted = {d.upper() for d in district_id} if district_id else None
    if wanted:
        unknown = sorted(wanted - set(network.districts))
        if unknown:
            raise api_error(404, "DISTRICT_NOT_FOUND", "Unknown district ids.", {"unknown": unknown})
    bands = set(loss_band) if loss_band else None
    ilis = set(ili_band_filter) if ili_band_filter else None
    types = set(detection_type) if detection_type else None

    rows: list[DistrictBalance] = []
    with network.lock:
        for did, dist in network.districts.items():
            if wanted and did not in wanted:
                continue
            if region and dist.region.upper() != region.upper():
                continue
            records = [r for r in network.days.get(did, []) if start <= r.date <= end]
            if not records:
                continue
            view = analyse(network, dist, records)
            if bands and view.nrw.loss_band not in bands:
                continue
            if ilis and view.performance.ili_band not in ilis:
                continue
            if types and not ({d.detection_type for d in view.detections} & types):
                continue
            if has_detections is not None and bool(view.detections) != has_detections:
                continue
            if has_committed_actions is not None and bool(view.committed_actions) != has_committed_actions:
                continue
            if min_mnf_change_lps is not None and (view.night_flow.mnf_change_lps is None
                                                   or view.night_flow.mnf_change_lps < min_mnf_change_lps):
                continue
            if min_ili is not None and view.performance.infrastructure_leakage_index < min_ili:
                continue
            rows.append(view)

    keys = {
        "real_losses": lambda v: (-v.economics.real_losses_m3_day, v.district_id),
        "nrw_pct": lambda v: (-v.nrw.non_revenue_water_pct, v.district_id),
        "nrw_value": lambda v: (-float(v.nrw.non_revenue_water_value), v.district_id),
        "ili": lambda v: (-v.performance.infrastructure_leakage_index, v.district_id),
        "litres_per_connection": lambda v: (-v.performance.litres_per_connection_per_day, v.district_id),
        "mnf_change": lambda v: (-(v.night_flow.mnf_change_lps if v.night_flow.mnf_change_lps is not None
                                   else -1e9), v.district_id),
        "recoverable_value": lambda v: (-float(v.economics.recoverable_value_per_year), v.district_id),
    }
    rows.sort(key=keys[sort_by])
    window, meta = paginate(rows, page, page_size)

    siv_total = sum((v.water_balance.system_input_volume_m3 for v in rows), Decimal("0"))
    nrw_total = sum((v.water_balance.non_revenue_water_m3 for v in rows), Decimal("0"))
    real_total = sum((v.water_balance.real_losses_m3 for v in rows), Decimal("0"))
    apparent_total = sum((v.water_balance.apparent_losses.total_m3 for v in rows), Decimal("0"))
    value_total = sum((v.nrw.non_revenue_water_value for v in rows), Decimal("0"))
    days = max((v.water_balance.days for v in rows), default=0)
    detection_counts: dict[str, int] = defaultdict(int)
    for view in rows:
        for found in view.detections:
            detection_counts[found.detection_type.value] += 1
    worst = sorted(rows, key=lambda v: -v.economics.real_losses_m3_day)[:5]
    summary = {
        "districts": len(rows), "days_in_window": days,
        "system_input_volume_m3": str(siv_total),
        "non_revenue_water_m3": str(nrw_total),
        "non_revenue_water_pct": round(100 * float(nrw_total / siv_total), 2) if siv_total > 0 else 0.0,
        "non_revenue_water_value": str(money(value_total)),
        "non_revenue_water_value_per_year": str(money(value_total / Decimal(days) * Decimal("365")))
        if days else "0.00",
        "real_losses_m3_day": round(float(real_total) / days, 2) if days else 0.0,
        "apparent_losses_m3_day": round(float(apparent_total) / days, 2) if days else 0.0,
        "balance_reconciles": all(v.water_balance.reconciles for v in rows),
        "mean_infrastructure_leakage_index": round(
            statistics.fmean([v.performance.infrastructure_leakage_index for v in rows]), 3) if rows else 0.0,
        "by_ili_band": {band: sum(1 for v in rows if v.performance.ili_band == band)
                        for band in ("A", "B", "C", "D")},
        "by_loss_band": {band: sum(1 for v in rows if v.nrw.loss_band == band)
                         for band in ("LOW", "MODERATE", "HIGH", "SEVERE")},
        "detections": dict(sorted(detection_counts.items())),
        "economic_level_of_leakage_m3_day": round(
            sum(v.economics.economic_level_of_leakage_m3_day for v in rows), 2),
        "recoverable_losses_m3_day": round(sum(v.economics.recoverable_losses_m3_day for v in rows), 2),
        "recoverable_value_per_year": str(money(sum((v.economics.recoverable_value_per_year for v in rows),
                                                    Decimal("0")))),
        "districts_below_service_pressure": sum(1 for v in rows
                                                if not v.pressure_leakage.service_pressure_compliant),
        "committed_tasks": sum(len(v.committed_actions) for v in rows),
        "worst_districts": [{"district_id": v.district_id, "name": v.name,
                             "real_losses_m3_day": v.economics.real_losses_m3_day,
                             "ili": v.performance.infrastructure_leakage_index,
                             "non_revenue_water_pct": v.nrw.non_revenue_water_pct,
                             "detections": [d.detection_type.value for d in v.detections]} for v in worst],
    }
    return BalancePage(as_of=network.as_of, date_from=start, date_to=end, data=window,
                       pagination=meta, summary=summary)


@app.post("/api/v1/leaks/investigate", response_model=InvestigateResponse, tags=["leakage"])
def investigate(req: InvestigateRequest, actor: Annotated[str, Depends(require_api_key)]) -> InvestigateResponse:
    key = str(req.request_id)
    fingerprint = hashlib.sha256(
        json.dumps(req.model_dump(mode="json", exclude={"request_id"}), sort_keys=True).encode()).hexdigest()
    cached = state.idempotency.get(key)
    if cached is not None:
        if cached[0] != fingerprint:
            raise api_error(409, "IDEMPOTENCY_KEY_REUSED",
                            "This request_id was already used with a different payload.",
                            {"request_id": key})
        return cached[1].model_copy(update={"idempotent_replay": True})
    with state.network.lock:
        response = plan_investigation(state.network, req, actor)
    state.idempotency.put(key, (fingerprint, response))
    logger.info("investigate %s mode=%s districts=%d tasks=%d cost=%s recovery=%.1f actor=%s",
                req.request_id, req.mode, response.totals["districts_in_scope"], len(response.tasks),
                response.total_cost, response.totals["expected_recovery_m3_day"], actor)
    return response


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000)
