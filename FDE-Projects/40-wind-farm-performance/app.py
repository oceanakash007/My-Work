"""
app.py -- Wind Farm Performance & Curtailment
=============================================

FastAPI + Pydantic v2 engine for a 72-turbine onshore wind farm. It reads seven
days of ten-minute SCADA per turbine, a met-mast reference, the layout, the
warranted power curve, the grid connection, the market series and the
environmental constraints, and it answers two questions: *how is every machine
performing against its warranty*, and *how should the farm be curtailed over the
next window*.

**Performance analysis.** Every ten-minute record is density-normalised the way
IEC 61400-12-1 requires for a pitch-regulated turbine -- air density from the
measured temperature, pressure and relative humidity (Annex F moist-air
formula), then ``v_norm = v * (rho / 1.225)^(1/3)``. The free-stream speed comes
from the mast, sheared to hub height with the site exponent and scaled by the
turbine's flow speed-up factor; the rotor-plane speed is that value after a
Jensen/Park wake deficit with Katic sum-of-squares superposition and a
circle-to-circle rotor overlap fraction. Power is read from the warranted curve
in 0.5 m/s bins (method of bins, IEC 61400-12-1), and the measured curve is
binned the same way over full-performance intervals only.

**Loss attribution.** For each interval the engine splits the gap between the
free-stream reference and the meter into wake, forced outage, scheduled
maintenance, grid curtailment, environmental curtailment, icing, yaw
misalignment (``cos^3`` of the nacelle-to-wind error), pitch misalignment (a
``1 - k * delta^2`` Cp penalty), blade degradation and an unexplained residual.
The buckets sum exactly to the gross gap, so the energy books close.

**Availability.** Minutes are accumulated per IEC 61400-26-1 information
category; time-based availability excludes forced outage, scheduled maintenance
and suspended time, and energy-based availability follows IEC 61400-26-2
(``1 - supplier-attributable lost energy / potential energy``), which is the
quantity the warranty settles on.

**Curtailment planning.** The POST plans ten-minute set points across the farm
for a window under a grid export cap, a negative-price interval, a noise or
shadow-flicker receptor, or the bat-protection rule. It water-fills the export
cap, prefers de-rating to stopping, stops in a fatigue- and revenue-aware order,
honours minimum run and minimum stop times seeded from the SCADA tail, and
leaves faulted machines out of the arithmetic entirely.

Endpoints
---------
GET  /api/v1/turbines/performance   Per-turbine-day performance, losses and availability.
POST /api/v1/dispatch/curtail       Plan (PLAN) or issue (COMMIT) a farm curtailment instruction set.
GET  /health                        Liveness and readiness.
"""

from zoneinfo import ZoneInfo

from datetime import time as dt_time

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
DEV_API_KEY = "dev-wind-key-change-me"
CENT = Decimal("0.01")


class ServiceSettings(BaseSettings):
    """Common runtime settings. Every field can be overridden with ``WIND_<FIELD_NAME>``."""

    model_config = SettingsConfigDict(env_prefix="WIND_", env_file=".env", extra="ignore")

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
        logging.getLogger("security").warning("Default development API key is active -- set WIND_API_KEYS.")


class Settings(ServiceSettings):
    app_name: str = "Wind Farm Performance & Curtailment"
    dataset_path: Path = BASE_DIR / "wind_turbines.json"
    # --- analysis tunables ------------------------------------------------- #
    min_reference_kw: float = Field(default=50.0, gt=0, le=1000)
    min_valid_intervals: int = Field(default=18, ge=3, le=144)
    power_curve_min_bin_samples: int = Field(default=3, ge=1, le=20)
    icing_temperature_c: float = Field(default=2.0, ge=-10, le=10)
    icing_humidity_pct: float = Field(default=93.0, ge=50, le=100)
    icing_deficit_threshold: float = Field(default=0.08, gt=0, lt=1)
    yaw_error_threshold_deg: float = Field(default=5.0, gt=0, le=45)
    pitch_offset_threshold_deg: float = Field(default=0.7, gt=0, le=10)
    pitch_loss_coefficient_per_deg2: float = Field(default=0.015, gt=0, le=0.2)
    sensor_bias_threshold_ms: float = Field(default=0.35, gt=0, le=5)
    gearbox_residual_threshold_k: float = Field(default=6.0, gt=0, le=40)
    gearbox_residual_fraction: float = Field(default=0.30, gt=0, le=1)
    performance_residual_threshold: float = Field(default=0.04, gt=0, lt=1)
    wake_exposure_threshold: float = Field(default=0.06, gt=0, lt=1)
    curtailment_materiality_mwh: float = Field(default=0.05, gt=0, le=10)
    wake_direction_step_deg: int = Field(default=2, ge=1, le=10)
    # --- planner tunables --------------------------------------------------- #
    max_window_hours: int = Field(default=24, ge=1, le=48)
    max_exclusions: int = Field(default=200, ge=1, le=2000)
    fatigue_weight: float = Field(default=0.35, ge=0, le=5)
    default_price_floor_eur_mwh: Decimal = Field(default=Decimal("0.00"), ge=-500, le=500)


settings = Settings()
logger = configure_logging("wind")

REFERENCE_DENSITY = 1.225
R_DRY = 287.05
R_VAPOUR = 461.5
MWH = 1000.0

#: IEC 61400-26-1 categories whose downtime leaves the supplier's availability scope.
SUPPLIER_DOWNTIME_STATES = frozenset({"SM", "FO", "SU"})
PRODUCING_STATES = frozenset({"FP", "PP"})

LOSS_CAUSES = ("WAKE", "FORCED_OUTAGE", "SCHEDULED_MAINTENANCE", "GRID_CURTAILMENT",
               "ENVIRONMENTAL_CURTAILMENT", "ICING", "YAW_MISALIGNMENT", "PITCH_MISALIGNMENT",
               "BLADE_DEGRADATION", "UNEXPLAINED")
#: Losses the operation-and-maintenance contractor carries under the availability warranty.
SUPPLIER_SCOPE_CAUSES = ("FORCED_OUTAGE", "SCHEDULED_MAINTENANCE", "YAW_MISALIGNMENT",
                         "PITCH_MISALIGNMENT", "BLADE_DEGRADATION", "UNEXPLAINED")

ALARM_CAUSE_BY_SUBSYSTEM = {
    "PITCH": "PITCH_MISALIGNMENT", "YAW": "YAW_MISALIGNMENT", "ICE": "ICING",
    "GEARBOX": "FORCED_OUTAGE", "GENERATOR": "FORCED_OUTAGE", "CONVERTER": "FORCED_OUTAGE",
    "GRID": "GRID_CURTAILMENT", "ENVIRONMENT": "ENVIRONMENTAL_CURTAILMENT",
    "MAINTENANCE": "SCHEDULED_MAINTENANCE", "SENSOR": "UNEXPLAINED",
}


# =========================================================================== #
# Dataset models                                                              #
# =========================================================================== #
class Site(StrictModel):
    site_id: str
    name: str
    country: str
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    elevation_m: float = Field(ge=-500, le=5000)
    timezone: str
    reference_air_density_kgm3: float = Field(gt=0.5, lt=2.0)
    annual_mean_air_density_kgm3: float = Field(gt=0.5, lt=2.0)
    wind_shear_exponent: float = Field(ge=0, le=0.6)
    surface_roughness_length_m: float = Field(gt=0, le=5)
    wake_decay_constant: float = Field(gt=0, le=0.5)
    turbine_count: int = Field(gt=0, le=500)
    installed_capacity_kw: float = Field(gt=0)
    grid_x_spacing_m: float = Field(gt=0)
    grid_y_spacing_m: float = Field(gt=0)


class PowerCurvePoint(StrictModel):
    wind_speed_ms: float = Field(ge=0, le=60)
    power_kw: float = Field(ge=0)
    thrust_coefficient: float = Field(ge=0, le=1.2)


class NoiseMode(StrictModel):
    mode_id: str
    max_power_kw: float = Field(gt=0)
    sound_power_level_db_a: float = Field(gt=0, le=130)


class ThermalModel(StrictModel):
    base_rise_k: float = Field(ge=0, le=100)
    load_rise_k: float = Field(ge=0, le=200)
    alarm_threshold_c: float | None = Field(default=None, ge=0, le=200)


class TurbineModel(StrictModel):
    model: str
    manufacturer: str
    rated_power_kw: float = Field(gt=0)
    rotor_diameter_m: float = Field(gt=0, le=400)
    hub_height_m: float = Field(gt=0, le=400)
    swept_area_m2: float = Field(gt=0)
    cut_in_wind_speed_ms: float = Field(gt=0, le=10)
    rated_wind_speed_ms: float = Field(gt=0, le=30)
    cut_out_wind_speed_ms: float = Field(gt=0, le=40)
    restart_wind_speed_ms: float = Field(gt=0, le=40)
    rated_rotor_speed_rpm: float = Field(gt=0, le=60)
    min_rotor_speed_rpm: float = Field(ge=0, le=60)
    gearbox_ratio: float = Field(gt=0, le=400)
    technical_min_fraction: float = Field(gt=0, le=0.6)
    power_curve_reference_density_kgm3: float = Field(gt=0.5, lt=2)
    power_curve_standard: str
    power_curve: list[PowerCurvePoint] = Field(min_length=10)
    noise_modes: list[NoiseMode] = Field(min_length=1)
    gearbox_thermal_model: ThermalModel
    generator_thermal_model: ThermalModel


class MaintenanceRecord(StrictModel):
    work_order_id: str
    turbine_id: str
    type: str
    start_utc: datetime
    end_utc: datetime
    down_hours: float = Field(ge=0, le=2000)
    description: str


class Turbine(StrictModel):
    turbine_id: str = Field(pattern=r"^WTG-[A-Z]\d{2}$")
    row: str
    column: int = Field(ge=1, le=99)
    easting_m: float
    northing_m: float
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    ground_elevation_m: float
    hub_height_m: float = Field(gt=0, le=400)
    feeder_id: str
    flow_speedup_factor: float = Field(gt=0.5, lt=1.5)
    bat_habitat_zone: bool
    commissioning_date: date
    cumulative_curtailment_hours: float = Field(ge=0)
    cumulative_stop_starts: int = Field(ge=0)
    maintenance_history: list[MaintenanceRecord]


class PowerCurveWarranty(StrictModel):
    standard: str
    guaranteed_fraction_of_warranted_aep: float = Field(gt=0, le=1.2)
    measurement_sector_deg: list[float] = Field(min_length=2, max_length=2)


class Warranty(StrictModel):
    contract_id: str
    service_provider: str
    availability_guarantee_pct: float = Field(gt=0, le=100)
    basis: str
    measurement_period: str
    liquidated_damages_eur_per_mwh: Decimal = Field(ge=0)
    bonus_threshold_pct: float = Field(gt=0, le=100)
    bonus_eur_per_mwh: Decimal = Field(ge=0)
    excluded_loss_categories: list[str]
    power_curve_warranty: PowerCurveWarranty
    note: str


class MastSeries(StrictModel):
    wind_speed_ms: list[float]
    wind_direction_deg: list[float]
    air_temperature_c: list[float]
    air_pressure_hpa: list[float]
    relative_humidity_pct: list[float]
    turbulence_intensity: list[float]


class MetMast(StrictModel):
    mast_id: str
    height_m: float = Field(gt=0, le=400)
    easting_m: float
    northing_m: float
    latitude: float
    longitude: float
    interval_minutes: int = Field(gt=0, le=60)
    start_utc: datetime
    intervals: int = Field(gt=0)
    calibration: str
    series: MastSeries


class GridConnection(StrictModel):
    point_of_connection_id: str
    network_operator: str
    voltage_kv: float = Field(gt=0)
    export_limit_kw: float = Field(gt=0)
    import_limit_kw: float = Field(ge=0)
    ramp_rate_limit_kw_per_min: float = Field(gt=0)
    power_factor_range: list[float] = Field(min_length=2, max_length=2)
    settlement_interval_minutes: int = Field(gt=0, le=60)
    note: str


class PricePoint(StrictModel):
    index: int = Field(ge=0)
    ts_utc: datetime
    day_ahead_eur_mwh: Decimal
    balancing_eur_mwh: Decimal


class DispatchInstruction(StrictModel):
    instruction_id: str
    issued_by: str
    type: str
    start_utc: datetime
    end_utc: datetime
    cap_kw: float = Field(ge=0)
    compensation_eur_mwh: Decimal = Field(ge=0)
    reason: str


class Market(StrictModel):
    currency: str
    price_basis: str
    interval_minutes: int = Field(gt=0, le=60)
    start_utc: datetime
    intervals: int = Field(gt=0)
    negative_price_interval_count: int = Field(ge=0)
    price_series: list[PricePoint] = Field(min_length=1)
    dispatch_instructions: list[DispatchInstruction]
    note: str


class NoiseReceptor(StrictModel):
    receptor_id: str
    name: str
    bearing_deg_from_farm: float = Field(ge=0, lt=360)
    distance_m: float = Field(gt=0)
    night_limit_db_a: float = Field(gt=0, le=120)
    day_limit_db_a: float = Field(gt=0, le=120)
    wind_sector_from_deg: float = Field(ge=0, lt=360)
    wind_sector_to_deg: float = Field(ge=0, lt=360)
    wind_speed_from_ms: float = Field(ge=0, le=40)
    wind_speed_to_ms: float = Field(ge=0, le=40)
    night_start_local: str
    night_end_local: str
    required_noise_mode: str
    affected_turbine_ids: list[str]


class FlickerWindow(StrictModel):
    start_utc: datetime
    end_utc: datetime


class ShadowFlickerReceptor(StrictModel):
    receptor_id: str
    name: str
    bearing_deg_from_farm: float = Field(ge=0, lt=360)
    distance_m: float = Field(gt=0)
    annual_limit_minutes: int = Field(ge=0)
    daily_limit_minutes: int = Field(ge=0)
    affected_turbine_ids: list[str]
    windows: list[FlickerWindow]


class BatProtection(StrictModel):
    rule_id: str
    authority: str
    active_months: list[int]
    night_start_local: str
    night_end_local: str
    temperature_above_c: float = Field(ge=-20, le=40)
    wind_speed_below_ms: float = Field(gt=0, le=20)
    affected_turbine_ids: list[str]
    note: str


class Constraints(StrictModel):
    noise_receptors: list[NoiseReceptor]
    shadow_flicker_receptors: list[ShadowFlickerReceptor]
    bat_protection: BatProtection


class CurtailmentEvent(StrictModel):
    event_id: str
    type: str
    start_utc: datetime
    end_utc: datetime
    turbine_ids: list[str]
    setpoint_kw_per_turbine: float = Field(ge=0)
    instruction_ref: str
    reason: str
    compensation_eur_mwh: Decimal = Field(ge=0)


class ForecastInterval(StrictModel):
    index: int = Field(ge=0)
    ts_utc: datetime
    wind_speed_ms: float = Field(ge=0, le=60)
    wind_direction_deg: float = Field(ge=0, lt=360)
    air_temperature_c: float = Field(ge=-60, le=60)
    air_pressure_hpa: float = Field(gt=300, lt=1200)
    relative_humidity_pct: float = Field(ge=0, le=100)
    is_night: bool


class WindForecast(StrictModel):
    issued_utc: datetime
    interval_minutes: int = Field(gt=0, le=60)
    horizon_intervals: int = Field(gt=0)
    reference_height_m: float = Field(gt=0, le=400)
    intervals: list[ForecastInterval] = Field(min_length=1)


class AvailabilityCategory(StrictModel):
    code: str
    name: str
    counts_as_available: bool
    supplier_scope_downtime: bool
    standard: str


class AlarmDefinition(StrictModel):
    code: str
    description: str
    subsystem: str
    severity: str


class ScadaChannels(StrictModel):
    nacelle_wind_speed_ms: list[float]
    wind_direction_deg: list[float]
    air_temperature_c: list[float]
    air_pressure_hpa: list[float]
    active_power_kw: list[float]
    rotor_speed_rpm: list[float]
    generator_speed_rpm: list[float]
    pitch_angle_deg: list[float]
    nacelle_position_deg: list[float]
    gearbox_oil_temp_c: list[float]
    generator_winding_temp_c: list[float]
    state: list[str]
    alarm_code: list[str | None]
    power_setpoint_kw: list[float | None]


class TurbineDay(StrictModel):
    record_id: str = Field(pattern=r"^TD-\d{5}$")
    turbine_id: str = Field(pattern=r"^WTG-[A-Z]\d{2}$")
    operating_date: date
    day_index: int = Field(ge=0)
    mast_offset_index: int = Field(ge=0)
    interval_minutes: int = Field(gt=0, le=60)
    intervals: int = Field(gt=0, le=1440)
    scada: ScadaChannels
    synthetic_scenario: str


# =========================================================================== #
# Response models                                                             #
# =========================================================================== #
class AvailabilityBand(str, Enum):
    AT_OR_ABOVE_99 = "AT_OR_ABOVE_99"
    FROM_97_TO_99 = "FROM_97_TO_99"
    FROM_95_TO_97 = "FROM_95_TO_97"
    BELOW_95 = "BELOW_95"


class FindingCode(str, Enum):
    PITCH_MISALIGNMENT = "PITCH_MISALIGNMENT"
    YAW_MISALIGNMENT = "YAW_MISALIGNMENT"
    ICING = "ICING"
    BLADE_DEGRADATION = "BLADE_DEGRADATION"
    SENSOR_DRIFT = "SENSOR_DRIFT"
    GEARBOX_TEMP_RISE = "GEARBOX_TEMP_RISE"
    CURTAILED_GRID = "CURTAILED_GRID"
    CURTAILED_NOISE = "CURTAILED_NOISE"
    CURTAILED_BAT = "CURTAILED_BAT"
    UNDERPERFORMING_WAKE = "UNDERPERFORMING_WAKE"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"


class Finding(BaseModel):
    code: FindingCode
    severity: Literal["INFO", "WARNING", "CRITICAL"]
    detail: str
    evidence: dict[str, Any]
    lost_energy_mwh: float


class AlarmSummary(BaseModel):
    code: str
    description: str
    subsystem: str
    severity: str
    occurrences: int
    minutes: int
    attributed_cause: str


class PowerCurveBin(BaseModel):
    bin_centre_ms: float
    samples: int
    mean_normalised_wind_speed_ms: float
    measured_mean_kw: float
    warranted_kw: float
    deviation_pct: float


class PerformanceRow(BaseModel):
    record_id: str
    turbine_id: str
    operating_date: date
    feeder_id: str
    intervals: int
    valid_intervals: int
    dominant_state: str
    mean_wind_speed_ms: float
    mean_normalised_wind_speed_ms: float
    mean_air_density_kgm3: float
    actual_energy_mwh: float
    potential_energy_mwh: float
    reference_after_wake_mwh: float
    over_performance_mwh: float
    capacity_factor: float
    energy_performance_index: float
    power_curve_deviation_pct: float
    residual_deviation_pct: float
    nacelle_wind_bias_ms: float
    median_yaw_error_deg: float
    mean_pitch_below_rated_deg: float
    gearbox_temp_residual_k: float
    wake_exposure_pct: float
    lost_energy_mwh: float
    lost_energy_by_cause: dict[str, float]
    availability_minutes_by_category: dict[str, int]
    time_based_availability: float
    energy_based_availability: float
    availability_band: AvailabilityBand
    findings: list[Finding]
    alarms: list[AlarmSummary]
    power_curve_bins: list[PowerCurveBin]
    scheduled_curtailment_minutes: int
    scheduled_energy_foregone_mwh: float
    instruction_set_ids: list[str]


class PerformancePage(BaseModel):
    as_of: datetime
    data_window: dict[str, str]
    data: list[PerformanceRow]
    pagination: PageMeta
    summary: dict[str, Any]


class CurtailRequest(StrictModel):
    request_id: uuid.UUID
    mode: Literal["PLAN", "COMMIT"] = "PLAN"
    driver: Literal["GRID_EXPORT_CAP", "NEGATIVE_PRICE", "NOISE", "SHADOW_FLICKER",
                    "BAT_PROTECTION", "BALANCING_BID"]
    window_start_utc: datetime
    window_end_utc: datetime
    export_cap_kw: float | None = Field(default=None, gt=0, le=2_000_000)
    receptor_id: str | None = Field(default=None, pattern=r"^[A-Z]{2}-\d{2}$")
    price_floor_eur_mwh: Decimal | None = Field(default=None, ge=-500, le=500,
                                                max_digits=8, decimal_places=2)
    compensation_eur_mwh: Decimal | None = Field(default=None, ge=0, le=2000,
                                                 max_digits=8, decimal_places=2)
    min_run_minutes: int = Field(default=30, ge=0, le=720)
    min_stop_minutes: int = Field(default=30, ge=0, le=720)
    exclude_turbine_ids: list[str] | None = Field(default=None, max_length=2000)
    apply_standing_constraints: bool = True
    balance_fatigue: bool = True
    notes: str | None = Field(default=None, max_length=400)

    @field_validator("window_start_utc", "window_end_utc")
    @classmethod
    def _aware(cls, value: datetime) -> datetime:
        return require_aware(value, "window timestamps")

    @model_validator(mode="after")
    def _window(self) -> "CurtailRequest":
        if self.window_end_utc <= self.window_start_utc:
            raise ValueError("window_end_utc must be after window_start_utc")
        for label, moment in (("window_start_utc", self.window_start_utc),
                              ("window_end_utc", self.window_end_utc)):
            if moment.second or moment.microsecond or moment.minute % 10:
                raise ValueError(f"{label} must fall on a ten-minute boundary")
        if self.driver in ("GRID_EXPORT_CAP", "BALANCING_BID") and self.export_cap_kw is None:
            raise ValueError(f"export_cap_kw is required for driver {self.driver}")
        if self.driver in ("NOISE", "SHADOW_FLICKER") and not self.receptor_id:
            raise ValueError(f"receptor_id is required for driver {self.driver}")
        return self


class IntervalTotal(BaseModel):
    index: int
    ts_utc: datetime
    available_kw: float
    planned_kw: float
    cap_kw: float | None
    price_eur_mwh: Decimal
    binding_constraint: str
    turbines_running: int
    turbines_stopped: int


class SetpointSegment(BaseModel):
    start_utc: datetime
    end_utc: datetime
    intervals: int
    mode: Literal["RUN_FREE", "DERATE", "NOISE_MODE", "STOP", "HELD_STOP", "EXCLUDED_FAULTED",
                  "EXCLUDED_BY_REQUEST"]
    setpoint_kw: float | None
    binding_constraint: str


class TurbinePlan(BaseModel):
    turbine_id: str
    status: Literal["PLANNED", "EXCLUDED_FAULTED", "EXCLUDED_BY_REQUEST"]
    segments: list[SetpointSegment]
    energy_available_mwh: float
    energy_planned_mwh: float
    energy_foregone_mwh: float
    revenue_foregone_eur: Decimal
    revenue_protected_eur: Decimal
    compensation_eur: Decimal
    stop_count: int
    stopped_minutes: int
    derated_minutes: int
    min_run_blocked_intervals: int
    min_stop_blocked_intervals: int
    curtailment_duty_hours_before: float
    curtailment_duty_hours_after: float


class CurtailResponse(BaseModel):
    request_id: uuid.UUID
    idempotent_replay: bool
    mode: Literal["PLAN", "COMMIT"]
    committed: bool
    instruction_set_id: str | None
    driver: str
    window_start_utc: datetime
    window_end_utc: datetime
    intervals: int
    farm: dict[str, Any]
    interval_totals: list[IntervalTotal]
    turbines: list[TurbinePlan]
    warnings: list[str]


class CachedPlan(BaseModel):
    payload_fingerprint: str
    response: CurtailResponse


# =========================================================================== #
# Physics                                                                     #
# =========================================================================== #
def air_density(temp_c: float, pressure_hpa: float, humidity_pct: float) -> float:
    """IEC 61400-12-1 Annex F moist-air density from measured T, B and relative humidity."""
    temp_k = temp_c + 273.15
    phi = max(0.0, min(1.0, humidity_pct / 100.0))
    vapour_pa = 0.0000205 * math.exp(0.0631846 * temp_k)
    return (1.0 / temp_k) * (pressure_hpa * 100.0 / R_DRY - phi * vapour_pa * (1.0 / R_DRY - 1.0 / R_VAPOUR))


def normalise_speed(speed: float, rho: float) -> float:
    """IEC 61400-12-1 density normalisation of wind speed for a pitch-regulated turbine."""
    return speed * (rho / REFERENCE_DENSITY) ** (1.0 / 3.0)


def circle_overlap_fraction(separation: float, wake_radius: float, rotor_radius: float) -> float:
    """Fraction of the rotor disc inside a wake disc whose centres are `separation` apart."""
    if separation >= wake_radius + rotor_radius:
        return 0.0
    if separation <= abs(wake_radius - rotor_radius):
        return 1.0 if wake_radius >= rotor_radius else (wake_radius ** 2) / (rotor_radius ** 2)
    d = separation
    a1 = math.acos((d * d + rotor_radius ** 2 - wake_radius ** 2) / (2 * d * rotor_radius))
    a2 = math.acos((d * d + wake_radius ** 2 - rotor_radius ** 2) / (2 * d * wake_radius))
    area = rotor_radius ** 2 * (a1 - math.sin(2 * a1) / 2) + wake_radius ** 2 * (a2 - math.sin(2 * a2) / 2)
    return min(1.0, area / (math.pi * rotor_radius ** 2))


def wrap360(angle: float) -> float:
    return angle % 360.0


def wrap180(angle: float) -> float:
    return (angle + 180.0) % 360.0 - 180.0


def sector_contains(angle: float, start: float, end: float) -> bool:
    """Inclusive wind-direction sector test that tolerates wrap-around through north."""
    angle, start, end = wrap360(angle), wrap360(start), wrap360(end)
    return start <= angle <= end if start <= end else (angle >= start or angle <= end)


def parse_local_hour(text: str) -> float:
    hours, _, minutes = text.partition(":")
    return int(hours) + int(minutes or 0) / 60.0


# =========================================================================== #
# Engine                                                                      #
# =========================================================================== #
class InstructionSet(BaseModel):
    instruction_set_id: str
    request_id: uuid.UUID
    driver: str
    window_start_utc: datetime
    window_end_utc: datetime
    committed_at: datetime
    actor: str
    notes: str | None
    energy_foregone_mwh: float
    revenue_foregone_eur: Decimal
    turbine_minutes: dict[str, int]
    turbine_energy_mwh: dict[str, float]


class Engine:
    def __init__(self, raw: dict[str, Any], records: list[TurbineDay]) -> None:
        self.metadata = raw.get("metadata", {})
        self.site = Site.model_validate(raw["site"])
        self.model = TurbineModel.model_validate(raw["turbine_model"])
        self.warranty = Warranty.model_validate(raw["warranty"])
        self.mast = MetMast.model_validate(raw["met_mast"])
        self.grid = GridConnection.model_validate(raw["grid_connection"])
        self.market = Market.model_validate(raw["market"])
        self.constraints = Constraints.model_validate(raw["constraints"])
        self.forecast = WindForecast.model_validate(raw["wind_forecast"])
        self.events = [CurtailmentEvent.model_validate(e) for e in raw["curtailment_history"]]
        self.categories = {c["code"]: AvailabilityCategory.model_validate(c)
                           for c in raw["availability_categories"]}
        self.alarms = {a["code"]: AlarmDefinition.model_validate(a) for a in raw["alarm_catalogue"]}
        self.turbines: dict[str, Turbine] = {}
        for row in raw["turbines"]:
            turbine = Turbine.model_validate(row)
            if turbine.turbine_id in self.turbines:
                raise ValueError(f"duplicate turbine {turbine.turbine_id}")
            self.turbines[turbine.turbine_id] = turbine
        self.records: dict[str, TurbineDay] = {}
        for record in records:
            if record.turbine_id not in self.turbines:
                raise ValueError(f"{record.record_id}: unknown turbine {record.turbine_id}")
            self.records[record.record_id] = record
        self.tz = ZoneInfo(self.site.timezone)
        self.lock = threading.RLock()
        self.instruction_sets: "OrderedDict[str, InstructionSet]" = OrderedDict()
        self._analysis: dict[str, PerformanceRow] = {}

        self.rated_kw = self.model.rated_power_kw
        self.rotor_radius = self.model.rotor_diameter_m / 2.0
        self.interval_hours = self.mast.interval_minutes / 60.0
        self._curve_speeds = [p.wind_speed_ms for p in self.model.power_curve]
        self._curve_power = [p.power_kw for p in self.model.power_curve]
        self._curve_ct = [p.thrust_coefficient for p in self.model.power_curve]
        self._curve_step = (self._curve_speeds[1] - self._curve_speeds[0]) if len(self._curve_speeds) > 1 else 0.5
        self._geometry = self._build_wake_geometry()
        self._latest_record: dict[str, TurbineDay] = {}
        for record in self.records.values():
            current = self._latest_record.get(record.turbine_id)
            if current is None or record.operating_date > current.operating_date:
                self._latest_record[record.turbine_id] = record
        self.noise_mode_cap = {m.mode_id: m.max_power_kw for m in self.model.noise_modes}
        self.noise_by_id = {r.receptor_id: r for r in self.constraints.noise_receptors}
        self.flicker_by_id = {r.receptor_id: r for r in self.constraints.shadow_flicker_receptors}

    # --- power curve ------------------------------------------------------- #
    def power_at(self, speed: float) -> float:
        """Warranted power at a density-normalised speed (linear inside the 0.5 m/s bins)."""
        if speed < self.model.cut_in_wind_speed_ms or speed > self.model.cut_out_wind_speed_ms:
            return 0.0
        index = int(speed / self._curve_step)
        if index >= len(self._curve_power) - 1:
            return self._curve_power[-1]
        lo_v, hi_v = self._curve_speeds[index], self._curve_speeds[index + 1]
        lo_p, hi_p = self._curve_power[index], self._curve_power[index + 1]
        span = hi_v - lo_v
        return lo_p if span <= 0 else lo_p + (hi_p - lo_p) * (speed - lo_v) / span

    def uncapped_power_at(self, speed: float) -> float:
        """Aerodynamic power before the rated cap, so Cp penalties above rated behave correctly."""
        if speed < self.model.cut_in_wind_speed_ms or speed > self.model.cut_out_wind_speed_ms:
            return 0.0
        if speed <= self.model.rated_wind_speed_ms:
            return self.power_at(speed)
        return self.rated_kw * (speed / self.model.rated_wind_speed_ms) ** 3

    def ct_at(self, speed: float) -> float:
        if speed < self.model.cut_in_wind_speed_ms or speed > self.model.cut_out_wind_speed_ms:
            return 0.0
        index = int(speed / self._curve_step)
        if index >= len(self._curve_ct) - 1:
            return self._curve_ct[-1]
        lo_v, hi_v = self._curve_speeds[index], self._curve_speeds[index + 1]
        lo_c, hi_c = self._curve_ct[index], self._curve_ct[index + 1]
        span = hi_v - lo_v
        return lo_c if span <= 0 else lo_c + (hi_c - lo_c) * (speed - lo_v) / span

    # --- wake -------------------------------------------------------------- #
    def _build_wake_geometry(self) -> dict[int, dict[str, float]]:
        """Speed-independent Park geometry factor per turbine, cached on a direction grid.

        ``g_i(theta) = sqrt(sum_j (overlap_ij / (1 + 2 k x_ij / D)^2)^2)`` is the Katic
        sum-of-squares aggregation with the velocity-deficit amplitude factored out, which
        only depends on the thrust coefficient and is applied per interval.
        """
        positions = [(t.turbine_id, t.easting_m, t.northing_m) for t in self.turbines.values()]
        decay = self.site.wake_decay_constant
        diameter = self.model.rotor_diameter_m
        grid: dict[int, dict[str, float]] = {}
        for bucket in range(0, 360, settings.wake_direction_step_deg):
            theta = math.radians(float(bucket))
            dx, dy = -math.sin(theta), -math.cos(theta)
            row: dict[str, float] = {}
            for i, (tid, xi, yi) in enumerate(positions):
                total = 0.0
                for j, (_, xj, yj) in enumerate(positions):
                    if i == j:
                        continue
                    vx, vy = xi - xj, yi - yj
                    downwind = vx * dx + vy * dy
                    if downwind <= 1.0:
                        continue
                    cross = math.hypot(vx - downwind * dx, vy - downwind * dy)
                    overlap = circle_overlap_fraction(cross, self.rotor_radius + decay * downwind,
                                                      self.rotor_radius)
                    if overlap <= 0.0:
                        continue
                    factor = overlap / ((1.0 + 2.0 * decay * downwind / diameter) ** 2)
                    total += factor * factor
                row[tid] = math.sqrt(total)
            grid[bucket] = row
        return grid

    def wake_factor(self, direction_deg: float, turbine_id: str) -> float:
        step = settings.wake_direction_step_deg
        bucket = int(round(wrap360(direction_deg) / step)) * step % 360
        return self._geometry[bucket][turbine_id]

    def wake_deficit(self, direction_deg: float, turbine_id: str, free_speed_norm: float) -> float:
        ct = self.ct_at(free_speed_norm)
        amplitude = 1.0 - math.sqrt(max(0.0, 1.0 - ct))
        return min(0.95, amplitude * self.wake_factor(direction_deg, turbine_id))

    def hub_speed(self, mast_speed: float, turbine: Turbine) -> float:
        """Power-law shear from the mast height to hub height, times the flow speed-up factor."""
        return mast_speed * (turbine.hub_height_m / self.mast.height_m) ** self.site.wind_shear_exponent \
            * turbine.flow_speedup_factor

    # --- time helpers ------------------------------------------------------- #
    def local_hour(self, moment: datetime) -> float:
        local = moment.astimezone(self.tz)
        return local.hour + local.minute / 60.0

    def in_night(self, moment: datetime, start_local: str, end_local: str) -> bool:
        hour = self.local_hour(moment)
        start, end = parse_local_hour(start_local), parse_local_hour(end_local)
        return hour >= start or hour < end if start > end else start <= hour < end

    # --- environmental rules ------------------------------------------------ #
    def noise_rule_active(self, receptor: NoiseReceptor, moment: datetime, direction: float,
                          hub_speed: float) -> bool:
        return (self.in_night(moment, receptor.night_start_local, receptor.night_end_local)
                and sector_contains(direction, receptor.wind_sector_from_deg, receptor.wind_sector_to_deg)
                and receptor.wind_speed_from_ms <= hub_speed <= receptor.wind_speed_to_ms)

    def bat_rule_active(self, moment: datetime, temperature: float, hub_speed: float) -> bool:
        rule = self.constraints.bat_protection
        return (moment.astimezone(self.tz).month in rule.active_months
                and self.in_night(moment, rule.night_start_local, rule.night_end_local)
                and temperature >= rule.temperature_above_c
                and hub_speed < rule.wind_speed_below_ms)

    def flicker_active(self, receptor: ShadowFlickerReceptor, moment: datetime) -> bool:
        return any(w.start_utc <= moment < w.end_utc for w in receptor.windows)

    # =================================================================== #
    # Performance analysis                                                #
    # =================================================================== #
    def analyse(self, record: TurbineDay) -> PerformanceRow:
        cached = self._analysis.get(record.record_id)
        if cached is not None:
            return cached
        row = self._analyse_uncached(record)
        self._analysis[record.record_id] = row
        return row

    def _analyse_uncached(self, record: TurbineDay) -> PerformanceRow:
        turbine = self.turbines[record.turbine_id]
        scada = record.scada
        mast = self.mast.series
        offset = record.mast_offset_index
        dt_hours = record.interval_minutes / 60.0
        day_start = datetime.combine(record.operating_date, dt_time(0, 0), tzinfo=timezone.utc)
        events = [e for e in self.events if record.turbine_id in e.turbine_ids]

        losses = {cause: 0.0 for cause in LOSS_CAUSES}
        residual_pool = 0.0
        minutes: dict[str, int] = defaultdict(int)
        alarm_minutes: dict[str, int] = defaultdict(int)
        alarm_counts: dict[str, int] = defaultdict(int)
        actual_mwh = over_mwh = 0.0
        free_mwh = wake_ref_mwh = 0.0
        producing_free = producing_wake = producing_actual = 0.0
        residual_expected = residual_actual = 0.0
        icing_reference = icing_actual = 0.0
        icing_intervals = 0
        yaw_errors: list[float] = []
        pitch_values: list[float] = []
        bias_values: list[float] = []
        gearbox_residuals: list[float] = []
        speeds: list[float] = []
        norm_speeds: list[float] = []
        densities: list[float] = []
        bins: dict[int, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])
        valid_intervals = 0

        gearbox = self.model.gearbox_thermal_model
        rated_speed = self.model.rated_wind_speed_ms

        for k in range(record.intervals):
            gi = offset + k
            moment = day_start + timedelta(minutes=record.interval_minutes * k)
            temperature = mast.air_temperature_c[gi]
            pressure = mast.air_pressure_hpa[gi]
            humidity = mast.relative_humidity_pct[gi]
            direction = mast.wind_direction_deg[gi]
            rho = air_density(temperature, pressure, humidity)
            v_hub = self.hub_speed(mast.wind_speed_ms[gi], turbine)
            v_free_norm = normalise_speed(v_hub, rho)
            deficit = self.wake_deficit(direction, record.turbine_id, v_free_norm)
            v_wake = v_hub * (1.0 - deficit)
            v_wake_norm = normalise_speed(v_wake, rho)
            p_free = self.power_at(v_free_norm)
            p_wake = self.power_at(v_wake_norm)
            p_uncapped = self.uncapped_power_at(v_wake_norm)
            actual = scada.active_power_kw[k]
            state = scada.state[k]
            setpoint = scada.power_setpoint_kw[k]
            alarm = scada.alarm_code[k]

            minutes[state] += record.interval_minutes
            if alarm:
                alarm_counts[alarm] += 1
                alarm_minutes[alarm] += record.interval_minutes
            actual_mwh += actual * dt_hours / MWH
            free_mwh += p_free * dt_hours / MWH
            wake_ref_mwh += p_wake * dt_hours / MWH
            speeds.append(v_hub)
            norm_speeds.append(v_free_norm)
            densities.append(rho)

            losses["WAKE"] += max(0.0, p_free - p_wake) * dt_hours / MWH
            gap = max(0.0, p_wake - actual) * dt_hours / MWH
            over_mwh += max(0.0, actual - p_wake) * dt_hours / MWH

            icing_conditions = (temperature <= settings.icing_temperature_c
                                and humidity >= settings.icing_humidity_pct)
            grid_event = next((e for e in events if e.start_utc <= moment < e.end_utc), None)

            if state == "FO" or state == "SU":
                losses["FORCED_OUTAGE"] += gap
            elif state == "SM":
                losses["SCHEDULED_MAINTENANCE"] += gap
            elif state == "OEL" or grid_event is not None:
                losses["GRID_CURTAILMENT"] += gap
            elif state == "RS":
                losses["ENVIRONMENTAL_CURTAILMENT"] += gap
            elif state in PRODUCING_STATES and setpoint is None:
                yaw_error = wrap180(scada.wind_direction_deg[k] - scada.nacelle_position_deg[k])
                yaw_factor = max(0.0, math.cos(math.radians(yaw_error))) ** 3
                pitch = scada.pitch_angle_deg[k] if v_wake_norm <= rated_speed else 0.0
                pitch_factor = max(0.2, 1.0 - settings.pitch_loss_coefficient_per_deg2 * pitch * pitch)
                after_yaw = min(self.rated_kw, p_uncapped * yaw_factor)
                after_pitch = min(self.rated_kw, p_uncapped * yaw_factor * pitch_factor)
                yaw_loss = min(gap, max(0.0, p_wake - after_yaw) * dt_hours / MWH)
                losses["YAW_MISALIGNMENT"] += yaw_loss
                remaining = gap - yaw_loss
                pitch_loss = min(remaining, max(0.0, after_yaw - after_pitch) * dt_hours / MWH)
                losses["PITCH_MISALIGNMENT"] += pitch_loss
                remaining -= pitch_loss
                if icing_conditions:
                    losses["ICING"] += remaining
                else:
                    residual_pool += remaining
                if p_wake >= settings.min_reference_kw:
                    valid_intervals += 1
                    producing_free += p_free
                    producing_wake += p_wake
                    producing_actual += actual
                    if icing_conditions:
                        icing_reference += p_wake
                        icing_actual += actual
                        icing_intervals += 1
                    else:
                        residual_expected += after_pitch
                        residual_actual += actual
                    if state == "FP":
                        yaw_errors.append(abs(yaw_error))
                        bias_values.append(scada.nacelle_wind_speed_ms[k] - v_wake)
                        expected_oil = (scada.air_temperature_c[k] + gearbox.base_rise_k
                                        + gearbox.load_rise_k * actual / self.rated_kw)
                        gearbox_residuals.append(scada.gearbox_oil_temp_c[k] - expected_oil)
                        if v_wake_norm <= rated_speed:
                            pitch_values.append(scada.pitch_angle_deg[k])
                        slot = int(round(v_wake_norm / 0.5))
                        bucket = bins[slot]
                        bucket[0] += 1
                        bucket[1] += v_wake_norm
                        bucket[2] += actual
            else:
                losses["UNEXPLAINED"] += gap

        total_minutes = record.intervals * record.interval_minutes
        wake_exposure = ((producing_free - producing_wake) / producing_free) if producing_free > 0 else 0.0
        residual_deviation = (residual_actual / residual_expected - 1.0) if residual_expected > 0 else 0.0
        icing_deviation = (icing_actual / icing_reference - 1.0) if icing_reference > 0 else 0.0
        median_yaw = statistics.median(yaw_errors) if yaw_errors else 0.0
        mean_pitch = statistics.fmean(pitch_values) if pitch_values else 0.0
        bias = statistics.median(bias_values) if bias_values else 0.0
        gearbox_mean = statistics.fmean(gearbox_residuals) if gearbox_residuals else 0.0
        gearbox_hits = (sum(1 for r in gearbox_residuals if r >= settings.gearbox_residual_threshold_k)
                        / len(gearbox_residuals)) if gearbox_residuals else 0.0

        findings = self._findings(record, losses, valid_intervals, residual_deviation, icing_deviation,
                                  icing_intervals, median_yaw, mean_pitch, bias, gearbox_mean,
                                  gearbox_hits, wake_exposure)
        codes = {f.code for f in findings}
        if FindingCode.BLADE_DEGRADATION in codes:
            losses["BLADE_DEGRADATION"] += residual_pool
        elif FindingCode.UNDERPERFORMING_WAKE in codes:
            losses["WAKE"] += residual_pool
        else:
            losses["UNEXPLAINED"] += residual_pool

        total_lost = sum(losses.values())
        potential = actual_mwh + total_lost - over_mwh
        supplier_lost = sum(losses[c] for c in SUPPLIER_SCOPE_CAUSES)
        energy_availability = 1.0 - (supplier_lost / potential) if potential > 0 else 1.0
        downtime = sum(v for k, v in minutes.items() if k in SUPPLIER_DOWNTIME_STATES)
        time_availability = (total_minutes - downtime) / total_minutes if total_minutes else 1.0
        capacity_factor = actual_mwh / (self.rated_kw / MWH * total_minutes / 60.0) if total_minutes else 0.0

        for finding in findings:
            finding.lost_energy_mwh = round(self._finding_loss(finding.code, losses), 4)

        alarms = []
        for code in sorted(alarm_counts, key=lambda c: -alarm_minutes[c]):
            definition = self.alarms.get(code)
            alarms.append(AlarmSummary(
                code=code, description=definition.description if definition else "Unknown alarm",
                subsystem=definition.subsystem if definition else "UNKNOWN",
                severity=definition.severity if definition else "UNKNOWN",
                occurrences=alarm_counts[code], minutes=alarm_minutes[code],
                attributed_cause=ALARM_CAUSE_BY_SUBSYSTEM.get(
                    definition.subsystem if definition else "", "UNEXPLAINED")))

        curve_bins = []
        for slot in sorted(bins):
            count, speed_sum, power_sum = bins[slot]
            if count < settings.power_curve_min_bin_samples:
                continue
            centre = slot * 0.5
            warranted = self.power_at(centre)
            measured = power_sum / count
            curve_bins.append(PowerCurveBin(
                bin_centre_ms=round(centre, 2), samples=int(count),
                mean_normalised_wind_speed_ms=round(speed_sum / count, 3),
                measured_mean_kw=round(measured, 1), warranted_kw=round(warranted, 1),
                deviation_pct=round((measured / warranted - 1.0) * 100.0, 2) if warranted > 0 else 0.0))

        dominant = max(minutes.items(), key=lambda kv: (kv[1], kv[0]))[0] if minutes else "IU"
        band = (AvailabilityBand.AT_OR_ABOVE_99 if energy_availability >= 0.99
                else AvailabilityBand.FROM_97_TO_99 if energy_availability >= 0.97
                else AvailabilityBand.FROM_95_TO_97 if energy_availability >= 0.95
                else AvailabilityBand.BELOW_95)

        return PerformanceRow(
            record_id=record.record_id, turbine_id=record.turbine_id, operating_date=record.operating_date,
            feeder_id=turbine.feeder_id, intervals=record.intervals, valid_intervals=valid_intervals,
            dominant_state=dominant,
            mean_wind_speed_ms=round(statistics.fmean(speeds), 2) if speeds else 0.0,
            mean_normalised_wind_speed_ms=round(statistics.fmean(norm_speeds), 2) if norm_speeds else 0.0,
            mean_air_density_kgm3=round(statistics.fmean(densities), 4) if densities else 0.0,
            actual_energy_mwh=round(actual_mwh, 4), potential_energy_mwh=round(potential, 4),
            reference_after_wake_mwh=round(wake_ref_mwh, 4), over_performance_mwh=round(over_mwh, 4),
            capacity_factor=round(capacity_factor, 4),
            energy_performance_index=round(producing_actual / producing_wake, 4) if producing_wake > 0 else 0.0,
            power_curve_deviation_pct=round((producing_actual / producing_wake - 1.0) * 100.0, 3)
            if producing_wake > 0 else 0.0,
            residual_deviation_pct=round(residual_deviation * 100.0, 3),
            nacelle_wind_bias_ms=round(bias, 3), median_yaw_error_deg=round(median_yaw, 2),
            mean_pitch_below_rated_deg=round(mean_pitch, 3), gearbox_temp_residual_k=round(gearbox_mean, 2),
            wake_exposure_pct=round(wake_exposure * 100.0, 3),
            lost_energy_mwh=round(total_lost, 4),
            lost_energy_by_cause={cause: round(losses[cause], 4) for cause in LOSS_CAUSES},
            availability_minutes_by_category={code: minutes.get(code, 0) for code in sorted(self.categories)},
            time_based_availability=round(time_availability, 5),
            energy_based_availability=round(max(0.0, min(1.0, energy_availability)), 5),
            availability_band=band, findings=findings, alarms=alarms, power_curve_bins=curve_bins,
            scheduled_curtailment_minutes=0, scheduled_energy_foregone_mwh=0.0, instruction_set_ids=[])

    @staticmethod
    def _finding_loss(code: FindingCode, losses: dict[str, float]) -> float:
        mapping = {FindingCode.PITCH_MISALIGNMENT: "PITCH_MISALIGNMENT",
                   FindingCode.YAW_MISALIGNMENT: "YAW_MISALIGNMENT", FindingCode.ICING: "ICING",
                   FindingCode.BLADE_DEGRADATION: "BLADE_DEGRADATION",
                   FindingCode.UNDERPERFORMING_WAKE: "WAKE",
                   FindingCode.CURTAILED_GRID: "GRID_CURTAILMENT",
                   FindingCode.CURTAILED_NOISE: "ENVIRONMENTAL_CURTAILMENT",
                   FindingCode.CURTAILED_BAT: "ENVIRONMENTAL_CURTAILMENT"}
        key = mapping.get(code)
        return losses.get(key, 0.0) if key else 0.0

    def _findings(self, record: TurbineDay, losses: dict[str, float], valid_intervals: int,
                  residual_deviation: float, icing_deviation: float, icing_intervals: int,
                  median_yaw: float, mean_pitch: float, bias: float, gearbox_mean: float,
                  gearbox_hits: float, wake_exposure: float) -> list[Finding]:
        findings: list[Finding] = []
        if valid_intervals < settings.min_valid_intervals:
            findings.append(Finding(
                code=FindingCode.INSUFFICIENT_DATA, severity="INFO",
                detail=f"Only {valid_intervals} analysable ten-minute records; "
                       f"{settings.min_valid_intervals} are required for a performance verdict.",
                evidence={"valid_intervals": valid_intervals}, lost_energy_mwh=0.0))
            return findings

        icing = (icing_intervals >= settings.min_valid_intervals
                 and icing_deviation <= -settings.icing_deficit_threshold)
        if icing:
            findings.append(Finding(
                code=FindingCode.ICING, severity="CRITICAL",
                detail=f"Power deficit of {abs(icing_deviation) * 100:.1f} % over {icing_intervals} "
                       f"intervals at or below {settings.icing_temperature_c} degC with high humidity.",
                evidence={"icing_intervals": icing_intervals,
                          "deficit_pct": round(abs(icing_deviation) * 100.0, 2),
                          "temperature_threshold_c": settings.icing_temperature_c,
                          "humidity_threshold_pct": settings.icing_humidity_pct}, lost_energy_mwh=0.0))
        if median_yaw >= settings.yaw_error_threshold_deg:
            loss_pct = (1.0 - math.cos(math.radians(median_yaw)) ** 3) * 100.0
            findings.append(Finding(
                code=FindingCode.YAW_MISALIGNMENT, severity="WARNING",
                detail=f"Median nacelle-to-wind error {median_yaw:.1f} deg implies a cos-cubed power "
                       f"loss of {loss_pct:.1f} %.",
                evidence={"median_yaw_error_deg": round(median_yaw, 2),
                          "modelled_loss_pct": round(loss_pct, 2),
                          "threshold_deg": settings.yaw_error_threshold_deg}, lost_energy_mwh=0.0))
        if mean_pitch >= settings.pitch_offset_threshold_deg:
            loss_pct = settings.pitch_loss_coefficient_per_deg2 * mean_pitch * mean_pitch * 100.0
            findings.append(Finding(
                code=FindingCode.PITCH_MISALIGNMENT, severity="WARNING",
                detail=f"Mean below-rated pitch angle {mean_pitch:.2f} deg off the optimum; modelled "
                       f"Cp penalty {loss_pct:.1f} %.",
                evidence={"mean_pitch_deg": round(mean_pitch, 3), "modelled_loss_pct": round(loss_pct, 2),
                          "threshold_deg": settings.pitch_offset_threshold_deg}, lost_energy_mwh=0.0))
        if abs(bias) >= settings.sensor_bias_threshold_ms:
            findings.append(Finding(
                code=FindingCode.SENSOR_DRIFT, severity="WARNING",
                detail=f"Nacelle anemometer reads {bias:+.2f} m/s against the mast-derived rotor-plane "
                       f"wind speed; recalibrate the nacelle transfer function.",
                evidence={"bias_ms": round(bias, 3), "threshold_ms": settings.sensor_bias_threshold_ms},
                lost_energy_mwh=0.0))
        if gearbox_hits >= settings.gearbox_residual_fraction and gearbox_mean >= settings.gearbox_residual_threshold_k:
            findings.append(Finding(
                code=FindingCode.GEARBOX_TEMP_RISE, severity="WARNING",
                detail=f"Gearbox oil runs {gearbox_mean:.1f} K above the load-and-ambient thermal model "
                       f"in {gearbox_hits * 100:.0f} % of producing intervals.",
                evidence={"mean_residual_k": round(gearbox_mean, 2),
                          "fraction_above_threshold": round(gearbox_hits, 3),
                          "threshold_k": settings.gearbox_residual_threshold_k}, lost_energy_mwh=0.0))
        if not icing and residual_deviation <= -settings.performance_residual_threshold:
            waked = wake_exposure >= settings.wake_exposure_threshold
            code = FindingCode.UNDERPERFORMING_WAKE if waked else FindingCode.BLADE_DEGRADATION
            detail = (f"Measured energy {abs(residual_deviation) * 100:.1f} % below the wake-, yaw- and "
                      f"pitch-corrected reference while {wake_exposure * 100:.1f} % of the free-stream "
                      f"energy is already lost to array wakes; the Park model under-predicts the deficit.")
            if not waked:
                detail = (f"Measured energy {abs(residual_deviation) * 100:.1f} % below the yaw- and "
                          f"pitch-corrected reference on a near-free-stream machine "
                          f"({wake_exposure * 100:.1f} % wake exposure): rotor or blade degradation.")
            findings.append(Finding(
                code=code, severity="CRITICAL" if abs(residual_deviation) >= 0.08 else "WARNING",
                detail=detail,
                evidence={"residual_deviation_pct": round(residual_deviation * 100.0, 2),
                          "wake_exposure_pct": round(wake_exposure * 100.0, 2),
                          "threshold_pct": round(settings.performance_residual_threshold * 100.0, 2)},
                lost_energy_mwh=0.0))

        if losses["GRID_CURTAILMENT"] >= settings.curtailment_materiality_mwh:
            findings.append(Finding(
                code=FindingCode.CURTAILED_GRID, severity="INFO",
                detail=f"{losses['GRID_CURTAILMENT']:.2f} MWh withheld under a network export instruction.",
                evidence={"lost_energy_mwh": round(losses["GRID_CURTAILMENT"], 3)}, lost_energy_mwh=0.0))
        if losses["ENVIRONMENTAL_CURTAILMENT"] >= settings.curtailment_materiality_mwh:
            code, detail = self._environmental_finding(record)
            findings.append(Finding(
                code=code, severity="INFO",
                detail=f"{losses['ENVIRONMENTAL_CURTAILMENT']:.2f} MWh withheld: {detail}",
                evidence={"lost_energy_mwh": round(losses["ENVIRONMENTAL_CURTAILMENT"], 3)},
                lost_energy_mwh=0.0))
        return findings

    def _environmental_finding(self, record: TurbineDay) -> tuple[FindingCode, str]:
        """Separate noise-mode de-rating from a bat-protection stop by re-evaluating the rules."""
        turbine = self.turbines[record.turbine_id]
        mast = self.mast.series
        day_start = datetime.combine(record.operating_date, dt_time(0, 0), tzinfo=timezone.utc)
        bat_rule = self.constraints.bat_protection
        receptors = [r for r in self.constraints.noise_receptors
                     if record.turbine_id in r.affected_turbine_ids]
        bat_hits = noise_hits = 0
        for k in range(record.intervals):
            if record.scada.state[k] != "RS":
                continue
            gi = record.mast_offset_index + k
            moment = day_start + timedelta(minutes=record.interval_minutes * k)
            v_hub = self.hub_speed(mast.wind_speed_ms[gi], turbine)
            if (record.turbine_id in bat_rule.affected_turbine_ids
                    and self.bat_rule_active(moment, mast.air_temperature_c[gi], v_hub)):
                bat_hits += 1
                continue
            if any(self.noise_rule_active(r, moment, mast.wind_direction_deg[gi], v_hub) for r in receptors):
                noise_hits += 1
        if bat_hits >= noise_hits and bat_hits > 0:
            return FindingCode.CURTAILED_BAT, (f"bat-protection shutdown ({bat_rule.rule_id}) over "
                                               f"{bat_hits} intervals.")
        if noise_hits > 0:
            names = ", ".join(r.receptor_id for r in receptors) or "noise receptor"
            return FindingCode.CURTAILED_NOISE, (f"reduced-noise operation for {names} over "
                                                 f"{noise_hits} intervals.")
        return FindingCode.CURTAILED_NOISE, "operator-requested environmental shutdown."

    # =================================================================== #
    # Curtailment planner                                                 #
    # =================================================================== #
    def faulted_turbines(self) -> dict[str, str]:
        """Machines still in a supplier-scope outage at the end of their most recent SCADA day."""
        faulted: dict[str, str] = {}
        for tid, record in self._latest_record.items():
            state = record.scada.state[-1]
            if state in SUPPLIER_DOWNTIME_STATES:
                faulted[tid] = state
        return faulted

    def run_state_at_window_start(self, turbine_id: str) -> tuple[bool, int]:
        """(running, minutes already spent in that state) from the tail of the SCADA history."""
        record = self._latest_record.get(turbine_id)
        if record is None:
            return True, 10_000
        powers = record.scada.active_power_kw
        running = powers[-1] > 0.0
        minutes = 0
        for value in reversed(powers):
            if (value > 0.0) != running:
                break
            minutes += record.interval_minutes
        return running, minutes

    def plan(self, req: CurtailRequest, actor: str) -> CurtailResponse:
        forecast = self.forecast.intervals
        step = self.forecast.interval_minutes
        first = forecast[0].ts_utc
        last = forecast[-1].ts_utc + timedelta(minutes=step)
        if req.window_start_utc < first or req.window_end_utc > last:
            raise api_error(422, "WINDOW_OUTSIDE_FORECAST",
                            "The window must lie inside the published wind forecast horizon.",
                            {"forecast_start_utc": first.isoformat(), "forecast_end_utc": last.isoformat()})
        duration = (req.window_end_utc - req.window_start_utc).total_seconds() / 3600.0
        if duration > settings.max_window_hours:
            raise api_error(422, "WINDOW_TOO_LONG",
                            f"At most {settings.max_window_hours} hours per instruction set.",
                            {"requested_hours": round(duration, 2)})
        excluded = list(dict.fromkeys(req.exclude_turbine_ids or []))
        if len(excluded) > settings.max_exclusions:
            raise api_error(413, "TOO_MANY_EXCLUSIONS",
                            f"At most {settings.max_exclusions} turbine exclusions per request.")
        unknown = [t for t in excluded if t not in self.turbines]
        if unknown:
            raise api_error(404, "TURBINE_NOT_FOUND", "Unknown turbine ids in exclude_turbine_ids.",
                            {"unknown": unknown[:20]})
        receptor_noise: NoiseReceptor | None = None
        receptor_flicker: ShadowFlickerReceptor | None = None
        if req.driver == "NOISE":
            receptor_noise = self.noise_by_id.get(req.receptor_id or "")
            if receptor_noise is None:
                raise api_error(404, "RECEPTOR_NOT_FOUND", "Unknown noise receptor.",
                                {"known": sorted(self.noise_by_id)})
        if req.driver == "SHADOW_FLICKER":
            receptor_flicker = self.flicker_by_id.get(req.receptor_id or "")
            if receptor_flicker is None:
                raise api_error(404, "RECEPTOR_NOT_FOUND", "Unknown shadow-flicker receptor.",
                                {"known": sorted(self.flicker_by_id)})

        window = [f for f in forecast
                  if req.window_start_utc <= f.ts_utc < req.window_end_utc]
        if not window:
            raise api_error(422, "EMPTY_WINDOW", "The window contains no forecast intervals.")
        prices = {p.ts_utc: p for p in self.market.price_series}
        faulted = self.faulted_turbines()
        active = [tid for tid in sorted(self.turbines)
                  if tid not in faulted and tid not in set(excluded)]
        if not active:
            raise api_error(422, "NO_ACTIVE_TURBINES", "Every turbine is faulted or excluded.")

        dt_hours = step / 60.0
        tech_min = self.rated_kw * self.model.technical_min_fraction
        price_floor = req.price_floor_eur_mwh if req.price_floor_eur_mwh is not None \
            else settings.default_price_floor_eur_mwh
        noise_rules = self.constraints.noise_receptors if req.apply_standing_constraints else []
        if receptor_noise is not None and receptor_noise not in noise_rules:
            noise_rules = list(noise_rules) + [receptor_noise]
        flicker_rules = self.constraints.shadow_flicker_receptors if req.apply_standing_constraints else []
        if receptor_flicker is not None and receptor_flicker not in flicker_rules:
            flicker_rules = list(flicker_rules) + [receptor_flicker]
        bat_enabled = req.apply_standing_constraints or req.driver == "BAT_PROTECTION"

        running: dict[str, bool] = {}
        state_minutes: dict[str, int] = {}
        for tid in active:
            is_running, minutes_in_state = self.run_state_at_window_start(tid)
            running[tid] = is_running
            state_minutes[tid] = minutes_in_state

        per_turbine: dict[str, dict[str, Any]] = {
            tid: {"segments": [], "available": 0.0, "planned": 0.0, "revenue_foregone": Decimal("0"),
                  "revenue_protected": Decimal("0"), "foregone": 0.0, "stops": 0, "stopped_minutes": 0,
                  "derated_minutes": 0, "min_run_blocked": 0, "min_stop_blocked": 0} for tid in active}
        totals: list[IntervalTotal] = []
        warnings: list[str] = []
        farm_available = farm_planned = 0.0
        compensation_rate = req.compensation_eur_mwh

        for position, interval in enumerate(window):
            moment = interval.ts_utc
            price_point = prices.get(moment)
            value = price_point.day_ahead_eur_mwh if price_point else Decimal("0")
            if req.driver == "BALANCING_BID" and price_point is not None:
                value = price_point.balancing_eur_mwh
            rho = air_density(interval.air_temperature_c, interval.air_pressure_hpa,
                              interval.relative_humidity_pct)

            caps: dict[str, float] = {}
            reasons: dict[str, str] = {}
            available: dict[str, float] = {}
            for tid in active:
                turbine = self.turbines[tid]
                v_hub = self.hub_speed(interval.wind_speed_ms, turbine)
                v_free_norm = normalise_speed(v_hub, rho)
                deficit = self.wake_deficit(interval.wind_direction_deg, tid, v_free_norm)
                v_wake_norm = normalise_speed(v_hub * (1.0 - deficit), rho)
                avail = self.power_at(v_wake_norm)
                available[tid] = avail
                cap = avail
                reason = "NONE"
                for receptor in noise_rules:
                    if tid in receptor.affected_turbine_ids and \
                            self.noise_rule_active(receptor, moment, interval.wind_direction_deg, v_hub):
                        limit = self.noise_mode_cap.get(receptor.required_noise_mode, self.rated_kw)
                        if limit < cap:
                            cap, reason = limit, f"NOISE_{receptor.receptor_id}"
                for receptor in flicker_rules:
                    if tid in receptor.affected_turbine_ids and self.flicker_active(receptor, moment):
                        cap, reason = 0.0, f"SHADOW_FLICKER_{receptor.receptor_id}"
                if bat_enabled and tid in self.constraints.bat_protection.affected_turbine_ids and \
                        self.bat_rule_active(moment, interval.air_temperature_c, v_hub):
                    cap, reason = 0.0, "BAT_PROTECTION"
                caps[tid] = cap
                reasons[tid] = reason

            farm_cap: float | None = None
            farm_reason = "NONE"

            def tighten(limit: float, label: str) -> None:
                nonlocal farm_cap, farm_reason
                if farm_cap is None or limit < farm_cap:
                    farm_cap, farm_reason = limit, label

            if req.apply_standing_constraints:
                tighten(self.grid.export_limit_kw, "EXPORT_LIMIT")
                for instruction in self.market.dispatch_instructions:
                    if instruction.start_utc <= moment < instruction.end_utc:
                        tighten(instruction.cap_kw, f"DISPATCH_{instruction.instruction_id}")
                        if compensation_rate is None:
                            compensation_rate = instruction.compensation_eur_mwh
            if req.driver in ("GRID_EXPORT_CAP", "BALANCING_BID") and req.export_cap_kw is not None:
                tighten(req.export_cap_kw, "REQUEST_EXPORT_CAP")
            if req.driver == "NEGATIVE_PRICE" and value < price_floor:
                tighten(0.0, "NEGATIVE_PRICE")

            base: dict[str, float] = {}
            for tid in active:
                setpoint = min(available[tid], caps[tid])
                if not running[tid] and state_minutes[tid] < req.min_stop_minutes:
                    if setpoint > 0.0:
                        per_turbine[tid]["min_stop_blocked"] += 1
                        reasons[tid] = "MIN_STOP_TIME"
                    setpoint = 0.0
                base[tid] = max(0.0, setpoint)

            if farm_cap is not None and sum(base.values()) > farm_cap:
                stoppable = [tid for tid in active
                             if not (running[tid] and state_minutes[tid] < req.min_run_minutes)]
                for tid in active:
                    if tid not in stoppable and base[tid] > 0.0:
                        per_turbine[tid]["min_run_blocked"] += 1
                stop_order = self._stop_order(stoppable, base, req.balance_fatigue)
                base, stopped, feasible = self._allocate(base, farm_cap, tech_min, stop_order)
                for tid in stopped:
                    reasons[tid] = farm_reason
                if not feasible:
                    raise api_error(422, "EXPORT_CAP_INFEASIBLE",
                                    "The export cap cannot be met without breaking minimum run times.",
                                    {"interval_utc": moment.isoformat(), "cap_kw": farm_cap,
                                     "floor_kw": round(sum(base.values()), 1)})
                for tid in active:
                    if base[tid] < min(available[tid], caps[tid]) - 0.05 and reasons[tid] == "NONE":
                        reasons[tid] = farm_reason

            planned_total = 0.0
            stopped_count = 0
            for tid in active:
                setpoint = base[tid]
                planned_total += setpoint
                avail = available[tid]
                foregone = max(0.0, avail - setpoint) * dt_hours / MWH
                entry = per_turbine[tid]
                entry["available"] += avail * dt_hours / MWH
                entry["planned"] += setpoint * dt_hours / MWH
                entry["foregone"] += foregone
                quantity = Decimal(str(round(foregone, 6)))
                entry["revenue_foregone"] += quantity * max(Decimal("0"), value)
                entry["revenue_protected"] += quantity * max(Decimal("0"), -value)
                was_running = running[tid]
                now_running = setpoint > 0.0
                if now_running != was_running:
                    if not now_running:
                        entry["stops"] += 1
                    running[tid] = now_running
                    state_minutes[tid] = step
                else:
                    state_minutes[tid] += step
                if not now_running:
                    stopped_count += 1
                    entry["stopped_minutes"] += step
                    mode = "HELD_STOP" if reasons[tid] == "MIN_STOP_TIME" else "STOP"
                elif setpoint < avail - 0.05:
                    entry["derated_minutes"] += step
                    mode = "NOISE_MODE" if reasons[tid].startswith("NOISE_") else "DERATE"
                else:
                    mode = "RUN_FREE"
                self._append_segment(entry["segments"], moment, step, mode, setpoint, reasons[tid])

            farm_available += sum(available.values()) * dt_hours / MWH
            farm_planned += planned_total * dt_hours / MWH
            totals.append(IntervalTotal(
                index=position, ts_utc=moment, available_kw=round(sum(available.values()), 1),
                planned_kw=round(planned_total, 1),
                cap_kw=None if farm_cap is None else round(farm_cap, 1), price_eur_mwh=value,
                binding_constraint=farm_reason if farm_cap is not None
                and planned_total < sum(available.values()) - 0.05 else "NONE",
                turbines_running=len(active) - stopped_count, turbines_stopped=stopped_count))

        plans: list[TurbinePlan] = []
        total_compensation = Decimal("0")
        total_foregone_revenue = Decimal("0")
        total_protected = Decimal("0")
        for tid in sorted(self.turbines):
            if tid in faulted:
                plans.append(self._excluded_plan(tid, "EXCLUDED_FAULTED", req, faulted[tid]))
                continue
            if tid in set(excluded):
                plans.append(self._excluded_plan(tid, "EXCLUDED_BY_REQUEST", req, "operator exclusion"))
                continue
            entry = per_turbine[tid]
            compensation = money(Decimal(str(round(entry["foregone"], 6)))
                                 * (compensation_rate if compensation_rate is not None else Decimal("0")))
            total_compensation += compensation
            total_foregone_revenue += money(entry["revenue_foregone"])
            total_protected += money(entry["revenue_protected"])
            duty_before = self.turbines[tid].cumulative_curtailment_hours
            plans.append(TurbinePlan(
                turbine_id=tid, status="PLANNED", segments=entry["segments"],
                energy_available_mwh=round(entry["available"], 4),
                energy_planned_mwh=round(entry["planned"], 4),
                energy_foregone_mwh=round(entry["foregone"], 4),
                revenue_foregone_eur=money(entry["revenue_foregone"]),
                revenue_protected_eur=money(entry["revenue_protected"]),
                compensation_eur=compensation, stop_count=entry["stops"],
                stopped_minutes=entry["stopped_minutes"], derated_minutes=entry["derated_minutes"],
                min_run_blocked_intervals=entry["min_run_blocked"],
                min_stop_blocked_intervals=entry["min_stop_blocked"],
                curtailment_duty_hours_before=round(duty_before, 2),
                curtailment_duty_hours_after=round(duty_before + (entry["stopped_minutes"]
                                                                  + entry["derated_minutes"]) / 60.0, 2)))

        if not totals:
            warnings.append("The window resolved to no forecast intervals.")
        if any(t.cap_kw is None for t in totals):
            warnings.append("No farm-level cap applied in at least one interval.")
        foregone_total = round(farm_available - farm_planned, 4)
        farm = {
            "turbines_planned": len(active), "turbines_excluded_faulted": len(faulted),
            "turbines_excluded_by_request": len(set(excluded) - set(faulted)),
            "energy_available_mwh": round(farm_available, 4), "energy_planned_mwh": round(farm_planned, 4),
            "energy_foregone_mwh": foregone_total,
            "revenue_foregone_eur": str(money(total_foregone_revenue)),
            "revenue_protected_eur": str(money(total_protected)),
            "compensation_eur": str(money(total_compensation)),
            "net_revenue_impact_eur": str(money(total_compensation + total_protected - total_foregone_revenue)),
            "peak_planned_kw": round(max((t.planned_kw for t in totals), default=0.0), 1),
            "tightest_cap_kw": round(min((t.cap_kw for t in totals if t.cap_kw is not None),
                                         default=0.0), 1),
            "stop_events": sum(p.stop_count for p in plans),
            "turbines_stopped_at_some_point": sum(1 for p in plans if p.stopped_minutes > 0),
            "turbines_derated_at_some_point": sum(1 for p in plans if p.derated_minutes > 0),
            "compensation_rate_eur_mwh": str(compensation_rate) if compensation_rate is not None else None,
            "min_run_minutes": req.min_run_minutes, "min_stop_minutes": req.min_stop_minutes,
            "currency": self.market.currency,
        }
        return CurtailResponse(
            request_id=req.request_id, idempotent_replay=False, mode=req.mode, committed=False,
            instruction_set_id=None, driver=req.driver, window_start_utc=req.window_start_utc,
            window_end_utc=req.window_end_utc, intervals=len(window), farm=farm,
            interval_totals=totals, turbines=plans, warnings=warnings)

    def _excluded_plan(self, turbine_id: str, status: str, req: CurtailRequest, reason: str) -> TurbinePlan:
        duty = self.turbines[turbine_id].cumulative_curtailment_hours
        return TurbinePlan(
            turbine_id=turbine_id, status=status,  # type: ignore[arg-type]
            segments=[SetpointSegment(start_utc=req.window_start_utc, end_utc=req.window_end_utc,
                                      intervals=0, mode=status,  # type: ignore[arg-type]
                                      setpoint_kw=None, binding_constraint=reason)],
            energy_available_mwh=0.0, energy_planned_mwh=0.0, energy_foregone_mwh=0.0,
            revenue_foregone_eur=Decimal("0.00"), revenue_protected_eur=Decimal("0.00"),
            compensation_eur=Decimal("0.00"), stop_count=0, stopped_minutes=0, derated_minutes=0,
            min_run_blocked_intervals=0, min_stop_blocked_intervals=0,
            curtailment_duty_hours_before=round(duty, 2), curtailment_duty_hours_after=round(duty, 2))

    def _stop_order(self, stoppable: list[str], base: dict[str, float], balance_fatigue: bool) -> list[str]:
        """Stop the cheapest machines first, nudged towards those with the least curtailment duty."""
        duties = [self.turbines[t].cumulative_curtailment_hours for t in stoppable] or [1.0]
        worst = max(duties) or 1.0

        def score(tid: str) -> tuple[float, str]:
            value = base[tid] / self.rated_kw
            if balance_fatigue:
                value += settings.fatigue_weight * (self.turbines[tid].cumulative_curtailment_hours / worst)
            return value, tid

        return sorted((t for t in stoppable if base[t] > 0.0), key=score)

    @staticmethod
    def _ceiling(values: list[float], cap: float) -> float:
        """Exact water-filling ceiling c with sum(min(v, c)) == cap."""
        ordered = sorted(values)
        prefix = 0.0
        remaining = len(ordered)
        for index, value in enumerate(ordered):
            if prefix + value * (len(ordered) - index) > cap:
                return max(0.0, (cap - prefix) / (len(ordered) - index))
            prefix += value
            remaining -= 1
        return float("inf") if remaining >= 0 else 0.0

    def _allocate(self, base: dict[str, float], cap: float, tech_min: float,
                  stop_order: list[str]) -> tuple[dict[str, float], set[str], bool]:
        """Water-fill the farm cap, stopping machines only when de-rating cannot reach it."""
        stopped: set[str] = set()
        live = dict(base)
        for _ in range(len(stop_order) + 1):
            values = [v for v in live.values() if v > 0.0]
            if sum(values) <= cap:
                result = {tid: (0.0 if tid in stopped else live[tid]) for tid in base}
                return self._floor_to_cap(result, cap), stopped, True
            ceiling = self._ceiling(values, cap)
            if ceiling >= tech_min:
                result = {tid: (0.0 if tid in stopped else min(live[tid], ceiling)) for tid in base}
                return self._floor_to_cap(result, cap), stopped, True
            nxt = next((t for t in stop_order if t not in stopped and live.get(t, 0.0) > 0.0), None)
            if nxt is None:
                result = {tid: (0.0 if tid in stopped else min(live[tid], max(ceiling, 0.0)))
                          for tid in base}
                return self._floor_to_cap(result, cap), stopped, False
            stopped.add(nxt)
            live[nxt] = 0.0
        return self._floor_to_cap({tid: 0.0 for tid in base}, cap), stopped, True

    @staticmethod
    def _floor_to_cap(values: dict[str, float], cap: float) -> dict[str, float]:
        """Round set points down to 0.1 kW and shave any floating-point overshoot off the cap."""
        result = {tid: math.floor(max(0.0, v) * 10.0) / 10.0 for tid, v in values.items()}
        excess = sum(result.values()) - cap
        if excess > 0:
            for tid in sorted(result, key=lambda t: -result[t]):
                if excess <= 0:
                    break
                cut = min(result[tid], excess)
                result[tid] = round(result[tid] - cut, 1)
                excess -= cut
        return result

    @staticmethod
    def _append_segment(segments: list[SetpointSegment], moment: datetime, step: int, mode: str,
                        setpoint: float, reason: str) -> None:
        rounded = round(setpoint, 1)
        end = moment + timedelta(minutes=step)
        if segments:
            last = segments[-1]
            if last.mode == mode and last.binding_constraint == reason and \
                    last.setpoint_kw is not None and abs(last.setpoint_kw - rounded) < 0.2 and \
                    last.end_utc == moment:
                last.end_utc = end
                last.intervals += 1
                return
        segments.append(SetpointSegment(start_utc=moment, end_utc=end, intervals=1,
                                        mode=mode,  # type: ignore[arg-type]
                                        setpoint_kw=rounded, binding_constraint=reason))

    # --- commit ------------------------------------------------------------- #
    def commit(self, req: CurtailRequest, response: CurtailResponse, actor: str) -> CurtailResponse:
        with self.lock:
            clash = next((s for s in self.instruction_sets.values()
                          if s.driver == req.driver and s.window_start_utc < req.window_end_utc
                          and req.window_start_utc < s.window_end_utc), None)
            if clash is not None:
                raise api_error(409, "INSTRUCTION_SET_CONFLICT",
                                "A committed instruction set for this driver already overlaps the window.",
                                {"instruction_set_id": clash.instruction_set_id,
                                 "window_start_utc": clash.window_start_utc.isoformat(),
                                 "window_end_utc": clash.window_end_utc.isoformat()})
            identifier = f"ISET-{uuid.uuid4().hex[:10].upper()}"
            record = InstructionSet(
                instruction_set_id=identifier, request_id=req.request_id, driver=req.driver,
                window_start_utc=req.window_start_utc, window_end_utc=req.window_end_utc,
                committed_at=utcnow(), actor=actor, notes=req.notes,
                energy_foregone_mwh=float(response.farm["energy_foregone_mwh"]),
                revenue_foregone_eur=Decimal(str(response.farm["revenue_foregone_eur"])),
                turbine_minutes={p.turbine_id: p.stopped_minutes + p.derated_minutes
                                 for p in response.turbines if p.status == "PLANNED"},
                turbine_energy_mwh={p.turbine_id: p.energy_foregone_mwh
                                    for p in response.turbines if p.status == "PLANNED"})
            self.instruction_sets[identifier] = record
            return response.model_copy(update={"committed": True, "instruction_set_id": identifier})

    def scheduled_for(self, turbine_id: str) -> tuple[int, float, list[str]]:
        minutes = 0
        energy = 0.0
        identifiers: list[str] = []
        for record in self.instruction_sets.values():
            turbine_minutes = record.turbine_minutes.get(turbine_id, 0)
            turbine_energy = record.turbine_energy_mwh.get(turbine_id, 0.0)
            if turbine_minutes or turbine_energy:
                minutes += turbine_minutes
                energy += turbine_energy
                identifiers.append(record.instruction_set_id)
        return minutes, round(energy, 4), identifiers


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
    state.engine = Engine(raw, parse_rows(TurbineDay, raw, "turbine_days"))
    state.idempotency = IdempotencyCache()
    state.started_at = utcnow()
    logger.info("Loaded %d turbine-days across %d turbines (%s)", len(state.engine.records),
                len(state.engine.turbines), state.engine.site.name)
    yield


app = FastAPI(title=settings.app_name, version=settings.app_version, lifespan=lifespan,
              responses={401: {"model": ErrorEnvelope}, 422: {"model": ErrorEnvelope},
                         429: {"model": ErrorEnvelope}})
install_infra(app)


@app.get("/health", tags=["ops"])
def health() -> dict[str, Any]:
    engine = state.engine
    age = (utcnow() - engine.forecast.issued_utc).total_seconds() / 3600.0
    return {"status": "ok", "version": settings.app_version, "turbine_days": len(engine.records),
            "turbines": len(engine.turbines), "site": engine.site.site_id,
            "installed_capacity_kw": engine.site.installed_capacity_kw,
            "forecast_issued_utc": engine.forecast.issued_utc.isoformat(),
            "forecast_age_hours": round(age, 2),
            "committed_instruction_sets": len(engine.instruction_sets),
            "uptime_seconds": int((utcnow() - state.started_at).total_seconds())}


@app.get("/api/v1/turbines/performance", response_model=PerformancePage, tags=["performance"])
def turbine_performance(
    _: Annotated[str, Depends(require_api_key)],
    turbine_id: Annotated[list[str] | None, Query(max_length=80)] = None,
    feeder_id: Annotated[str | None, Query(max_length=16)] = None,
    state_code: Annotated[list[str] | None, Query(alias="state", max_length=20)] = None,
    finding: Annotated[list[FindingCode] | None, Query()] = None,
    min_lost_energy_mwh: Annotated[float | None, Query(ge=0, le=1000)] = None,
    availability_band: Annotated[list[AvailabilityBand] | None, Query()] = None,
    date_from: Annotated[date | None, Query()] = None,
    date_to: Annotated[date | None, Query()] = None,
    has_scheduled_curtailment: Annotated[bool | None, Query()] = None,
    include_power_curve: Annotated[bool, Query()] = False,
    sort_by: Annotated[Literal["lost_energy", "performance_index", "availability", "capacity_factor",
                               "date", "turbine"], Query()] = "lost_energy",
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=200)] = 25,
) -> PerformancePage:
    engine = state.engine
    if date_from and date_to and date_to < date_from:
        raise api_error(422, "INVALID_DATE_RANGE", "date_to must not precede date_from.",
                        {"date_from": date_from.isoformat(), "date_to": date_to.isoformat()})
    wanted_turbines = set(turbine_id) if turbine_id else None
    if wanted_turbines:
        unknown = sorted(wanted_turbines - set(engine.turbines))
        if unknown:
            raise api_error(404, "TURBINE_NOT_FOUND", "Unknown turbine ids.", {"unknown": unknown[:20]})
    wanted_states = {s.upper() for s in state_code} if state_code else None
    if wanted_states:
        unknown_states = sorted(wanted_states - set(engine.categories))
        if unknown_states:
            raise api_error(422, "UNKNOWN_STATE", "Unknown IEC 61400-26-1 category code.",
                            {"unknown": unknown_states, "allowed": sorted(engine.categories)})
    wanted_findings = set(finding) if finding else None
    wanted_bands = set(availability_band) if availability_band else None

    rows: list[PerformanceRow] = []
    with engine.lock:
        for record in engine.records.values():
            if wanted_turbines and record.turbine_id not in wanted_turbines:
                continue
            if date_from and record.operating_date < date_from:
                continue
            if date_to and record.operating_date > date_to:
                continue
            if feeder_id and engine.turbines[record.turbine_id].feeder_id != feeder_id.upper():
                continue
            row = engine.analyse(record)
            if wanted_states and row.dominant_state not in wanted_states:
                continue
            if wanted_findings and not ({f.code for f in row.findings} & wanted_findings):
                continue
            if min_lost_energy_mwh is not None and row.lost_energy_mwh < min_lost_energy_mwh:
                continue
            if wanted_bands and row.availability_band not in wanted_bands:
                continue
            minutes, energy, identifiers = engine.scheduled_for(record.turbine_id)
            if has_scheduled_curtailment is not None and (minutes > 0) != has_scheduled_curtailment:
                continue
            rows.append(row.model_copy(update={
                "scheduled_curtailment_minutes": minutes, "scheduled_energy_foregone_mwh": energy,
                "instruction_set_ids": identifiers,
                "power_curve_bins": row.power_curve_bins if include_power_curve else []}))
        committed = len(engine.instruction_sets)
        committed_energy = round(sum(s.energy_foregone_mwh for s in engine.instruction_sets.values()), 4)
        guarantee = engine.warranty.availability_guarantee_pct
        damages_rate = engine.warranty.liquidated_damages_eur_per_mwh

    keys = {
        "lost_energy": lambda r: (-r.lost_energy_mwh, r.turbine_id),
        "performance_index": lambda r: (r.energy_performance_index, r.turbine_id),
        "availability": lambda r: (r.energy_based_availability, r.turbine_id),
        "capacity_factor": lambda r: (-r.capacity_factor, r.turbine_id),
        "date": lambda r: (r.operating_date, r.turbine_id),
        "turbine": lambda r: (r.turbine_id, r.operating_date.isoformat()),
    }
    rows.sort(key=keys[sort_by])
    window, meta = paginate(rows, page, page_size)

    by_cause = {cause: round(sum(r.lost_energy_by_cause[cause] for r in rows), 3) for cause in LOSS_CAUSES}
    actual = sum(r.actual_energy_mwh for r in rows)
    potential = sum(r.potential_energy_mwh for r in rows)
    supplier_lost = sum(sum(r.lost_energy_by_cause[c] for c in SUPPLIER_SCOPE_CAUSES) for r in rows)
    hours = sum(r.intervals for r in rows) * state.engine.mast.interval_minutes / 60.0
    rated_mw = state.engine.rated_kw / MWH
    fleet_energy_availability = (1.0 - supplier_lost / potential) * 100.0 if potential > 0 else 100.0
    total_minutes = sum(r.intervals for r in rows) * state.engine.mast.interval_minutes
    downtime = sum(sum(r.availability_minutes_by_category.get(code, 0) for code in SUPPLIER_DOWNTIME_STATES)
                   for r in rows)
    fleet_time_availability = ((total_minutes - downtime) / total_minutes * 100.0) if total_minutes else 100.0
    shortfall_pct = max(0.0, guarantee - fleet_energy_availability)
    shortfall_mwh = potential * shortfall_pct / 100.0
    per_turbine: dict[str, dict[str, float]] = defaultdict(lambda: {"lost": 0.0, "actual": 0.0,
                                                                    "potential": 0.0, "supplier": 0.0})
    for row in rows:
        bucket = per_turbine[row.turbine_id]
        bucket["lost"] += row.lost_energy_mwh
        bucket["actual"] += row.actual_energy_mwh
        bucket["potential"] += row.potential_energy_mwh
        bucket["supplier"] += sum(row.lost_energy_by_cause[c] for c in SUPPLIER_SCOPE_CAUSES)
    worst = sorted(per_turbine.items(), key=lambda kv: -kv[1]["lost"])[:5]
    findings_by_code: dict[str, int] = defaultdict(int)
    for row in rows:
        for item in row.findings:
            findings_by_code[item.code.value] += 1

    summary = {
        "turbine_days": len(rows),
        "turbines": len({r.turbine_id for r in rows}),
        "actual_energy_mwh": round(actual, 3),
        "potential_energy_mwh": round(potential, 3),
        "lost_energy_mwh": round(sum(r.lost_energy_mwh for r in rows), 3),
        "lost_energy_by_cause_mwh": by_cause,
        "farm_capacity_factor": round(actual / (hours * rated_mw), 4) if hours > 0 else 0.0,
        "findings_by_code": dict(sorted(findings_by_code.items())),
        "worst_turbines": [{"turbine_id": tid, "lost_energy_mwh": round(v["lost"], 3),
                            "actual_energy_mwh": round(v["actual"], 3),
                            "energy_based_availability": round(1.0 - v["supplier"] / v["potential"], 5)
                            if v["potential"] > 0 else 1.0} for tid, v in worst],
        "warranty_position": {
            "basis": state.engine.warranty.basis,
            "standard": "IEC 61400-26-2",
            "guarantee_pct": guarantee,
            "fleet_energy_based_availability_pct": round(fleet_energy_availability, 4),
            "fleet_time_based_availability_pct": round(fleet_time_availability, 4),
            "shortfall_pct": round(shortfall_pct, 4),
            "shortfall_energy_mwh": round(shortfall_mwh, 3),
            "liquidated_damages_eur": str(money(Decimal(str(round(shortfall_mwh, 6))) * damages_rate)),
            "note": "ILLUSTRATIVE warranty settlement; excluded categories are "
                    f"{state.engine.warranty.excluded_loss_categories}."},
        "committed_instruction_sets": committed,
        "committed_energy_foregone_mwh": committed_energy,
    }
    return PerformancePage(
        as_of=utcnow(),
        data_window={"from": min((r.operating_date for r in rows), default=date.min).isoformat(),
                     "to": max((r.operating_date for r in rows), default=date.min).isoformat()},
        data=window, pagination=meta, summary=summary)


@app.post("/api/v1/dispatch/curtail", response_model=CurtailResponse, tags=["dispatch"])
def dispatch_curtail(req: CurtailRequest, actor: Annotated[str, Depends(require_api_key)]) -> CurtailResponse:
    fingerprint = hashlib.sha256(
        json.dumps(req.model_dump(mode="json", exclude={"request_id"}), sort_keys=True,
                   default=str).encode()).hexdigest()
    cached = state.idempotency.get(str(req.request_id))
    if cached is not None:
        if cached.payload_fingerprint != fingerprint:
            raise api_error(409, "IDEMPOTENCY_KEY_REUSED",
                            "This request_id was already used with a different payload.",
                            {"request_id": str(req.request_id)})
        return cached.response.model_copy(update={"idempotent_replay": True})

    engine = state.engine
    with engine.lock:
        response = engine.plan(req, actor)
        if req.mode == "COMMIT":
            response = engine.commit(req, response, actor)
    state.idempotency.put(str(req.request_id), CachedPlan(payload_fingerprint=fingerprint, response=response))
    logger.info("curtail %s driver=%s mode=%s intervals=%d foregone=%.2f MWh set=%s actor=%s",
                req.request_id, req.driver, req.mode, response.intervals,
                response.farm["energy_foregone_mwh"], response.instruction_set_id, actor)
    return response


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000)
