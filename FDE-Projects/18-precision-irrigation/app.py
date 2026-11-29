"""
app.py -- Precision Irrigation Scheduling (FAO-56)
==================================================

FastAPI + Pydantic v2 irrigation scheduler built on FAO Irrigation and
Drainage Paper 56 (Allen, Pereira, Raes and Smith, 1998).

* **Reference ET.** Daily FAO-56 Penman-Monteith ET0 from Tmax, Tmin, RHmax,
  RHmin, 2 m wind and solar radiation, with extraterrestrial radiation from
  latitude and day of year (eq. 6, 7-13, 17, 21, 37-39).
* **Crop ET.** Single crop coefficient Kc curve (initial, development, mid,
  late stages) with the climate adjustment of Kc mid/end for wind, RHmin and
  crop height (eq. 62).
* **Root-zone water balance.** Daily balance (eq. 85) of TAW, RAW = p x TAW
  with p adjusted for ETc (Annex 8), and the water-stress coefficient Ks
  (eq. 84). Starts from the agronomist's balance-start estimate and the
  recorded irrigations, then fuses a soil-moisture sensor after quality
  control (stale, stuck, out of range, disagreeing with the model).
* **Scheduling.** Projects depletion over the forecast with rain weighted by
  probability, finds when each zone reaches RAW, and books refills into
  farm-local off-peak windows within the shared pump capacity. Gross depth
  covers application efficiency and the leaching requirement for saline
  water (LR = ECw / (5 ECe - ECw)). Events are deferred when rain is likely,
  capped by the seasonal water allocation, and priced by time-of-use tariff.

Endpoints
---------
GET  /api/v1/zones/water-status    Root-zone depletion, stress and days to trigger per zone.
POST /api/v1/irrigation/schedule   Plan (or commit) irrigation events.
GET  /health                       Liveness and readiness.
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
DEV_API_KEY = "dev-irrigation-key-change-me"
CENT = Decimal("0.01")


class ServiceSettings(BaseSettings):
    """Common runtime settings. Every field can be overridden with ``IRRIGATION_<FIELD_NAME>``."""

    model_config = SettingsConfigDict(env_prefix="IRRIGATION_", env_file=".env", extra="ignore")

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
        logging.getLogger("security").warning("Default development API key is active -- set IRRIGATION_API_KEYS.")


class Settings(ServiceSettings):
    app_name: str = "Precision Irrigation Scheduling (FAO-56)"
    dataset_path: Path = BASE_DIR / "irrigation_zones.json"
    sensor_max_age_hours: float = Field(default=24, gt=0)
    sensor_disagreement_fraction_taw: float = Field(default=0.30, gt=0, le=1)
    sensor_weight: float = Field(default=0.7, ge=0, le=1)
    rain_defer_probability: float = Field(default=0.7, gt=0, le=1)
    rain_defer_fraction_of_net: float = Field(default=0.5, gt=0, le=2)
    stressed_ks: float = Field(default=0.8, gt=0, le=1)


settings = Settings()
logger = configure_logging("irrigation")


# =========================================================================== #
# FAO-56 equations                                                            #
# =========================================================================== #
def sat_vp(t: float) -> float:
    """Saturation vapour pressure e°(T), kPa (eq. 11)."""
    return 0.6108 * math.exp(17.27 * t / (t + 237.3))


def extraterrestrial_radiation(lat_deg: float, doy: int) -> float:
    """Ra, MJ m-2 day-1 (eq. 21 with 23-25)."""
    phi = math.radians(lat_deg)
    dr = 1 + 0.033 * math.cos(2 * math.pi * doy / 365)
    delta = 0.409 * math.sin(2 * math.pi * doy / 365 - 1.39)
    ws = math.acos(max(-1.0, min(1.0, -math.tan(phi) * math.tan(delta))))
    return 24 * 60 / math.pi * 0.0820 * dr * (ws * math.sin(phi) * math.sin(delta) +
                                               math.cos(phi) * math.cos(delta) * math.sin(ws))


def et0_pm(tmax: float, tmin: float, rhmax: float, rhmin: float, u2: float, rs: float, lat: float, elev: float,
           doy: int) -> float:
    """FAO-56 Penman-Monteith reference evapotranspiration, mm/day (eq. 6), with G = 0 for daily steps."""
    tmean = (tmax + tmin) / 2
    pressure = 101.3 * ((293 - 0.0065 * elev) / 293) ** 5.26          # eq. 7
    gamma = 0.000665 * pressure                                       # eq. 8
    es = (sat_vp(tmax) + sat_vp(tmin)) / 2                            # eq. 12
    ea = (sat_vp(tmin) * rhmax / 100 + sat_vp(tmax) * rhmin / 100) / 2  # eq. 17
    delta = 4098 * sat_vp(tmean) / (tmean + 237.3) ** 2               # eq. 13
    ra = extraterrestrial_radiation(lat, doy)
    rso = (0.75 + 2e-5 * elev) * ra                                   # eq. 37
    rns = 0.77 * rs                                                   # eq. 38, albedo 0.23
    ratio = min(1.0, rs / rso) if rso > 0 else 0.5
    rnl = 4.903e-9 * (((tmax + 273.16) ** 4 + (tmin + 273.16) ** 4) / 2) * (0.34 - 0.14 * math.sqrt(max(ea, 0))) * \
        (1.35 * ratio - 0.35)                                         # eq. 39
    rn = rns - rnl
    num = 0.408 * delta * rn + gamma * 900 / (tmean + 273) * u2 * (es - ea)
    return max(0.0, num / (delta + gamma * (1 + 0.34 * u2)))


def effective_rain(rain: float) -> float:
    """Rain reaching the root zone: none below 2 mm (interception, evaporation), 85 % above (runoff losses)."""
    return 0.0 if rain < 2.0 else 0.85 * rain


def leaching_requirement(ecw: float, ece_threshold: float) -> float:
    """LR = ECw / (5 ECe - ECw) (FAO-29 / Rhoades), bounded to [0, 0.5]."""
    denom = 5 * ece_threshold - ecw
    return 0.5 if denom <= 0 else max(0.0, min(0.5, ecw / denom))


# =========================================================================== #
# Models                                                                      #
# =========================================================================== #
class Tariff(StrictModel):
    off_peak: Decimal = Field(ge=0)
    mid: Decimal = Field(ge=0)
    peak: Decimal = Field(ge=0)


class Farm(StrictModel):
    farm_id: str
    name: str
    latitude: float = Field(ge=-66, le=66)
    elevation_m: float = Field(ge=-400, le=5000)
    timezone: str
    pump_capacity_m3h: float = Field(gt=0)
    energy_kwh_per_m3: float = Field(ge=0)
    water_ec_ds_m: float = Field(ge=0, le=20)
    off_peak_start_hour: int = Field(ge=0, le=23)
    off_peak_end_hour: int = Field(ge=0, le=23)
    tariff_per_kwh: Tariff
    peak_hours: list[int]
    currency: str = Field(pattern=r"^[A-Z]{3}$")

    @field_validator("timezone")
    @classmethod
    def _tz(cls, value: str) -> str:
        ZoneInfo(value)
        return value


class WeatherDay(StrictModel):
    date: date
    tmax_c: float = Field(ge=-40, le=60)
    tmin_c: float = Field(ge=-50, le=45)
    rh_max_pct: float = Field(ge=0, le=100)
    rh_min_pct: float = Field(ge=0, le=100)
    wind_2m_ms: float = Field(ge=0, le=40)
    solar_mj_m2: float = Field(ge=0, le=45)
    rain_mm: float = Field(ge=0, le=500)
    rain_probability: float | None = Field(default=None, ge=0, le=1)

    @model_validator(mode="after")
    def _consistent(self) -> "WeatherDay":
        if self.tmin_c > self.tmax_c or self.rh_min_pct > self.rh_max_pct:
            raise ValueError("tmin/rh_min must not exceed tmax/rh_max")
        return self


class FarmWeather(StrictModel):
    observed: list[WeatherDay]
    forecast: list[WeatherDay] = Field(min_length=1)


class IrrigationEvent(StrictModel):
    date: date
    gross_mm: float = Field(gt=0, le=300)


class Sensor(StrictModel):
    sensor_id: str
    depth_cm: int = Field(ge=1, le=300)
    reading_vwc: float = Field(ge=0, le=0.7)
    timestamp: datetime
    recent_readings: list[float] = Field(default_factory=list)

    @field_validator("timestamp")
    @classmethod
    def _aware(cls, value: datetime) -> datetime:
        return require_aware(value, "timestamp")  # type: ignore[return-value]


class BalanceStart(StrictModel):
    date: date
    depletion_mm: float = Field(ge=0)


class Zone(StrictModel):
    zone_id: str = Field(pattern=r"^ZONE-\d{4}$")
    farm_id: str
    name: str
    crop: str
    season_start_date: date
    kc_ini: float = Field(gt=0, le=1.5)
    kc_mid: float = Field(gt=0, le=1.5)
    kc_end: float = Field(gt=0, le=1.5)
    stage_lengths_days: list[int] = Field(min_length=4, max_length=4)
    root_depth_m: float = Field(gt=0, le=4)
    depletion_fraction_p: float = Field(gt=0, lt=1)
    crop_height_m: float = Field(gt=0, le=10)
    salinity_threshold_ece_ds_m: float = Field(gt=0, le=30)
    soil_texture: str
    theta_fc: float = Field(gt=0, lt=1)
    theta_wp: float = Field(ge=0, lt=1)
    theta_sat: float = Field(gt=0, le=1)
    irrigation_system: Literal["DRIP", "MICRO_SPRINKLER", "CENTER_PIVOT", "SOLID_SET_SPRINKLER", "FURROW"]
    application_efficiency: float = Field(gt=0, le=1)
    application_rate_mm_h: float = Field(gt=0, le=100)
    max_run_hours: float = Field(gt=0, le=24)
    area_ha: float = Field(gt=0, le=2000)
    balance_start: BalanceStart
    irrigation_events: list[IrrigationEvent]
    soil_moisture_sensor: Sensor | None
    allocation_remaining_mm: float = Field(ge=0)
    synthetic_sensor_fault: str | None = None
    synthetic_true_depletion_mm: float | None = None

    @model_validator(mode="after")
    def _soil(self) -> "Zone":
        if not self.theta_wp < self.theta_fc < self.theta_sat:
            raise ValueError("require theta_wp < theta_fc < theta_sat")
        return self

    @property
    def taw(self) -> float:
        return 1000 * (self.theta_fc - self.theta_wp) * self.root_depth_m

    @property
    def flow_m3h(self) -> float:
        return self.application_rate_mm_h * self.area_ha * 10


class DayProjection(BaseModel):
    date: date
    et0_mm: float
    kc: float
    etc_mm: float
    expected_rain_mm: float
    irrigation_net_mm: float
    depletion_end_mm: float
    ks: float


ZoneStatusLiteral = Literal["WATERLOGGED", "STRESSED", "IRRIGATE_NOW", "APPROACHING", "OK"]


class ZoneWaterStatus(BaseModel):
    zone_id: str
    farm_id: str
    name: str
    crop: str
    growth_stage: str
    days_after_season_start: int
    irrigation_system: str
    area_ha: float
    kc: float
    et0_today_mm: float
    etc_today_mm: float
    et0_last_7d_mm: float
    taw_mm: float
    raw_mm: float
    p_adjusted: float
    depletion_mm: float
    depletion_pct_taw: float
    ks: float
    status: ZoneStatusLiteral
    days_to_trigger: int | None
    trigger_date: date | None
    depletion_source: Literal["SENSOR", "BLENDED", "MODEL"]
    model_depletion_mm: float
    sensor_depletion_mm: float | None
    sensor_flags: list[str]
    allocation_remaining_mm: float
    scheduled_events: list[dict[str, Any]]
    projection: list[DayProjection]


class StatusPage(BaseModel):
    as_of: date
    data: list[ZoneWaterStatus]
    pagination: PageMeta
    summary: dict[str, Any]


class ScheduleRequest(StrictModel):
    request_id: uuid.UUID
    zone_ids: list[str] | None = Field(default=None, max_length=500)
    farm_id: str | None = None
    horizon_days: int = Field(default=3, ge=1, le=7)
    mode: Literal["PLAN", "COMMIT"] = "PLAN"
    respect_off_peak: bool = True
    allow_peak_for_stressed: bool = True
    refill_fraction: float = Field(default=1.0, ge=0.5, le=1.0, description="Share of depletion to refill (below 1 = deficit)")
    min_event_mm: float = Field(default=5.0, ge=0, le=50)

    @model_validator(mode="after")
    def _scope(self) -> "ScheduleRequest":
        if not self.zone_ids and not self.farm_id:
            raise ValueError("provide zone_ids or farm_id")
        return self


class PlannedEvent(BaseModel):
    event_id: str | None
    zone_id: str
    farm_id: str
    night_of: date
    start_local: datetime
    end_local: datetime
    runtime_hours: float
    net_mm: float
    gross_mm: float
    leaching_fraction: float
    volume_m3: float
    flow_m3h: float
    energy_kwh: float
    energy_cost: Decimal
    currency: str
    peak_hours_used: float


class ZonePlan(BaseModel):
    zone_id: str
    farm_id: str
    outcome: Literal["SCHEDULED", "DEFERRED_RAIN", "NOT_NEEDED", "UNSCHEDULED_CAPACITY", "ALLOCATION_EXHAUSTED",
                     "FLOW_EXCEEDS_PUMP"]
    status_before: str
    depletion_now_mm: float
    raw_mm: float
    days_to_trigger: int | None
    events: list[PlannedEvent]
    projected_depletion_after_mm: float | None
    reason: str
    warnings: list[str]


class ScheduleResponse(BaseModel):
    request_id: uuid.UUID
    idempotent_replay: bool
    mode: str
    committed: bool
    as_of: date
    zones: list[ZonePlan]
    totals_by_farm: dict[str, dict[str, Any]]


# =========================================================================== #
# Engine                                                                      #
# =========================================================================== #
STAGES = ("INITIAL", "DEVELOPMENT", "MID_SEASON", "LATE_SEASON", "POST_SEASON")


def kc_curve(z: Zone, day: int, u2: float, rhmin: float) -> tuple[float, str]:
    l_ini, l_dev, l_mid, l_late = z.stage_lengths_days

    def adjust(kc: float) -> float:
        if kc < 0.45:
            return kc
        return kc + (0.04 * (u2 - 2) - 0.004 * (rhmin - 45)) * (z.crop_height_m / 3) ** 0.3  # eq. 62

    mid, end = adjust(z.kc_mid), adjust(z.kc_end)
    if day < l_ini:
        return z.kc_ini, STAGES[0]
    if day < l_ini + l_dev:
        return z.kc_ini + (day - l_ini) / l_dev * (mid - z.kc_ini), STAGES[1]
    if day < l_ini + l_dev + l_mid:
        return mid, STAGES[2]
    if day < l_ini + l_dev + l_mid + l_late:
        return mid + (day - l_ini - l_dev - l_mid) / l_late * (end - mid), STAGES[3]
    return end, STAGES[4]


def p_adjusted(p_tab: float, etc: float) -> float:
    return max(0.1, min(0.8, p_tab + 0.04 * (5 - etc)))  # FAO-56 Table 22 footnote


def step(z: Zone, dr: float, et0: float, kc: float, rain_eff: float, irr_net: float) -> tuple[float, float, float, float]:
    """One day of eq. 85. Returns (new depletion, actual ETc, Ks, p)."""
    taw = z.taw
    p = p_adjusted(z.depletion_fraction_p, kc * et0)
    raw = p * taw
    ks = 1.0 if dr <= raw else max(0.0, (taw - dr) / ((1 - p) * taw))
    etc = ks * kc * et0
    return max(0.0, min(taw, dr - rain_eff - irr_net + etc)), etc, ks, p


class Engine:
    def __init__(self, farms: list[Farm], weather: dict[str, FarmWeather], zones: list[Zone], as_of: date,
                 anchor: datetime) -> None:
        self.farms = {f.farm_id: f for f in farms}
        self.weather = weather
        self.zones: dict[str, Zone] = {}
        self.as_of = as_of
        self.anchor = anchor
        self.lock = threading.RLock()
        self.pump_usage: dict[str, dict[datetime, float]] = defaultdict(dict)  # farm -> UTC hour -> m3/h booked
        self.scheduled: dict[str, list[PlannedEvent]] = defaultdict(list)
        for z in zones:
            if z.zone_id in self.zones:
                raise ValueError(f"duplicate zone {z.zone_id}")
            if z.farm_id not in self.farms or z.farm_id not in weather:
                raise ValueError(f"{z.zone_id}: unknown farm or missing weather {z.farm_id}")
            self.zones[z.zone_id] = z

    def et0_for(self, farm: Farm, w: WeatherDay) -> float:
        return et0_pm(w.tmax_c, w.tmin_c, w.rh_max_pct, w.rh_min_pct, w.wind_2m_ms, w.solar_mj_m2, farm.latitude,
                      farm.elevation_m, w.date.timetuple().tm_yday)

    def model_depletion(self, z: Zone) -> float:
        farm = self.farms[z.farm_id]
        events: dict[date, float] = defaultdict(float)
        for e in z.irrigation_events:
            events[e.date] += e.gross_mm * z.application_efficiency
        dr = min(z.balance_start.depletion_mm, z.taw)
        for w in self.weather[z.farm_id].observed:
            if w.date < z.balance_start.date or w.date >= self.as_of:
                continue
            kc, _ = kc_curve(z, (w.date - z.season_start_date).days, w.wind_2m_ms, w.rh_min_pct)
            dr, _, _, _ = step(z, dr, self.et0_for(farm, w), kc, effective_rain(w.rain_mm), events.get(w.date, 0.0))
        return dr

    def sensor_depletion(self, z: Zone, model_dr: float) -> tuple[float, str, float | None, list[str], bool]:
        """Returns (depletion, source, sensor depletion, flags, waterlogged)."""
        s = z.soil_moisture_sensor
        flags: list[str] = []
        if s is None:
            return model_dr, "MODEL", None, ["SENSOR_MISSING"], False
        age_h = (self.anchor - s.timestamp).total_seconds() / 3600
        raw_dr = 1000 * (z.theta_fc - s.reading_vwc) * z.root_depth_m
        if age_h > settings.sensor_max_age_hours:
            flags.append("SENSOR_STALE")
        if len(s.recent_readings) >= 4 and statistics.pstdev(s.recent_readings) < 1e-5:
            flags.append("SENSOR_STUCK")
        if s.reading_vwc < z.theta_wp - 0.03 or s.reading_vwc > z.theta_sat:
            flags.append("SENSOR_OUT_OF_RANGE")
        if flags:
            return model_dr, "MODEL", round(raw_dr, 1), flags, False
        if abs(raw_dr - model_dr) > settings.sensor_disagreement_fraction_taw * z.taw:
            return model_dr, "MODEL", round(raw_dr, 1), ["SENSOR_MODEL_DISAGREEMENT"], False
        if s.reading_vwc > z.theta_fc + 0.03:
            return 0.0, "SENSOR", round(raw_dr, 1), ["ABOVE_FIELD_CAPACITY"], True
        sensor_dr = max(0.0, min(z.taw, raw_dr))
        w = settings.sensor_weight
        return w * sensor_dr + (1 - w) * model_dr, "BLENDED", round(raw_dr, 1), flags, False

    def project(self, z: Zone, dr0: float, extra: dict[int, float] | None = None) -> list[DayProjection]:
        """Forecast-day balance. extra maps forecast index -> net irrigation applied at the start of that day."""
        farm = self.farms[z.farm_id]
        applied: dict[int, float] = defaultdict(float)
        for ev in self.scheduled.get(z.zone_id, []):
            idx = (ev.night_of - self.as_of).days + 1
            applied[idx] += ev.net_mm
        for k, v in (extra or {}).items():
            applied[k] += v
        out = []
        dr = dr0
        for i, w in enumerate(self.weather[z.farm_id].forecast):
            if w.date < self.as_of:
                continue
            kc, _ = kc_curve(z, (w.date - z.season_start_date).days, w.wind_2m_ms, w.rh_min_pct)
            et0 = self.et0_for(farm, w)
            rain = effective_rain(w.rain_mm) * (w.rain_probability if w.rain_probability is not None else 1.0)
            idx = (w.date - self.as_of).days
            p = p_adjusted(z.depletion_fraction_p, kc * et0)
            ks = 1.0 if dr <= p * z.taw else max(0.0, (z.taw - dr) / ((1 - p) * z.taw))
            dr, etc, _, _ = step(z, dr, et0, kc, rain, applied.get(idx, 0.0))
            out.append(DayProjection(date=w.date, et0_mm=round(et0, 2), kc=round(kc, 3), etc_mm=round(etc, 2),
                                     expected_rain_mm=round(rain, 1), irrigation_net_mm=round(applied.get(idx, 0.0), 1),
                                     depletion_end_mm=round(dr, 1), ks=round(ks, 3)))
        return out

    def status(self, z: Zone) -> ZoneWaterStatus:
        farm = self.farms[z.farm_id]
        model_dr = self.model_depletion(z)
        dr, source, sensor_dr, flags, waterlogged = self.sensor_depletion(z, model_dr)
        fc0 = next((w for w in self.weather[z.farm_id].forecast if w.date >= self.as_of), None)
        if fc0 is None:
            raise api_error(503, "FORECAST_UNAVAILABLE", f"No forecast covering {self.as_of} for {z.farm_id}.")
        day = (self.as_of - z.season_start_date).days
        kc, stage = kc_curve(z, day, fc0.wind_2m_ms, fc0.rh_min_pct)
        et0 = self.et0_for(farm, fc0)
        p = p_adjusted(z.depletion_fraction_p, kc * et0)
        taw = z.taw
        raw = p * taw
        ks = 1.0 if dr <= raw else max(0.0, (taw - dr) / ((1 - p) * taw))
        proj = self.project(z, dr)
        def watered_next(i: int) -> bool:
            # Water applied on the night of day i reaches the root zone at the start of day i + 1.
            return i + 1 < len(proj) and proj[i + 1].irrigation_net_mm > 0

        trigger = None
        if dr >= raw and not watered_next(0):
            trigger = 0
        else:
            for i, d in enumerate(proj):
                p_i = p_adjusted(z.depletion_fraction_p, d.etc_mm)
                if d.depletion_end_mm >= p_i * taw and not watered_next(i):
                    trigger = i + 1
                    break
        if waterlogged:
            status = "WATERLOGGED"
        elif ks < settings.stressed_ks:
            status = "STRESSED"
        elif dr >= raw:
            status = "IRRIGATE_NOW"
        elif trigger is not None and trigger <= 2:
            status = "APPROACHING"
        else:
            status = "OK"
        last7 = [w for w in self.weather[z.farm_id].observed if self.as_of - timedelta(days=7) <= w.date < self.as_of]
        return ZoneWaterStatus(
            zone_id=z.zone_id, farm_id=z.farm_id, name=z.name, crop=z.crop, growth_stage=stage,
            days_after_season_start=day, irrigation_system=z.irrigation_system, area_ha=z.area_ha, kc=round(kc, 3),
            et0_today_mm=round(et0, 2), etc_today_mm=round(ks * kc * et0, 2),
            et0_last_7d_mm=round(sum(self.et0_for(farm, w) for w in last7), 1), taw_mm=round(taw, 1),
            raw_mm=round(raw, 1), p_adjusted=round(p, 3), depletion_mm=round(dr, 1),
            depletion_pct_taw=round(100 * dr / taw, 1) if taw else 0.0, ks=round(ks, 3), status=status,
            days_to_trigger=trigger, trigger_date=None if trigger is None else self.as_of + timedelta(days=trigger),
            depletion_source=source, model_depletion_mm=round(model_dr, 1), sensor_depletion_mm=sensor_dr,
            sensor_flags=flags, allocation_remaining_mm=round(z.allocation_remaining_mm, 1),
            scheduled_events=[{"event_id": e.event_id, "night_of": e.night_of.isoformat(), "net_mm": e.net_mm,
                               "start_local": e.start_local.isoformat()} for e in self.scheduled.get(z.zone_id, [])],
            projection=proj)

    # ---- pump windows --------------------------------------------------- #
    def window(self, farm: Farm, night: date, respect_off_peak: bool) -> tuple[datetime, datetime]:
        tz = ZoneInfo(farm.timezone)
        start_day = night if farm.off_peak_start_hour >= 12 else night + timedelta(days=1)
        start = datetime(start_day.year, start_day.month, start_day.day, farm.off_peak_start_hour, tzinfo=tz)
        hours = (farm.off_peak_end_hour - farm.off_peak_start_hour) % 24 or 24
        if not respect_off_peak:
            start = datetime(night.year, night.month, night.day, 18, tzinfo=tz)
            hours = 24
        return start, start + timedelta(hours=hours)

    def price(self, farm: Farm, local_hour: int) -> Decimal:
        t = farm.tariff_per_kwh
        start, end = farm.off_peak_start_hour, farm.off_peak_end_hour
        off = (start <= local_hour or local_hour < end) if start > end else (start <= local_hour < end)
        if off:
            return t.off_peak
        if local_hour in farm.peak_hours:
            return t.peak
        return t.mid

    def fit(self, farm: Farm, usage: dict[datetime, float], flow: float, runtime: float, start: datetime,
            end: datetime) -> datetime | None:
        """Earliest whole-hour start inside [start, end) where the pump has spare capacity for the full runtime."""
        slots = math.ceil(runtime - 1e-9)
        cursor = start
        while cursor + timedelta(hours=runtime) <= end + timedelta(seconds=1):
            ok = True
            for h in range(slots):
                key = (cursor + timedelta(hours=h)).astimezone(timezone.utc)
                if usage.get(key, 0.0) + flow > farm.pump_capacity_m3h + 1e-9:
                    ok = False
                    break
            if ok:
                return cursor
            cursor += timedelta(hours=1)
        return None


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
    meta = raw.get("metadata", {})
    try:
        weather = {k: FarmWeather.model_validate(v) for k, v in raw["weather"].items()}
    except (KeyError, ValidationError) as exc:
        raise RuntimeError(f"Invalid weather section in {settings.dataset_path}: {exc}") from exc
    as_of = date.fromisoformat(meta["as_of_date"]) if meta.get("as_of_date") else utcnow().date()
    anchor = datetime.fromisoformat(meta["anchor_utc"].replace("Z", "+00:00")) if meta.get("anchor_utc") else utcnow()
    state.engine = Engine(parse_rows(Farm, raw, "farms"), weather, parse_rows(Zone, raw, "zones"), as_of, anchor)
    state.idempotency = IdempotencyCache()
    state.started_at = utcnow()
    lag = (utcnow().date() - as_of).days
    if lag > 1:
        logger.warning("Weather and sensor data are %d days old; regenerate or ingest fresh data.", lag)
    logger.info("Loaded %d zones across %d farms (as of %s)", len(state.engine.zones), len(state.engine.farms), as_of)
    yield


app = FastAPI(title=settings.app_name, version=settings.app_version, lifespan=lifespan,
              responses={401: {"model": ErrorEnvelope}, 422: {"model": ErrorEnvelope}, 429: {"model": ErrorEnvelope}})
install_infra(app)


@app.get("/health", tags=["ops"])
def health() -> dict[str, Any]:
    e = state.engine
    return {"status": "ok", "version": settings.app_version, "zones": len(e.zones), "farms": len(e.farms),
            "data_as_of": e.as_of.isoformat(), "data_age_days": (utcnow().date() - e.as_of).days,
            "scheduled_events": sum(len(v) for v in e.scheduled.values()),
            "uptime_seconds": int((utcnow() - state.started_at).total_seconds())}


@app.get("/api/v1/zones/water-status", response_model=StatusPage, tags=["zones"])
def water_status(
    _: Annotated[str, Depends(require_api_key)],
    farm_id: Annotated[str | None, Query(max_length=20)] = None,
    crop: Annotated[list[str] | None, Query()] = None,
    status: Annotated[list[Literal["WATERLOGGED", "STRESSED", "IRRIGATE_NOW", "APPROACHING", "OK"]] | None, Query()] = None,
    min_depletion_pct: Annotated[float | None, Query(ge=0, le=100)] = None,
    sensor_issue_only: Annotated[bool, Query()] = False,
    include_projection: Annotated[bool, Query()] = True,
    sort_by: Annotated[Literal["urgency", "depletion_pct", "days_to_trigger", "zone_id"], Query()] = "urgency",
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=200)] = 50,
) -> StatusPage:
    e = state.engine
    if farm_id and farm_id not in e.farms:
        raise api_error(404, "FARM_NOT_FOUND", f"Unknown farm {farm_id}.")
    crops = {c.upper() for c in crop} if crop else None
    statuses = set(status) if status else None
    rows: list[ZoneWaterStatus] = []
    with e.lock:
        for z in e.zones.values():
            if farm_id and z.farm_id != farm_id:
                continue
            if crops and z.crop not in crops:
                continue
            s = e.status(z)
            if statuses and s.status not in statuses:
                continue
            if min_depletion_pct is not None and s.depletion_pct_taw < min_depletion_pct:
                continue
            if sensor_issue_only and not s.sensor_flags:
                continue
            if not include_projection:
                s = s.model_copy(update={"projection": []})
            rows.append(s)
    rank = {"STRESSED": 0, "IRRIGATE_NOW": 1, "APPROACHING": 2, "OK": 3, "WATERLOGGED": 4}
    keys = {"urgency": lambda s: (rank[s.status], s.days_to_trigger if s.days_to_trigger is not None else 99, -s.depletion_pct_taw),
            "depletion_pct": lambda s: -s.depletion_pct_taw,
            "days_to_trigger": lambda s: (s.days_to_trigger if s.days_to_trigger is not None else 99, -s.depletion_pct_taw),
            "zone_id": lambda s: s.zone_id}
    rows.sort(key=keys[sort_by])
    flags: dict[str, int] = defaultdict(int)
    for s in rows:
        for f in s.sensor_flags:
            flags[f] += 1
    window, meta = paginate(rows, page, page_size)
    return StatusPage(as_of=e.as_of, data=window, pagination=meta, summary={
        "zones": len(rows),
        "by_status": {k: sum(1 for s in rows if s.status == k) for k in rank},
        "by_depletion_source": {k: sum(1 for s in rows if s.depletion_source == k) for k in ("SENSOR", "BLENDED", "MODEL")},
        "sensor_flags": dict(flags),
        "area_ha_needing_water_48h": round(sum(s.area_ha for s in rows if s.days_to_trigger is not None
                                               and s.days_to_trigger <= 2), 1),
        "mean_depletion_pct_taw": round(statistics.fmean(s.depletion_pct_taw for s in rows), 1) if rows else None,
    })


@app.post("/api/v1/irrigation/schedule", response_model=ScheduleResponse, tags=["irrigation"])
def schedule_irrigation(req: ScheduleRequest, actor: Annotated[str, Depends(require_api_key)]) -> ScheduleResponse:
    cached = state.idempotency.get(str(req.request_id))
    if cached is not None:
        return cached.model_copy(update={"idempotent_replay": True})
    e = state.engine
    commit = req.mode == "COMMIT"
    with e.lock:
        if req.zone_ids:
            unknown = [z for z in req.zone_ids if z not in e.zones]
            if unknown:
                raise api_error(404, "ZONE_NOT_FOUND", "Unknown zone ids.", {"unknown": unknown[:20]})
            targets = [e.zones[z] for z in dict.fromkeys(req.zone_ids)]
        else:
            if req.farm_id not in e.farms:
                raise api_error(404, "FARM_NOT_FOUND", f"Unknown farm {req.farm_id}.")
            targets = [z for z in e.zones.values() if z.farm_id == req.farm_id]
        usage = {fid: dict(u) for fid, u in e.pump_usage.items()}
        statuses = [(e.status(z), z) for z in targets]
        # Priority: lowest Ks, then soonest trigger, then deepest depletion.
        statuses.sort(key=lambda sz: (sz[0].ks, sz[0].days_to_trigger if sz[0].days_to_trigger is not None else 99,
                                      -sz[0].depletion_pct_taw))
        plans: list[ZonePlan] = []
        new_events: list[tuple[Zone, PlannedEvent]] = []
        alloc_use: dict[str, float] = defaultdict(float)
        now_utc = utcnow()
        for st, z in statuses:
            farm = e.farms[z.farm_id]
            fusage = usage.setdefault(z.farm_id, {})
            base = dict(zone_id=z.zone_id, farm_id=z.farm_id, status_before=st.status, depletion_now_mm=st.depletion_mm,
                        raw_mm=st.raw_mm, days_to_trigger=st.days_to_trigger)
            warnings: list[str] = []
            if st.status == "WATERLOGGED":
                plans.append(ZonePlan(**base, outcome="NOT_NEEDED", events=[], projected_depletion_after_mm=None,
                                      reason="Root zone is above field capacity.", warnings=[]))
                continue
            if st.days_to_trigger is None or st.days_to_trigger > req.horizon_days:
                why = (f"Already scheduled ({len(st.scheduled_events)} event(s)); depletion stays below RAW afterwards."
                       if st.scheduled_events else f"Depletion stays below RAW for the next {req.horizon_days} day(s).")
                plans.append(ZonePlan(**base, outcome="NOT_NEEDED", events=[], projected_depletion_after_mm=None,
                                      reason=why, warnings=[]))
                continue
            remaining_alloc = z.allocation_remaining_mm - alloc_use[z.zone_id]
            if remaining_alloc < max(1.0, req.min_event_mm):
                plans.append(ZonePlan(**base, outcome="ALLOCATION_EXHAUSTED", events=[], projected_depletion_after_mm=None,
                                      reason=f"Only {remaining_alloc:.1f} mm of seasonal allocation remains.",
                                      warnings=["Crop will enter water stress; request an allocation transfer."]))
                continue
            flow = z.flow_m3h
            if flow > farm.pump_capacity_m3h:
                plans.append(ZonePlan(**base, outcome="FLOW_EXCEEDS_PUMP", events=[], projected_depletion_after_mm=None,
                                      reason=f"Zone flow {flow:.0f} m3/h exceeds pump capacity {farm.pump_capacity_m3h:.0f} m3/h.",
                                      warnings=["Split the zone into sub-blocks or run a second pump."]))
                continue
            proj = st.projection
            trigger = st.days_to_trigger
            stressed = st.ks < settings.stressed_ks
            preferred = max(0, trigger - 1)
            order = list(range(preferred, -1, -1)) + list(range(preferred + 1, req.horizon_days))
            lr = leaching_requirement(farm.water_ec_ds_m, z.salinity_threshold_ece_ds_m)
            chosen: list[PlannedEvent] = []
            outcome_reason = ""
            deferred = False
            for night in order:
                dr_night = proj[night].depletion_end_mm if night < len(proj) else st.depletion_mm
                net = dr_night * req.refill_fraction
                if net < req.min_event_mm and not stressed:
                    continue
                # Rain deferral: likely rain in the next two forecast days covers much of the refill.
                upcoming = proj[night + 1:night + 3]
                likely = sum(d.expected_rain_mm for d, w in zip(upcoming, e.weather[z.farm_id].forecast[night + 1:night + 3])
                             if (w.rain_probability or 0) >= settings.rain_defer_probability)
                if likely >= settings.rain_defer_fraction_of_net * net and not stressed and night == order[0]:
                    deferred = True
                    outcome_reason = f"{likely:.1f} mm of likely rain expected within 48 h of the planned night."
                    break
                gross = net / (z.application_efficiency * (1 - lr))
                capped = False
                if gross > remaining_alloc:
                    gross = remaining_alloc
                    net = gross * z.application_efficiency * (1 - lr)
                    capped = True
                runtime_total = math.ceil(gross / z.application_rate_mm_h * 60) / 60  # whole minutes
                w0, w1 = e.window(farm, e.as_of, req.respect_off_peak)
                per_night = min(z.max_run_hours, (w1 - w0).total_seconds() / 3600)
                parts = max(1, math.ceil(runtime_total / per_night - 1e-9))
                events: list[PlannedEvent] = []
                ok = True
                trial_usage = dict(fusage)
                for k in range(parts):
                    run = round(min(per_night, runtime_total - k * per_night), 4)
                    n_date = e.as_of + timedelta(days=night + k)
                    w_start, w_end = e.window(farm, n_date, req.respect_off_peak)
                    if run > (w_end - w_start).total_seconds() / 3600:
                        ok = False
                        break
                    if stressed and req.allow_peak_for_stressed and k == 0 and night == 0:
                        now_local = now_utc.astimezone(ZoneInfo(farm.timezone))
                        if now_local.date() == e.as_of:
                            w_start = min(w_start, now_local.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1))
                    start = e.fit(farm, trial_usage, flow, run, w_start, w_end)
                    if start is None:
                        ok = False
                        break
                    for h in range(math.ceil(run - 1e-9)):
                        key = (start + timedelta(hours=h)).astimezone(timezone.utc)
                        trial_usage[key] = trial_usage.get(key, 0.0) + flow
                    volume = run * flow
                    energy = volume * farm.energy_kwh_per_m3
                    cost = Decimal("0")
                    peak_h = 0.0
                    for h in range(math.ceil(run - 1e-9)):
                        frac = min(1.0, run - h)
                        local = start + timedelta(hours=h)
                        price = e.price(farm, local.hour)
                        if local.hour in farm.peak_hours:
                            peak_h += frac
                        cost += Decimal(str(round(flow * frac * farm.energy_kwh_per_m3, 4))) * price
                    share = run / runtime_total
                    events.append(PlannedEvent(
                        event_id=f"IRR-{uuid.uuid4().hex[:10].upper()}" if commit else None, zone_id=z.zone_id,
                        farm_id=z.farm_id, night_of=n_date, start_local=start,
                        end_local=start + timedelta(minutes=round(run * 60)),
                        runtime_hours=round(run, 2), net_mm=round(net * share, 1), gross_mm=round(gross * share, 1),
                        leaching_fraction=round(lr, 3), volume_m3=round(volume, 1), flow_m3h=round(flow, 1),
                        energy_kwh=round(energy, 1), energy_cost=money(cost), currency=farm.currency,
                        peak_hours_used=round(peak_h, 2)))
                if not ok:
                    continue
                fusage.clear()
                fusage.update(trial_usage)
                chosen = events
                if capped:
                    warnings.append("Gross depth capped by the remaining seasonal allocation (deficit irrigation).")
                if parts > 1:
                    warnings.append(f"Refill split over {parts} nights ({per_night:g} h per night: maximum run time "
                                    "or window length).")
                if night > preferred:
                    warnings.append(f"Pump capacity pushed the event {night - preferred} night(s) past the trigger; "
                                    "expect mild stress.")
                if lr > 0.05:
                    warnings.append(f"Leaching fraction {lr:.0%} added for ECw {farm.water_ec_ds_m} dS/m against crop "
                                    f"threshold ECe {z.salinity_threshold_ece_ds_m} dS/m.")
                if z.irrigation_system in ("CENTER_PIVOT", "SOLID_SET_SPRINKLER"):
                    wind = e.weather[z.farm_id].forecast[min(night, len(e.weather[z.farm_id].forecast) - 1)].wind_2m_ms
                    if wind > 4.5:
                        warnings.append(f"Forecast wind {wind} m/s: expect sprinkler drift and lower uniformity.")
                outcome_reason = f"Refill {sum(ev.net_mm for ev in events):.1f} mm net before depletion reaches RAW."
                break
            if deferred:
                plans.append(ZonePlan(**base, outcome="DEFERRED_RAIN", events=[], projected_depletion_after_mm=None,
                                      reason=outcome_reason, warnings=warnings))
                continue
            if not chosen:
                plans.append(ZonePlan(**base, outcome="UNSCHEDULED_CAPACITY", events=[], projected_depletion_after_mm=None,
                                      reason="No pump capacity in the allowed windows within the horizon.",
                                      warnings=warnings + ["Allow peak hours, extend the horizon or stagger zones."]))
                continue
            extra: dict[int, float] = defaultdict(float)
            for ev in chosen:
                extra[(ev.night_of - e.as_of).days + 1] += ev.net_mm
                alloc_use[z.zone_id] += ev.gross_mm
            after = e.project(z, st.depletion_mm, extra)
            plans.append(ZonePlan(**base, outcome="SCHEDULED", events=chosen,
                                  projected_depletion_after_mm=after[min(len(after) - 1, req.horizon_days)].depletion_end_mm,
                                  reason=outcome_reason, warnings=warnings))
            new_events.extend((z, ev) for ev in chosen)
        if commit:
            for fid, u in usage.items():
                e.pump_usage[fid] = u
            for z, ev in new_events:
                e.scheduled[z.zone_id].append(ev)
            for zid, used in alloc_use.items():
                z = e.zones[zid]
                e.zones[zid] = z.model_copy(update={"allocation_remaining_mm": round(max(0.0, z.allocation_remaining_mm - used), 1)})
    totals: dict[str, dict[str, Any]] = {}
    for p in plans:
        t = totals.setdefault(p.farm_id, {"zones": 0, "scheduled": 0, "events": 0, "volume_m3": 0.0, "energy_kwh": 0.0,
                                          "energy_cost": Decimal("0"), "currency": e.farms[p.farm_id].currency,
                                          "peak_hours_used": 0.0})
        t["zones"] += 1
        t["scheduled"] += p.outcome == "SCHEDULED"
        for ev in p.events:
            t["events"] += 1
            t["volume_m3"] += ev.volume_m3
            t["energy_kwh"] += ev.energy_kwh
            t["energy_cost"] += ev.energy_cost
            t["peak_hours_used"] += ev.peak_hours_used
    for t in totals.values():
        t["volume_m3"] = round(t["volume_m3"], 1)
        t["energy_kwh"] = round(t["energy_kwh"], 1)
        t["energy_cost"] = str(money(t["energy_cost"]))
        t["peak_hours_used"] = round(t["peak_hours_used"], 2)
    response = ScheduleResponse(request_id=req.request_id, idempotent_replay=False, mode=req.mode, committed=commit,
                                as_of=e.as_of, zones=plans, totals_by_farm=totals)
    state.idempotency.put(str(req.request_id), response)
    logger.info("irrigation schedule %s mode=%s zones=%d scheduled=%d actor=%s", req.request_id, req.mode, len(plans),
                sum(1 for p in plans if p.outcome == "SCHEDULED"), actor)
    return response


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000)
