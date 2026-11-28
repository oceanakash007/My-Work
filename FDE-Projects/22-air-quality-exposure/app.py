"""
app.py -- Urban Air Quality (EPA AQI) Exposure Alerts
=====================================================

FastAPI + Pydantic v2 service that turns a mixed network of low-cost PM
sensors and regulatory reference monitors into Air Quality Index (AQI)
conditions, population exposure and targeted health alerts.

* **Low-cost sensor QA and correction.** Hourly A/B channel agreement
  (valid when the channels differ by no more than 5 ug/m3 or 70 %), indoor
  siting excluded, stale feeds flagged. The EPA US-wide correction for
  dual-laser optical sensors (Barkjohn et al., 2021):
  ``PM2.5 = 0.524 x cf1 - 0.0862 x RH + 5.75``. Readings above the range the
  correction was fitted on (cf1 > 343) are flagged ``ABOVE_CORRECTION_RANGE``.
  A regional calibration factor is derived from low-cost sensors within
  2 km of a reference monitor.
* **AQI.** NowCast for PM2.5 (12-hour weighted average, weight factor
  min/max with a floor of 0.5, at least 2 of the 3 latest hours). Ozone uses
  the 8-hour average, or the 1-hour value at 0.125 ppm and above. NO2 uses
  the 1-hour value. Breakpoints follow 40 CFR Part 58 Appendix G, including
  the 2024 PM2.5 revision (Good up to 9.0 ug/m3). The overall AQI is the
  maximum over pollutants, which also names the dominant pollutant.
* **Exposure.** Inverse-distance-weighted (IDW) surfaces at neighbourhood
  centroids, weighted by population and sensitive-group shares.
* **Alerts.** For each location (registered schools, hospitals, senior
  centres and sports fields, or ad-hoc points) with a sensitivity profile
  and activity window: current and 6-hour forecast AQI (damped PM trend,
  ozone diurnal profile), alert level, health guidance and site-specific
  actions. SEND records alerts with a cooldown that is bypassed when the
  level escalates.

Endpoints
---------
GET  /api/v1/air/conditions     Current AQI per monitor with QA flags and exposure summary.
POST /api/v1/alerts/evaluate    Evaluate (or send) exposure alerts for sites and locations.
GET  /health                    Liveness and readiness.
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
from datetime import datetime, timedelta, timezone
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
DEV_API_KEY = "dev-airq-key-change-me"
CENT = Decimal("0.01")


class ServiceSettings(BaseSettings):
    """Common runtime settings. Every field can be overridden with ``AIRQ_<FIELD_NAME>``."""

    model_config = SettingsConfigDict(env_prefix="AIRQ_", env_file=".env", extra="ignore")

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
        logging.getLogger("security").warning("Default development API key is active -- set AIRQ_API_KEYS.")


class Settings(ServiceSettings):
    app_name: str = "Urban Air Quality (EPA AQI) Exposure Alerts"
    dataset_path: Path = BASE_DIR / "air_quality_network.json"
    stale_hours: int = Field(default=3, ge=1, le=24)
    idw_radius_km: float = Field(default=6.0, gt=0)
    idw_neighbours: int = Field(default=8, ge=1, le=50)
    calibration_pair_km: float = Field(default=2.0, gt=0)
    alert_cooldown_hours: float = Field(default=3.0, ge=0)
    forecast_trend_damping: float = Field(default=0.85, gt=0, le=1)


settings = Settings()
logger = configure_logging("airq")

# (C_lo, C_hi, I_lo, I_hi)
PM25_BP = [(0.0, 9.0, 0, 50), (9.1, 35.4, 51, 100), (35.5, 55.4, 101, 150), (55.5, 125.4, 151, 200),
           (125.5, 225.4, 201, 300), (225.5, 325.4, 301, 500)]
O3_8H_BP = [(0.000, 0.054, 0, 50), (0.055, 0.070, 51, 100), (0.071, 0.085, 101, 150), (0.086, 0.105, 151, 200),
            (0.106, 0.200, 201, 300)]
O3_1H_BP = [(0.125, 0.164, 101, 150), (0.165, 0.204, 151, 200), (0.205, 0.404, 201, 300), (0.405, 0.604, 301, 500)]
NO2_BP = [(0, 53, 0, 50), (54, 100, 51, 100), (101, 360, 101, 150), (361, 649, 151, 200), (650, 1249, 201, 300),
          (1250, 2049, 301, 500)]
CATEGORIES = [(50, "GOOD", "#00E400"), (100, "MODERATE", "#FFFF00"), (150, "UNHEALTHY_FOR_SENSITIVE_GROUPS", "#FF7E00"),
              (200, "UNHEALTHY", "#FF0000"), (300, "VERY_UNHEALTHY", "#8F3F97"), (10_000, "HAZARDOUS", "#7E0023")]
GUIDANCE = {
    "GOOD": "Air quality is satisfactory; enjoy outdoor activities.",
    "MODERATE": "Unusually sensitive people should consider reducing prolonged or heavy outdoor exertion.",
    "UNHEALTHY_FOR_SENSITIVE_GROUPS": "People with heart or lung disease, older adults, children and teens, and outdoor "
                                      "workers should reduce prolonged or heavy exertion and take more breaks.",
    "UNHEALTHY": "Sensitive groups should avoid prolonged or heavy exertion outdoors; everyone else should reduce it. "
                 "Move activities indoors or reschedule.",
    "VERY_UNHEALTHY": "Sensitive groups should avoid all outdoor physical activity; everyone else should avoid prolonged "
                      "or heavy exertion.",
    "HAZARDOUS": "Everyone should avoid all outdoor physical activity. Sensitive groups should stay indoors with "
                 "filtered air and keep activity levels low.",
}


def category_of(aqi: int) -> tuple[str, str]:
    for top, name, color in CATEGORIES:
        if aqi <= top:
            return name, color
    return CATEGORIES[-1][1], CATEGORIES[-1][2]


def aqi_from(conc: float, table: list[tuple[float, float, int, int]]) -> int | None:
    """Linear interpolation inside the breakpoint row (40 CFR 58 App. G); concentrations beyond the table cap at 500."""
    if conc < table[0][0]:
        return None
    for c_lo, c_hi, i_lo, i_hi in table:
        if c_lo <= conc <= c_hi:
            return int(Decimal(str((i_hi - i_lo) / (c_hi - c_lo) * (conc - c_lo) + i_lo)).quantize(Decimal("1"),
                                                                                                  rounding=ROUND_HALF_UP))
    # Inside a truncation gap (for example 9.05) or above the table.
    for k in range(1, len(table)):
        if table[k - 1][1] < conc < table[k][0]:
            return table[k][2]
    return 500


def aqi_pm25(c: float) -> int:
    t = math.floor(c * 10) / 10  # truncate to 0.1 ug/m3
    return aqi_from(max(0.0, t), PM25_BP) or 0


def aqi_o3(avg8_ppb: float | None, one_h_ppb: float | None) -> int | None:
    vals = []
    if avg8_ppb is not None:
        c8 = math.floor(avg8_ppb) / 1000  # truncate to 0.001 ppm
        if c8 <= 0.200:
            vals.append(aqi_from(c8, O3_8H_BP) or 0)
    if one_h_ppb is not None:
        c1 = math.floor(one_h_ppb) / 1000
        if c1 >= 0.125:
            vals.append(aqi_from(c1, O3_1H_BP) or 0)
    return max(vals) if vals else None


def aqi_no2(ppb: float | None) -> int | None:
    if ppb is None:
        return None
    return aqi_from(float(math.floor(ppb)), NO2_BP)


CORRECTION_MAX_CF1 = 343.0


def epa_correction(cf1: float, rh: float) -> float:
    """EPA US-wide correction (Barkjohn et al., 2021). Fitted for cf1 up to about 343 ug/m3."""
    return max(0.0, 0.524 * cf1 - 0.0862 * rh + 5.75)


def nowcast(hourly: list[float | None]) -> float | None:
    """EPA NowCast. hourly[0] is the current hour, hourly[1] one hour ago, and so on (12 values)."""
    recent = [x for x in hourly[:3] if x is not None]
    if len(recent) < 2:
        return None
    avail = [(i, x) for i, x in enumerate(hourly[:12]) if x is not None]
    cmin, cmax = min(x for _, x in avail), max(x for _, x in avail)
    w = max(cmin / cmax if cmax > 0 else 1.0, 0.5)
    num = sum((w ** i) * x for i, x in avail)
    den = sum(w ** i for i, _ in avail)
    return num / den


def haversine_km(a: tuple[float, float], b: tuple[float, float]) -> float:
    la1, lo1, la2, lo2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371.0088 * math.asin(math.sqrt(h))


# =========================================================================== #
# Models                                                                      #
# =========================================================================== #
class Metro(StrictModel):
    metro_id: str
    name: str
    center_lat: float
    center_lon: float
    timezone: str

    @field_validator("timezone")
    @classmethod
    def _tz(cls, value: str) -> str:
        ZoneInfo(value)
        return value


class Neighborhood(StrictModel):
    neighborhood_id: str
    name: str
    lat: float
    lon: float
    population: int = Field(ge=0)
    pct_under_18: float = Field(ge=0, le=100)
    pct_65_plus: float = Field(ge=0, le=100)
    adult_asthma_pct: float = Field(ge=0, le=100)


class ActivityWindow(StrictModel):
    start: str = Field(pattern=r"^\d{2}:\d{2}$")
    end: str = Field(pattern=r"^\d{2}:\d{2}$")


class Site(StrictModel):
    site_id: str
    name: str
    kind: Literal["SCHOOL", "HOSPITAL", "SENIOR_CENTER", "SPORTS_FIELD", "OTHER"]
    lat: float
    lon: float
    sensitivity: Literal["GENERAL", "SENSITIVE"]
    outdoor_activity_local: ActivityWindow | None = None
    contact_channel: str


class Reading(StrictModel):
    ts: datetime
    pm25_cf1_a: float | None = Field(default=None, ge=0, le=5000)
    pm25_cf1_b: float | None = Field(default=None, ge=0, le=5000)
    pm25_fem: float | None = Field(default=None, ge=-5, le=2000)
    o3_ppb: float | None = Field(default=None, ge=0, le=700)
    no2_ppb: float | None = Field(default=None, ge=0, le=3000)
    rh_pct: float | None = Field(default=None, ge=0, le=100)
    temp_c: float | None = Field(default=None, ge=-50, le=70)


class Sensor(StrictModel):
    sensor_id: str
    kind: Literal["LOW_COST_PM", "REFERENCE_FEM"]
    model: str
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    siting: Literal["OUTDOOR", "INDOOR"]
    owner: str
    readings: list[Reading]
    synthetic_fault: str | None = None
    synthetic_true_pm25_now: float | None = None


class SensorStatus(BaseModel):
    sensor_id: str
    kind: str
    lat: float
    lon: float
    siting: str
    valid: bool
    qa_flags: list[str]
    hours_valid_24h: int
    pm25_corrected_latest: float | None
    pm25_nowcast: float | None
    aqi_pm25: int | None
    o3_8h_ppb: float | None
    aqi_o3: int | None
    no2_ppb: float | None
    aqi_no2: int | None
    aqi: int | None
    dominant_pollutant: str | None
    category: str | None
    color: str | None
    trend_ug_m3_per_h: float | None
    trend: Literal["RISING", "FALLING", "STEADY"] | None
    nearest_neighborhood: str


class ConditionsPage(BaseModel):
    as_of: datetime
    data: list[SensorStatus]
    pagination: PageMeta
    summary: dict[str, Any]


class LocationIn(StrictModel):
    location_id: str = Field(min_length=1, max_length=40)
    label: str | None = Field(default=None, max_length=120)
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    sensitivity: Literal["GENERAL", "SENSITIVE"] = "GENERAL"
    kind: Literal["SCHOOL", "HOSPITAL", "SENIOR_CENTER", "SPORTS_FIELD", "OTHER"] = "OTHER"
    activity_start_local: str | None = Field(default=None, pattern=r"^\d{2}:\d{2}$")
    activity_end_local: str | None = Field(default=None, pattern=r"^\d{2}:\d{2}$")


class AlertRequest(StrictModel):
    request_id: uuid.UUID
    locations: list[LocationIn] = Field(default_factory=list, max_length=500)
    include_registered_sites: bool = True
    horizon_hours: int = Field(default=6, ge=1, le=12)
    mode: Literal["PREVIEW", "SEND"] = "PREVIEW"

    @model_validator(mode="after")
    def _scope(self) -> "AlertRequest":
        if not self.locations and not self.include_registered_sites:
            raise ValueError("provide locations or include_registered_sites=true")
        ids = [l.location_id for l in self.locations]
        if len(ids) != len(set(ids)):
            raise ValueError("location_id values must be unique")
        return self


class ForecastHour(BaseModel):
    hour_local: datetime
    pm25: float
    aqi_pm25: int
    aqi_o3: int | None
    aqi: int


class LocationAlert(BaseModel):
    location_id: str
    label: str | None
    kind: str
    sensitivity: str
    aqi_now: int
    category_now: str
    dominant_pollutant: str
    pm25_nowcast: float
    confidence: Literal["HIGH", "MEDIUM", "LOW"]
    sensors_used: list[str]
    forecast: list[ForecastHour]
    peak_aqi_in_window: int
    peak_hour_local: datetime | None
    alert_level: Literal["NONE", "ADVISORY", "WARNING", "EMERGENCY"]
    alert_basis: Literal["CURRENT", "FORECAST", "NONE"]
    guidance: str
    actions: list[str]
    alert_id: str | None
    sent: bool
    suppressed_reason: str | None


class AlertResponse(BaseModel):
    request_id: uuid.UUID
    idempotent_replay: bool
    mode: str
    as_of: datetime
    alerts: list[LocationAlert]
    totals: dict[str, Any]


# =========================================================================== #
# Engine                                                                      #
# =========================================================================== #
class Network:
    def __init__(self, metro: Metro, neighborhoods: list[Neighborhood], sites: list[Site], sensors: list[Sensor],
                 data_through: datetime) -> None:
        self.metro = metro
        self.tz = ZoneInfo(metro.timezone)
        self.neighborhoods = neighborhoods
        self.sites = {s.site_id: s for s in sites}
        self.sensors: dict[str, Sensor] = {}
        self.data_through = data_through
        self.lock = threading.RLock()
        self.alert_log: dict[str, tuple[str, datetime, str]] = {}
        for s in sensors:
            if s.sensor_id in self.sensors:
                raise ValueError(f"duplicate sensor {s.sensor_id}")
            self.sensors[s.sensor_id] = s
        self.hourly: dict[str, list[float | None]] = {}
        self.flags: dict[str, list[str]] = {}
        self.calibration = 1.0
        self.status = self._compute()

    def _series(self, s: Sensor) -> tuple[list[float | None], list[str], int]:
        """PM2.5 hourly series ending at data_through (index 0 = latest), QA flags and valid hours in 24 h."""
        by_hour = {r.ts.replace(minute=0, second=0, microsecond=0): r for r in s.readings}
        flags: list[str] = []
        series: list[float | None] = []
        disagree = 0
        above_range = False
        for i in range(72):
            t = self.data_through - timedelta(hours=i)
            r = by_hour.get(t)
            if r is None:
                series.append(None)
                continue
            if s.kind == "REFERENCE_FEM":
                series.append(None if r.pm25_fem is None else max(0.0, r.pm25_fem))
                continue
            if r.pm25_cf1_a is None or r.pm25_cf1_b is None:
                series.append(None)
                continue
            a, b = r.pm25_cf1_a, r.pm25_cf1_b
            diff = abs(a - b)
            mean = (a + b) / 2
            if not (diff <= 5 or (mean > 0 and diff / mean <= 0.7)):
                disagree += 1 if i < 24 else 0
                series.append(None)
                continue
            if i < 12 and mean > CORRECTION_MAX_CF1:
                above_range = True
            series.append(epa_correction(mean, r.rh_pct if r.rh_pct is not None else 40.0))
        latest = max((r.ts for r in s.readings), default=None)
        if latest is None or (self.data_through - latest).total_seconds() / 3600 > settings.stale_hours:
            flags.append("STALE_OR_OFFLINE")
        if disagree >= 3:
            flags.append("CHANNEL_DISAGREEMENT")
        if s.siting == "INDOOR":
            flags.append("INDOOR_SITING")
        if above_range:
            flags.append("ABOVE_CORRECTION_RANGE")
        valid_24 = sum(1 for x in series[:24] if x is not None)
        if valid_24 < 18 and "STALE_OR_OFFLINE" not in flags:
            flags.append("LOW_COMPLETENESS")
        return series, flags, valid_24

    def _compute(self) -> dict[str, SensorStatus]:
        for s in self.sensors.values():
            series, flags, _ = self._series(s)
            self.hourly[s.sensor_id] = series
            self.flags[s.sensor_id] = flags
        # Regional calibration: reference NowCast vs mean of nearby valid outdoor low-cost NowCasts.
        ratios = []
        for f in (x for x in self.sensors.values() if x.kind == "REFERENCE_FEM"):
            ref = nowcast(self.hourly[f.sensor_id][:12])
            near = [nowcast(self.hourly[s.sensor_id][:12]) for s in self.sensors.values()
                    if s.kind == "LOW_COST_PM" and not self.flags[s.sensor_id]
                    and haversine_km((s.lat, s.lon), (f.lat, f.lon)) <= settings.calibration_pair_km]
            near = [x for x in near if x is not None]
            if ref and near and statistics.fmean(near) > 0:
                ratios.append(ref / statistics.fmean(near))
        self.calibration = round(max(0.7, min(1.3, statistics.median(ratios))), 3) if len(ratios) >= 3 else 1.0
        out = {}
        for s in self.sensors.values():
            out[s.sensor_id] = self._status(s)
        return out

    def _gas(self, s: Sensor) -> tuple[float | None, float | None, float | None]:
        by_hour = {r.ts.replace(minute=0, second=0, microsecond=0): r for r in s.readings}
        o3 = [by_hour.get(self.data_through - timedelta(hours=i)) for i in range(8)]
        o3_vals = [r.o3_ppb for r in o3 if r is not None and r.o3_ppb is not None]
        avg8 = statistics.fmean(o3_vals) if len(o3_vals) >= 6 else None
        latest = by_hour.get(self.data_through)
        return avg8, (latest.o3_ppb if latest else None), (latest.no2_ppb if latest else None)

    def _status(self, s: Sensor) -> SensorStatus:
        series = self.hourly[s.sensor_id]
        flags = self.flags[s.sensor_id]
        factor = self.calibration if s.kind == "LOW_COST_PM" else 1.0
        scaled = [None if x is None else x * factor for x in series]
        nc = nowcast(scaled[:12])
        valid = nc is not None and not ({"INDOOR_SITING", "CHANNEL_DISAGREEMENT", "STALE_OR_OFFLINE"} & set(flags))
        a_pm = aqi_pm25(nc) if nc is not None else None
        avg8 = one_h = no2 = None
        a_o3 = a_no2 = None
        if s.kind == "REFERENCE_FEM":
            avg8, one_h, no2 = self._gas(s)
            a_o3 = aqi_o3(avg8, one_h)
            a_no2 = aqi_no2(no2)
        candidates = [(v, k) for v, k in ((a_pm, "PM2.5"), (a_o3, "O3"), (a_no2, "NO2")) if v is not None]
        aqi, dom = max(candidates) if candidates else (None, None)
        cat, color = category_of(aqi) if aqi is not None else (None, None)
        recent = [(i, x) for i, x in enumerate(scaled[:4]) if x is not None]
        slope = None
        if len(recent) >= 3:
            xs = [-i for i, _ in recent]
            ys = [x for _, x in recent]
            mx, my = statistics.fmean(xs), statistics.fmean(ys)
            sxx = sum((x - mx) ** 2 for x in xs)
            slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx else 0.0
        trend = None if slope is None else ("RISING" if slope > 1.0 else "FALLING" if slope < -1.0 else "STEADY")
        nearest = min(self.neighborhoods, key=lambda n: haversine_km((n.lat, n.lon), (s.lat, s.lon))).neighborhood_id
        return SensorStatus(
            sensor_id=s.sensor_id, kind=s.kind, lat=s.lat, lon=s.lon, siting=s.siting, valid=valid, qa_flags=flags,
            hours_valid_24h=sum(1 for x in series[:24] if x is not None),
            pm25_corrected_latest=None if scaled[0] is None else round(scaled[0], 1),
            pm25_nowcast=None if nc is None else round(nc, 1), aqi_pm25=a_pm,
            o3_8h_ppb=None if avg8 is None else round(avg8, 1), aqi_o3=a_o3, no2_ppb=no2, aqi_no2=a_no2, aqi=aqi,
            dominant_pollutant=dom, category=cat, color=color,
            trend_ug_m3_per_h=None if slope is None else round(slope, 2), trend=trend, nearest_neighborhood=nearest)

    # ---- interpolation --------------------------------------------------- #
    def idw_pm(self, lat: float, lon: float) -> tuple[float, float, list[str], str]:
        """Returns (NowCast PM2.5, trend slope, sensors used, confidence)."""
        cands = []
        for sid, st in self.status.items():
            if not st.valid or st.pm25_nowcast is None:
                continue
            d = haversine_km((lat, lon), (st.lat, st.lon))
            if d <= settings.idw_radius_km:
                cands.append((d, sid, st))
        cands.sort(key=lambda x: x[0])
        cands = cands[: settings.idw_neighbours]
        if not cands:
            refs = sorted(((haversine_km((lat, lon), (st.lat, st.lon)), sid, st) for sid, st in self.status.items()
                           if st.kind == "REFERENCE_FEM" and st.pm25_nowcast is not None), key=lambda x: x[0])
            if not refs:
                return 0.0, 0.0, [], "LOW"
            d, sid, st = refs[0]
            return st.pm25_nowcast or 0.0, st.trend_ug_m3_per_h or 0.0, [sid], "LOW"
        weights = [1 / max(d, 0.1) ** 2 for d, _, _ in cands]
        tot = sum(weights)
        pm = sum(w * st.pm25_nowcast for w, (_, _, st) in zip(weights, cands)) / tot  # type: ignore[operator]
        slope = sum(w * (st.trend_ug_m3_per_h or 0.0) for w, (_, _, st) in zip(weights, cands)) / tot
        close = [st.pm25_nowcast for d, _, st in cands if d <= 3]
        cv = (statistics.pstdev(close) / statistics.fmean(close)) if len(close) >= 2 and statistics.fmean(close) > 0 else 1.0
        conf = "HIGH" if len(close) >= 3 and cv < 0.5 else "MEDIUM"
        return pm, slope, [sid for _, sid, _ in cands], conf

    def o3_profiles(self) -> dict[str, tuple[list[float], float, list[float]]]:
        """Per reference monitor: mean ozone by local hour, today's ratio, last 7 hourly values (oldest first)."""
        out = {}
        for s in self.sensors.values():
            if s.kind != "REFERENCE_FEM":
                continue
            by_hour: dict[int, list[float]] = defaultdict(list)
            recent: list[float] = []
            for r in sorted(s.readings, key=lambda r: r.ts):
                if r.o3_ppb is None:
                    continue
                if r.ts <= self.data_through - timedelta(hours=24):
                    by_hour[r.ts.astimezone(self.tz).hour].append(r.o3_ppb)
                if r.ts > self.data_through - timedelta(hours=7):
                    recent.append(r.o3_ppb)
            prof = [statistics.fmean(by_hour[h]) if by_hour[h] else 30.0 for h in range(24)]
            now_h = self.data_through.astimezone(self.tz).hour
            ratio = (recent[-1] / prof[now_h]) if recent and prof[now_h] > 0 else 1.0
            out[s.sensor_id] = (prof, max(0.5, min(2.0, ratio)), recent)
        return out

    def o3_forecast_aqi(self, lat: float, lon: float, hours: int, profiles: dict[str, Any]) -> list[int | None]:
        if not profiles:
            return [None] * (hours + 1)
        refs = sorted(((haversine_km((lat, lon), (self.sensors[k].lat, self.sensors[k].lon)), k) for k in profiles))[:4]
        weights = [1 / max(d, 0.5) ** 2 for d, _ in refs]
        tot = sum(weights)
        series_by_ref = []
        for _, k in refs:
            prof, ratio, recent = profiles[k]
            vals = list(recent)
            for h in range(1, hours + 1):
                hour = (self.data_through + timedelta(hours=h)).astimezone(self.tz).hour
                vals.append(prof[hour] * (1 + (ratio - 1) * settings.forecast_trend_damping ** h))
            series_by_ref.append(vals)
        out: list[int | None] = []
        base = len(series_by_ref[0]) - hours - 1
        for h in range(hours + 1):
            idx = base + h
            blended = [sum(w * sr[j] for w, sr in zip(weights, series_by_ref)) / tot for j in range(max(0, idx - 7), idx + 1)]
            out.append(aqi_o3(statistics.fmean(blended) if len(blended) >= 6 else None, blended[-1]))
        return out


ACTIONS = {
    "SCHOOL": {101: "Move recess and PE indoors for students with asthma; keep inhalers accessible.",
               151: "Move all recess, PE and athletics indoors; keep windows closed and HVAC on recirculation.",
               201: "Cancel all outdoor activities and field trips; consider early dismissal procedures for bus waits."},
    "HOSPITAL": {101: "Switch air handlers to recirculation where possible; check MERV-13 or better filters.",
                 151: "Prepare for respiratory and cardiac surge in the ED; limit outdoor patient transfers.",
                 201: "Activate the smoke/air-quality surge plan; run portable HEPA units in waiting areas."},
    "SENIOR_CENTER": {101: "Postpone outdoor walks; remind members to carry medications.",
                      151: "Cancel outdoor outings; open as a clean-air space with HEPA filtration.",
                      201: "Operate as a clean-air shelter; check on homebound members."},
    "SPORTS_FIELD": {101: "Youth teams: shorten practices and add rest breaks; watch athletes with asthma.",
                     151: "Postpone or move practices and games indoors.",
                     201: "Close fields to organised activity."},
    "OTHER": {101: "Sensitive individuals: reduce prolonged or heavy outdoor exertion.",
              151: "Limit time outdoors; use HEPA filtration indoors.",
              201: "Stay indoors with windows closed; avoid outdoor exertion."},
}


def level_for(aqi: int, sensitivity: str) -> str:
    thresholds = [(301, "EMERGENCY"), (201, "WARNING"), (151, "ADVISORY")] if sensitivity == "GENERAL" else \
        [(201, "EMERGENCY"), (151, "WARNING"), (101, "ADVISORY")]
    for t, name in thresholds:
        if aqi >= t:
            return name
    return "NONE"


LEVEL_RANK = {"NONE": 0, "ADVISORY": 1, "WARNING": 2, "EMERGENCY": 3}


# =========================================================================== #
# App wiring                                                                  #
# =========================================================================== #
class AppState:
    net: Network
    idempotency: IdempotencyCache
    started_at: datetime


state = AppState()


@asynccontextmanager
async def lifespan(_: FastAPI):
    raw = load_dataset(settings.dataset_path)
    try:
        metro = Metro.model_validate(raw["metro"])
    except (KeyError, ValidationError) as exc:
        raise RuntimeError(f"Invalid metro section in {settings.dataset_path}: {exc}") from exc
    sensors = parse_rows(Sensor, raw, "sensors")
    meta = raw.get("metadata", {})
    through = datetime.fromisoformat(meta["data_through_utc"].replace("Z", "+00:00")) if meta.get("data_through_utc") \
        else max(r.ts for s in sensors for r in s.readings)
    state.net = Network(metro, parse_rows(Neighborhood, raw, "neighborhoods"), parse_rows(Site, raw, "sites"), sensors,
                        through)
    state.idempotency = IdempotencyCache()
    state.started_at = utcnow()
    logger.info("Loaded %d sensors (calibration factor %.3f); data through %s", len(state.net.sensors),
                state.net.calibration, through)
    yield


app = FastAPI(title=settings.app_name, version=settings.app_version, lifespan=lifespan,
              responses={401: {"model": ErrorEnvelope}, 422: {"model": ErrorEnvelope}, 429: {"model": ErrorEnvelope}})
install_infra(app)


@app.get("/health", tags=["ops"])
def health() -> dict[str, Any]:
    n = state.net
    return {"status": "ok", "version": settings.app_version, "sensors": len(n.sensors),
            "valid_sensors": sum(1 for s in n.status.values() if s.valid), "data_through": n.data_through.isoformat(),
            "calibration_factor": n.calibration, "uptime_seconds": int((utcnow() - state.started_at).total_seconds())}


@app.get("/api/v1/air/conditions", response_model=ConditionsPage, tags=["air"])
def air_conditions(
    _: Annotated[str, Depends(require_api_key)],
    neighborhood_id: Annotated[str | None, Query(max_length=20)] = None,
    category: Annotated[list[str] | None, Query()] = None,
    min_aqi: Annotated[int | None, Query(ge=0, le=500)] = None,
    kind: Annotated[Literal["LOW_COST_PM", "REFERENCE_FEM"] | None, Query()] = None,
    include_invalid: Annotated[bool, Query()] = False,
    sort_by: Annotated[Literal["aqi", "sensor_id", "trend"], Query()] = "aqi",
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=200)] = 50,
) -> ConditionsPage:
    n = state.net
    if neighborhood_id and neighborhood_id not in {x.neighborhood_id for x in n.neighborhoods}:
        raise api_error(404, "NEIGHBORHOOD_NOT_FOUND", f"Unknown neighborhood {neighborhood_id}.")
    cats = {c.upper() for c in category} if category else None
    rows = []
    for st in n.status.values():
        if not include_invalid and not st.valid:
            continue
        if neighborhood_id and st.nearest_neighborhood != neighborhood_id:
            continue
        if kind and st.kind != kind:
            continue
        if cats and (st.category or "") not in cats:
            continue
        if min_aqi is not None and (st.aqi or -1) < min_aqi:
            continue
        rows.append(st)
    keys = {"aqi": lambda s: -(s.aqi or -1), "sensor_id": lambda s: s.sensor_id,
            "trend": lambda s: -(s.trend_ug_m3_per_h or -1e9)}
    rows.sort(key=keys[sort_by])
    window, meta = paginate(rows, page, page_size)
    # Population exposure from IDW at neighbourhood centroids.
    exposure: dict[str, dict[str, float]] = {name: {"population": 0, "children": 0, "older_adults": 0}
                                             for _, name, _ in CATEGORIES}
    nbh_rows = []
    for nb in n.neighborhoods:
        pm, _, used, conf = n.idw_pm(nb.lat, nb.lon)
        aqi = aqi_pm25(pm)
        cat, _ = category_of(aqi)
        exposure[cat]["population"] += nb.population
        exposure[cat]["children"] += nb.population * nb.pct_under_18 / 100
        exposure[cat]["older_adults"] += nb.population * nb.pct_65_plus / 100
        nbh_rows.append({"neighborhood_id": nb.neighborhood_id, "aqi_pm25": aqi, "category": cat, "confidence": conf,
                         "sensors_used": len(used)})
    flags: dict[str, int] = defaultdict(int)
    for st in n.status.values():
        for f in st.qa_flags:
            flags[f] += 1
    valid = [s for s in n.status.values() if s.valid and s.aqi is not None]
    worst = max(valid, key=lambda s: s.aqi or 0) if valid else None
    return ConditionsPage(as_of=n.data_through, data=window, pagination=meta, summary={
        "sensors_matching": len(rows),
        "valid_sensors": len(valid),
        "qa_flags": dict(flags),
        "calibration_factor": n.calibration,
        "max_aqi": worst.aqi if worst else None,
        "max_aqi_sensor": worst.sensor_id if worst else None,
        "population_by_category": {k: {kk: int(round(vv)) for kk, vv in v.items()} for k, v in exposure.items()},
        "population_usg_or_worse": int(sum(v["population"] for k, v in exposure.items()
                                           if k not in ("GOOD", "MODERATE"))),
        "worst_neighborhoods": sorted(nbh_rows, key=lambda r: -r["aqi_pm25"])[:5],
    })


@app.post("/api/v1/alerts/evaluate", response_model=AlertResponse, tags=["alerts"])
def evaluate_alerts(req: AlertRequest, actor: Annotated[str, Depends(require_api_key)]) -> AlertResponse:
    cached = state.idempotency.get(str(req.request_id))
    if cached is not None:
        return cached.model_copy(update={"idempotent_replay": True})
    n = state.net
    send = req.mode == "SEND"
    locs: list[LocationIn] = list(req.locations)
    if req.include_registered_sites:
        for s in n.sites.values():
            if any(l.location_id == s.site_id for l in locs):
                continue
            w = s.outdoor_activity_local
            locs.append(LocationIn(location_id=s.site_id, label=s.name, lat=s.lat, lon=s.lon, sensitivity=s.sensitivity,
                                   kind=s.kind, activity_start_local=w.start if w else None,
                                   activity_end_local=w.end if w else None))
    profiles = n.o3_profiles()
    now = n.data_through
    alerts: list[LocationAlert] = []
    with n.lock:
        for loc in locs:
            pm, slope, used, conf = n.idw_pm(loc.lat, loc.lon)
            o3_aqi = n.o3_forecast_aqi(loc.lat, loc.lon, req.horizon_hours, profiles)
            fc: list[ForecastHour] = []
            cum = 0.0
            for h in range(req.horizon_hours + 1):
                if h > 0:
                    cum += settings.forecast_trend_damping ** h
                pm_h = max(0.0, pm + slope * cum)
                a_pm = aqi_pm25(pm_h)
                a = max(a_pm, o3_aqi[h] or 0)
                fc.append(ForecastHour(hour_local=(now + timedelta(hours=h)).astimezone(n.tz), pm25=round(pm_h, 1),
                                       aqi_pm25=a_pm, aqi_o3=o3_aqi[h], aqi=a))
            current = fc[0]
            dom = "PM2.5" if current.aqi_pm25 >= (current.aqi_o3 or 0) else "O3"
            # Window: the activity window if set (and within the horizon), else the whole horizon.
            in_window = fc
            if loc.activity_start_local and loc.activity_end_local:
                sh, sm = map(int, loc.activity_start_local.split(":"))
                eh, em = map(int, loc.activity_end_local.split(":"))
                lo, hi = sh * 60 + sm, eh * 60 + em
                in_window = [f for f in fc if lo <= f.hour_local.hour * 60 + f.hour_local.minute <= hi] or []
            peak = max(in_window, key=lambda f: f.aqi) if in_window else None
            peak_aqi = peak.aqi if peak else current.aqi
            lvl_now = level_for(current.aqi, loc.sensitivity)
            lvl_fc = level_for(peak_aqi, loc.sensitivity)
            level = max(lvl_now, lvl_fc, key=lambda x: LEVEL_RANK[x])
            basis = "NONE" if level == "NONE" else ("CURRENT" if LEVEL_RANK[lvl_now] >= LEVEL_RANK[lvl_fc] else "FORECAST")
            worst = max(current.aqi, peak_aqi)
            cat_worst, _ = category_of(worst)
            acts = []
            table = ACTIONS.get(loc.kind, ACTIONS["OTHER"])
            for threshold in sorted(table):
                if worst >= threshold:
                    acts = [table[threshold]]
            if dom == "O3" and worst >= 101:
                acts.append("Ozone peaks mid-afternoon: schedule outdoor activity for the morning.")
            if dom == "PM2.5" and worst >= 151:
                acts.append("Fine particles penetrate indoors: keep windows closed and run HEPA purifiers.")
            alert_id = None
            sent = False
            suppressed = None
            if level != "NONE":
                alert_id = f"AQA-{loc.location_id}-{now.strftime('%Y%m%d%H')}-{level}"
                prior = n.alert_log.get(loc.location_id)
                if prior and LEVEL_RANK[prior[0]] >= LEVEL_RANK[level] and \
                        (now - prior[1]).total_seconds() / 3600 < settings.alert_cooldown_hours:
                    suppressed = f"COOLDOWN: {prior[0]} already sent at {prior[1].isoformat()} ({prior[2]})"
                elif send:
                    sent = True
                    n.alert_log[loc.location_id] = (level, now, alert_id)
            alerts.append(LocationAlert(
                location_id=loc.location_id, label=loc.label, kind=loc.kind, sensitivity=loc.sensitivity,
                aqi_now=current.aqi, category_now=category_of(current.aqi)[0], dominant_pollutant=dom,
                pm25_nowcast=round(pm, 1), confidence=conf, sensors_used=used[:8], forecast=fc,
                peak_aqi_in_window=peak_aqi, peak_hour_local=peak.hour_local if peak else None, alert_level=level,  # type: ignore[arg-type]
                alert_basis=basis, guidance=GUIDANCE[cat_worst], actions=acts, alert_id=alert_id, sent=sent,  # type: ignore[arg-type]
                suppressed_reason=suppressed))
    alerts.sort(key=lambda a: (-LEVEL_RANK[a.alert_level], -a.peak_aqi_in_window))
    response = AlertResponse(request_id=req.request_id, idempotent_replay=False, mode=req.mode, as_of=now, alerts=alerts,
                             totals={"locations": len(alerts),
                                     "by_level": {k: sum(1 for a in alerts if a.alert_level == k) for k in LEVEL_RANK},
                                     "sent": sum(1 for a in alerts if a.sent),
                                     "suppressed": sum(1 for a in alerts if a.suppressed_reason),
                                     "forecast_driven": sum(1 for a in alerts if a.alert_basis == "FORECAST")})
    state.idempotency.put(str(req.request_id), response)
    logger.info("alerts %s mode=%s locations=%d sent=%d actor=%s", req.request_id, req.mode, len(alerts),
                response.totals["sent"], actor)
    return response


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000)
