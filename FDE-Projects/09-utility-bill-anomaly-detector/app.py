"""
app.py -- Household Utility Bill Anomaly & Leak Detector
========================================================

FastAPI + Pydantic v2 microservice for smart electricity, water and gas meters.
For each meter it:

* prices consumption to date under FLAT, TIERED (inclining block) or
  TIME_OF_USE tariffs, including the fixed daily charge and tax, with exact
  Decimal arithmetic;
* projects the end-of-cycle bill from an exponentially weighted daily run rate
  and compares it with the household's budget;
* detects anomalies against a weather-normalised model
  (``expected = base + heating_coef * HDD + cooling_coef * CDD``) using residual
  z-scores, with a robust median/MAD cross-check;
* detects continuous-flow leaks from overnight minimum hourly flow (water and
  gas) and abnormal always-on load (electricity);
* recommends savings, such as shifting peak load on time-of-use plans.

Endpoints
---------
GET  /api/v1/meters/usage     Filterable, paginated usage and anomaly overview.
POST /api/v1/bills/analyze    Optionally ingest new readings, then return a full bill analysis.
GET  /health                  Liveness and readiness.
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
from collections import OrderedDict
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
DEV_API_KEY = "dev-utility-key-change-me"
CENT = Decimal("0.01")


class ServiceSettings(BaseSettings):
    """Common runtime settings. Every field can be overridden with ``UTILITY_<FIELD_NAME>``."""

    model_config = SettingsConfigDict(env_prefix="UTILITY_", env_file=".env", extra="ignore")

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
        logging.getLogger("security").warning("Default development API key is active -- set UTILITY_API_KEYS.")


# =========================================================================== #
# Configuration                                                               #
# =========================================================================== #
class Settings(ServiceSettings):
    app_name: str = "Household Utility Bill Anomaly & Leak Detector"
    dataset_path: Path = BASE_DIR / "household_utility_meters.json"
    ewma_alpha: float = Field(default=0.3, gt=0, le=1)
    anomaly_z_threshold: float = Field(default=3.0, gt=0)
    elevated_z_threshold: float = Field(default=1.5, gt=0)
    leak_night_hours: list[int] = Field(default_factory=lambda: [1, 2, 3, 4, 5])
    leak_min_flow_ratio: float = Field(default=0.25, gt=0, le=2,
                                       description="Night minimum flow / average hourly base flow that flags a leak")
    baseload_ratio_alert: float = Field(default=0.85, gt=0, le=2)
    budget_warning_ratio: float = Field(default=0.9, gt=0, le=2)
    shiftable_peak_fraction: float = Field(default=0.3, ge=0, le=1)
    max_new_readings: int = Field(default=400, ge=1)


settings = Settings()
logger = configure_logging("utility")


# =========================================================================== #
# Dataset models                                                              #
# =========================================================================== #
class UtilityType(str, Enum):
    ELECTRICITY = "ELECTRICITY"
    WATER = "WATER"
    GAS = "GAS"


class PlanType(str, Enum):
    FLAT = "FLAT"
    TIERED = "TIERED"
    TIME_OF_USE = "TIME_OF_USE"


class Location(StrictModel):
    city: str
    climate_zone: str
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)


class Household(StrictModel):
    occupants: int = Field(ge=1, le=20)
    floor_area_m2: float = Field(gt=0, le=5000)
    dwelling_type: str
    heating_type: str


class Tier(StrictModel):
    up_to: float | None = Field(default=None, gt=0)
    rate: Decimal = Field(ge=0)


class TimeOfUse(StrictModel):
    peak_rate: Decimal = Field(ge=0)
    shoulder_rate: Decimal = Field(ge=0)
    offpeak_rate: Decimal = Field(ge=0)
    peak_hours: list[int]
    shoulder_hours: list[int]


class Tariff(StrictModel):
    plan_type: PlanType
    currency: Literal["USD"]
    fixed_daily_charge: Decimal = Field(ge=0)
    flat_rate: Decimal = Field(ge=0)
    tiers: list[Tier] = Field(min_length=1)
    time_of_use: TimeOfUse | None
    tax_pct: Decimal = Field(ge=0, le=30)

    @model_validator(mode="after")
    def _consistency(self) -> "Tariff":
        if self.plan_type == PlanType.TIME_OF_USE and self.time_of_use is None:
            raise ValueError("TIME_OF_USE plans require time_of_use rates")
        bounds = [t.up_to for t in self.tiers]
        if bounds[-1] is not None:
            raise ValueError("the last tier must be open-ended (up_to = null)")
        finite = [b for b in bounds[:-1] if b is not None]
        if finite != sorted(finite) or len(finite) != len(bounds) - 1:
            raise ValueError("tier bounds must be ascending and only the last may be open-ended")
        return self


class ConsumptionModel(StrictModel):
    base_load_per_day: float = Field(ge=0)
    heating_coef_per_hdd: float = Field(ge=0)
    cooling_coef_per_cdd: float = Field(ge=0)
    residual_std: float = Field(gt=0)
    heat_balance_c: float
    cool_balance_c: float


class BillingCycle(StrictModel):
    cycle_start: date
    cycle_length_days: int = Field(ge=7, le=95)
    budget_target: Decimal = Field(gt=0)


class DailyReading(StrictModel):
    date: date
    usage: float = Field(ge=0)
    mean_temp_c: float = Field(ge=-60, le=60)
    peak_share: float = Field(default=0.0, ge=0, le=1)
    shoulder_share: float = Field(default=0.0, ge=0, le=1)

    @model_validator(mode="after")
    def _shares(self) -> "DailyReading":
        if self.peak_share + self.shoulder_share > 1.0 + 1e-9:
            raise ValueError("peak_share + shoulder_share cannot exceed 1")
        return self


class Meter(StrictModel):
    meter_id: str = Field(pattern=r"^MTR-[EWG]-\d{6}$")
    household_id: str
    utility_type: UtilityType
    unit: Literal["kWh", "L", "therm"]
    location: Location
    household: Household
    tariff: Tariff
    consumption_model: ConsumptionModel
    billing_cycle: BillingCycle
    daily_readings: list[DailyReading] = Field(min_length=7)
    hourly_series_end: datetime
    hourly_readings_last_48h: list[float] = Field(min_length=24, max_length=24 * 14)
    synthetic_ground_truth: str
    installed_at: datetime

    @model_validator(mode="after")
    def _ordered(self) -> "Meter":
        dates = [r.date for r in self.daily_readings]
        if any(b <= a for a, b in zip(dates, dates[1:])):
            raise ValueError(f"{self.meter_id}: daily readings must be strictly ascending by date")
        return self


# =========================================================================== #
# API schemas                                                                 #
# =========================================================================== #
class AnomalyStatus(str, Enum):
    NORMAL = "NORMAL"
    ELEVATED = "ELEVATED"
    ANOMALOUS = "ANOMALOUS"
    LEAK_SUSPECTED = "LEAK_SUSPECTED"
    LOW_USAGE_VACANCY = "LOW_USAGE_VACANCY"


class MeterOverview(BaseModel):
    meter_id: str
    household_id: str
    utility_type: UtilityType
    unit: str
    city: str
    plan_type: PlanType
    last_reading_date: date
    avg_daily_usage_7d: float
    expected_daily_usage_7d: float
    mean_residual_z_7d: float
    latest_residual_z: float
    anomaly_status: AnomalyStatus
    cycle_cost_to_date: Decimal
    projected_cycle_cost: Decimal
    budget_target: Decimal
    projected_budget_ratio: float


class UsagePage(BaseModel):
    data: list[MeterOverview]
    pagination: PageMeta
    summary: dict[str, int]
    filters_applied: dict[str, Any]


class NewDailyReading(StrictModel):
    date: date
    usage: float = Field(ge=0, le=1_000_000)
    mean_temp_c: float = Field(ge=-60, le=60)
    peak_share: float = Field(default=0.0, ge=0, le=1)
    shoulder_share: float = Field(default=0.0, ge=0, le=1)


class AnalyzeRequest(StrictModel):
    analysis_id: uuid.UUID
    meter_id: str = Field(pattern=r"^MTR-[EWG]-\d{6}$")
    as_of: datetime | None = Field(default=None, description="Evaluation instant; default now")
    new_daily_readings: list[NewDailyReading] = Field(default_factory=list)
    new_hourly_readings: list[float] = Field(default_factory=list, max_length=24 * 14,
                                             description="Most recent hourly usage values, oldest first")
    budget_target_override: Decimal | None = Field(default=None, gt=0, max_digits=12, decimal_places=2)

    @field_validator("as_of")
    @classmethod
    def _aware(cls, v: datetime | None) -> datetime | None:
        return require_aware(v, "as_of")

    @field_validator("new_hourly_readings")
    @classmethod
    def _non_negative(cls, v: list[float]) -> list[float]:
        if any(x < 0 for x in v):
            raise ValueError("hourly readings cannot be negative")
        return v


class CostBreakdown(BaseModel):
    usage: float
    energy_charge: Decimal
    fixed_charge: Decimal
    tax: Decimal
    total: Decimal
    tier_usage: list[dict[str, Any]]


class DayDiagnostic(BaseModel):
    date: date
    usage: float
    expected: float
    residual_z: float
    hdd: float
    cdd: float
    flagged: bool


class LeakAssessment(BaseModel):
    method: str
    night_min_flow_per_hour: float
    base_flow_per_hour: float
    ratio: float
    continuous_hours_above_threshold: int
    suspected: bool
    estimated_daily_waste: float
    estimated_monthly_cost: Decimal


class UtilityAlert(BaseModel):
    code: str
    severity: Literal["INFO", "WARNING", "CRITICAL"]
    message: str


class Recommendation(BaseModel):
    code: str
    message: str
    estimated_monthly_savings: Decimal


class AnalyzeResponse(BaseModel):
    analysis_id: uuid.UUID
    idempotent_replay: bool
    meter_id: str
    utility_type: UtilityType
    unit: str
    as_of: datetime
    readings_ingested: int
    cycle_start: date
    cycle_end: date
    days_elapsed: int
    days_remaining: int
    cost_to_date: CostBreakdown
    projected_daily_usage: float
    projected_cycle: CostBreakdown
    budget_target: Decimal
    projected_budget_ratio: float
    anomaly_status: AnomalyStatus
    robust_median_abs_deviation_z: float
    diagnostics_last_7_days: list[DayDiagnostic]
    leak: LeakAssessment
    alerts: list[UtilityAlert]
    recommendations: list[Recommendation]
    model_accuracy_mape_pct: float


# =========================================================================== #
# Domain engine                                                               #
# =========================================================================== #
def degree_days(temp: float, model: ConsumptionModel) -> tuple[float, float]:
    return max(0.0, model.heat_balance_c - temp), max(0.0, temp - model.cool_balance_c)


def expected_usage(reading: DailyReading, model: ConsumptionModel) -> float:
    hdd, cdd = degree_days(reading.mean_temp_c, model)
    weekend = 1.08 if reading.date.weekday() >= 5 else 1.0
    return (model.base_load_per_day + model.heating_coef_per_hdd * hdd + model.cooling_coef_per_cdd * cdd) * weekend


def residual_z(reading: DailyReading, model: ConsumptionModel) -> float:
    return (reading.usage - expected_usage(reading, model)) / model.residual_std


def price_usage(tariff: Tariff, usage: float, readings: list[DailyReading], days: int) -> CostBreakdown:
    """Price a cycle's cumulative usage. ToU uses the per-day peak/shoulder shares of the supplied readings."""
    u = Decimal(str(round(usage, 6)))
    tier_usage: list[dict[str, Any]] = []
    if tariff.plan_type == PlanType.FLAT:
        energy = u * tariff.flat_rate
    elif tariff.plan_type == PlanType.TIERED:
        energy = Decimal("0")
        lower = Decimal("0")
        for tier in tariff.tiers:
            upper = Decimal(str(tier.up_to)) if tier.up_to is not None else None
            if u <= lower:
                break
            in_tier = (min(u, upper) if upper is not None else u) - lower
            energy += in_tier * tier.rate
            tier_usage.append({"from": float(lower), "to": float(upper) if upper is not None else None,
                               "usage": float(in_tier), "rate": str(tier.rate)})
            if upper is None:
                break
            lower = upper
    else:
        tou = tariff.time_of_use
        assert tou is not None
        total_use = sum(r.usage for r in readings) or 1.0
        peak = sum(r.usage * r.peak_share for r in readings) / total_use
        shoulder = sum(r.usage * r.shoulder_share for r in readings) / total_use
        off = max(0.0, 1.0 - peak - shoulder)
        energy = (u * Decimal(str(round(peak, 6))) * tou.peak_rate
                  + u * Decimal(str(round(shoulder, 6))) * tou.shoulder_rate
                  + u * Decimal(str(round(off, 6))) * tou.offpeak_rate)
        tier_usage = [{"band": "PEAK", "share": round(peak, 4)}, {"band": "SHOULDER", "share": round(shoulder, 4)},
                      {"band": "OFF_PEAK", "share": round(off, 4)}]
    energy = money(energy)
    fixed = money(tariff.fixed_daily_charge * days)
    tax = money((energy + fixed) * tariff.tax_pct / Decimal(100))
    return CostBreakdown(usage=round(usage, 3), energy_charge=energy, fixed_charge=fixed, tax=tax,
                         total=money(energy + fixed + tax), tier_usage=tier_usage)


def ewma(values: list[float], alpha: float) -> float:
    if not values:
        return 0.0
    acc = values[0]
    for v in values[1:]:
        acc = alpha * v + (1 - alpha) * acc
    return acc


def assess_leak(meter: Meter, hourly: list[float], series_end: datetime) -> LeakAssessment:
    model = meter.consumption_model
    base_flow = model.base_load_per_day / 24 if model.base_load_per_day > 0 else 1e-9
    night_values: list[float] = []
    for idx, value in enumerate(hourly):
        hour = (series_end - timedelta(hours=len(hourly) - idx)).hour
        if hour in settings.leak_night_hours:
            night_values.append(value)
    night_min = min(night_values) if night_values else 0.0
    if meter.utility_type == UtilityType.ELECTRICITY:
        threshold = base_flow * settings.baseload_ratio_alert
        method = "ALWAYS_ON_BASELOAD"
    else:
        threshold = base_flow * settings.leak_min_flow_ratio
        method = "NIGHT_MINIMUM_FLOW"
    # Longest run of consecutive hours never dropping below the threshold.
    longest = run = 0
    for value in hourly:
        run = run + 1 if value >= threshold else 0
        longest = max(longest, run)
    suspected = bool(night_values) and night_min >= threshold and (
        meter.utility_type == UtilityType.ELECTRICITY or longest >= 24)
    waste_per_day = max(0.0, night_min - (0.12 * base_flow if meter.utility_type != UtilityType.ELECTRICITY
                                          else 0.45 * base_flow)) * 24 if suspected else 0.0
    rate = meter.tariff.flat_rate if meter.tariff.plan_type != PlanType.TIERED else meter.tariff.tiers[-1].rate
    monthly_cost = money(Decimal(str(round(waste_per_day * 30, 6))) * rate)
    return LeakAssessment(method=method, night_min_flow_per_hour=round(night_min, 4),
                          base_flow_per_hour=round(base_flow, 4), ratio=round(night_min / base_flow, 3),
                          continuous_hours_above_threshold=longest, suspected=suspected,
                          estimated_daily_waste=round(waste_per_day, 3), estimated_monthly_cost=monthly_cost)


class MeterStore:
    def __init__(self, meters: list[Meter], metadata: dict[str, Any]) -> None:
        self.metadata = metadata
        self.meters: dict[str, Meter] = {}
        self.lock = threading.RLock()
        for m in meters:
            if m.meter_id in self.meters:
                raise ValueError(f"duplicate meter {m.meter_id}")
            self.meters[m.meter_id] = m

    def ingest(self, meter: Meter, daily: list[NewDailyReading], hourly: list[float], now: datetime) -> tuple[Meter, int]:
        if len(daily) > settings.max_new_readings:
            raise api_error(413, "TOO_MANY_READINGS", f"At most {settings.max_new_readings} daily readings per call.")
        readings = list(meter.daily_readings)
        last = readings[-1].date
        ingested = 0
        seen: set[date] = set()
        for r in sorted(daily, key=lambda x: x.date):
            if r.date in seen:
                raise api_error(422, "DUPLICATE_READING_DATE", f"Reading for {r.date} supplied twice.")
            seen.add(r.date)
            if r.date > now.date():
                raise api_error(422, "READING_IN_FUTURE", f"Reading dated {r.date} is in the future.")
            if r.date <= last:
                raise api_error(409, "READING_NOT_AFTER_LAST",
                                f"Readings must be after the last stored date {last}; corrections go through "
                                "the meter-data-management correction workflow.")
            if (r.date - last).days > 1:
                logger.warning("Gap of %d day(s) before %s on %s", (r.date - last).days - 1, r.date, meter.meter_id)
            readings.append(DailyReading(**r.model_dump()))
            last = r.date
            ingested += 1
        update: dict[str, Any] = {"daily_readings": readings}
        if hourly:
            merged = (list(meter.hourly_readings_last_48h) + hourly)[-len(meter.hourly_readings_last_48h):]
            update["hourly_readings_last_48h"] = merged
            update["hourly_series_end"] = now.replace(minute=0, second=0, microsecond=0)
        updated = meter.model_copy(update=update)
        self.meters[meter.meter_id] = updated
        return updated, ingested


def cycle_window(meter: Meter, as_of_day: date) -> tuple[date, date]:
    """Roll the configured cycle forward so that it contains as_of_day."""
    start = meter.billing_cycle.cycle_start
    length = meter.billing_cycle.cycle_length_days
    while as_of_day >= start + timedelta(days=length):
        start += timedelta(days=length)
    while as_of_day < start:
        start -= timedelta(days=length)
    return start, start + timedelta(days=length - 1)


def classify(meter: Meter, leak: LeakAssessment) -> tuple[AnomalyStatus, list[float]]:
    recent = meter.daily_readings[-7:]
    zs = [residual_z(r, meter.consumption_model) for r in recent]
    latest = zs[-1]
    mean7 = statistics.fmean(zs)
    expected7 = statistics.fmean(expected_usage(r, meter.consumption_model) for r in recent)
    actual7 = statistics.fmean(r.usage for r in recent)
    if leak.suspected and meter.utility_type != UtilityType.ELECTRICITY:
        return AnomalyStatus.LEAK_SUSPECTED, zs
    if abs(latest) >= settings.anomaly_z_threshold or statistics.fmean(zs[-3:]) >= settings.anomaly_z_threshold * 0.8:
        if latest < 0 and actual7 < expected7 * 0.45:
            return AnomalyStatus.LOW_USAGE_VACANCY, zs
        return AnomalyStatus.ANOMALOUS, zs
    if expected7 > 0 and actual7 < expected7 * 0.45:
        return AnomalyStatus.LOW_USAGE_VACANCY, zs
    if mean7 >= settings.elevated_z_threshold or leak.suspected:
        return AnomalyStatus.ELEVATED, zs
    return AnomalyStatus.NORMAL, zs


def cycle_costs(meter: Meter, as_of_day: date, budget: Decimal) -> dict[str, Any]:
    start, end = cycle_window(meter, as_of_day)
    in_cycle = [r for r in meter.daily_readings if start <= r.date <= as_of_day]
    days_elapsed = (min(as_of_day, end) - start).days + 1
    days_remaining = max(0, (end - as_of_day).days)
    usage_to_date = sum(r.usage for r in in_cycle)
    cost_now = price_usage(meter.tariff, usage_to_date, in_cycle or meter.daily_readings[-7:], days_elapsed)
    run_rate = ewma([r.usage for r in (in_cycle or meter.daily_readings[-7:])], settings.ewma_alpha)
    projected_usage = usage_to_date + run_rate * days_remaining
    projected = price_usage(meter.tariff, projected_usage, in_cycle or meter.daily_readings[-7:],
                            meter.billing_cycle.cycle_length_days)
    ratio = float(projected.total / budget) if budget > 0 else 0.0
    return {"start": start, "end": end, "days_elapsed": days_elapsed, "days_remaining": days_remaining,
            "cost_now": cost_now, "run_rate": run_rate, "projected": projected, "ratio": ratio}


def overview(meter: Meter, as_of_day: date) -> MeterOverview:
    leak = assess_leak(meter, meter.hourly_readings_last_48h, meter.hourly_series_end)
    status, zs = classify(meter, leak)
    recent = meter.daily_readings[-7:]
    costs = cycle_costs(meter, as_of_day, meter.billing_cycle.budget_target)
    return MeterOverview(
        meter_id=meter.meter_id, household_id=meter.household_id, utility_type=meter.utility_type, unit=meter.unit,
        city=meter.location.city, plan_type=meter.tariff.plan_type, last_reading_date=meter.daily_readings[-1].date,
        avg_daily_usage_7d=round(statistics.fmean(r.usage for r in recent), 3),
        expected_daily_usage_7d=round(statistics.fmean(expected_usage(r, meter.consumption_model) for r in recent), 3),
        mean_residual_z_7d=round(statistics.fmean(zs), 3), latest_residual_z=round(zs[-1], 3), anomaly_status=status,
        cycle_cost_to_date=costs["cost_now"].total, projected_cycle_cost=costs["projected"].total,
        budget_target=meter.billing_cycle.budget_target, projected_budget_ratio=round(costs["ratio"], 4))


# =========================================================================== #
# App wiring                                                                  #
# =========================================================================== #
class AppState:
    store: MeterStore
    idempotency: IdempotencyCache
    started_at: datetime


state = AppState()


@asynccontextmanager
async def lifespan(_: FastAPI):
    raw = load_dataset(settings.dataset_path)
    state.store = MeterStore(parse_rows(Meter, raw, "meters"), raw.get("metadata", {}))
    state.idempotency = IdempotencyCache()
    state.started_at = utcnow()
    logger.info("Loaded %d meters", len(state.store.meters))
    yield


app = FastAPI(title=settings.app_name, version=settings.app_version, lifespan=lifespan,
              responses={401: {"model": ErrorEnvelope}, 422: {"model": ErrorEnvelope}, 429: {"model": ErrorEnvelope}})
install_infra(app)


@app.get("/health", tags=["ops"])
def health() -> dict[str, Any]:
    return {"status": "ok", "version": settings.app_version, "meters": len(state.store.meters),
            "analyses_cached": len(state.idempotency),
            "uptime_seconds": int((utcnow() - state.started_at).total_seconds())}


@app.get("/api/v1/meters/usage", response_model=UsagePage, tags=["meters"])
def meters_usage(
    _: Annotated[str, Depends(require_api_key)],
    utility_type: Annotated[list[UtilityType] | None, Query()] = None,
    plan_type: Annotated[list[PlanType] | None, Query()] = None,
    anomaly_status: Annotated[list[AnomalyStatus] | None, Query()] = None,
    city: Annotated[str | None, Query(min_length=2, max_length=60)] = None,
    household_id: Annotated[str | None, Query(max_length=40)] = None,
    min_budget_ratio: Annotated[float | None, Query(ge=0, le=10)] = None,
    sort_by: Annotated[Literal["meter_id", "residual_z", "projected_cost", "budget_ratio"], Query()] = "residual_z",
    order: Annotated[Literal["asc", "desc"], Query()] = "desc",
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=200)] = 25,
) -> UsagePage:
    today = utcnow().date()
    types = set(utility_type) if utility_type else None
    plans = set(plan_type) if plan_type else None
    statuses = set(anomaly_status) if anomaly_status else None
    rows: list[MeterOverview] = []
    with state.store.lock:
        meters = list(state.store.meters.values())
    for m in meters:
        if types and m.utility_type not in types:
            continue
        if plans and m.tariff.plan_type not in plans:
            continue
        if city and city.lower() not in m.location.city.lower():
            continue
        if household_id and m.household_id != household_id:
            continue
        ov = overview(m, today)
        if statuses and ov.anomaly_status not in statuses:
            continue
        if min_budget_ratio is not None and ov.projected_budget_ratio < min_budget_ratio:
            continue
        rows.append(ov)
    keys = {"meter_id": lambda o: o.meter_id, "residual_z": lambda o: (o.mean_residual_z_7d, o.meter_id),
            "projected_cost": lambda o: (o.projected_cycle_cost, o.meter_id),
            "budget_ratio": lambda o: (o.projected_budget_ratio, o.meter_id)}
    rows.sort(key=keys[sort_by], reverse=(order == "desc"))
    summary = {s.value: 0 for s in AnomalyStatus}
    for o in rows:
        summary[o.anomaly_status.value] += 1
    window, meta = paginate(rows, page, page_size)
    return UsagePage(data=window, pagination=meta, summary=summary,
                     filters_applied={"utility_type": sorted(t.value for t in types) if types else None,
                                      "plan_type": sorted(p.value for p in plans) if plans else None,
                                      "anomaly_status": sorted(s.value for s in statuses) if statuses else None,
                                      "city": city, "household_id": household_id,
                                      "min_budget_ratio": min_budget_ratio, "sort_by": sort_by, "order": order})


@app.post("/api/v1/bills/analyze", response_model=AnalyzeResponse, tags=["bills"])
def analyze_bill(req: AnalyzeRequest, actor: Annotated[str, Depends(require_api_key)]) -> AnalyzeResponse:
    cached = state.idempotency.get(str(req.analysis_id))
    if cached is not None:
        return cached.model_copy(update={"idempotent_replay": True})
    now = utcnow()
    as_of = req.as_of or now
    if as_of > now + timedelta(minutes=5):
        raise api_error(422, "AS_OF_IN_FUTURE", "as_of cannot be in the future.")
    with state.store.lock:
        meter = state.store.meters.get(req.meter_id)
        if meter is None:
            raise api_error(404, "METER_NOT_FOUND", f"Unknown meter {req.meter_id}.")
        meter, ingested = state.store.ingest(meter, req.new_daily_readings, req.new_hourly_readings, now)

    as_of_day = min(as_of.date(), meter.daily_readings[-1].date)
    budget = req.budget_target_override or meter.billing_cycle.budget_target
    costs = cycle_costs(meter, as_of_day, budget)
    leak = assess_leak(meter, meter.hourly_readings_last_48h, meter.hourly_series_end)
    status, zs = classify(meter, leak)
    model = meter.consumption_model

    # Robust cross-check: median/MAD of the 45-day residuals, applied to the latest day.
    residuals = [r.usage - expected_usage(r, model) for r in meter.daily_readings]
    med = statistics.median(residuals)
    mad = statistics.median(abs(x - med) for x in residuals) or 1e-9
    robust_z = 0.6745 * (residuals[-1] - med) / mad

    diags = []
    for r, z in zip(meter.daily_readings[-7:], zs):
        hdd, cdd = degree_days(r.mean_temp_c, model)
        diags.append(DayDiagnostic(date=r.date, usage=round(r.usage, 3), expected=round(expected_usage(r, model), 3),
                                   residual_z=round(z, 3), hdd=round(hdd, 2), cdd=round(cdd, 2),
                                   flagged=abs(z) >= settings.anomaly_z_threshold))
    history = meter.daily_readings[:-7] or meter.daily_readings
    mape = statistics.fmean(abs(r.usage - expected_usage(r, model)) / max(expected_usage(r, model), 1e-9)
                            for r in history) * 100

    alerts: list[UtilityAlert] = []
    if leak.suspected and meter.utility_type == UtilityType.GAS:
        alerts.append(UtilityAlert(code="GAS_CONTINUOUS_FLOW", severity="CRITICAL",
                                   message="Gas flow never stopped overnight. If you smell gas, leave the property and "
                                           "call the utility emergency line."))
    elif leak.suspected and meter.utility_type == UtilityType.WATER:
        alerts.append(UtilityAlert(code="WATER_LEAK_SUSPECTED", severity="CRITICAL",
                                   message=f"Continuous overnight flow of {leak.night_min_flow_per_hour:.1f} "
                                           f"{meter.unit}/h for {leak.continuous_hours_above_threshold} h; check "
                                           f"toilets, irrigation and the water heater."))
    elif leak.suspected:
        alerts.append(UtilityAlert(code="HIGH_ALWAYS_ON_LOAD", severity="WARNING",
                                   message=f"Overnight base load of {leak.night_min_flow_per_hour:.2f} kWh/h is high; "
                                           f"look for devices left running."))
    if status == AnomalyStatus.ANOMALOUS:
        alerts.append(UtilityAlert(code="USAGE_SPIKE", severity="WARNING",
                                   message=f"Latest day is {zs[-1]:+.1f} standard deviations from the weather-adjusted "
                                           f"expectation."))
    if status == AnomalyStatus.LOW_USAGE_VACANCY:
        alerts.append(UtilityAlert(code="UNUSUALLY_LOW_USAGE", severity="INFO",
                                   message="Usage is far below normal; the home may be vacant or the meter faulty."))
    if costs["ratio"] >= 1.0:
        alerts.append(UtilityAlert(code="BUDGET_PROJECTED_OVERRUN", severity="WARNING",
                                   message=f"Projected bill {costs['projected'].total} exceeds the budget of {budget}."))
    elif costs["ratio"] >= settings.budget_warning_ratio:
        alerts.append(UtilityAlert(code="BUDGET_APPROACHING", severity="INFO",
                                   message=f"Projected bill is {costs['ratio'] * 100:.0f}% of the budget."))
    if meter.tariff.plan_type == PlanType.TIERED:
        bounds = [t.up_to for t in meter.tariff.tiers if t.up_to is not None]
        nxt = next((b for b in bounds if b > costs["cost_now"].usage), None)
        if nxt is not None and costs["projected"].usage > nxt:
            alerts.append(UtilityAlert(code="TIER_THRESHOLD_WILL_BE_CROSSED", severity="INFO",
                                       message=f"Projected usage {costs['projected'].usage:.0f} {meter.unit} crosses the "
                                               f"{nxt:.0f} {meter.unit} tier boundary; marginal price rises."))

    recs: list[Recommendation] = []
    if meter.tariff.plan_type == PlanType.TIME_OF_USE and meter.tariff.time_of_use:
        tou = meter.tariff.time_of_use
        peak_share = next((t["share"] for t in costs["projected"].tier_usage if t.get("band") == "PEAK"), 0.0)
        shift = Decimal(str(round(costs["run_rate"] * 30 * peak_share * settings.shiftable_peak_fraction, 6)))
        saving = money(shift * (tou.peak_rate - tou.offpeak_rate))
        if saving > 0:
            recs.append(Recommendation(code="SHIFT_PEAK_LOAD",
                                       message=f"Move about {settings.shiftable_peak_fraction:.0%} of peak-hour use "
                                               f"(laundry, dishwasher, EV charging) to off-peak hours.",
                                       estimated_monthly_savings=saving))
    if leak.suspected:
        recs.append(Recommendation(code="FIX_CONTINUOUS_FLOW", message="Eliminate the continuous overnight load/flow.",
                                   estimated_monthly_savings=leak.estimated_monthly_cost))
    if model.cooling_coef_per_cdd > 0 and statistics.fmean(d.cdd for d in diags) > 2:
        cool_cost = Decimal(str(round(model.cooling_coef_per_cdd * statistics.fmean(d.cdd for d in diags) * 30 * 0.1, 6)))
        recs.append(Recommendation(code="RAISE_COOLING_SETPOINT",
                                   message="Raising the cooling setpoint by about 1 C typically cuts cooling use ~10%.",
                                   estimated_monthly_savings=money(cool_cost * meter.tariff.flat_rate)))

    response = AnalyzeResponse(
        analysis_id=req.analysis_id, idempotent_replay=False, meter_id=meter.meter_id, utility_type=meter.utility_type,
        unit=meter.unit, as_of=as_of, readings_ingested=ingested, cycle_start=costs["start"], cycle_end=costs["end"],
        days_elapsed=costs["days_elapsed"], days_remaining=costs["days_remaining"], cost_to_date=costs["cost_now"],
        projected_daily_usage=round(costs["run_rate"], 3), projected_cycle=costs["projected"], budget_target=budget,
        projected_budget_ratio=round(costs["ratio"], 4), anomaly_status=status,
        robust_median_abs_deviation_z=round(robust_z, 3), diagnostics_last_7_days=diags, leak=leak, alerts=alerts,
        recommendations=recs, model_accuracy_mape_pct=round(mape, 2))
    state.idempotency.put(str(req.analysis_id), response)
    logger.info("analysis %s meter=%s status=%s alerts=%s actor=%s", req.analysis_id, meter.meter_id, status.value,
                [a.code for a in alerts], actor)
    return response


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000)
