"""
app.py -- Livestock Health & Heat Detection
===========================================

FastAPI + Pydantic v2 service for a dairy herd fitted with neck activity
collars, rumination sensors, reticulorumen temperature boluses and in-line
milk meters.

* **Heat (estrus) detection.** Activity per 2-hour block is compared with
  the cow's own baseline for the same time of day. Two or more consecutive
  blocks at 1.8x baseline or more (z >= 2.5) inside the last 24 h mark an
  onset. The insemination window (8-18 h after onset, optimum 12 h) is given
  in farm-local time. Return heats after AI, heats in cows recorded pregnant,
  and heats before the voluntary waiting period are classified separately.
* **Health.** Mastitis (milk conductivity rise with a yield drop), ketosis
  risk (fresh cow, rumination and milk drop, no fever), metritis (fresh cow
  with fever), fever, rumination drop, lameness (fewer steps and longer
  lying for several days) and individual heat stress (sustained high rumen
  temperature while barn THI >= 72).
* **Reproduction management.** Open cows past the voluntary waiting period
  (VWP) and not seen in heat, and bred cows due a pregnancy check.
* **Breeding plans.** For cows in heat (or on timed AI), predicts conception
  probability; chooses sexed, conventional or beef semen from the cow's
  genomic rank and fertility; selects a sire under an inbreeding limit
  (pedigree kinship), calving-ease rules for heifers and tank inventory; and
  reports the expected calf value net of the straw cost. COMMIT records the
  insemination and decrements the tank.

Endpoints
---------
GET  /api/v1/herd/alerts             Heat, health and repro alerts with herd THI summary.
POST /api/v1/breeding/inseminations  Plan (or commit) inseminations with sire selection.
GET  /health                         Liveness and readiness.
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
DEV_API_KEY = "dev-herd-key-change-me"
CENT = Decimal("0.01")


class ServiceSettings(BaseSettings):
    """Common runtime settings. Every field can be overridden with ``HERD_<FIELD_NAME>``."""

    model_config = SettingsConfigDict(env_prefix="HERD_", env_file=".env", extra="ignore")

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
        logging.getLogger("security").warning("Default development API key is active -- set HERD_API_KEYS.")


class Settings(ServiceSettings):
    app_name: str = "Livestock Health & Heat Detection"
    dataset_path: Path = BASE_DIR / "dairy_herd_sensors.json"
    heat_ratio_threshold: float = Field(default=1.8, gt=1)
    heat_z_threshold: float = Field(default=2.5, gt=0)
    heat_min_blocks: int = Field(default=2, ge=1, le=6)
    ai_window_start_h: float = Field(default=8, ge=0)
    ai_window_end_h: float = Field(default=18, gt=0)
    mastitis_conductivity_rise: float = Field(default=0.15, gt=0)
    ketosis_rumination_drop: float = Field(default=0.25, gt=0, lt=1)
    fever_c: float = Field(default=39.5, gt=37)
    thi_heat_stress: float = Field(default=72, gt=50)
    max_inbreeding: float = Field(default=0.0625, gt=0, lt=0.5)


settings = Settings()
logger = configure_logging("herd")
BLOCKS_PER_DAY = 12


# =========================================================================== #
# Models                                                                      #
# =========================================================================== #
class ClimateHour(StrictModel):
    timestamp: datetime
    temp_c: float = Field(ge=-40, le=55)
    rh_pct: float = Field(ge=0, le=100)


class Farm(StrictModel):
    farm_id: str
    name: str
    timezone: str
    voluntary_waiting_period_days: int = Field(ge=20, le=120)
    pens: list[str]
    milk_price_per_kg: Decimal = Field(ge=0)
    heifer_calf_value: Decimal = Field(ge=0)
    bull_calf_value: Decimal = Field(ge=0)
    beef_cross_calf_value: Decimal = Field(ge=0)
    replacement_heifers_needed_12m: int = Field(ge=0)
    climate_hourly: list[ClimateHour]

    @field_validator("timezone")
    @classmethod
    def _tz(cls, value: str) -> str:
        ZoneInfo(value)
        return value


class Sire(StrictModel):
    sire_id: str
    naab_code: str
    name: str
    breed: Literal["HOLSTEIN", "JERSEY", "ANGUS"]
    beef: bool
    net_merit_usd: int
    daughter_pregnancy_rate: float
    sire_calving_ease_pct: float = Field(ge=0, le=20)
    sexed_available: bool
    straw_cost_conventional: Decimal = Field(ge=0)
    straw_cost_sexed: Decimal = Field(ge=0)
    straws_conventional: int = Field(ge=0)
    straws_sexed: int = Field(ge=0)
    sire_of_sire_id: str | None = None


class AIRecord(StrictModel):
    date: date
    sire_id: str
    semen_type: Literal["CONVENTIONAL", "SEXED", "BEEF"]
    technician: str


class Cow(StrictModel):
    cow_id: str = Field(pattern=r"^COW-\d{4,6}$")
    animal_id: str = Field(pattern=r"^\d{15}$", description="ISO 11784 15-digit animal ID")
    breed: Literal["HOLSTEIN", "JERSEY"]
    pen: str
    birth_date: date
    parity: int = Field(ge=0, le=15)
    last_calving_date: date | None
    sire_id: str | None
    maternal_grandsire_id: str | None
    genomic_nm_percentile: int = Field(ge=1, le=99)
    repro_status: Literal["OPEN", "BRED", "PREGNANT", "DRY", "DO_NOT_BREED"]
    heat_history: list[date]
    ai_history: list[AIRecord]
    sensor_start_utc: datetime
    activity_2h: list[int] = Field(min_length=BLOCKS_PER_DAY * 5)
    rumination_min_daily: list[int] = Field(min_length=5)
    lying_hours_daily: list[float] = Field(min_length=5)
    milk_kg_daily: list[float] = Field(min_length=5)
    conductivity_ms_cm_daily: list[float | None] = Field(min_length=5)
    rumen_temp_max_c_daily: list[float] = Field(min_length=5)
    synthetic_condition: str | None = None
    synthetic_heat_onset_utc: datetime | None = None

    @model_validator(mode="after")
    def _lengths(self) -> "Cow":
        days = len(self.milk_kg_daily)
        if len(self.activity_2h) != days * BLOCKS_PER_DAY:
            raise ValueError("activity_2h must have 12 blocks per day of daily series")
        for name in ("rumination_min_daily", "lying_hours_daily", "conductivity_ms_cm_daily", "rumen_temp_max_c_daily"):
            if len(getattr(self, name)) != days:
                raise ValueError(f"{name} length must match milk_kg_daily")
        return self


class AlertType(str, Enum):
    HEAT = "HEAT"
    RETURN_HEAT = "RETURN_HEAT"
    HEAT_IN_PREGNANT_COW = "HEAT_IN_PREGNANT_COW"
    HEAT_BEFORE_VWP = "HEAT_BEFORE_VWP"
    MASTITIS = "MASTITIS"
    KETOSIS_RISK = "KETOSIS_RISK"
    METRITIS = "METRITIS"
    FEVER = "FEVER"
    RUMINATION_DROP = "RUMINATION_DROP"
    LAMENESS = "LAMENESS"
    HEAT_STRESS = "HEAT_STRESS"
    NOT_SEEN_IN_HEAT = "NOT_SEEN_IN_HEAT"
    PREG_CHECK_DUE = "PREG_CHECK_DUE"


HEAT_TYPES = {AlertType.HEAT, AlertType.RETURN_HEAT, AlertType.HEAT_IN_PREGNANT_COW, AlertType.HEAT_BEFORE_VWP}
REPRO_TYPES = {AlertType.NOT_SEEN_IN_HEAT, AlertType.PREG_CHECK_DUE}
Severity = Literal["LOW", "MEDIUM", "HIGH", "URGENT"]
SEVERITY_RANK = {"LOW": 0, "MEDIUM": 1, "HIGH": 2, "URGENT": 3}


class Alert(BaseModel):
    alert_id: str
    cow_id: str
    animal_id: str
    pen: str
    parity: int
    days_in_milk: int | None
    type: AlertType
    severity: Severity
    confidence: float
    detected_at: datetime
    message: str
    recommended_action: str
    evidence: dict[str, Any]
    ai_window_start_local: datetime | None = None
    ai_window_end_local: datetime | None = None
    ai_optimal_local: datetime | None = None


class AlertPage(BaseModel):
    as_of: datetime
    data: list[Alert]
    pagination: PageMeta
    summary: dict[str, Any]


class BreedingRequest(StrictModel):
    request_id: uuid.UUID
    cow_ids: list[str] | None = Field(default=None, max_length=500)
    all_in_heat: bool = False
    protocol: Literal["HEAT_DETECTED", "TIMED_AI"] = "HEAT_DETECTED"
    planned_time: datetime | None = None
    technician: str = Field(default="Tech-A", min_length=1, max_length=40)
    allow_before_vwp: bool = False
    beef_bottom_percentile: int = Field(default=25, ge=0, le=60)
    sexed_top_percentile: int = Field(default=40, ge=0, le=100)
    mode: Literal["PLAN", "COMMIT"] = "PLAN"

    @field_validator("planned_time")
    @classmethod
    def _aware(cls, value: datetime | None) -> datetime | None:
        return require_aware(value, "planned_time")

    @model_validator(mode="after")
    def _scope(self) -> "BreedingRequest":
        if not self.cow_ids and not self.all_in_heat:
            raise ValueError("provide cow_ids or set all_in_heat=true")
        return self


class SireChoice(BaseModel):
    sire_id: str
    name: str
    breed: str
    semen_type: Literal["CONVENTIONAL", "SEXED", "BEEF"]
    net_merit_usd: int
    daughter_pregnancy_rate: float
    sire_calving_ease_pct: float
    expected_inbreeding: float
    straw_cost: Decimal


class BreedingPlan(BaseModel):
    cow_id: str
    outcome: Literal["BREED_NOW", "BREED_AT", "NO_HEAT_DETECTED", "INELIGIBLE", "DEFER_HEALTH", "NO_SEMEN_AVAILABLE"]
    reason: str
    recommended_time_local: datetime | None
    hours_since_onset: float | None
    timing: str | None
    conception_probability: float | None
    semen_strategy: str | None
    sire: SireChoice | None
    alternatives: list[SireChoice]
    expected_calf_value: Decimal | None
    expected_net_value: Decimal | None
    excluded_sires: dict[str, int]
    ai_record_committed: bool


class BreedingResponse(BaseModel):
    request_id: uuid.UUID
    idempotent_replay: bool
    mode: str
    committed: bool
    as_of: datetime
    plans: list[BreedingPlan]
    totals: dict[str, Any]


# =========================================================================== #
# Analytics                                                                   #
# =========================================================================== #
def thi(temp_c: float, rh: float) -> float:
    """Temperature-humidity index (NRC 1971): (1.8T + 32) - (0.55 - 0.0055 RH)(1.8T - 26)."""
    return (1.8 * temp_c + 32) - (0.55 - 0.0055 * rh) * (1.8 * temp_c - 26)


def mean_sd(values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    m = statistics.fmean(values)
    return m, statistics.pstdev(values) if len(values) > 1 else 0.0


class Herd:
    def __init__(self, farm: Farm, sires: list[Sire], cows: list[Cow], sensor_end: datetime) -> None:
        self.farm = farm
        self.tz = ZoneInfo(farm.timezone)
        self.sires = {s.sire_id: s for s in sires}
        self.cows: dict[str, Cow] = {}
        self.sensor_end = sensor_end
        self.lock = threading.RLock()
        for c in cows:
            if c.cow_id in self.cows:
                raise ValueError(f"duplicate cow {c.cow_id}")
            self.cows[c.cow_id] = c
        self.daily_thi: dict[date, float] = {}
        by_day: dict[date, list[float]] = defaultdict(list)
        for h in farm.climate_hourly:
            by_day[h.timestamp.astimezone(self.tz).date()].append(thi(h.temp_c, h.rh_pct))
        self.daily_thi = {d: max(v) for d, v in by_day.items()}

    @property
    def as_of(self) -> datetime:
        return self.sensor_end

    def dim(self, c: Cow) -> int | None:
        if c.last_calving_date is None:
            return None
        return (self.sensor_end.date() - c.last_calving_date).days

    def thi_summary(self) -> dict[str, Any]:
        last24 = [h for h in self.farm.climate_hourly if h.timestamp > self.sensor_end - timedelta(hours=24)]
        values = [thi(h.temp_c, h.rh_pct) for h in last24]
        current = values[-1] if values else None
        return {"current_thi": None if current is None else round(current, 1),
                "max_thi_24h": round(max(values), 1) if values else None,
                "hours_thi_ge_68_24h": sum(1 for v in values if v >= 68),
                "hours_thi_ge_72_24h": sum(1 for v in values if v >= 72),
                "heat_stress_level": ("NONE" if not values or max(values) < 68 else "MILD" if max(values) < 72
                                      else "MODERATE" if max(values) < 80 else "SEVERE")}

    def detect_heat(self, c: Cow) -> dict[str, Any] | None:
        act = c.activity_2h
        days = len(act) // BLOCKS_PER_DAY
        base_days = max(3, days - 2)
        recent_start = len(act) - BLOCKS_PER_DAY
        best = None
        run: list[int] = []
        for b in range(recent_start, len(act)):
            pos = b % BLOCKS_PER_DAY
            ref = [act[d * BLOCKS_PER_DAY + pos] for d in range(base_days)]
            m, sd = mean_sd([float(x) for x in ref])
            ratio = act[b] / m if m > 0 else 0.0
            z = (act[b] - m) / sd if sd > 0 else 0.0
            if ratio >= settings.heat_ratio_threshold and z >= settings.heat_z_threshold:
                run.append(b)
                if len(run) >= settings.heat_min_blocks and best is None:
                    best = run[0]
            else:
                if best is None:
                    run = []
        if best is None:
            return None
        peak = 0.0
        for b in range(best, len(act)):
            pos = b % BLOCKS_PER_DAY
            m, _ = mean_sd([float(act[d * BLOCKS_PER_DAY + pos]) for d in range(base_days)])
            peak = max(peak, act[b] / m if m else 0.0)
        onset = c.sensor_start_utc + timedelta(hours=2 * best)
        return {"onset_utc": onset, "peak_ratio": round(peak, 2), "blocks_elevated": len(run)}

    def signals(self, c: Cow) -> dict[str, Any]:
        days = len(c.milk_kg_daily)
        base = slice(0, max(3, days - 3))
        rum_base, _ = mean_sd([float(x) for x in c.rumination_min_daily[base]])
        rum_recent = statistics.fmean(c.rumination_min_daily[-2:])
        milk_base, _ = mean_sd(c.milk_kg_daily[base])
        milk_recent = statistics.fmean(c.milk_kg_daily[-2:])
        ec_vals = [x for x in c.conductivity_ms_cm_daily[base] if x is not None]
        ec_base, _ = mean_sd(ec_vals)
        ec_last = c.conductivity_ms_cm_daily[-1]
        lying_base, _ = mean_sd(c.lying_hours_daily[: max(3, days - 4)])
        lying_recent = statistics.fmean(c.lying_hours_daily[-4:])
        steps = [sum(c.activity_2h[d * BLOCKS_PER_DAY:(d + 1) * BLOCKS_PER_DAY]) for d in range(days)]
        steps_base, _ = mean_sd([float(x) for x in steps[: max(3, days - 4)]])
        steps_recent = statistics.fmean(steps[-4:])
        return {
            "rumination_drop": (1 - rum_recent / rum_base) if rum_base else 0.0,
            "milk_drop": (1 - milk_recent / milk_base) if milk_base > 1 else 0.0,
            "conductivity_rise": (ec_last / ec_base - 1) if ec_last is not None and ec_base else 0.0,
            "temp_last2_max": max(c.rumen_temp_max_c_daily[-2:]),
            "temp_last3_mean": statistics.fmean(c.rumen_temp_max_c_daily[-3:]),
            "lying_increase_h": lying_recent - lying_base,
            "steps_ratio": steps_recent / steps_base if steps_base else 1.0,
            "milk_base_kg": milk_base,
        }

    def alerts(self, c: Cow) -> list[Alert]:
        out: list[Alert] = []
        dim = self.dim(c)
        now = self.sensor_end
        vwp = self.farm.voluntary_waiting_period_days
        sig = self.signals(c)

        def add(t: AlertType, sev: Severity, conf: float, msg: str, action: str, evidence: dict[str, Any],
                **extra: Any) -> None:
            out.append(Alert(alert_id=f"ALR-{c.cow_id[4:]}-{t.value}", cow_id=c.cow_id, animal_id=c.animal_id, pen=c.pen,
                             parity=c.parity, days_in_milk=dim, type=t, severity=sev, confidence=round(max(0.0, min(1.0, conf)), 3),
                             detected_at=now, message=msg, recommended_action=action,
                             evidence={k: (round(v, 3) if isinstance(v, float) else v) for k, v in evidence.items()}, **extra))

        heat = self.detect_heat(c)
        if heat:
            onset = heat["onset_utc"]
            conf = min(1.0, 0.35 + (heat["peak_ratio"] - 1.8) / 2.0 + (0.1 if 0.05 <= sig["rumination_drop"] <= 0.25 else 0))
            last_ai = max((a.date for a in c.ai_history), default=None)
            days_since_ai = (now.date() - last_ai).days if last_ai else None
            ev = {"onset_utc": onset.isoformat(), "peak_activity_ratio": heat["peak_ratio"],
                  "hours_since_onset": round((now - onset).total_seconds() / 3600, 1),
                  "rumination_drop": sig["rumination_drop"], "days_since_last_ai": days_since_ai}
            window = dict(ai_window_start_local=(onset + timedelta(hours=settings.ai_window_start_h)).astimezone(self.tz),
                          ai_window_end_local=(onset + timedelta(hours=settings.ai_window_end_h)).astimezone(self.tz),
                          ai_optimal_local=(onset + timedelta(hours=12)).astimezone(self.tz))
            if c.repro_status == "BRED" and days_since_ai is not None and days_since_ai <= 3:
                pass  # already inseminated on this heat
            elif c.repro_status in ("PREGNANT", "DRY"):
                add(AlertType.HEAT_IN_PREGNANT_COW, "MEDIUM", conf * 0.8, "Heat signs in a cow recorded pregnant.",
                    "Do not inseminate on activity alone; schedule a pregnancy recheck (possible embryonic loss).", ev)
            elif c.repro_status == "BRED" and days_since_ai is not None and 17 <= days_since_ai <= 25:
                add(AlertType.RETURN_HEAT, "HIGH", conf, f"Return to heat {days_since_ai} days after AI: not pregnant.",
                    "Confirm standing heat and re-inseminate in the AI window.", ev, **window)
            elif dim is not None and dim < vwp:
                add(AlertType.HEAT_BEFORE_VWP, "LOW", conf, f"Heat at {dim} DIM, before the {vwp}-day waiting period.",
                    "Record the heat (a good sign of cyclicity); do not inseminate yet.", ev)
            elif c.repro_status == "DO_NOT_BREED":
                pass
            else:
                add(AlertType.HEAT, "HIGH", conf, f"Estrus onset {round((now - onset).total_seconds() / 3600, 1)} h ago "
                    f"(peak activity {heat['peak_ratio']}x baseline).", "Inseminate in the AI window.", ev, **window)
        # Health.
        fever = sig["temp_last2_max"] >= settings.fever_c
        if sig["conductivity_rise"] >= settings.mastitis_conductivity_rise and sig["milk_base_kg"] > 1:
            conf = min(1.0, 0.4 + sig["conductivity_rise"] + max(0.0, sig["milk_drop"]))
            add(AlertType.MASTITIS, "URGENT" if fever else "HIGH", conf,
                f"Milk conductivity +{sig['conductivity_rise']:.0%} with milk {-sig['milk_drop']:+.0%}"
                f"{' and fever' if fever else ''}.",
                "Strip and check foremilk, run a California Mastitis Test, culture before treatment; divert milk if treated.",
                {"conductivity_rise": sig["conductivity_rise"], "milk_drop": sig["milk_drop"],
                 "temp_max_c": sig["temp_last2_max"]})
        if dim is not None and dim <= 14 and fever:
            add(AlertType.METRITIS, "URGENT" if sig["temp_last2_max"] >= 40.0 else "HIGH",
                min(1.0, 0.5 + (sig["temp_last2_max"] - settings.fever_c) + max(0.0, sig["rumination_drop"])),
                f"Fresh cow ({dim} DIM) with fever {sig['temp_last2_max']:.1f} C.",
                "Veterinary exam for metritis or retained placenta; check uterine discharge.",
                {"temp_max_c": sig["temp_last2_max"], "rumination_drop": sig["rumination_drop"]})
        elif (dim is not None and 3 <= dim <= 30 and sig["rumination_drop"] >= settings.ketosis_rumination_drop
              and sig["milk_drop"] >= 0.08 and not fever):
            add(AlertType.KETOSIS_RISK, "HIGH", min(1.0, 0.3 + sig["rumination_drop"] + sig["milk_drop"]),
                f"Fresh cow ({dim} DIM): rumination {-sig['rumination_drop']:+.0%}, milk {-sig['milk_drop']:+.0%}.",
                "Test blood BHB (1.2 mmol/L or more is subclinical ketosis); oral propylene glycol per vet protocol.",
                {"rumination_drop": sig["rumination_drop"], "milk_drop": sig["milk_drop"]})
        elif fever and not any(a.type == AlertType.MASTITIS for a in out) and sig["temp_last2_max"] >= settings.fever_c + 0.2 \
                and sig["temp_last3_mean"] < settings.fever_c:
            add(AlertType.FEVER, "HIGH", 0.6, f"Rumen temperature {sig['temp_last2_max']:.1f} C.",
                "Clinical exam (rectal temperature, lungs, udder, feet).", {"temp_max_c": sig["temp_last2_max"]})
        elif sig["rumination_drop"] >= 0.3 and not heat:
            add(AlertType.RUMINATION_DROP, "MEDIUM", min(1.0, sig["rumination_drop"] * 1.5),
                f"Rumination down {sig['rumination_drop']:.0%} over 2 days.",
                "Check feed intake, manure, displaced abomasum.", {"rumination_drop": sig["rumination_drop"]})
        if sig["steps_ratio"] <= 0.75 and sig["lying_increase_h"] >= 1.5:
            add(AlertType.LAMENESS, "MEDIUM", min(1.0, 0.3 + (0.75 - sig["steps_ratio"]) * 2 + sig["lying_increase_h"] / 10),
                f"Activity {sig['steps_ratio'] - 1:+.0%} and lying +{sig['lying_increase_h']:.1f} h/day over 4 days.",
                "Locomotion score; hoof trimmer exam (sole ulcer, digital dermatitis, white line).",
                {"steps_ratio": sig["steps_ratio"], "lying_increase_h": sig["lying_increase_h"]})
        recent_days = sorted(self.daily_thi)[-3:]
        herd_hot = recent_days and max(self.daily_thi[d] for d in recent_days) >= settings.thi_heat_stress
        if (herd_hot and sig["temp_last3_mean"] >= 39.4 and min(c.rumen_temp_max_c_daily[-3:]) >= 39.3
                and not any(a.type in (AlertType.METRITIS, AlertType.MASTITIS) for a in out)):
            add(AlertType.HEAT_STRESS, "MEDIUM", min(1.0, 0.4 + (sig["temp_last3_mean"] - 39.4) * 1.5),
                f"Sustained rumen temperature {sig['temp_last3_mean']:.1f} C while barn THI reached "
                f"{max(self.daily_thi[d] for d in recent_days):.0f}.",
                "Move to the cooled pen, check soakers/fans and water access; expect lower conception for 2-3 weeks.",
                {"temp_mean_3d_c": sig["temp_last3_mean"], "max_thi_3d": max(self.daily_thi[d] for d in recent_days)})
        # Reproduction management.
        if not heat and c.repro_status == "OPEN" and dim is not None and dim > vwp + 30:
            last_heat = max(c.heat_history, default=None)
            if last_heat is None or (now.date() - last_heat).days > 30:
                add(AlertType.NOT_SEEN_IN_HEAT, "MEDIUM", 0.7,
                    f"Open at {dim} DIM with no heat in {'the lactation' if last_heat is None else str((now.date() - last_heat).days) + ' days'}.",
                    "Veterinary repro exam (anestrus, cystic ovary) or enrol in an Ovsynch timed-AI protocol.",
                    {"last_heat": last_heat.isoformat() if last_heat else None})
        if not heat and c.repro_status == "BRED" and c.ai_history:
            days_since = (now.date() - max(a.date for a in c.ai_history)).days
            if 28 <= days_since <= 45:
                add(AlertType.PREG_CHECK_DUE, "LOW", 0.9, f"Bred {days_since} days ago with no return heat.",
                    "Ultrasound or blood/milk PAG pregnancy test.", {"days_since_ai": days_since})
        return out


# =========================================================================== #
# App wiring                                                                  #
# =========================================================================== #
class AppState:
    herd: Herd
    idempotency: IdempotencyCache
    started_at: datetime


state = AppState()


@asynccontextmanager
async def lifespan(_: FastAPI):
    raw = load_dataset(settings.dataset_path)
    try:
        farm = Farm.model_validate(raw["farm"])
    except (KeyError, ValidationError) as exc:
        raise RuntimeError(f"Invalid farm section in {settings.dataset_path}: {exc}") from exc
    cows = parse_rows(Cow, raw, "cows")
    meta = raw.get("metadata", {})
    end = datetime.fromisoformat(meta["sensor_end_utc"].replace("Z", "+00:00")) if meta.get("sensor_end_utc") else \
        max(c.sensor_start_utc for c in cows) + timedelta(days=len(cows[0].milk_kg_daily))
    state.herd = Herd(farm, parse_rows(Sire, raw, "sires"), cows, end)
    state.idempotency = IdempotencyCache()
    state.started_at = utcnow()
    logger.info("Loaded %d cows and %d sires; sensors through %s", len(state.herd.cows), len(state.herd.sires), end)
    yield


app = FastAPI(title=settings.app_name, version=settings.app_version, lifespan=lifespan,
              responses={401: {"model": ErrorEnvelope}, 422: {"model": ErrorEnvelope}, 429: {"model": ErrorEnvelope}})
install_infra(app)


@app.get("/health", tags=["ops"])
def health() -> dict[str, Any]:
    h = state.herd
    return {"status": "ok", "version": settings.app_version, "cows": len(h.cows), "sires": len(h.sires),
            "sensor_data_through": h.sensor_end.isoformat(),
            "data_age_hours": round((utcnow() - h.sensor_end).total_seconds() / 3600, 1),
            "uptime_seconds": int((utcnow() - state.started_at).total_seconds())}


@app.get("/api/v1/herd/alerts", response_model=AlertPage, tags=["herd"])
def herd_alerts(
    _: Annotated[str, Depends(require_api_key)],
    type: Annotated[list[AlertType] | None, Query(description="Alert types (repeatable)")] = None,
    category: Annotated[Literal["HEAT", "HEALTH", "REPRO"] | None, Query()] = None,
    pen: Annotated[str | None, Query(max_length=30)] = None,
    min_severity: Annotated[Literal["LOW", "MEDIUM", "HIGH", "URGENT"], Query()] = "LOW",
    min_confidence: Annotated[float, Query(ge=0, le=1)] = 0.0,
    cow_id: Annotated[str | None, Query(max_length=12)] = None,
    sort_by: Annotated[Literal["severity", "confidence", "cow_id", "ai_window"], Query()] = "severity",
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=200)] = 50,
) -> AlertPage:
    h = state.herd
    types = set(type) if type else None
    floor = SEVERITY_RANK[min_severity]
    rows: list[Alert] = []
    with h.lock:
        cows = list(h.cows.values())
    for c in cows:
        if pen and c.pen != pen:
            continue
        if cow_id and c.cow_id != cow_id:
            continue
        for a in h.alerts(c):
            if types and a.type not in types:
                continue
            cat = "HEAT" if a.type in HEAT_TYPES else ("REPRO" if a.type in REPRO_TYPES else "HEALTH")
            if category and cat != category:
                continue
            if SEVERITY_RANK[a.severity] < floor or a.confidence < min_confidence:
                continue
            rows.append(a)
    far = datetime.max.replace(tzinfo=timezone.utc)
    keys = {"severity": lambda a: (-SEVERITY_RANK[a.severity], -a.confidence),
            "confidence": lambda a: -a.confidence, "cow_id": lambda a: (a.cow_id, a.type.value),
            "ai_window": lambda a: (a.ai_window_end_local or far, -a.confidence)}
    rows.sort(key=keys[sort_by])
    window, meta = paginate(rows, page, page_size)
    by_type: dict[str, int] = defaultdict(int)
    for a in rows:
        by_type[a.type.value] += 1
    return AlertPage(as_of=h.sensor_end, data=window, pagination=meta, summary={
        "alerts": len(rows), "cows_with_alerts": len({a.cow_id for a in rows}), "by_type": dict(by_type),
        "by_severity": {s: sum(1 for a in rows if a.severity == s) for s in SEVERITY_RANK},
        "herd_climate": h.thi_summary(),
    })


def expected_inbreeding(sire: Sire, cow: Cow) -> float:
    """Pedigree approximation of the calf's inbreeding coefficient F (kinship of sire and dam)."""
    if sire.sire_id == cow.sire_id:
        return 0.25                       # sire x daughter
    if sire.sire_id == cow.maternal_grandsire_id or (sire.sire_of_sire_id and sire.sire_of_sire_id == cow.sire_id):
        return 0.125                      # sire is the dam's grandsire, or the dam's paternal half-brother
    if sire.sire_of_sire_id and sire.sire_of_sire_id == cow.maternal_grandsire_id:
        return 0.0625                     # sire is the dam's half-uncle
    return 0.03                           # background breed-level inbreeding


@app.post("/api/v1/breeding/inseminations", response_model=BreedingResponse, tags=["breeding"])
def plan_inseminations(req: BreedingRequest, actor: Annotated[str, Depends(require_api_key)]) -> BreedingResponse:
    cached = state.idempotency.get(str(req.request_id))
    if cached is not None:
        return cached.model_copy(update={"idempotent_replay": True})
    h = state.herd
    commit = req.mode == "COMMIT"
    planned = req.planned_time or h.sensor_end
    if planned < h.sensor_end - timedelta(hours=24) or planned > h.sensor_end + timedelta(hours=48):
        raise api_error(422, "PLANNED_TIME_OUT_OF_RANGE", "planned_time must be within 24 h before and 48 h after the "
                        "latest sensor data.", {"sensor_data_through": h.sensor_end.isoformat()})
    farm = h.farm
    thi_24 = h.thi_summary()["max_thi_24h"] or 0
    with h.lock:
        if req.cow_ids:
            unknown = [x for x in req.cow_ids if x not in h.cows]
            if unknown:
                raise api_error(404, "COW_NOT_FOUND", "Unknown cow ids.", {"unknown": unknown[:20]})
            targets = [h.cows[x] for x in dict.fromkeys(req.cow_ids)]
        else:
            targets = [c for c in h.cows.values() if any(a.type in (AlertType.HEAT, AlertType.RETURN_HEAT)
                                                         for a in h.alerts(c))]
        straws_conv = {s.sire_id: s.straws_conventional for s in h.sires.values()}
        straws_sexed = {s.sire_id: s.straws_sexed for s in h.sires.values()}
        plans: list[BreedingPlan] = []
        committed_cows: list[tuple[Cow, SireChoice, datetime]] = []
        for c in targets:
            dim = h.dim(c)
            alerts = h.alerts(c)
            heat_alert = next((a for a in alerts if a.type in (AlertType.HEAT, AlertType.RETURN_HEAT)), None)
            empty = dict(cow_id=c.cow_id, recommended_time_local=None, hours_since_onset=None, timing=None,
                         conception_probability=None, semen_strategy=None, sire=None, alternatives=[],
                         expected_calf_value=None, expected_net_value=None, excluded_sires={}, ai_record_committed=False)
            if c.repro_status in ("PREGNANT", "DRY", "DO_NOT_BREED"):
                plans.append(BreedingPlan(**empty, outcome="INELIGIBLE", reason=f"Reproductive status is {c.repro_status}."))
                continue
            last_ai = max((a.date for a in c.ai_history), default=None)
            if last_ai is not None and (planned.astimezone(h.tz).date() - last_ai).days <= 3:
                plans.append(BreedingPlan(**empty, outcome="INELIGIBLE",
                                          reason=f"Already inseminated on {last_ai} (same heat)."))
                continue
            age_months = (h.sensor_end.date() - c.birth_date).days / 30.44
            if c.parity == 0 and age_months < 13:
                plans.append(BreedingPlan(**empty, outcome="INELIGIBLE", reason=f"Heifer is {age_months:.1f} months old "
                                          "(breed at 13 months or more and about 55 % of mature weight)."))
                continue
            if dim is not None and dim < farm.voluntary_waiting_period_days and not req.allow_before_vwp:
                plans.append(BreedingPlan(**empty, outcome="INELIGIBLE",
                                          reason=f"{dim} DIM is inside the {farm.voluntary_waiting_period_days}-day VWP."))
                continue
            sick = [a for a in alerts if a.type in (AlertType.METRITIS, AlertType.FEVER, AlertType.MASTITIS,
                                                    AlertType.KETOSIS_RISK) and a.severity in ("HIGH", "URGENT")]
            if sick:
                plans.append(BreedingPlan(**empty, outcome="DEFER_HEALTH",
                                          reason=f"Active {sick[0].type.value} alert; treat first (and observe any "
                                                 "milk/meat withdrawal)."))
                continue
            # Timing.
            if req.protocol == "HEAT_DETECTED":
                if heat_alert is None:
                    plans.append(BreedingPlan(**empty, outcome="NO_HEAT_DETECTED",
                                              reason="No activity-based heat in the last 24 h; use TIMED_AI or observe."))
                    continue
                onset = datetime.fromisoformat(heat_alert.evidence["onset_utc"])
                hrs = (planned - onset).total_seconds() / 3600
                if hrs < settings.ai_window_start_h:
                    when = onset + timedelta(hours=12)
                    outcome, timing, timing_f = "BREED_AT", "EARLY_WAIT", 1.0
                    hrs_at = 12.0
                elif hrs <= settings.ai_window_end_h:
                    when, outcome, timing, timing_f, hrs_at = planned, "BREED_NOW", "OPTIMAL", 1.0, hrs
                elif hrs <= 24:
                    when, outcome, timing, timing_f, hrs_at = planned, "BREED_NOW", "LATE", 0.75, hrs
                else:
                    when, outcome, timing, timing_f, hrs_at = planned, "BREED_NOW", "VERY_LATE", 0.4, hrs
                peak = heat_alert.evidence.get("peak_activity_ratio", 2.5)
                strength_f = 1.08 if peak >= 3.0 else (0.92 if peak < 2.2 else 1.0)
            else:
                when, outcome, timing, timing_f, hrs_at, strength_f = planned, "BREED_NOW", "TIMED_AI", 0.85, None, 1.0
            base = 0.58 if c.parity == 0 else (0.42 if c.parity == 1 else 0.35)
            dim_f = 0.9 if dim is not None and dim < 70 else 1.0
            stress_f = 0.85 if thi_24 >= settings.thi_heat_stress else 1.0
            repeat_f = 0.85 if dim is not None and sum(1 for a in c.ai_history if c.last_calving_date and a.date >= c.last_calving_date) >= 3 else 1.0
            p_conv = max(0.02, min(0.75, base * timing_f * strength_f * dim_f * stress_f * repeat_f))
            # Semen strategy.
            if c.parity >= 1 and c.genomic_nm_percentile <= req.beef_bottom_percentile:
                strategy = "BEEF"
            elif (c.parity == 0 or c.genomic_nm_percentile >= 100 - req.sexed_top_percentile) and p_conv >= 0.35:
                strategy = "SEXED"
            else:
                strategy = "CONVENTIONAL"
            excluded: dict[str, int] = defaultdict(int)

            def candidates(kind: str) -> list[SireChoice]:
                out = []
                for s in h.sires.values():
                    if kind == "BEEF":
                        if not s.beef:
                            excluded["breed"] += 1
                            continue
                    else:
                        if s.beef or s.breed != c.breed:
                            excluded["breed"] += 1
                            continue
                    if kind == "SEXED" and (not s.sexed_available or straws_sexed[s.sire_id] <= 0):
                        excluded["no_sexed_straws"] += 1
                        continue
                    if kind != "SEXED" and straws_conv[s.sire_id] <= 0:
                        excluded["no_straws"] += 1
                        continue
                    f = expected_inbreeding(s, c)
                    if f > settings.max_inbreeding:
                        excluded["inbreeding"] += 1
                        continue
                    if c.parity == 0 and s.sire_calving_ease_pct > 2.5:
                        excluded["calving_ease_for_heifer"] += 1
                        continue
                    out.append(SireChoice(sire_id=s.sire_id, name=s.name, breed=s.breed, semen_type=kind,  # type: ignore[arg-type]
                                          net_merit_usd=s.net_merit_usd, daughter_pregnancy_rate=s.daughter_pregnancy_rate,
                                          sire_calving_ease_pct=s.sire_calving_ease_pct, expected_inbreeding=f,
                                          straw_cost=s.straw_cost_sexed if kind == "SEXED" else s.straw_cost_conventional))
                if kind == "BEEF":
                    out.sort(key=lambda x: (x.sire_calving_ease_pct, x.straw_cost))
                else:
                    out.sort(key=lambda x: -(x.net_merit_usd + 25 * x.daughter_pregnancy_rate - 1000 * x.expected_inbreeding))
                return out

            ranked = candidates(strategy)
            if not ranked and strategy == "SEXED":
                strategy = "CONVENTIONAL"
                ranked = candidates(strategy)
            if not ranked and strategy == "BEEF":
                strategy = "CONVENTIONAL"
                ranked = candidates(strategy)
            if not ranked:
                plans.append(BreedingPlan(**{**empty, "excluded_sires": dict(excluded)}, outcome="NO_SEMEN_AVAILABLE",
                                          reason="No sire passes breed, inventory, inbreeding and calving-ease filters."))
                continue
            sire = ranked[0]
            p = p_conv * (0.85 if strategy == "SEXED" else 1.0)
            if strategy == "SEXED":
                calf = farm.heifer_calf_value * Decimal("0.9") + farm.bull_calf_value * Decimal("0.1")
            elif strategy == "BEEF":
                calf = farm.beef_cross_calf_value
            else:
                calf = (farm.heifer_calf_value + farm.bull_calf_value) / 2
            ev_calf = money(calf * Decimal(str(round(p, 4))))
            if strategy == "SEXED":
                straws_sexed[sire.sire_id] -= 1
            else:
                straws_conv[sire.sire_id] -= 1
            plan = BreedingPlan(
                cow_id=c.cow_id, outcome=outcome,  # type: ignore[arg-type]
                reason=("Inseminate now." if outcome == "BREED_NOW" else
                        f"Too early ({(planned - onset).total_seconds() / 3600:.1f} h after onset); inseminate at the optimum."),
                recommended_time_local=when.astimezone(h.tz), hours_since_onset=None if hrs_at is None else round(hrs_at, 1),
                timing=timing, conception_probability=round(p, 3), semen_strategy=strategy, sire=sire,
                alternatives=ranked[1:4], expected_calf_value=ev_calf, expected_net_value=money(ev_calf - sire.straw_cost),
                excluded_sires=dict(excluded), ai_record_committed=commit)
            plans.append(plan)
            committed_cows.append((c, sire, when))
        if commit:
            for c, sire, when in committed_cows:
                s = h.sires[sire.sire_id]
                if sire.semen_type == "SEXED":
                    h.sires[s.sire_id] = s.model_copy(update={"straws_sexed": max(0, s.straws_sexed - 1)})
                else:
                    h.sires[s.sire_id] = s.model_copy(update={"straws_conventional": max(0, s.straws_conventional - 1)})
                record = AIRecord(date=when.astimezone(h.tz).date(), sire_id=sire.sire_id, semen_type=sire.semen_type,
                                  technician=req.technician)
                heats = c.heat_history + ([when.astimezone(h.tz).date()] if req.protocol == "HEAT_DETECTED" else [])
                h.cows[c.cow_id] = c.model_copy(update={"repro_status": "BRED", "ai_history": c.ai_history + [record],
                                                        "heat_history": sorted(set(heats))})
    bred = [p for p in plans if p.outcome in ("BREED_NOW", "BREED_AT")]
    response = BreedingResponse(
        request_id=req.request_id, idempotent_replay=False, mode=req.mode, committed=commit, as_of=h.sensor_end,
        plans=plans, totals={
            "cows": len(plans),
            "by_outcome": {o: sum(1 for p in plans if p.outcome == o) for o in
                           ("BREED_NOW", "BREED_AT", "NO_HEAT_DETECTED", "INELIGIBLE", "DEFER_HEALTH", "NO_SEMEN_AVAILABLE")},
            "by_semen": {k: sum(1 for p in bred if p.semen_strategy == k) for k in ("SEXED", "CONVENTIONAL", "BEEF")},
            "expected_pregnancies": round(sum(p.conception_probability or 0 for p in bred), 2),
            "straw_cost": str(money(sum((p.sire.straw_cost for p in bred if p.sire), Decimal("0")))),
            "expected_net_value": str(money(sum((p.expected_net_value or Decimal("0") for p in bred), Decimal("0")))),
            "herd_max_thi_24h": thi_24,
        })
    state.idempotency.put(str(req.request_id), response)
    logger.info("breeding %s mode=%s cows=%d bred=%d actor=%s", req.request_id, req.mode, len(plans), len(bred), actor)
    return response


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000)
