"""
app.py -- Smart Waste Bin Fill Prediction & Routing
===================================================

FastAPI + Pydantic v2 service that replaces fixed weekly collection rounds
with demand-driven routes for sensor-equipped bins.

* **Sensor quality control.** Stale feeds, stuck sensors (flat for 24 h
  while the bin normally fills), single-reading spikes (cardboard bridging or
  a lid echo), low battery and high internal temperature (organics odour or
  fire risk).
* **Fill forecasting.** Collections are detected as drops in the readings.
  Fill increments between collections, excluding readings while the bin was
  full, give a day-of-week fill rate (shrunk toward the bin's mean) and an
  intraday 2-hour profile. The forecast projects the time to 90 % and 100 %,
  and gives the probability of overflow by any time from the day-to-day
  variance.
* **Collection selection.** Must-collect bins: predicted fill at the end of
  the shift above a threshold, overflow likely before the next service day,
  high-priority sites, unreliable sensors on bins not emptied for 5 days, or
  hot organics. May-collect bins are added only when the detour is small.
* **Routing.** Per stream and depot: Clarke-Wright savings builds trips under
  the truck's loose-volume (compacted body x compaction ratio) and payload
  limits, 2-opt improves each trip, and trips go onto trucks with
  first-fit-decreasing within shift hours. Each trip ends with a visit to
  the right disposal facility (landfill, MRF or compost). ETAs are checked
  against access windows, and cost, fuel, CO2 and tipping fees are reported
  against the legacy fixed-schedule round.

Endpoints
---------
GET  /api/v1/bins/fill-forecast   Fill level, overflow risk and sensor health per bin.
POST /api/v1/routes/optimize      Build (or commit) collection routes for a service day.
GET  /health                      Liveness and readiness.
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
DEV_API_KEY = "dev-waste-key-change-me"
CENT = Decimal("0.01")


class ServiceSettings(BaseSettings):
    """Common runtime settings. Every field can be overridden with ``WASTE_<FIELD_NAME>``."""

    model_config = SettingsConfigDict(env_prefix="WASTE_", env_file=".env", extra="ignore")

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
        logging.getLogger("security").warning("Default development API key is active -- set WASTE_API_KEYS.")


class Settings(ServiceSettings):
    app_name: str = "Smart Waste Bin Fill Prediction & Routing"
    dataset_path: Path = BASE_DIR / "smart_bins.json"
    stale_hours: float = Field(default=8, gt=0)
    spike_jump_pct: float = Field(default=35, gt=0)
    collection_drop_pct: float = Field(default=10, gt=0)
    max_trip_hours: float = Field(default=3.5, gt=0.5)
    shift_end_reference_hour: int = Field(default=14, ge=0, le=23)
    co2_kg_per_l_diesel: float = Field(default=2.68, gt=0)
    co2_kg_per_l_cng_equivalent: float = Field(default=2.25, gt=0)


settings = Settings()
logger = configure_logging("waste")
STEP_H = 2


# =========================================================================== #
# Models                                                                      #
# =========================================================================== #
class Depot(StrictModel):
    depot_id: str
    name: str
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)


class Facility(StrictModel):
    facility_id: str
    kind: Literal["LANDFILL", "MRF", "COMPOST", "TRANSFER_STATION"]
    accepts: list[str]
    lat: float
    lon: float
    tipping_fee_per_tonne: Decimal = Field(ge=0)
    unload_minutes: float = Field(ge=0)


class City(StrictModel):
    city_id: str
    name: str
    center_lat: float
    center_lon: float
    timezone: str
    districts: list[str]
    road_circuity: float = Field(ge=1, le=3)
    avg_speed_kmh: float = Field(gt=0, le=120)
    depots: list[Depot] = Field(min_length=1)
    facilities: list[Facility] = Field(min_length=1)

    @field_validator("timezone")
    @classmethod
    def _tz(cls, value: str) -> str:
        ZoneInfo(value)
        return value


class Vehicle(StrictModel):
    vehicle_id: str
    stream: Literal["GENERAL", "RECYCLING", "ORGANICS", "GLASS"]
    depot_id: str
    body: str
    capacity_m3: float = Field(gt=0)
    compaction_ratio: float = Field(ge=1, le=8)
    payload_kg: float = Field(gt=0)
    shift_start_local: str = Field(pattern=r"^\d{2}:\d{2}$")
    shift_hours: float = Field(gt=0, le=14)
    cost_per_km: Decimal = Field(ge=0)
    cost_per_hour: Decimal = Field(ge=0)
    fuel_l_per_km: float = Field(ge=0)
    fuel: Literal["DIESEL", "CNG", "ELECTRIC"]


class Reading(StrictModel):
    ts: datetime
    fill_pct: float = Field(ge=0, le=100)


class SensorMeta(StrictModel):
    sensor_id: str
    battery_v: float = Field(ge=0, le=5)
    temp_max_24h_c: float = Field(ge=-40, le=120)


class AccessWindow(StrictModel):
    not_before_local: str = Field(pattern=r"^\d{2}:\d{2}$")
    not_after_local: str = Field(pattern=r"^\d{2}:\d{2}$")
    reason: str = ""


class Bin(StrictModel):
    bin_id: str = Field(pattern=r"^BIN-\d{4}$")
    stream: Literal["GENERAL", "RECYCLING", "ORGANICS", "GLASS"]
    capacity_l: int = Field(gt=0, le=10000)
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    district: str
    district_type: str
    priority: Literal["NORMAL", "HIGH"]
    access_window: AccessWindow | None
    service_minutes: float = Field(gt=0, le=60)
    density_kg_m3: float = Field(gt=0, le=1500)
    static_collection_weekdays: list[int]
    sensor: SensorMeta
    last_collection_utc: datetime | None
    readings: list[Reading] = Field(min_length=12)
    synthetic_sensor_fault: str | None = None
    synthetic_true_daily_rate_pct: float | None = None


class FillModel(BaseModel):
    current_fill_pct: float
    as_of: datetime
    daily_rate_pct: float
    dow_rate: list[float]
    block_share: list[float]
    sd_daily_pct: float
    flags: list[str]
    reliable: bool
    last_collection: datetime | None


class BinForecast(BaseModel):
    bin_id: str
    stream: str
    district: str
    priority: str
    capacity_l: int
    current_fill_pct: float
    fill_rate_pct_per_day: float
    hours_to_90: float | None
    hours_to_100: float | None
    overflow_probability_24h: float
    overflow_probability_48h: float
    status: Literal["OVERFLOWING", "CRITICAL", "HIGH", "MEDIUM", "LOW"]
    sensor_flags: list[str]
    sensor_reliable: bool
    days_since_collection: float | None
    next_scheduled_collection: datetime | None
    on_static_schedule_tomorrow: bool


class ForecastPage(BaseModel):
    as_of: datetime
    data: list[BinForecast]
    pagination: PageMeta
    summary: dict[str, Any]


class RouteRequest(StrictModel):
    request_id: uuid.UUID
    service_date: date | None = None
    streams: list[Literal["GENERAL", "RECYCLING", "ORGANICS", "GLASS"]] | None = None
    must_threshold_pct: float = Field(default=85, ge=30, le=100)
    may_threshold_pct: float = Field(default=60, ge=0, le=100)
    overflow_probability: float = Field(default=0.3, gt=0, le=1)
    max_detour_km: float = Field(default=0.8, ge=0, le=10)
    include_static_baseline: bool = True
    mode: Literal["PLAN", "COMMIT"] = "PLAN"

    @model_validator(mode="after")
    def _thresholds(self) -> "RouteRequest":
        if self.may_threshold_pct > self.must_threshold_pct:
            raise ValueError("may_threshold_pct must not exceed must_threshold_pct")
        return self


class Stop(BaseModel):
    sequence: int
    kind: Literal["BIN", "DISPOSAL"]
    id: str
    eta_local: datetime
    predicted_fill_pct: float | None
    reason: str | None
    load_m3_compacted_after: float
    load_kg_after: float
    window_ok: bool


class Route(BaseModel):
    route_id: str | None
    vehicle_id: str
    stream: str
    depot_id: str
    start_local: datetime
    end_local: datetime
    stops: list[Stop]
    bins: int
    disposal_trips: int
    distance_km: float
    duration_hours: float
    tonnes: float
    cost: Decimal
    fuel_l: float
    co2_kg: float
    warnings: list[str]


class RouteResponse(BaseModel):
    request_id: uuid.UUID
    idempotent_replay: bool
    service_date: date
    mode: str
    committed: bool
    routes: list[Route]
    unserved_bins: list[dict[str, Any]]
    totals: dict[str, Any]
    static_baseline: dict[str, Any] | None


# =========================================================================== #
# Geometry                                                                    #
# =========================================================================== #
def haversine_km(a: tuple[float, float], b: tuple[float, float]) -> float:
    la1, lo1, la2, lo2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371.0088 * math.asin(math.sqrt(h))


# =========================================================================== #
# Fill model                                                                  #
# =========================================================================== #
class CityState:
    """Runtime city state: bins, models, fleet and committed schedules."""

    def __init__(self, city: City, vehicles: list[Vehicle], bins: list[Bin], data_through: datetime) -> None:
        self.city = city
        self.tz = ZoneInfo(city.timezone)
        self.vehicles = {v.vehicle_id: v for v in vehicles}
        self.depots = {d.depot_id: d for d in city.depots}
        self.bins: dict[str, Bin] = {}
        self.data_through = data_through
        self.lock = threading.RLock()
        self.committed: dict[tuple[date, str], list[str]] = {}
        self.scheduled: dict[str, datetime] = {}
        for v in vehicles:
            if v.depot_id not in self.depots:
                raise ValueError(f"{v.vehicle_id}: unknown depot {v.depot_id}")
        for b in bins:
            if b.bin_id in self.bins:
                raise ValueError(f"duplicate bin {b.bin_id}")
            self.bins[b.bin_id] = b
        self.models = {bid: self.fit(b) for bid, b in self.bins.items()}

    def km(self, a: tuple[float, float], b: tuple[float, float]) -> float:
        return haversine_km(a, b) * self.city.road_circuity

    def hours(self, km: float) -> float:
        return km / self.city.avg_speed_kmh

    def fit(self, b: Bin) -> FillModel:
        rs = sorted(b.readings, key=lambda r: r.ts)
        flags: list[str] = []
        vals = [r.fill_pct for r in rs]
        keep = [True] * len(rs)
        # Single-reading spikes: big jump up then back down (or the latest reading jumping far above trend).
        for i in range(1, len(rs)):
            jump = vals[i] - vals[i - 1]
            if jump >= settings.spike_jump_pct:
                nxt = vals[i + 1] - vals[i] if i + 1 < len(rs) else None
                if nxt is None or nxt <= -settings.spike_jump_pct * 0.6:
                    keep[i] = False
                    if i >= len(rs) - 12:
                        flags.append("SPIKE_REMOVED")
        rs = [r for r, k in zip(rs, keep) if k]
        vals = [r.fill_pct for r in rs]
        # Stuck: flat over the last 24 h.
        stuck_from = None
        tail = 24 // STEP_H
        if len(vals) > tail + 12:
            window = vals[-tail:]
            if max(window) - min(window) < 0.5:
                j = len(vals) - tail
                while j > 0 and abs(vals[j - 1] - vals[-1]) < 0.5:
                    j -= 1
                stuck_from = j
        increments: dict[tuple[int, int], float] = defaultdict(float)
        day_totals: dict[date, float] = defaultdict(float)
        steps_by_dow: dict[int, int] = defaultdict(int)
        last_collection = b.last_collection_utc
        usable_end = stuck_from if stuck_from is not None else len(rs)
        for i in range(1, usable_end):
            d = vals[i] - vals[i - 1]
            local = rs[i].ts.astimezone(self.tz)
            if d <= -settings.collection_drop_pct:
                last_collection = max(last_collection or rs[i].ts, rs[i].ts)
                continue
            if vals[i - 1] >= 97 or vals[i] >= 97:
                continue  # censored: the bin is (nearly) full, so the true increment is unknown
            inc = d  # signed, so sensor noise cancels instead of biasing the rate upward
            increments[(local.weekday(), local.hour // 2)] += inc
            day_totals[local.date()] += inc
            steps_by_dow[local.weekday()] += 1
        total_steps = sum(steps_by_dow.values())
        total_inc = sum(increments.values())
        overall = max(0.1, total_inc / (total_steps * STEP_H / 24)) if total_steps else 10.0
        dow_rate = []
        for d in range(7):
            n_days = steps_by_dow[d] * STEP_H / 24
            raw = sum(v for (dd, _), v in increments.items() if dd == d) / n_days if n_days else overall
            dow_rate.append(max(0.0, (n_days * raw + 1.0 * overall) / (n_days + 1.0)))
        block_tot = [max(0.0, sum(v for (_, bb), v in increments.items() if bb == k)) for k in range(12)]
        s = sum(block_tot)
        share = [0.8 * (x / s if s else 1 / 12) + 0.2 / 12 for x in block_tot]
        totals = [v for v in day_totals.values()]
        sd = statistics.pstdev(totals) if len(totals) > 3 else max(3.0, overall * 0.3)
        if stuck_from is not None and overall > 3:
            flags.append("SENSOR_STUCK")
        latest = rs[-1].ts
        age_h = (self.data_through - latest).total_seconds() / 3600
        if age_h > settings.stale_hours:
            flags.append("SENSOR_STALE")
        if b.sensor.battery_v < 3.2:
            flags.append("LOW_BATTERY")
        if (b.stream == "ORGANICS" and b.sensor.temp_max_24h_c > 45) or b.sensor.temp_max_24h_c > 60:
            flags.append("HIGH_TEMPERATURE")
        # Current fill: last trustworthy reading, rolled forward by the model when stuck or stale.
        if stuck_from is not None and overall > 3:
            base_i = max(0, stuck_from - 1)
            base_t, base_v = rs[base_i].ts, vals[base_i]
        else:
            base_t, base_v = latest, vals[-1]
        model = FillModel(current_fill_pct=base_v, as_of=base_t, daily_rate_pct=round(overall, 2),
                          dow_rate=[round(x, 3) for x in dow_rate], block_share=share, sd_daily_pct=round(sd, 2),
                          flags=flags, reliable=not ({"SENSOR_STUCK", "SENSOR_STALE"} & set(flags)),
                          last_collection=last_collection)
        if base_t < self.data_through:
            rolled = self.project(model, base_t, base_v, self.data_through, None)
            model = model.model_copy(update={"current_fill_pct": round(min(100.0, rolled), 1), "as_of": self.data_through})
        return model

    def project(self, m: FillModel, t0: datetime, f0: float, t1: datetime, reset_at: datetime | None) -> float:
        f = f0
        t = t0
        while t < t1:
            nxt = min(t1, t + timedelta(hours=STEP_H))
            if reset_at is not None and t <= reset_at < nxt:
                f = 0.0
            local = t.astimezone(self.tz)
            frac = (nxt - t).total_seconds() / (STEP_H * 3600)
            f += m.dow_rate[local.weekday()] * m.block_share[local.hour // 2] * frac
            t = nxt
        return f

    def fill_at(self, bin_id: str, t: datetime) -> float:
        m = self.models[bin_id]
        return self.project(m, m.as_of, m.current_fill_pct, t, self.scheduled.get(bin_id))

    def overflow_prob(self, bin_id: str, t: datetime) -> float:
        m = self.models[bin_id]
        mean = self.fill_at(bin_id, t)
        if mean >= 100:
            return 1.0
        days = max((t - m.as_of).total_seconds() / 86400, 1 / 24)
        sd = math.sqrt((m.sd_daily_pct ** 2) * days + 4.0)
        return 1 - statistics.NormalDist().cdf((100 - mean) / sd)

    def hours_to(self, bin_id: str, level: float, horizon_h: int = 168) -> float | None:
        m = self.models[bin_id]
        if m.current_fill_pct >= level:
            return 0.0
        f = m.current_fill_pct
        t = m.as_of
        reset = self.scheduled.get(bin_id)
        for k in range(horizon_h // STEP_H):
            nxt = t + timedelta(hours=STEP_H)
            if reset is not None and t <= reset < nxt:
                f = 0.0
            local = t.astimezone(self.tz)
            inc = m.dow_rate[local.weekday()] * m.block_share[local.hour // 2]
            if f + inc >= level:
                return round(k * STEP_H + STEP_H * (level - f) / inc, 1) if inc > 0 else None
            f += inc
            t = nxt
        return None

    def forecast(self, b: Bin) -> BinForecast:
        m = self.models[b.bin_id]
        h90, h100 = self.hours_to(b.bin_id, 90), self.hours_to(b.bin_id, 100)
        p24 = self.overflow_prob(b.bin_id, m.as_of + timedelta(hours=24))
        p48 = self.overflow_prob(b.bin_id, m.as_of + timedelta(hours=48))
        if m.current_fill_pct >= 98:
            status = "OVERFLOWING"
        elif h100 is not None and h100 <= 24:
            status = "CRITICAL"
        elif h90 is not None and h90 <= 24:
            status = "HIGH"
        elif h90 is not None and h90 <= 72:
            status = "MEDIUM"
        else:
            status = "LOW"
        tomorrow = (self.data_through.astimezone(self.tz) + timedelta(days=1)).weekday()
        return BinForecast(
            bin_id=b.bin_id, stream=b.stream, district=b.district, priority=b.priority, capacity_l=b.capacity_l,
            current_fill_pct=round(m.current_fill_pct, 1), fill_rate_pct_per_day=m.daily_rate_pct, hours_to_90=h90,
            hours_to_100=h100, overflow_probability_24h=round(p24, 3), overflow_probability_48h=round(p48, 3),
            status=status, sensor_flags=m.flags, sensor_reliable=m.reliable,
            days_since_collection=round((self.data_through - m.last_collection).total_seconds() / 86400, 1)
            if m.last_collection else None,
            next_scheduled_collection=self.scheduled.get(b.bin_id),
            on_static_schedule_tomorrow=tomorrow in b.static_collection_weekdays)


# =========================================================================== #
# Routing                                                                     #
# =========================================================================== #
class TripBin(BaseModel):
    bin_id: str
    point: tuple[float, float]
    vol_m3: float
    kg: float
    service_h: float
    fill: float
    reason: str


def route_km(city: CityState, start: tuple[float, float], seq: list[TripBin], end: tuple[float, float]) -> float:
    pts = [start] + [b.point for b in seq] + [end]
    return sum(city.km(pts[i], pts[i + 1]) for i in range(len(pts) - 1))


def clarke_wright(city: CityState, depot: tuple[float, float], facility: tuple[float, float], items: list[TripBin],
                  cap_m3: float, cap_kg: float, max_h: float) -> list[list[TripBin]]:
    routes: dict[int, list[TripBin]] = {i: [b] for i, b in enumerate(items)}
    where = {i: i for i in range(len(items))}
    d0 = [city.km(depot, b.point) for b in items]
    savings = []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            s = d0[i] + d0[j] - city.km(items[i].point, items[j].point)
            if s > 0:
                savings.append((s, i, j))
    savings.sort(reverse=True)
    idx = {id(b): k for k, b in enumerate(items)}

    def stats(seq: list[TripBin]) -> tuple[float, float, float]:
        return (sum(b.vol_m3 for b in seq), sum(b.kg for b in seq),
                city.hours(route_km(city, depot, seq, facility)) + sum(b.service_h for b in seq))

    for _, i, j in savings:
        ri, rj = where[i], where[j]
        if ri == rj:
            continue
        a, b = routes[ri], routes[rj]
        # i and j must be route ends; orient so that i ends a and j starts b.
        if idx[id(a[-1])] != i:
            if idx[id(a[0])] == i:
                a = a[::-1]
            else:
                continue
        if idx[id(b[0])] != j:
            if idx[id(b[-1])] == j:
                b = b[::-1]
            else:
                continue
        merged = a + b
        v, kg, h = stats(merged)
        if v > cap_m3 or kg > cap_kg or h > max_h:
            continue
        routes[ri] = merged
        del routes[rj]
        for x in merged:
            where[idx[id(x)]] = ri
    return list(routes.values())


def two_opt(city: CityState, start: tuple[float, float], seq: list[TripBin], end: tuple[float, float]) -> list[TripBin]:
    best = seq[:]
    best_km = route_km(city, start, best, end)
    improved = True
    while improved and len(best) > 3:
        improved = False
        for i in range(0, len(best) - 1):
            for j in range(i + 1, len(best)):
                cand = best[:i] + best[i:j + 1][::-1] + best[j + 1:]
                k = route_km(city, start, cand, end)
                if k < best_km - 1e-6:
                    best, best_km, improved = cand, k, True
    return best


def parse_hhmm(day: date, hhmm: str, tz: ZoneInfo) -> datetime:
    h, m = map(int, hhmm.split(":"))
    return datetime(day.year, day.month, day.day, h, m, tzinfo=tz)


# =========================================================================== #
# App wiring                                                                  #
# =========================================================================== #
class AppState:
    city: CityState
    idempotency: IdempotencyCache
    started_at: datetime


state = AppState()


@asynccontextmanager
async def lifespan(_: FastAPI):
    raw = load_dataset(settings.dataset_path)
    try:
        city = City.model_validate(raw["city"])
    except (KeyError, ValidationError) as exc:
        raise RuntimeError(f"Invalid city section in {settings.dataset_path}: {exc}") from exc
    bins = parse_rows(Bin, raw, "bins")
    meta = raw.get("metadata", {})
    through = datetime.fromisoformat(meta["readings_through_utc"].replace("Z", "+00:00")) if meta.get(
        "readings_through_utc") else max(r.ts for b in bins for r in b.readings)
    state.city = CityState(city, parse_rows(Vehicle, raw, "vehicles"), bins, through)
    state.idempotency = IdempotencyCache()
    state.started_at = utcnow()
    logger.info("Loaded %d bins, %d vehicles; readings through %s", len(state.city.bins), len(state.city.vehicles), through)
    yield


app = FastAPI(title=settings.app_name, version=settings.app_version, lifespan=lifespan,
              responses={401: {"model": ErrorEnvelope}, 422: {"model": ErrorEnvelope}, 429: {"model": ErrorEnvelope}})
install_infra(app)


@app.get("/health", tags=["ops"])
def health() -> dict[str, Any]:
    c = state.city
    return {"status": "ok", "version": settings.app_version, "bins": len(c.bins), "vehicles": len(c.vehicles),
            "readings_through": c.data_through.isoformat(), "committed_rounds": len(c.committed),
            "uptime_seconds": int((utcnow() - state.started_at).total_seconds())}


@app.get("/api/v1/bins/fill-forecast", response_model=ForecastPage, tags=["bins"])
def fill_forecast(
    _: Annotated[str, Depends(require_api_key)],
    stream: Annotated[list[Literal["GENERAL", "RECYCLING", "ORGANICS", "GLASS"]] | None, Query()] = None,
    district: Annotated[str | None, Query(max_length=40)] = None,
    status: Annotated[list[Literal["OVERFLOWING", "CRITICAL", "HIGH", "MEDIUM", "LOW"]] | None, Query()] = None,
    min_fill_pct: Annotated[float | None, Query(ge=0, le=100)] = None,
    overflow_within_hours: Annotated[float | None, Query(gt=0, le=168)] = None,
    sensor_issue_only: Annotated[bool, Query()] = False,
    sort_by: Annotated[Literal["urgency", "fill", "rate", "bin_id"], Query()] = "urgency",
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=200)] = 50,
) -> ForecastPage:
    c = state.city
    if district and district not in c.city.districts:
        raise api_error(404, "DISTRICT_NOT_FOUND", f"Unknown district {district}.", {"districts": c.city.districts})
    streams = set(stream) if stream else None
    statuses = set(status) if status else None
    rows: list[BinForecast] = []
    with c.lock:
        for b in c.bins.values():
            if streams and b.stream not in streams:
                continue
            if district and b.district != district:
                continue
            f = c.forecast(b)
            if statuses and f.status not in statuses:
                continue
            if min_fill_pct is not None and f.current_fill_pct < min_fill_pct:
                continue
            if overflow_within_hours is not None and (f.hours_to_100 is None or f.hours_to_100 > overflow_within_hours):
                continue
            if sensor_issue_only and not f.sensor_flags:
                continue
            rows.append(f)
    rank = {"OVERFLOWING": 0, "CRITICAL": 1, "HIGH": 2, "MEDIUM": 3, "LOW": 4}
    keys = {"urgency": lambda f: (rank[f.status], f.hours_to_100 if f.hours_to_100 is not None else 1e9),
            "fill": lambda f: -f.current_fill_pct, "rate": lambda f: -f.fill_rate_pct_per_day, "bin_id": lambda f: f.bin_id}
    rows.sort(key=keys[sort_by])
    flags: dict[str, int] = defaultdict(int)
    for f in rows:
        for x in f.sensor_flags:
            flags[x] += 1
    window, meta = paginate(rows, page, page_size)
    static_tomorrow = [f for f in rows if f.on_static_schedule_tomorrow]
    return ForecastPage(as_of=c.data_through, data=window, pagination=meta, summary={
        "bins": len(rows),
        "by_status": {k: sum(1 for f in rows if f.status == k) for k in rank},
        "sensor_flags": dict(flags),
        "mean_fill_pct": round(statistics.fmean(f.current_fill_pct for f in rows), 1) if rows else None,
        "static_schedule_tomorrow_bins": len(static_tomorrow),
        "static_schedule_tomorrow_mean_fill_pct": round(statistics.fmean(f.current_fill_pct for f in static_tomorrow), 1)
        if static_tomorrow else None,
        "overflow_risk_not_on_static_schedule": sum(1 for f in rows if f.overflow_probability_48h >= 0.5
                                                    and not f.on_static_schedule_tomorrow),
    })


def build_routes(c: CityState, req: RouteRequest, day: date, stream: str, selected: list[TripBin],
                 optional: list[TripBin]) -> tuple[list[Route], list[TripBin], dict[str, Any]]:
    tz = c.tz
    vehicles = [v for v in c.vehicles.values() if v.stream == stream]
    facility = next((f for f in c.city.facilities if stream in f.accepts), None)
    if facility is None or not vehicles:
        return [], selected, {"reason": "no vehicle or facility for stream"}
    fac_pt = (facility.lat, facility.lon)
    depot_ids = sorted({v.depot_id for v in vehicles})
    groups: dict[str, list[TripBin]] = defaultdict(list)
    for tb in selected:
        dep = min(depot_ids, key=lambda d: c.km((c.depots[d].lat, c.depots[d].lon), tb.point))
        groups[dep].append(tb)
    routes: list[Route] = []
    unserved: list[TripBin] = []
    for dep_id in depot_ids:
        dep_pt = (c.depots[dep_id].lat, c.depots[dep_id].lon)
        fleet = [v for v in vehicles if v.depot_id == dep_id]
        cap_m3 = min(v.capacity_m3 * v.compaction_ratio for v in fleet)
        cap_kg = min(v.payload_kg for v in fleet)
        trips = clarke_wright(c, dep_pt, fac_pt, groups.get(dep_id, []), cap_m3, cap_kg, settings.max_trip_hours)
        trips = [two_opt(c, dep_pt, t, fac_pt) for t in trips]
        trips.sort(key=lambda t: -len(t))
        timelines: dict[str, list[list[TripBin]]] = {v.vehicle_id: [] for v in fleet}

        def truck_hours(trip_list: list[list[TripBin]]) -> float:
            total = 0.0
            pos = dep_pt
            for t in trip_list:
                total += c.hours(route_km(c, pos, t, fac_pt)) + sum(b.service_h for b in t) + facility.unload_minutes / 60
                pos = fac_pt
            if trip_list:
                total += c.hours(c.km(fac_pt, dep_pt))
            return total

        for t in trips:
            best_v, best_h = None, None
            for v in fleet:
                h = truck_hours(timelines[v.vehicle_id] + [t])
                if h <= v.shift_hours and (best_h is None or h < best_h):
                    best_v, best_h = v, h
            if best_v is None:
                unserved.extend(t)
            else:
                timelines[best_v.vehicle_id].append(t)
        # Opportunistic additions: cheapest insertion within the detour limit, capacity and shift.
        for ob in sorted(optional, key=lambda x: -x.fill):
            if c.km((c.depots[dep_id].lat, c.depots[dep_id].lon), ob.point) > min(
                    c.km((c.depots[d].lat, c.depots[d].lon), ob.point) for d in depot_ids) + 1e-9:
                continue
            best = None
            for v in fleet:
                tl = timelines[v.vehicle_id]
                for ti, t in enumerate(tl):
                    if sum(b.vol_m3 for b in t) + ob.vol_m3 > cap_m3 or sum(b.kg for b in t) + ob.kg > cap_kg:
                        continue
                    start = dep_pt if ti == 0 else fac_pt
                    base = route_km(c, start, t, fac_pt)
                    for pos in range(len(t) + 1):
                        cand = t[:pos] + [ob] + t[pos:]
                        detour = route_km(c, start, cand, fac_pt) - base
                        if detour > req.max_detour_km:
                            continue
                        new_tl = tl[:ti] + [cand] + tl[ti + 1:]
                        if truck_hours(new_tl) > v.shift_hours:
                            continue
                        if best is None or detour < best[0]:
                            best = (detour, v.vehicle_id, ti, cand)
            if best is not None:
                _, vid, ti, cand = best
                timelines[vid][ti] = cand
                optional = [x for x in optional if x.bin_id != ob.bin_id]
        # Materialise routes with ETAs.
        for v in fleet:
            tl = timelines[v.vehicle_id]
            if not tl:
                continue
            t_now = parse_hhmm(day, v.shift_start_local, tz)
            start_time = t_now
            pos = dep_pt
            stops: list[Stop] = []
            warnings: list[str] = []
            km_total = 0.0
            kg_total = 0.0
            seqn = 0
            for t in tl:
                # Try the reverse order if it removes access-window violations.
                def violations(order: list[TripBin], t0: datetime, p0: tuple[float, float]) -> int:
                    tt, pp, bad = t0, p0, 0
                    for b in order:
                        tt += timedelta(hours=c.hours(c.km(pp, b.point)))
                        w = c.bins[b.bin_id].access_window
                        if w and not (parse_hhmm(day, w.not_before_local, tz) <= tt <= parse_hhmm(day, w.not_after_local, tz)):
                            bad += 1
                        tt += timedelta(hours=b.service_h)
                        pp = b.point
                    return bad
                if violations(t[::-1], t_now, pos) < violations(t, t_now, pos):
                    t = t[::-1]
                load_m3 = load_kg = 0.0
                for b in t:
                    d = c.km(pos, b.point)
                    km_total += d
                    t_now += timedelta(hours=c.hours(d))
                    w = c.bins[b.bin_id].access_window
                    ok = True
                    if w:
                        lo, hi = parse_hhmm(day, w.not_before_local, tz), parse_hhmm(day, w.not_after_local, tz)
                        if t_now < lo:
                            t_now = lo  # wait for the window to open
                        ok = lo <= t_now <= hi
                        if not ok:
                            warnings.append(f"{b.bin_id} ETA {t_now.strftime('%H:%M')} outside access window "
                                            f"{w.not_before_local}-{w.not_after_local} ({w.reason}).")
                    load_m3 += b.vol_m3
                    load_kg += b.kg
                    seqn += 1
                    stops.append(Stop(sequence=seqn, kind="BIN", id=b.bin_id, eta_local=t_now.replace(microsecond=0),
                                      predicted_fill_pct=round(b.fill, 1), reason=b.reason,
                                      load_m3_compacted_after=round(load_m3 / v.compaction_ratio, 2),
                                      load_kg_after=round(load_kg, 0), window_ok=ok))
                    t_now += timedelta(hours=b.service_h)
                    pos = b.point
                d = c.km(pos, fac_pt)
                km_total += d
                t_now += timedelta(hours=c.hours(d))
                seqn += 1
                stops.append(Stop(sequence=seqn, kind="DISPOSAL", id=facility.facility_id, eta_local=t_now.replace(microsecond=0),
                                  predicted_fill_pct=None, reason=f"Unload {load_kg / 1000:.2f} t", load_m3_compacted_after=0.0,
                                  load_kg_after=0.0, window_ok=True))
                t_now += timedelta(minutes=facility.unload_minutes)
                kg_total += load_kg
                pos = fac_pt
            d = c.km(pos, dep_pt)
            km_total += d
            t_now += timedelta(hours=c.hours(d))
            dur = (t_now - start_time).total_seconds() / 3600
            fuel = km_total * v.fuel_l_per_km
            co2 = fuel * (settings.co2_kg_per_l_diesel if v.fuel == "DIESEL" else
                          settings.co2_kg_per_l_cng_equivalent if v.fuel == "CNG" else 0.0)
            cost = (v.cost_per_km * Decimal(str(round(km_total, 3))) + v.cost_per_hour * Decimal(str(round(dur, 3)))
                    + facility.tipping_fee_per_tonne * Decimal(str(round(kg_total / 1000, 3))))
            routes.append(Route(
                route_id=None, vehicle_id=v.vehicle_id, stream=stream, depot_id=dep_id, start_local=start_time,
                end_local=t_now.replace(microsecond=0), stops=stops, bins=sum(1 for s in stops if s.kind == "BIN"),
                disposal_trips=sum(1 for s in stops if s.kind == "DISPOSAL"), distance_km=round(km_total, 2),
                duration_hours=round(dur, 2), tonnes=round(kg_total / 1000, 3), cost=money(cost), fuel_l=round(fuel, 1),
                co2_kg=round(co2, 1), warnings=warnings))
    return routes, unserved, {}


@app.post("/api/v1/routes/optimize", response_model=RouteResponse, tags=["routes"])
def optimize_routes(req: RouteRequest, actor: Annotated[str, Depends(require_api_key)]) -> RouteResponse:
    cached = state.idempotency.get(str(req.request_id))
    if cached is not None:
        return cached.model_copy(update={"idempotent_replay": True})
    c = state.city
    local_now = c.data_through.astimezone(c.tz)
    day = req.service_date or (local_now.date() + timedelta(days=1))
    if day < local_now.date() or day > local_now.date() + timedelta(days=6):
        raise api_error(422, "SERVICE_DATE_OUT_OF_RANGE", "service_date must be within the next 7 days of the sensor data.",
                        {"readings_through_local": local_now.isoformat()})
    streams = req.streams or ["GENERAL", "RECYCLING", "ORGANICS", "GLASS"]
    commit = req.mode == "COMMIT"
    shift_end = datetime(day.year, day.month, day.day, settings.shift_end_reference_hour, tzinfo=c.tz)
    next_end = shift_end + timedelta(days=1)
    with c.lock:
        for s in streams:
            if commit and (day, s) in c.committed:
                raise api_error(409, "ROUTES_ALREADY_COMMITTED", f"{s} routes for {day} are already committed.")
        all_routes: list[Route] = []
        unserved_all: list[dict[str, Any]] = []
        selected_count: dict[str, int] = defaultdict(int)
        baseline: dict[str, Any] = {}
        for s in streams:
            must: list[TripBin] = []
            may: list[TripBin] = []
            static: list[TripBin] = []
            for b in c.bins.values():
                if b.stream != s:
                    continue
                m = c.models[b.bin_id]
                sched = c.scheduled.get(b.bin_id)
                fill_end = min(100.0, c.fill_at(b.bin_id, shift_end))
                vol = fill_end / 100 * b.capacity_l / 1000
                tb = TripBin(bin_id=b.bin_id, point=(b.lat, b.lon), vol_m3=vol, kg=vol * b.density_kg_m3,
                             service_h=b.service_minutes / 60, fill=fill_end, reason="")
                if day.weekday() in b.static_collection_weekdays:
                    static.append(tb)
                if sched is not None and sched.astimezone(c.tz).date() >= day - timedelta(days=1):
                    continue
                days_since = (c.data_through - m.last_collection).total_seconds() / 86400 if m.last_collection else 99
                reason = None
                if fill_end >= req.must_threshold_pct:
                    reason = f"Predicted {fill_end:.0f} % by {settings.shift_end_reference_hour}:00"
                elif c.overflow_prob(b.bin_id, next_end) >= req.overflow_probability:
                    reason = "Overflow likely before the next service day"
                elif b.priority == "HIGH" and fill_end >= 70:
                    reason = "High-priority site at 70 % or more"
                elif not m.reliable and days_since >= 5:
                    reason = "Unreliable sensor and not emptied for 5+ days"
                elif "HIGH_TEMPERATURE" in m.flags and s == "ORGANICS" and fill_end >= 30:
                    reason = "Hot organics bin (odour/fire risk)"
                if reason:
                    must.append(tb.model_copy(update={"reason": reason}))
                elif fill_end >= req.may_threshold_pct:
                    may.append(tb.model_copy(update={"reason": f"Opportunistic ({fill_end:.0f} %)"}))
            routes, unserved, _ = build_routes(c, req, day, s, must, may)
            all_routes.extend(routes)
            selected_count[s] = len(must)
            for u in unserved:
                unserved_all.append({"bin_id": u.bin_id, "stream": s, "predicted_fill_pct": round(u.fill, 1),
                                     "reason": "Fleet shift capacity exhausted", "selection_reason": u.reason})
            if req.include_static_baseline and static:
                b_routes, b_unserved, _ = build_routes(c, req.model_copy(update={"max_detour_km": 0.0}), day, s, static, [])
                baseline[s] = {"bins_scheduled": len(static),
                               "mean_predicted_fill_pct": round(statistics.fmean(x.fill for x in static), 1),
                               "bins_below_50_pct": sum(1 for x in static if x.fill < 50),
                               "distance_km": round(sum(r.distance_km for r in b_routes), 1),
                               "cost": str(money(sum((r.cost for r in b_routes), Decimal("0")))),
                               "co2_kg": round(sum(r.co2_kg for r in b_routes), 1),
                               "overflow_bins_missed": sum(1 for b in c.bins.values() if b.stream == s
                                                           and day.weekday() not in b.static_collection_weekdays
                                                           and c.fill_at(b.bin_id, shift_end) >= 100)}
        if commit:
            for r in all_routes:
                r.route_id = f"RTE-{uuid.uuid4().hex[:10].upper()}"
                for st in r.stops:
                    if st.kind == "BIN":
                        c.scheduled[st.id] = st.eta_local.astimezone(timezone.utc)
            for s in streams:
                c.committed[(day, s)] = [r.route_id for r in all_routes if r.stream == s and r.route_id]
    collected = [st for r in all_routes for st in r.stops if st.kind == "BIN"]
    response = RouteResponse(
        request_id=req.request_id, idempotent_replay=False, service_date=day, mode=req.mode, committed=commit,
        routes=all_routes, unserved_bins=unserved_all, totals={
            "trucks_used": len(all_routes),
            "bins_collected": len(collected),
            "must_collect_selected": dict(selected_count),
            "opportunistic_added": sum(1 for st in collected if st.reason and st.reason.startswith("Opportunistic")),
            "mean_fill_at_collection_pct": round(statistics.fmean(st.predicted_fill_pct or 0 for st in collected), 1)
            if collected else None,
            "distance_km": round(sum(r.distance_km for r in all_routes), 1),
            "tonnes": round(sum(r.tonnes for r in all_routes), 2),
            "cost": str(money(sum((r.cost for r in all_routes), Decimal("0")))),
            "co2_kg": round(sum(r.co2_kg for r in all_routes), 1),
            "window_violations": sum(1 for st in collected if not st.window_ok),
            "unserved": len(unserved_all),
        }, static_baseline=baseline if req.include_static_baseline else None)
    state.idempotency.put(str(req.request_id), response)
    logger.info("routes %s day=%s mode=%s trucks=%d bins=%d actor=%s", req.request_id, day, req.mode, len(all_routes),
                len(collected), actor)
    return response


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000)
