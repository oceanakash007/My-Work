"""
app.py -- Community P2P Solar Energy Trading
============================================

FastAPI + Pydantic v2 day-ahead peer-to-peer (P2P) energy market for a
community behind one distribution transformer.

* **Forecasts.** Each site's hourly PV for the trading day uses solar
  position (NOAA equations), Haurwitz clear-sky irradiance, Kasten-Czeplak
  cloud attenuation and a cell-temperature derate, scaled by a performance
  factor learned from the site's own metered history (orientation, shading,
  soiling). Load is forecast from the same hour on the same kind of day
  (weekday or weekend) in the history.
* **Batteries.** Self-consumption first: midday surplus charges the battery
  before 15:00 local; evening deficits discharge it. Charge and discharge
  share the round-trip efficiency and keep a reserve.
* **Network.** Dynamic export limits: when a feeder's, or the
  transformer's, net injection exceeds its limit, exporting PV is curtailed
  pro rata before the market clears.
* **Market.** An hourly double auction. Asks are surplus kWh at each seller's
  minimum price grossed up for the platform fee. Bids are deficit kWh at each
  buyer's maximum price (a fraction of the retail time-of-use rate) less the
  worst-case network charge, so no participant can end up worse off than
  with the grid alone. Clearing is either UNIFORM_MID (one price per hour at
  the midpoint of the marginal bid and ask) or PAY_AS_BID_MID (each pair
  trades at the midpoint of its own bid and ask). Same-feeder pairs are
  preferred among equal prices because their network charge is lower.
* **Settlement.** Per participant: P2P energy bought and sold, grid import
  at the retail rate, grid export at the feed-in tariff, curtailment,
  network charges, platform fees, the bill against a grid-only baseline,
  savings and self-sufficiency.

Endpoints
---------
GET  /api/v1/market/positions   Forecast positions per participant (plus settlement once the day is settled).
POST /api/v1/market/clear       Clear the day-ahead market (PREVIEW, or SETTLE to record it).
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
DEV_API_KEY = "dev-p2p-key-change-me"
CENT = Decimal("0.01")


class ServiceSettings(BaseSettings):
    """Common runtime settings. Every field can be overridden with ``P2P_<FIELD_NAME>``."""

    model_config = SettingsConfigDict(env_prefix="P2P_", env_file=".env", extra="ignore")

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
        logging.getLogger("security").warning("Default development API key is active -- set P2P_API_KEYS.")


class Settings(ServiceSettings):
    app_name: str = "Community P2P Solar Energy Trading"
    dataset_path: Path = BASE_DIR / "energy_community.json"
    battery_charge_until_hour: int = Field(default=15, ge=0, le=23)
    min_trade_kwh: float = Field(default=0.001, ge=0)


settings = Settings()
logger = configure_logging("p2p")
D4 = Decimal("0.0001")


# =========================================================================== #
# Solar physics                                                               #
# =========================================================================== #
def cos_zenith(when_utc: datetime, lat: float, lon: float) -> float:
    """Cosine of the solar zenith angle (NOAA General Solar Position equations)."""
    doy = when_utc.timetuple().tm_yday
    hour = when_utc.hour + when_utc.minute / 60
    g = 2 * math.pi / 365 * (doy - 1 + (hour - 12) / 24)
    eqtime = 229.18 * (0.000075 + 0.001868 * math.cos(g) - 0.032077 * math.sin(g) - 0.014615 * math.cos(2 * g)
                       - 0.040849 * math.sin(2 * g))
    decl = (0.006918 - 0.399912 * math.cos(g) + 0.070257 * math.sin(g) - 0.006758 * math.cos(2 * g)
            + 0.000907 * math.sin(2 * g) - 0.002697 * math.cos(3 * g) + 0.00148 * math.sin(3 * g))
    tst = hour * 60 + eqtime + 4 * lon
    ha = math.radians(tst / 4 - 180)
    phi = math.radians(lat)
    return math.sin(phi) * math.sin(decl) + math.cos(phi) * math.cos(decl) * math.cos(ha)


def pv_kwh_per_kwp(hour_start_utc: datetime, cloud: float, temp_c: float, lat: float, lon: float) -> float:
    cz = cos_zenith(hour_start_utc + timedelta(minutes=30), lat, lon)
    if cz <= 0.01:
        return 0.0
    ghi_clear = 1098 * cz * math.exp(-0.059 / cz)                            # Haurwitz clear sky, W/m2
    ghi = ghi_clear * (1 - 0.75 * max(0.0, min(1.0, cloud)) ** 3.4)          # Kasten-Czeplak
    t_cell = temp_c + (45 - 20) / 800 * ghi                                   # NOCT 45 C
    return max(0.0, ghi / 1000 * 0.80 * (1 - 0.004 * (t_cell - 25)))          # PR 0.80, -0.4 %/K


# =========================================================================== #
# Models                                                                      #
# =========================================================================== #
class TariffBand(StrictModel):
    from_hour: int = Field(ge=0, le=23)
    to_hour: int = Field(ge=1, le=24)
    price: Decimal = Field(ge=0)
    band: str


class FeederSpec(StrictModel):
    feeder_id: str
    export_limit_kw: float = Field(gt=0)


class Community(StrictModel):
    community_id: str
    name: str
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    timezone: str
    currency: str = Field(pattern=r"^[A-Z]{3}$")
    transformer_kva: float = Field(gt=0)
    transformer_reverse_flow_limit_kw: float = Field(gt=0)
    feeders: list[FeederSpec] = Field(min_length=1)
    retail_tariff: list[TariffBand] = Field(min_length=1)
    feed_in_tariff: Decimal = Field(ge=0)
    network_charge_same_feeder: Decimal = Field(ge=0)
    network_charge_cross_feeder: Decimal = Field(ge=0)
    platform_fee_pct: float = Field(ge=0, le=20)
    battery_peak_hours: list[int]

    @model_validator(mode="after")
    def _tariff_cover(self) -> "Community":
        ZoneInfo(self.timezone)
        hours = [0] * 24
        for b in self.retail_tariff:
            for h in range(b.from_hour, b.to_hour):
                hours[h] += 1
        if any(x != 1 for x in hours):
            raise ValueError("retail_tariff bands must cover each hour 0-23 exactly once")
        return self

    def retail(self, local_hour: int) -> Decimal:
        return next(b.price for b in self.retail_tariff if b.from_hour <= local_hour < b.to_hour)


class WeatherHour(StrictModel):
    hour_start_utc: datetime
    cloud_fraction: float = Field(ge=0, le=1)
    temp_c: float = Field(ge=-30, le=55)


class WeatherSet(StrictModel):
    observed: list[WeatherHour]
    forecast: list[WeatherHour] = Field(min_length=24, max_length=24)


class Battery(StrictModel):
    capacity_kwh: float = Field(gt=0, le=2000)
    power_kw: float = Field(gt=0, le=1000)
    round_trip_efficiency: float = Field(gt=0.5, le=1)
    soc_kwh: float = Field(ge=0)
    reserve_fraction: float = Field(ge=0, lt=1)

    @model_validator(mode="after")
    def _soc(self) -> "Battery":
        if self.soc_kwh > self.capacity_kwh:
            raise ValueError("soc_kwh cannot exceed capacity_kwh")
        return self


class Participant(StrictModel):
    participant_id: str = Field(pattern=r"^PRT-\d{4}$")
    meter_id: str = Field(pattern=r"^\d{10}$")
    segment: Literal["RESIDENTIAL", "BUSINESS"]
    role: Literal["PROSUMER", "CONSUMER"]
    feeder_id: str
    pv_kwp: float = Field(ge=0, le=5000)
    battery: Battery | None
    min_sell_price: Decimal | None = Field(default=None, ge=0)
    max_buy_fraction_of_retail: float = Field(gt=0, le=1)
    trading_enabled: bool
    history_start_utc: datetime
    pv_kwh_hourly: list[float]
    load_kwh_hourly: list[float] = Field(min_length=24)
    synthetic_performance_factor: float | None = None

    @model_validator(mode="after")
    def _check(self) -> "Participant":
        if len(self.pv_kwh_hourly) != len(self.load_kwh_hourly):
            raise ValueError("pv and load history lengths differ")
        if self.role == "PROSUMER" and (self.pv_kwp <= 0 or self.min_sell_price is None):
            raise ValueError("prosumers need pv_kwp > 0 and min_sell_price")
        return self


class HourPosition(BaseModel):
    local_hour: int
    pv_kwh: float
    load_kwh: float
    battery_charge_kwh: float
    battery_discharge_kwh: float
    curtailed_kwh: float
    surplus_kwh: float
    deficit_kwh: float
    soc_end_kwh: float | None


class Settlement(BaseModel):
    participant_id: str
    p2p_bought_kwh: float
    p2p_sold_kwh: float
    grid_import_kwh: float
    grid_export_kwh: float
    curtailed_kwh: float
    p2p_purchase_cost: Decimal
    network_charges: Decimal
    p2p_sales_revenue: Decimal
    platform_fees: Decimal
    grid_import_cost: Decimal
    feed_in_revenue: Decimal
    bill: Decimal
    baseline_bill: Decimal
    savings: Decimal
    self_sufficiency_pct: float
    community_supplied_pct: float


class ParticipantPosition(BaseModel):
    participant_id: str
    segment: str
    role: str
    feeder_id: str
    pv_kwp: float
    battery_kwh: float | None
    trading_enabled: bool
    performance_factor_estimate: float | None
    forecast_pv_kwh: float
    forecast_load_kwh: float
    forecast_net_kwh: float
    surplus_kwh: float
    deficit_kwh: float
    curtailed_kwh: float
    surplus_hours: int
    deficit_hours: int
    min_sell_price: Decimal | None
    max_buy_fraction_of_retail: float
    settlement: Settlement | None
    hourly: list[HourPosition] | None = None


class PositionPage(BaseModel):
    trading_date: date
    settled: bool
    data: list[ParticipantPosition]
    pagination: PageMeta
    summary: dict[str, Any]


class ClearRequest(StrictModel):
    request_id: uuid.UUID
    mechanism: Literal["UNIFORM_MID", "PAY_AS_BID_MID"] = "UNIFORM_MID"
    use_batteries: bool = True
    hours: list[int] | None = Field(default=None, description="Local hours to clear (default all 24)")
    mode: Literal["PREVIEW", "SETTLE"] = "PREVIEW"
    include_participants: bool = True

    @field_validator("hours")
    @classmethod
    def _hours(cls, value: list[int] | None) -> list[int] | None:
        if value is None:
            return None
        if not value or any(h < 0 or h > 23 for h in value) or len(set(value)) != len(value):
            raise ValueError("hours must be distinct integers 0-23")
        return sorted(value)


class HourResult(BaseModel):
    local_hour: int
    retail_price: Decimal
    clearing_price: Decimal | None
    volume_kwh: float
    trades: int
    same_feeder_share: float
    supply_offered_kwh: float
    demand_bid_kwh: float
    unmatched_supply_kwh: float
    unmatched_demand_kwh: float
    curtailed_kwh: float
    binding_limits: list[str]


class ClearResponse(BaseModel):
    request_id: uuid.UUID
    idempotent_replay: bool
    trading_date: date
    mechanism: str
    mode: str
    settled: bool
    hours: list[HourResult]
    totals: dict[str, Any]
    participants: list[Settlement] | None


# =========================================================================== #
# Engine                                                                      #
# =========================================================================== #
class Market:
    def __init__(self, community: Community, weather: WeatherSet, participants: list[Participant],
                 trading_date: date) -> None:
        self.c = community
        self.tz = ZoneInfo(community.timezone)
        self.weather = weather
        self.trading_date = trading_date
        self.participants: dict[str, Participant] = {}
        self.feeders = {f.feeder_id: f for f in community.feeders}
        self.lock = threading.RLock()
        self.settlements: dict[date, dict[str, Settlement]] = {}
        self.settled_hours: dict[date, list[HourResult]] = {}
        for p in participants:
            if p.participant_id in self.participants:
                raise ValueError(f"duplicate participant {p.participant_id}")
            if p.feeder_id not in self.feeders:
                raise ValueError(f"{p.participant_id}: unknown feeder {p.feeder_id}")
            self.participants[p.participant_id] = p
        obs = {w.hour_start_utc: w for w in weather.observed}
        self.perf: dict[str, float | None] = {}
        self.forecasts: dict[str, tuple[list[float], list[float]]] = {}
        for p in self.participants.values():
            self.perf[p.participant_id] = self._learn_perf(p, obs)
            self.forecasts[p.participant_id] = (self._pv_forecast(p), self._load_forecast(p))

    def local_hour_start_utc(self, h: int) -> datetime:
        local = datetime(self.trading_date.year, self.trading_date.month, self.trading_date.day, h, tzinfo=self.tz)
        return local.astimezone(timezone.utc)

    def _learn_perf(self, p: Participant, obs: dict[datetime, WeatherHour]) -> float | None:
        if p.pv_kwp <= 0:
            return None
        num = den = 0.0
        for i, actual in enumerate(p.pv_kwh_hourly):
            t = p.history_start_utc + timedelta(hours=i)
            w = obs.get(t)
            if w is None:
                continue
            model = p.pv_kwp * pv_kwh_per_kwp(t, w.cloud_fraction, w.temp_c, self.c.latitude, self.c.longitude)
            if model > 0.05 * p.pv_kwp:  # daylight hours only
                num += actual
                den += model
        return round(num / den, 3) if den > 0 else 0.85

    def _pv_forecast(self, p: Participant) -> list[float]:
        if p.pv_kwp <= 0:
            return [0.0] * 24
        perf = self.perf[p.participant_id] or 0.85
        fc = {w.hour_start_utc: w for w in self.weather.forecast}
        out = []
        for h in range(24):
            t = self.local_hour_start_utc(h)
            w = fc.get(t)
            if w is None:
                raise ValueError(f"forecast missing for {t.isoformat()}")
            out.append(p.pv_kwp * perf * pv_kwh_per_kwp(t, w.cloud_fraction, w.temp_c, self.c.latitude, self.c.longitude))
        return out

    def _load_forecast(self, p: Participant) -> list[float]:
        weekend_target = self.trading_date.weekday() >= 5
        same: dict[int, list[float]] = defaultdict(list)
        anyday: dict[int, list[float]] = defaultdict(list)
        for i, v in enumerate(p.load_kwh_hourly):
            local = (p.history_start_utc + timedelta(hours=i)).astimezone(self.tz)
            anyday[local.hour].append(v)
            if (local.weekday() >= 5) == weekend_target:
                same[local.hour].append(v)
        return [statistics.fmean(same[h]) if len(same[h]) >= 2 else statistics.fmean(anyday[h]) if anyday[h] else 0.0
                for h in range(24)]

    # ---- physical dispatch ------------------------------------------------ #
    def dispatch(self, use_batteries: bool) -> dict[str, list[HourPosition]]:
        """Battery self-consumption, then pro-rata curtailment for feeder and transformer export limits."""
        pos: dict[str, list[dict[str, float]]] = {}
        for p in self.participants.values():
            pv, load = self.forecasts[p.participant_id]
            b = p.battery if use_batteries else None
            soc = b.soc_kwh if b else 0.0
            eta = math.sqrt(b.round_trip_efficiency) if b else 1.0
            rows = []
            for h in range(24):
                net = pv[h] - load[h]
                ch = dis = 0.0
                if b:
                    if net > 0 and h < settings.battery_charge_until_hour:
                        ch = min(net, b.power_kw, max(0.0, (b.capacity_kwh - soc) / eta))
                        soc += ch * eta
                    elif net < 0:
                        floor = b.capacity_kwh * b.reserve_fraction
                        if h in self.c.battery_peak_hours or soc > floor + 0.5 * (b.capacity_kwh - floor):
                            dis = min(-net, b.power_kw, max(0.0, (soc - floor) * eta))
                            soc -= dis / eta
                rows.append({"pv": pv[h], "load": load[h], "ch": ch, "dis": dis, "soc": soc if b else None,
                             "surplus": max(0.0, net - ch), "deficit": max(0.0, -net - dis), "curt": 0.0})
            pos[p.participant_id] = rows
        # Curtailment: feeders first, then the transformer.
        self.binding: dict[int, list[str]] = defaultdict(list)
        for h in range(24):
            for fid, spec in self.feeders.items():
                members = [pid for pid, p in self.participants.items() if p.feeder_id == fid]
                inj = sum(pos[m][h]["surplus"] - pos[m][h]["deficit"] for m in members)
                if inj > spec.export_limit_kw:
                    self._curtail(pos, members, h, inj - spec.export_limit_kw)
                    self.binding[h].append(f"{fid} export limit {spec.export_limit_kw:g} kW")
            total = sum(r[h]["surplus"] - r[h]["deficit"] for r in pos.values())
            if total > self.c.transformer_reverse_flow_limit_kw:
                self._curtail(pos, list(pos), h, total - self.c.transformer_reverse_flow_limit_kw)
                self.binding[h].append(f"transformer reverse-flow limit {self.c.transformer_reverse_flow_limit_kw:g} kW")
        return {pid: [HourPosition(local_hour=h, pv_kwh=round(r["pv"], 4), load_kwh=round(r["load"], 4),
                                   battery_charge_kwh=round(r["ch"], 4), battery_discharge_kwh=round(r["dis"], 4),
                                   curtailed_kwh=round(r["curt"], 4), surplus_kwh=round(r["surplus"], 4),
                                   deficit_kwh=round(r["deficit"], 4),
                                   soc_end_kwh=None if r["soc"] is None else round(r["soc"], 3))
                      for h, r in enumerate(rows)] for pid, rows in pos.items()}

    @staticmethod
    def _curtail(pos: dict[str, list[dict[str, float]]], members: list[str], h: int, excess: float) -> None:
        exporters = [m for m in members if pos[m][h]["surplus"] > 0]
        total = sum(pos[m][h]["surplus"] for m in exporters)
        if total <= 0:
            return
        frac = min(1.0, excess / total)
        for m in exporters:
            cut = pos[m][h]["surplus"] * frac
            pos[m][h]["surplus"] -= cut
            pos[m][h]["curt"] += cut

    # ---- market ----------------------------------------------------------- #
    def clear_hour(self, h: int, positions: dict[str, list[HourPosition]], mechanism: str
                   ) -> tuple[HourResult, list[tuple[str, str, float, Decimal, Decimal]]]:
        retail = self.c.retail(h)
        fit = self.c.feed_in_tariff
        fee = Decimal(str(self.c.platform_fee_pct)) / 100
        worst_net = max(self.c.network_charge_same_feeder, self.c.network_charge_cross_feeder)
        asks, bids = [], []
        for pid, p in self.participants.items():
            if not p.trading_enabled:
                continue
            hp = positions[pid][h]
            if hp.surplus_kwh > settings.min_trade_kwh and p.min_sell_price is not None:
                ask = max(p.min_sell_price, fit) / (1 - fee) if fee < 1 else p.min_sell_price
                asks.append([pid, p.feeder_id, hp.surplus_kwh, ask.quantize(D4, rounding=ROUND_HALF_UP)])
            if hp.deficit_kwh > settings.min_trade_kwh:
                limit = retail * Decimal(str(p.max_buy_fraction_of_retail)) - worst_net
                if limit > 0:
                    bids.append([pid, p.feeder_id, hp.deficit_kwh, limit.quantize(D4, rounding=ROUND_HALF_UP)])
        asks.sort(key=lambda a: (a[3], a[0]))
        bids.sort(key=lambda b: (-b[3], b[0]))
        supply = sum(a[2] for a in asks)
        demand = sum(b[2] for b in bids)
        trades: list[tuple[str, str, float, Decimal, Decimal]] = []  # seller, buyer, kWh, ask, bid
        ai = bi = 0
        while ai < len(asks) and bi < len(bids) and bids[bi][3] >= asks[ai][3]:
            # Among sellers at the same ask price, prefer one on the buyer's feeder (cheaper network charge).
            same_price = [k for k in range(ai, len(asks)) if asks[k][3] == asks[ai][3] and asks[k][2] > 1e-12]
            pick = next((k for k in same_price if asks[k][1] == bids[bi][1]), ai)
            if pick != ai:
                asks[ai], asks[pick] = asks[pick], asks[ai]
            q = min(asks[ai][2], bids[bi][2])
            if q > 1e-9:
                trades.append((asks[ai][0], bids[bi][0], q, asks[ai][3], bids[bi][3]))
            asks[ai][2] -= q
            bids[bi][2] -= q
            if asks[ai][2] <= 1e-9:
                ai += 1
            if bids[bi][2] <= 1e-9:
                bi += 1
        price = None
        priced: list[tuple[str, str, float, Decimal, Decimal]] = []
        if trades:
            if mechanism == "UNIFORM_MID":
                marginal_ask = trades[-1][3]
                marginal_bid = trades[-1][4]
                price = ((marginal_ask + marginal_bid) / 2).quantize(D4, rounding=ROUND_HALF_UP)
                priced = [(s, b, q, price, price) for s, b, q, _, _ in trades]
            else:
                priced = [(s, b, q, ((a + d) / 2).quantize(D4, rounding=ROUND_HALF_UP),
                           ((a + d) / 2).quantize(D4, rounding=ROUND_HALF_UP)) for s, b, q, a, d in trades]
                vol = sum(t[2] for t in priced)
                price = (sum((Decimal(str(t[2])) * t[3] for t in priced), Decimal("0")) / Decimal(str(vol))).quantize(D4)
        volume = sum(t[2] for t in priced)
        same = sum(t[2] for t in priced if self.participants[t[0]].feeder_id == self.participants[t[1]].feeder_id)
        result = HourResult(
            local_hour=h, retail_price=retail, clearing_price=price, volume_kwh=round(volume, 3), trades=len(priced),
            same_feeder_share=round(same / volume, 3) if volume else 0.0, supply_offered_kwh=round(supply, 3),
            demand_bid_kwh=round(demand, 3), unmatched_supply_kwh=round(supply - volume, 3),
            unmatched_demand_kwh=round(demand - volume, 3),
            curtailed_kwh=round(sum(positions[pid][h].curtailed_kwh for pid in positions), 3),
            binding_limits=self.binding.get(h, []))
        return result, priced

    def run(self, mechanism: str, use_batteries: bool, hours: list[int]) -> tuple[list[HourResult], dict[str, Settlement],
                                                                                    dict[str, list[HourPosition]]]:
        positions = self.dispatch(use_batteries)
        fee = Decimal(str(self.c.platform_fee_pct)) / 100
        acc: dict[str, dict[str, Any]] = {pid: defaultdict(lambda: Decimal("0")) for pid in self.participants}
        results = []
        for h in range(24):
            if h in hours:
                res, trades = self.clear_hour(h, positions, mechanism)
                results.append(res)
            else:
                trades = []
            bought: dict[str, float] = defaultdict(float)
            sold: dict[str, float] = defaultdict(float)
            for s, b, q, ps, pb in trades:
                qd = Decimal(str(q))
                net = (self.c.network_charge_same_feeder if self.participants[s].feeder_id == self.participants[b].feeder_id
                       else self.c.network_charge_cross_feeder)
                acc[b]["p2p_cost"] += qd * pb
                acc[b]["network"] += qd * net
                acc[s]["p2p_rev"] += qd * ps
                acc[s]["fees"] += qd * ps * fee
                bought[b] += q
                sold[s] += q
            retail = self.c.retail(h)
            for pid in self.participants:
                hp = positions[pid][h]
                imp = max(0.0, hp.deficit_kwh - bought[pid])
                exp = max(0.0, hp.surplus_kwh - sold[pid])
                a = acc[pid]
                a["imp_kwh"] += Decimal(str(imp))
                a["exp_kwh"] += Decimal(str(exp))
                a["imp_cost"] += Decimal(str(imp)) * retail
                a["fit_rev"] += Decimal(str(exp)) * self.c.feed_in_tariff
                a["base"] += Decimal(str(hp.deficit_kwh)) * retail - Decimal(str(hp.surplus_kwh)) * self.c.feed_in_tariff
                a["bought"] += Decimal(str(bought[pid]))
                a["sold"] += Decimal(str(sold[pid]))
                a["curt"] += Decimal(str(hp.curtailed_kwh))
                a["load"] += Decimal(str(hp.load_kwh))
                a["self"] += Decimal(str(max(0.0, hp.load_kwh - hp.deficit_kwh)))
        settlements = {}
        for pid, a in acc.items():
            bill = a["p2p_cost"] + a["network"] + a["imp_cost"] - (a["p2p_rev"] - a["fees"]) - a["fit_rev"]
            load = a["load"] or Decimal("1")
            settlements[pid] = Settlement(
                participant_id=pid, p2p_bought_kwh=round(float(a["bought"]), 3), p2p_sold_kwh=round(float(a["sold"]), 3),
                grid_import_kwh=round(float(a["imp_kwh"]), 3), grid_export_kwh=round(float(a["exp_kwh"]), 3),
                curtailed_kwh=round(float(a["curt"]), 3), p2p_purchase_cost=money(a["p2p_cost"]),
                network_charges=money(a["network"]), p2p_sales_revenue=money(a["p2p_rev"]), platform_fees=money(a["fees"]),
                grid_import_cost=money(a["imp_cost"]), feed_in_revenue=money(a["fit_rev"]), bill=money(bill),
                baseline_bill=money(a["base"]), savings=money(a["base"] - bill),
                self_sufficiency_pct=round(float(a["self"] / load * 100), 1),
                community_supplied_pct=round(float(a["bought"] / load * 100), 1))
        return results, settlements, positions


# =========================================================================== #
# App wiring                                                                  #
# =========================================================================== #
class AppState:
    market: Market
    idempotency: IdempotencyCache
    started_at: datetime


state = AppState()


@asynccontextmanager
async def lifespan(_: FastAPI):
    raw = load_dataset(settings.dataset_path)
    try:
        community = Community.model_validate(raw["community"])
        weather = WeatherSet.model_validate(raw["weather"])
        trading_date = date.fromisoformat(raw["metadata"]["trading_date"])
    except (KeyError, ValueError, ValidationError) as exc:
        raise RuntimeError(f"Invalid community/weather/metadata in {settings.dataset_path}: {exc}") from exc
    state.market = Market(community, weather, parse_rows(Participant, raw, "participants"), trading_date)
    state.idempotency = IdempotencyCache()
    state.started_at = utcnow()
    logger.info("Loaded %d participants; trading date %s", len(state.market.participants), trading_date)
    yield


app = FastAPI(title=settings.app_name, version=settings.app_version, lifespan=lifespan,
              responses={401: {"model": ErrorEnvelope}, 422: {"model": ErrorEnvelope}, 429: {"model": ErrorEnvelope}})
install_infra(app)


@app.get("/health", tags=["ops"])
def health() -> dict[str, Any]:
    m = state.market
    return {"status": "ok", "version": settings.app_version, "participants": len(m.participants),
            "trading_date": m.trading_date.isoformat(), "settled_days": sorted(d.isoformat() for d in m.settlements),
            "uptime_seconds": int((utcnow() - state.started_at).total_seconds())}


@app.get("/api/v1/market/positions", response_model=PositionPage, tags=["market"])
def market_positions(
    _: Annotated[str, Depends(require_api_key)],
    trading_date: Annotated[date | None, Query()] = None,
    feeder_id: Annotated[str | None, Query(max_length=20)] = None,
    role: Annotated[Literal["PROSUMER", "CONSUMER"] | None, Query()] = None,
    segment: Annotated[Literal["RESIDENTIAL", "BUSINESS"] | None, Query()] = None,
    min_surplus_kwh: Annotated[float | None, Query(ge=0)] = None,
    include_hourly: Annotated[bool, Query()] = False,
    use_batteries: Annotated[bool, Query()] = True,
    sort_by: Annotated[Literal["net", "surplus", "deficit", "savings", "participant_id"], Query()] = "net",
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=200)] = 50,
) -> PositionPage:
    m = state.market
    day = trading_date or m.trading_date
    if day != m.trading_date and day not in m.settlements:
        raise api_error(404, "TRADING_DAY_NOT_AVAILABLE", f"No forecast or settlement for {day}.",
                        {"trading_date": m.trading_date.isoformat()})
    if feeder_id and feeder_id not in m.feeders:
        raise api_error(404, "FEEDER_NOT_FOUND", f"Unknown feeder {feeder_id}.")
    with m.lock:
        positions = m.dispatch(use_batteries)
        settled = m.settlements.get(day)
        rows = []
        for pid, p in m.participants.items():
            if feeder_id and p.feeder_id != feeder_id:
                continue
            if role and p.role != role:
                continue
            if segment and p.segment != segment:
                continue
            hp = positions[pid]
            surplus = sum(x.surplus_kwh for x in hp)
            if min_surplus_kwh is not None and surplus < min_surplus_kwh:
                continue
            pv = sum(x.pv_kwh for x in hp)
            load = sum(x.load_kwh for x in hp)
            rows.append(ParticipantPosition(
                participant_id=pid, segment=p.segment, role=p.role, feeder_id=p.feeder_id, pv_kwp=p.pv_kwp,
                battery_kwh=p.battery.capacity_kwh if p.battery else None, trading_enabled=p.trading_enabled,
                performance_factor_estimate=m.perf[pid], forecast_pv_kwh=round(pv, 2), forecast_load_kwh=round(load, 2),
                forecast_net_kwh=round(pv - load, 2), surplus_kwh=round(surplus, 2),
                deficit_kwh=round(sum(x.deficit_kwh for x in hp), 2), curtailed_kwh=round(sum(x.curtailed_kwh for x in hp), 2),
                surplus_hours=sum(1 for x in hp if x.surplus_kwh > 0.01), deficit_hours=sum(1 for x in hp if x.deficit_kwh > 0.01),
                min_sell_price=p.min_sell_price, max_buy_fraction_of_retail=p.max_buy_fraction_of_retail,
                settlement=settled.get(pid) if settled else None, hourly=hp if include_hourly else None))
    keys = {"net": lambda r: -r.forecast_net_kwh, "surplus": lambda r: -r.surplus_kwh, "deficit": lambda r: -r.deficit_kwh,
            "savings": lambda r: -(r.settlement.savings if r.settlement else Decimal("0")),
            "participant_id": lambda r: r.participant_id}
    rows.sort(key=keys[sort_by])
    window, meta = paginate(rows, page, page_size)
    hourly_surplus = [sum(positions[pid][h].surplus_kwh for pid in positions) for h in range(24)]
    hourly_deficit = [sum(positions[pid][h].deficit_kwh for pid in positions) for h in range(24)]
    total_load = sum(x.load_kwh for hp in positions.values() for x in hp)
    matchable = sum(min(s, d) for s, d in zip(hourly_surplus, hourly_deficit))
    return PositionPage(trading_date=day, settled=settled is not None, data=window, pagination=meta, summary={
        "participants": len(rows),
        "community_pv_kwh": round(sum(x.pv_kwh for hp in positions.values() for x in hp), 1),
        "community_load_kwh": round(total_load, 1),
        "community_surplus_kwh": round(sum(hourly_surplus), 1),
        "community_deficit_kwh": round(sum(hourly_deficit), 1),
        "curtailed_kwh": round(sum(x.curtailed_kwh for hp in positions.values() for x in hp), 1),
        "max_local_match_kwh": round(matchable, 1),
        "max_local_match_pct_of_load": round(100 * matchable / total_load, 1) if total_load else 0.0,
        "peak_surplus_hour": max(range(24), key=lambda h: hourly_surplus[h] - hourly_deficit[h]),
        "batteries_modelled": use_batteries,
    })


@app.post("/api/v1/market/clear", response_model=ClearResponse, tags=["market"])
def clear_market(req: ClearRequest, actor: Annotated[str, Depends(require_api_key)]) -> ClearResponse:
    cached = state.idempotency.get(str(req.request_id))
    if cached is not None:
        return cached.model_copy(update={"idempotent_replay": True})
    m = state.market
    settle = req.mode == "SETTLE"
    hours = req.hours or list(range(24))
    with m.lock:
        if settle and m.trading_date in m.settlements:
            raise api_error(409, "DAY_ALREADY_SETTLED", f"{m.trading_date} has already been settled.")
        results, settlements, _ = m.run(req.mechanism, req.use_batteries, hours)
        if settle:
            m.settlements[m.trading_date] = settlements
            m.settled_hours[m.trading_date] = results
    vol = sum(r.volume_kwh for r in results)
    traded_value = sum(((r.clearing_price or Decimal("0")) * Decimal(str(r.volume_kwh)) for r in results), Decimal("0"))
    savings = [s.savings for s in settlements.values()]
    response = ClearResponse(
        request_id=req.request_id, idempotent_replay=False, trading_date=m.trading_date, mechanism=req.mechanism,
        mode=req.mode, settled=settle, hours=results, totals={
            "p2p_volume_kwh": round(vol, 2),
            "p2p_value": str(money(traded_value)),
            "volume_weighted_price": str((traded_value / Decimal(str(vol))).quantize(D4)) if vol else None,
            "grid_import_kwh": round(sum(s.grid_import_kwh for s in settlements.values()), 2),
            "grid_export_kwh": round(sum(s.grid_export_kwh for s in settlements.values()), 2),
            "curtailed_kwh": round(sum(s.curtailed_kwh for s in settlements.values()), 2),
            "community_savings": str(money(sum(savings, Decimal("0")))),
            "participants_better_off": sum(1 for x in savings if x > 0),
            "participants_worse_off": sum(1 for x in savings if x < 0),
            "network_charges": str(money(sum((s.network_charges for s in settlements.values()), Decimal("0")))),
            "platform_fees": str(money(sum((s.platform_fees for s in settlements.values()), Decimal("0")))),
            "currency": m.c.currency,
        }, participants=sorted(settlements.values(), key=lambda s: s.participant_id) if req.include_participants else None)
    state.idempotency.put(str(req.request_id), response)
    logger.info("market clear %s mode=%s mechanism=%s volume=%.1f kWh actor=%s", req.request_id, req.mode,
                req.mechanism, vol, actor)
    return response


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000)
