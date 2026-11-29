"""
app.py -- Electricity Imbalance Settlement: Balancing Actions, the Single Price
    Stack & Party Cashflows
=============================================================================

A service over one week of balancing-mechanism activity on a Great Britain-style
electricity market: 6,500 bid-offer acceptances issued to 280 balancing mechanism
units owned by 40 parties across 336 half-hour settlement periods, with every
party's metered and contracted position in each of them.

An acceptance is not a volume. It is an instruction to leave the physical
notification and follow a ramp, so what it is worth is the *area between two
profiles* over the settlement period -- and because both profiles are piecewise
linear, that area is exact trapezoids rather than an approximation. It has to be
exact: a de minimis test set at one megawatt hour is decided in the third decimal
place, and an action wrongly kept or wrongly dropped changes the price for
everybody in the market that half hour.

Once the volumes exist they go through a cascade before anybody is paid. Actions
taken for a system reason rather than an energy one come out. Actions too short to
be a reliable signal come out. Actions too small to matter come out. Pairs that
cancel each other, because a bid was priced through an offer, come out. What is left
is netted -- the whole of the shorter side, with as much of the longer side as
matches it -- and the price is the volume-weighted average of the dearest megawatt
hour of what still stands. Where the stack cannot fill that reference volume the
shortfall is priced at a replacement price, and where the system was short the whole
price is floored at the value of lost load multiplied by the probability that demand
outruns what was available.

Endpoints
---------
GET  /api/v1/acceptances        Per acceptance: the volume integrated from the
                                profiles, the dynamic parameters it did or did not
                                respect, and what the cascade did with it.
POST /api/v1/settlement/run     Run the settlement for a range of periods: prices,
                                loss multipliers, party cashflows and the residual
                                reallocation; SIMULATE or COMMIT.
GET  /api/v1/periods/prices     Per settlement period: the whole cascade, from the
                                actions offered to the price that came out.
GET  /health                    Liveness and readiness.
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
from datetime import date, datetime, timezone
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
DEV_API_KEY = "dev-imbal-key-change-me"
CENT = Decimal("0.01")


class ServiceSettings(BaseSettings):
    """Common runtime settings. Every field can be overridden with ``IMBAL_<FIELD_NAME>``."""

    model_config = SettingsConfigDict(env_prefix="IMBAL_", env_file=".env", extra="ignore")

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
        logging.getLogger("security").warning("Default development API key is active -- set IMBAL_API_KEYS.")


class Settings(ServiceSettings):
    app_name: str = ("Electricity Imbalance Settlement: Balancing Actions, the "
                     "Single Price Stack & Party Cashflows")
    dataset_path: Path = BASE_DIR / "imbalance_settlement.json"
    max_settlement_periods: int = Field(default=96, ge=1, le=2_000)


settings = Settings()
logger = configure_logging("imbal")

FLAGS = {
    "RUN_RATE_EXCEEDED": "The ramp is steeper than the unit's published run rate "
                         "for the bands it crosses, so the instruction cannot be "
                         "followed as given.",
    "ABOVE_MAXIMUM_EXPORT_LIMIT": "The level instructed is above the unit's "
                                  "maximum export limit.",
    "BELOW_MAXIMUM_IMPORT_LIMIT": "The level instructed draws more from the "
                                  "network than the unit's import limit allows.",
    "BELOW_STABLE_EXPORT_LIMIT": "The unit is left at a non-zero level below the "
                                 "one it is able to hold.",
    "NOTICE_TO_DEVIATE_NOT_GIVEN": "The unit is taken off zero with less warning "
                                   "than its notice to deviate from zero.",
    "MINIMUM_NON_ZERO_TIME_BREACHED": "The unit is returned to zero before it has "
                                      "run for its minimum non-zero time.",
    "MINIMUM_ZERO_TIME_BREACHED": "The unit is taken off zero before it has been "
                                  "at zero for its minimum zero time.",
    "SHORT_NOTICE_ACCEPTANCE": "The instruction was issued only minutes before it "
                               "was due to start.",
    "CADL_FLAGGED": "The acceptance is shorter than the continuous acceptance "
                    "duration limit, so it is excluded from the price.",
    "SO_FLAGGED": "The action was taken for a system reason rather than an energy "
                  "one, so it is excluded from the price.",
    "DE_MINIMIS_VOLUME": "The volume is below the de minimis threshold, so it is "
                         "excluded from the price.",
    "ZERO_VOLUME_ACCEPTANCE": "The instructed profile and the notified profile "
                              "enclose no area, so the acceptance moved no energy.",
    "SPANS_PERIOD_BOUNDARY": "The ramp runs past the end of its settlement period, "
                             "so only the part inside the period counts here.",
    "DEEMED_ACCEPTANCE": "A deemed acceptance, derived from an emergency "
                         "instruction rather than issued through the mechanism.",
    "REPLACEMENT_RESERVE_ACTION": "The action was taken to meet a replacement "
                                  "reserve requirement.",
    "NEGATIVE_OFFER_PRICE": "An offer priced below zero: the unit is paying to be "
                            "turned up.",
    "OFFER_PRICE_BELOW_MARKET_INDEX": "An offer priced well under the day-ahead "
                                      "index, which is cheaper energy than the "
                                      "market was selling.",
    "BID_PRICE_ABOVE_MARKET_INDEX": "A bid priced well over the day-ahead index, "
                                    "which is dearer than buying the energy back.",
    "PAIR_DIRECTION_CONTRADICTS_VOLUME": "The bid-offer pair says one direction and "
                                         "the integrated volume says the other, "
                                         "because the notification was already "
                                         "moving the other way.",
    "ARBITRAGE_PAIRED": "Paired off against an opposing action priced through it, "
                        "so neither counts towards the price.",
    "NIV_TAGGED": "Removed by net imbalance volume tagging: the shorter side of the "
                  "market and the cheapest matching volume of the longer side.",
    "PRICE_SETTING_ACTION": "The marginal action: its price is what the dearest "
                            "megawatt hour of the stack cost.",
}

SEVERITY_OF_FLAG = {
    "ABOVE_MAXIMUM_EXPORT_LIMIT": "CRITICAL",
    "BELOW_MAXIMUM_IMPORT_LIMIT": "CRITICAL",
    "RUN_RATE_EXCEEDED": "CRITICAL",
    "BELOW_STABLE_EXPORT_LIMIT": "HIGH",
    "NOTICE_TO_DEVIATE_NOT_GIVEN": "HIGH",
    "MINIMUM_NON_ZERO_TIME_BREACHED": "HIGH",
    "MINIMUM_ZERO_TIME_BREACHED": "HIGH",
    "PAIR_DIRECTION_CONTRADICTS_VOLUME": "HIGH",
    "ZERO_VOLUME_ACCEPTANCE": "MEDIUM",
    "SHORT_NOTICE_ACCEPTANCE": "MEDIUM",
    "NEGATIVE_OFFER_PRICE": "MEDIUM",
    "OFFER_PRICE_BELOW_MARKET_INDEX": "MEDIUM",
    "BID_PRICE_ABOVE_MARKET_INDEX": "MEDIUM",
    "DEEMED_ACCEPTANCE": "MEDIUM",
    "CADL_FLAGGED": "LOW",
    "SO_FLAGGED": "LOW",
    "DE_MINIMIS_VOLUME": "LOW",
    "SPANS_PERIOD_BOUNDARY": "LOW",
    "REPLACEMENT_RESERVE_ACTION": "LOW",
    "ARBITRAGE_PAIRED": "LOW",
    "NIV_TAGGED": "LOW",
    "PRICE_SETTING_ACTION": "LOW",
}
SEVERITY_RANK = {"CRITICAL": 4, "HIGH": 3, "MEDIUM": 2, "LOW": 1}

# A unit instructed outside one of these was given an instruction it could not
# lawfully or physically follow, as distinct from one that was merely priced out.
DYNAMIC_BREACH_FLAGS = ("RUN_RATE_EXCEEDED", "ABOVE_MAXIMUM_EXPORT_LIMIT",
                        "BELOW_MAXIMUM_IMPORT_LIMIT", "BELOW_STABLE_EXPORT_LIMIT",
                        "NOTICE_TO_DEVIATE_NOT_GIVEN",
                        "MINIMUM_NON_ZERO_TIME_BREACHED",
                        "MINIMUM_ZERO_TIME_BREACHED")
# The four reasons an action never reaches the price stack at all.
EXCLUSION_FLAGS = ("SO_FLAGGED", "CADL_FLAGGED", "DE_MINIMIS_VOLUME",
                   "ZERO_VOLUME_ACCEPTANCE")


# =========================================================================== #
# Dataset models                                                              #
# =========================================================================== #
class Policy(StrictModel):
    name: str
    standard: str
    as_of_utc: datetime
    first_settlement_date: date
    last_settlement_date: date
    settlement_period_minutes: int = Field(ge=1, le=60)
    periods_per_day: int = Field(ge=1, le=96)
    par_volume_mwh: float = Field(gt=0)
    de_minimis_mwh: float = Field(gt=0)
    continuous_acceptance_duration_limit_minutes: int = Field(ge=0)
    short_notice_minutes: int = Field(ge=0)
    zero_volume_mwh: float = Field(ge=0)
    value_of_lost_load_gbp_per_mwh: float = Field(gt=0)
    loss_share_delivering: float = Field(gt=0, lt=1)
    run_rate_tolerance_mw_per_min: float = Field(ge=0)
    wide_price_margin_gbp_per_mwh: float = Field(gt=0)
    demand_forecast_sigma_mw: float = Field(gt=0)
    installed_capacity_mw: float = Field(gt=0)
    notes: str

    @field_validator("as_of_utc")
    @classmethod
    def _aware(cls, value: datetime) -> datetime:
        return require_aware(value, "as_of_utc")


class PlantType(StrictModel):
    plant_type: str
    capacity_from_mw: int = Field(gt=0)
    capacity_to_mw: int = Field(gt=0)
    stable_export_fraction: float = Field(ge=0, le=1)
    maximum_import_fraction: float = Field(le=0)
    run_up_rates_mw_per_min: list[float] = Field(min_length=3, max_length=3)
    run_down_rates_mw_per_min: list[float] = Field(min_length=3, max_length=3)
    run_rate_breakpoint_fractions: list[float] = Field(min_length=2, max_length=2)
    notice_to_deviate_minutes: int = Field(ge=0)
    minimum_zero_time_minutes: int = Field(ge=0)
    minimum_non_zero_time_minutes: int = Field(ge=0)
    short_run_marginal_cost_gbp_per_mwh: float
    note: str


class GspGroup(StrictModel):
    gsp_group: str
    name: str
    note: str


class Interconnector(StrictModel):
    interconnector: str
    capacity_mw: int = Field(gt=0)
    connected_market: str
    note: str


class Party(StrictModel):
    party_id: str
    name: str
    code: str
    role: Literal["GENERATOR", "SUPPLIER", "VERTICAL", "TRADER"]
    credit_limit_gbp: float = Field(gt=0)
    note: str


class BmUnit(StrictModel):
    bm_unit_id: str
    party_id: str
    plant_type: str
    gsp_group: str
    interconnector: str | None = None
    capacity_mw: float = Field(gt=0)
    maximum_export_limit_mw: float = Field(gt=0)
    maximum_import_limit_mw: float = Field(le=0)
    stable_export_limit_mw: float = Field(ge=0)
    run_up_rates_mw_per_min: list[float] = Field(min_length=3, max_length=3)
    run_down_rates_mw_per_min: list[float] = Field(min_length=3, max_length=3)
    run_rate_breakpoints_mw: list[float] = Field(min_length=2, max_length=2)
    notice_to_deviate_minutes: int = Field(ge=0)
    minimum_zero_time_minutes: int = Field(ge=0)
    minimum_non_zero_time_minutes: int = Field(ge=0)
    short_run_marginal_cost_gbp_per_mwh: float
    note: str


class SettlementPeriodRow(StrictModel):
    settlement_date: date
    settlement_period: int = Field(ge=1, le=96)
    period_start_utc: datetime
    national_demand_forecast_mw: float = Field(gt=0)
    available_capacity_mw: float = Field(gt=0)
    market_index_price_gbp_per_mwh: float
    note: str

    @field_validator("period_start_utc")
    @classmethod
    def _aware(cls, value: datetime) -> datetime:
        return require_aware(value, "period_start_utc")


class PartyPosition(StrictModel):
    party_id: str
    settlement_date: date
    settlement_period: int = Field(ge=1, le=96)
    metered_volume_mwh: float
    contract_volume_mwh: float


class Acceptance(StrictModel):
    acceptance_id: str
    bm_unit_id: str
    party_id: str
    settlement_date: date
    settlement_period: int = Field(ge=1, le=96)
    bid_offer_pair_number: int
    acceptance_time_utc: datetime
    from_time_utc: datetime
    to_time_utc: datetime
    fpn_from_mw: float
    fpn_to_mw: float
    from_level_mw: float
    to_level_mw: float
    price_gbp_per_mwh: float
    so_flag: bool
    deemed: bool
    replacement_reserve: bool
    synthetic_scenario: str
    synthetic_expected_flags: list[str]

    @field_validator("acceptance_time_utc", "from_time_utc", "to_time_utc")
    @classmethod
    def _aware(cls, value: datetime) -> datetime:
        return require_aware(value, "an acceptance timestamp")


# =========================================================================== #
# The settlement rules                                                        #
# =========================================================================== #
def normal_cdf(value: float) -> float:
    """The standard normal distribution function, from the error function."""
    return 0.5 * (1.0 + math.erf(value / math.sqrt(2.0)))


def loss_of_load_probability(margin_mw: float, sigma_mw: float) -> float:
    """The chance demand outruns what is available to meet it.

    The margin is what is left after the demand forecast is met; the forecast is
    not exact, so the probability of running out is the probability that the error
    is larger than the margin. Reading it off a table of conditions would be a
    different model and a worse one, because the same margin means something
    different on a day the forecast is trusted and a day it is not.
    """
    if sigma_mw <= 0.0:
        return 0.0 if margin_mw > 0.0 else 1.0
    return normal_cdf(-margin_mw / sigma_mw)


def accepted_volume_mwh(fpn_from_mw: float, fpn_to_mw: float, from_minute: float,
                        to_minute: float, from_level_mw: float,
                        to_level_mw: float, period_minutes: int) -> float:
    """The area between the instructed profile and the physical notification.

    An acceptance is an instruction to leave the notified profile and follow a
    ramp, so what it is worth is not the level it reaches but the energy between
    the two profiles over the settlement period. Both profiles are piecewise
    linear, so the integral is exact trapezoids between the breakpoints and not an
    approximation -- which matters, because a de minimis test at one megawatt hour
    is decided in the third decimal place.
    """
    span = float(period_minutes)

    def notified(minute: float) -> float:
        return fpn_from_mw + (fpn_to_mw - fpn_from_mw) * minute / span

    def ramp(minute: float) -> float:
        if to_minute <= from_minute:
            return to_level_mw
        share = (minute - from_minute) / (to_minute - from_minute)
        return from_level_mw + (to_level_mw - from_level_mw) * share

    # Before the acceptance starts the unit is on its notification and nothing is
    # owed. At the instant it starts the instructed profile can step away from the
    # notification, so the ramp's own value is taken at that boundary rather than
    # the notification's: integrating a jump from the wrong side of it loses half
    # the step times the whole of the ramp, which is small enough to look like
    # rounding and large enough to move a de minimis test.
    start = min(max(from_minute, 0.0), span)
    finish = min(max(to_minute, 0.0), span)
    total = 0.0
    if finish > start:
        total += ((ramp(start) - notified(start))
                  + (ramp(finish) - notified(finish))) / 2.0 * (finish - start)
    if span > finish:
        total += ((to_level_mw - notified(finish))
                  + (to_level_mw - notified(span))) / 2.0 * (span - finish)
    return total / 60.0


def applicable_run_rate(unit: BmUnit, from_level_mw: float,
                        to_level_mw: float) -> float:
    """The rate a unit may change output at across the bands the ramp crosses.

    A unit publishes three rates, not one, because what it can do between zero and
    forty per cent of capacity is not what it can do at the top of its range. A
    ramp that crosses two bands is held to the slower of them: the plant has to be
    able to follow the whole instruction, not the easiest part of it.
    """
    rising = to_level_mw > from_level_mw
    rates = unit.run_up_rates_mw_per_min if rising else unit.run_down_rates_mw_per_min
    low = min(abs(from_level_mw), abs(to_level_mw))
    high = max(abs(from_level_mw), abs(to_level_mw))
    edges = [0.0, unit.run_rate_breakpoints_mw[0], unit.run_rate_breakpoints_mw[1],
             float("inf")]
    bands = [rates[index] for index in range(3)
             if high > edges[index] and low < edges[index + 1]]
    return min(bands) if bands else rates[0]


def loss_multipliers(delivering_mwh: float, offtaking_mwh: float,
                     share: float) -> tuple[float, float]:
    """The multipliers that share transmission losses between the two sides.

    Losses are the difference between what was put onto the network and what came
    off it, and the code shares them forty-five to fifty-five between generation
    and demand. The multipliers follow from that split and from nothing else,
    which is why they are derived rather than published: a stored multiplier is a
    multiplier that can disagree with the metering it came from.
    """
    if delivering_mwh <= 0.0 or offtaking_mwh <= 0.0:
        return 1.0, 1.0
    losses = delivering_mwh - offtaking_mwh
    delivering = 1.0 - share * losses / delivering_mwh
    offtaking = 1.0 + (1.0 - share) * losses / offtaking_mwh
    return delivering, offtaking


def tag_and_price(actions: list[dict[str, Any]], par_volume: float,
                  index_price: float, scarcity_price: float) -> dict[str, Any]:
    """Run one settlement period's actions through the cascade to a price.

    Four things are taken out before anybody is paid: actions taken for a system
    reason rather than an energy one, actions too short to be a reliable price
    signal, actions too small to matter, and pairs of actions that cancel each
    other out because a bid was priced through an offer. What is left is then
    netted -- the whole of the shorter side goes, with as much of the longer side
    as matches it -- and the price is the volume-weighted average of the dearest
    megawatt hour of what still stands.
    """
    tags: dict[str, set[str]] = {action["id"]: set() for action in actions}
    eligible = [a for a in actions if a["eligible"]]
    offers = sorted(((a["price"], a["id"], a["volume"])
                     for a in eligible if a["volume"] > 0.0),
                    key=lambda row: (row[0], row[1]))
    bids = sorted(((a["price"], a["id"], -a["volume"])
                   for a in eligible if a["volume"] < 0.0),
                  key=lambda row: (-row[0], row[1]))
    left_offer = {row[1]: row[2] for row in offers}
    left_bid = {row[1]: row[2] for row in bids}

    arbitrage_volume = 0.0
    first, second = 0, 0
    while first < len(offers) and second < len(bids):
        offer_price, offer_id, _ = offers[first]
        bid_price, bid_id, _ = bids[second]
        if bid_price <= offer_price:
            break
        take = min(left_offer[offer_id], left_bid[bid_id])
        if take <= 1e-12:
            if left_offer[offer_id] <= 1e-12:
                first += 1
            else:
                second += 1
            continue
        left_offer[offer_id] -= take
        left_bid[bid_id] -= take
        arbitrage_volume += take
        tags[offer_id].add("ARBITRAGE_PAIRED")
        tags[bid_id].add("ARBITRAGE_PAIRED")
        if left_offer[offer_id] <= 1e-9:
            first += 1
        if left_bid[bid_id] <= 1e-9:
            second += 1

    offer_total = sum(left_offer.values())
    bid_total = sum(left_bid.values())
    niv = offer_total - bid_total

    stack: list[tuple[float, str, float]] = []
    if niv > 1e-9:
        for _, bid_id, _ in bids:
            if left_bid[bid_id] > 1e-9:
                tags[bid_id].add("NIV_TAGGED")
        remaining = bid_total
        for price, offer_id, _ in offers:
            available = left_offer[offer_id]
            if available <= 1e-9:
                continue
            taken = min(available, remaining)
            if taken > 1e-9:
                tags[offer_id].add("NIV_TAGGED")
                remaining -= taken
            if available - taken > 1e-9:
                stack.append((price, offer_id, available - taken))
        stack.sort(key=lambda row: (-row[0], row[1]))
    elif niv < -1e-9:
        for _, offer_id, _ in offers:
            if left_offer[offer_id] > 1e-9:
                tags[offer_id].add("NIV_TAGGED")
        remaining = offer_total
        for price, bid_id, _ in bids:
            available = left_bid[bid_id]
            if available <= 1e-9:
                continue
            taken = min(available, remaining)
            if taken > 1e-9:
                tags[bid_id].add("NIV_TAGGED")
                remaining -= taken
            if available - taken > 1e-9:
                stack.append((price, bid_id, available - taken))
        stack.sort(key=lambda row: (row[0], row[1]))
    else:
        for identifier, volume in list(left_offer.items()) + list(left_bid.items()):
            if volume > 1e-9:
                tags[identifier].add("NIV_TAGGED")

    short = niv > 1e-9
    long_system = niv < -1e-9
    replacement = max(index_price, scarcity_price) if short else index_price
    stack_volume = sum(row[2] for row in stack)
    setter: str | None = None
    stack_taken: list[dict[str, Any]] = []
    if not stack:
        unadjusted = index_price
    else:
        needed = par_volume
        value = 0.0
        for price, identifier, volume in stack:
            taken = min(needed, volume)
            value += price * taken
            needed -= taken
            stack_taken.append({"acceptance_id": identifier,
                                "price_gbp_per_mwh": round(price, 4),
                                "volume_mwh": round(taken, 6)})
            setter = identifier
            if needed <= 1e-9:
                break
        value += replacement * max(0.0, needed)
        unadjusted = value / par_volume
    if setter is not None:
        tags[setter].add("PRICE_SETTING_ACTION")
    if short:
        price = max(unadjusted, scarcity_price)
    elif long_system:
        price = unadjusted
    else:
        price = index_price
    return {
        "tags": tags,
        "eligible_actions": len(eligible),
        "offer_volume_mwh": round(sum(max(0.0, a["volume"]) for a in eligible), 6),
        "bid_volume_mwh": round(sum(-min(0.0, a["volume"]) for a in eligible), 6),
        "arbitrage_volume_mwh": round(arbitrage_volume, 6),
        "net_imbalance_volume_mwh": round(niv, 6),
        "par_stack_volume_mwh": round(stack_volume, 6),
        "replacement_price_gbp_per_mwh": round(replacement, 4),
        "unadjusted_price_gbp_per_mwh": round(unadjusted, 4),
        "scarcity_price_gbp_per_mwh": round(scarcity_price, 4),
        "imbalance_price_gbp_per_mwh": round(price, 4),
        "price_setting_acceptance_id": setter,
        "par_stack": stack_taken,
        "system_direction": "SHORT" if short else ("LONG" if long_system
                                                   else "BALANCED"),
    }

# =========================================================================== #
# Response models                                                             #
# =========================================================================== #
class VolumeView(BaseModel):
    volume_mwh: float
    direction: Literal["OFFER", "BID", "NONE"]
    bid_offer_pair_number: int
    pair_direction_agrees: bool
    from_minute: float
    to_minute: float
    duration_minutes: float
    spans_period_boundary: bool
    fpn_from_mw: float
    fpn_to_mw: float
    from_level_mw: float
    to_level_mw: float


class DynamicView(BaseModel):
    ramp_rate_mw_per_min: float
    allowed_rate_mw_per_min: float
    maximum_export_limit_mw: float
    maximum_import_limit_mw: float
    stable_export_limit_mw: float
    notice_to_deviate_minutes: int
    lead_minutes: float
    leaving_zero: bool
    minimum_zero_time_minutes: int
    minimum_non_zero_time_minutes: int
    previous_acceptance_id: str | None
    previous_at_zero: bool | None
    gap_from_previous_minutes: float | None


class PricingView(BaseModel):
    price_gbp_per_mwh: float
    market_index_price_gbp_per_mwh: float
    short_run_marginal_cost_gbp_per_mwh: float
    eligible_for_pricing: bool
    excluded_by: list[str]
    arbitrage_paired: bool
    niv_tagged: bool
    price_setting: bool
    period_direction: str
    period_net_imbalance_volume_mwh: float
    period_imbalance_price_gbp_per_mwh: float
    cashflow_gbp: float


class AcceptanceRow(BaseModel):
    acceptance_id: str
    bm_unit_id: str
    plant_type: str
    gsp_group: str
    interconnector: str | None
    party_id: str
    party_name: str
    settlement_date: date
    settlement_period: int
    acceptance_time_utc: datetime
    from_time_utc: datetime
    to_time_utc: datetime
    so_flag: bool
    deemed: bool
    replacement_reserve: bool
    volume: VolumeView
    dynamic: DynamicView
    pricing: PricingView
    severity: str | None
    flags: list[str]
    flag_notes: list[str]


class AcceptancePage(BaseModel):
    as_of_utc: datetime
    standard: str
    first_settlement_date: date
    last_settlement_date: date
    data: list[AcceptanceRow]
    pagination: PageMeta
    summary: dict[str, Any]


class StackEntry(BaseModel):
    acceptance_id: str
    price_gbp_per_mwh: float
    volume_mwh: float


class PeriodRow(BaseModel):
    settlement_date: date
    settlement_period: int
    period_start_utc: datetime
    national_demand_forecast_mw: float
    available_capacity_mw: float
    margin_mw: float
    loss_of_load_probability: float
    market_index_price_gbp_per_mwh: float
    scarcity_price_gbp_per_mwh: float
    replacement_price_gbp_per_mwh: float
    unadjusted_price_gbp_per_mwh: float
    imbalance_price_gbp_per_mwh: float
    priced_by_scarcity: bool
    system_direction: str
    actions: int
    eligible_actions: int
    excluded_actions: int
    offer_volume_mwh: float
    bid_volume_mwh: float
    arbitrage_volume_mwh: float
    net_imbalance_volume_mwh: float
    par_volume_mwh: float
    par_stack_volume_mwh: float
    par_stack: list[StackEntry]
    price_setting_acceptance_id: str | None
    note: str


class PeriodPage(BaseModel):
    as_of_utc: datetime
    standard: str
    first_settlement_date: date
    last_settlement_date: date
    data: list[PeriodRow]
    pagination: PageMeta
    summary: dict[str, Any]


class SettlementRequest(StrictModel):
    request_id: uuid.UUID
    mode: Literal["SIMULATE", "COMMIT"] = "SIMULATE"
    run_id: str = Field(pattern=r"^SET-[A-Z0-9-]{3,24}$")
    run_name: str = Field(min_length=3, max_length=160)
    requested_by: str = Field(min_length=2, max_length=80)
    settlement_date: date
    period_from: int = Field(default=1, ge=1, le=96)
    period_to: int = Field(default=48, ge=1, le=96)
    par_volume_mwh: float | None = Field(default=None, gt=0, le=500)
    apply_scarcity_pricing: bool = True
    note: str | None = Field(default=None, max_length=500)

    @model_validator(mode="after")
    def _ordered(self) -> "SettlementRequest":
        if self.period_to < self.period_from:
            raise ValueError("period_to must not be before period_from")
        return self


class PeriodPriceRow(BaseModel):
    settlement_period: int
    system_direction: str
    net_imbalance_volume_mwh: float
    scarcity_price_gbp_per_mwh: float
    unadjusted_price_gbp_per_mwh: float
    imbalance_price_gbp_per_mwh: float
    priced_by_scarcity: bool
    delivering_mwh: float
    offtaking_mwh: float
    transmission_losses_mwh: float
    delivering_loss_multiplier: float
    offtaking_loss_multiplier: float
    party_imbalance_total_mwh: float
    residual_cashflow_gbp: float


class PartyCashflowRow(BaseModel):
    party_id: str
    name: str
    role: str
    periods: int
    metered_volume_mwh: float
    credited_volume_mwh: float
    contract_volume_mwh: float
    accepted_bm_volume_mwh: float
    imbalance_volume_mwh: float
    imbalance_cashflow_gbp: float
    residual_cashflow_gbp: float
    net_cashflow_gbp: float
    largest_single_period_exposure_gbp: float
    credit_limit_gbp: float
    credit_utilisation_pct: float
    credit_cover_exceeded: bool


class SettlementResponse(BaseModel):
    request_id: uuid.UUID
    idempotent_replay: bool
    mode: str
    committed: bool
    run_id: str
    run_name: str
    requested_by: str
    decided_at: datetime
    settlement_date: date
    period_from: int
    period_to: int
    periods_settled: int
    par_volume_mwh: float
    scarcity_pricing_applied: bool
    acceptances_in_scope: int
    excluded_acceptances: int
    periods_short: int
    periods_long: int
    periods_balanced: int
    periods_priced_by_scarcity: int
    total_offer_volume_mwh: float
    total_bid_volume_mwh: float
    total_net_imbalance_volume_mwh: float
    total_transmission_losses_mwh: float
    volume_weighted_price_gbp_per_mwh: float
    highest_price_gbp_per_mwh: float
    lowest_price_gbp_per_mwh: float
    total_imbalance_cashflow_gbp: float
    total_residual_cashflow_gbp: float
    settlement_residual_gbp: float
    parties_over_credit_limit: int
    periods: list[PeriodPriceRow]
    parties: list[PartyCashflowRow]
    warnings: list[str]


# =========================================================================== #
# Engine                                                                      #
# =========================================================================== #
class Engine:
    """The week's acceptances, indexed the three ways the rules need them.

    An acceptance is judged against the unit's own dynamic parameters, against the
    instruction that came before it on that unit, and against every other action
    in the same settlement period. None of those is available from the record
    alone, so all three indexes are built once at boot and the cascade is then run
    period by period.
    """

    def __init__(self, raw: dict[str, Any]) -> None:
        self.metadata = raw.get("metadata", {})
        self.policy = Policy.model_validate(raw["policy"])
        self.plant_types = {p.plant_type: p
                            for p in parse_rows(PlantType, raw, "plant_types")}
        self.zones = {z.gsp_group: z for z in parse_rows(GspGroup, raw,
                                                         "gsp_groups")}
        self.interconnectors = {i.interconnector: i
                                for i in parse_rows(Interconnector, raw,
                                                    "interconnectors")}
        self.parties = {p.party_id: p for p in parse_rows(Party, raw, "parties")}
        self.units = {u.bm_unit_id: u for u in parse_rows(BmUnit, raw, "bm_units")}
        self.periods = {(p.settlement_date, p.settlement_period): p
                        for p in parse_rows(SettlementPeriodRow, raw,
                                            "settlement_periods")}
        self.positions: dict[tuple[date, int], list[PartyPosition]] = defaultdict(
            list)
        for position in parse_rows(PartyPosition, raw, "party_positions"):
            self.positions[(position.settlement_date,
                            position.settlement_period)].append(position)
        self.acceptances = {a.acceptance_id: a
                            for a in parse_rows(Acceptance, raw, "acceptances")}
        self.as_of = self.policy.as_of_utc
        self.lock = threading.RLock()
        self.committed: dict[str, dict[str, Any]] = {}
        self._index()
        self._evaluate()
        self.rows = {identifier: self._row(record)
                     for identifier, record in self.acceptances.items()}
        self.period_rows = [self._period_row(key)
                            for key in sorted(self.periods)]

    # -- indexes ----------------------------------------------------------- #
    def _index(self) -> None:
        chains: dict[str, list[Acceptance]] = defaultdict(list)
        for record in self.acceptances.values():
            chains[record.bm_unit_id].append(record)
        self.previous: dict[str, str | None] = {}
        for chain in chains.values():
            chain.sort(key=lambda r: (r.from_time_utc, r.acceptance_id))
            earlier: str | None = None
            for record in chain:
                self.previous[record.acceptance_id] = earlier
                earlier = record.acceptance_id
        self.by_period: dict[tuple[date, int], list[str]] = defaultdict(list)
        for record in self.acceptances.values():
            self.by_period[(record.settlement_date,
                            record.settlement_period)].append(record.acceptance_id)
        for owned in self.by_period.values():
            owned.sort()

    def view(self, record: Acceptance) -> dict[str, Any]:
        """Everything about one acceptance that the rest of the period cannot change."""
        unit = self.units[record.bm_unit_id]
        row = self.periods[(record.settlement_date, record.settlement_period)]
        minutes = self.policy.settlement_period_minutes
        from_minute = (record.from_time_utc
                       - row.period_start_utc).total_seconds() / 60.0
        to_minute = (record.to_time_utc
                     - row.period_start_utc).total_seconds() / 60.0
        volume = accepted_volume_mwh(record.fpn_from_mw, record.fpn_to_mw,
                                     from_minute, to_minute, record.from_level_mw,
                                     record.to_level_mw, minutes)
        duration = to_minute - from_minute
        rate = abs(record.to_level_mw - record.from_level_mw) / max(1e-9, duration)
        allowed = applicable_run_rate(unit, record.from_level_mw,
                                      record.to_level_mw)
        lead = (record.from_time_utc
                - record.acceptance_time_utc).total_seconds() / 60.0
        earlier_id = self.previous[record.acceptance_id]
        gap = None
        previous_at_zero = None
        if earlier_id is not None:
            earlier = self.acceptances[earlier_id]
            gap = (record.from_time_utc
                   - earlier.to_time_utc).total_seconds() / 60.0
            previous_at_zero = abs(earlier.to_level_mw) < 1e-9
        return {
            "volume_mwh": volume,
            "duration_minutes": duration,
            "from_minute": from_minute,
            "to_minute": to_minute,
            "ramp_rate_mw_per_min": rate,
            "allowed_rate_mw_per_min": allowed,
            "lead_minutes": lead,
            "leaving_zero": (abs(record.from_level_mw) < 1e-9
                             and abs(record.to_level_mw) >= 1e-9),
            "previous_acceptance_id": earlier_id,
            "previous_at_zero": previous_at_zero,
            "gap_from_previous_minutes": gap,
            "market_index_price_gbp_per_mwh": row.market_index_price_gbp_per_mwh,
        }

    def eligible(self, record: Acceptance, view: dict[str, Any]) -> bool:
        return (not record.so_flag
                and view["duration_minutes"]
                >= self.policy.continuous_acceptance_duration_limit_minutes
                and abs(view["volume_mwh"]) >= self.policy.de_minimis_mwh)

    def period_outcome(self, key: tuple[date, int], par_volume: float,
                       scarcity: bool) -> dict[str, Any]:
        """Run one settlement period's cascade, at whatever reference volume."""
        row = self.periods[key]
        actions = []
        for identifier in self.by_period.get(key, []):
            record = self.acceptances[identifier]
            view = self.views[identifier]
            actions.append({"id": identifier, "volume": view["volume_mwh"],
                            "price": record.price_gbp_per_mwh,
                            "eligible": self.eligible(record, view)})
        margin = row.available_capacity_mw - row.national_demand_forecast_mw
        probability = loss_of_load_probability(margin,
                                               self.policy.demand_forecast_sigma_mw)
        scarcity_price = (self.policy.value_of_lost_load_gbp_per_mwh * probability
                          if scarcity else 0.0)
        outcome = tag_and_price(actions, par_volume,
                                row.market_index_price_gbp_per_mwh, scarcity_price)
        outcome["margin_mw"] = round(margin, 1)
        outcome["loss_of_load_probability"] = probability
        outcome["actions"] = len(actions)
        return outcome

    def _evaluate(self) -> None:
        self.views = {identifier: self.view(record)
                      for identifier, record in self.acceptances.items()}
        self.outcomes: dict[tuple[date, int], dict[str, Any]] = {}
        self.flags: dict[str, list[str]] = {}
        for key in self.periods:
            outcome = self.period_outcome(key, self.policy.par_volume_mwh, True)
            self.outcomes[key] = outcome
            for identifier in self.by_period.get(key, []):
                self.flags[identifier] = self._flags(
                    self.acceptances[identifier], self.views[identifier],
                    outcome["tags"][identifier])

    def _flags(self, record: Acceptance, view: dict[str, Any],
               tags: set[str]) -> list[str]:
        policy = self.policy
        unit = self.units[record.bm_unit_id]
        flags: list[str] = []
        volume = view["volume_mwh"]
        if view["ramp_rate_mw_per_min"] \
                > view["allowed_rate_mw_per_min"] \
                + policy.run_rate_tolerance_mw_per_min:
            flags.append("RUN_RATE_EXCEEDED")
        if record.to_level_mw > unit.maximum_export_limit_mw + 1e-9:
            flags.append("ABOVE_MAXIMUM_EXPORT_LIMIT")
        if record.to_level_mw < unit.maximum_import_limit_mw - 1e-9:
            flags.append("BELOW_MAXIMUM_IMPORT_LIMIT")
        if 1e-9 < record.to_level_mw < unit.stable_export_limit_mw - 1e-9:
            flags.append("BELOW_STABLE_EXPORT_LIMIT")
        if view["leaving_zero"] \
                and view["lead_minutes"] < unit.notice_to_deviate_minutes - 1e-9:
            flags.append("NOTICE_TO_DEVIATE_NOT_GIVEN")
        if view["gap_from_previous_minutes"] is not None:
            at_zero_now = abs(record.to_level_mw) < 1e-9
            if at_zero_now and view["previous_at_zero"] is False \
                    and 0.0 <= view["gap_from_previous_minutes"] \
                    < unit.minimum_non_zero_time_minutes:
                flags.append("MINIMUM_NON_ZERO_TIME_BREACHED")
            if not at_zero_now and view["previous_at_zero"] is True \
                    and 0.0 <= view["gap_from_previous_minutes"] \
                    < unit.minimum_zero_time_minutes:
                flags.append("MINIMUM_ZERO_TIME_BREACHED")
        if view["lead_minutes"] < policy.short_notice_minutes:
            flags.append("SHORT_NOTICE_ACCEPTANCE")
        if view["duration_minutes"] \
                < policy.continuous_acceptance_duration_limit_minutes:
            flags.append("CADL_FLAGGED")
        if record.so_flag:
            flags.append("SO_FLAGGED")
        if policy.zero_volume_mwh < abs(volume) < policy.de_minimis_mwh:
            flags.append("DE_MINIMIS_VOLUME")
        if abs(volume) <= policy.zero_volume_mwh:
            flags.append("ZERO_VOLUME_ACCEPTANCE")
        if view["to_minute"] > policy.settlement_period_minutes + 1e-9:
            flags.append("SPANS_PERIOD_BOUNDARY")
        if record.deemed:
            flags.append("DEEMED_ACCEPTANCE")
        if record.replacement_reserve:
            flags.append("REPLACEMENT_RESERVE_ACTION")
        index_price = view["market_index_price_gbp_per_mwh"]
        if volume > policy.zero_volume_mwh:
            if record.price_gbp_per_mwh < 0.0:
                flags.append("NEGATIVE_OFFER_PRICE")
            if record.price_gbp_per_mwh \
                    < index_price - policy.wide_price_margin_gbp_per_mwh:
                flags.append("OFFER_PRICE_BELOW_MARKET_INDEX")
        if volume < -policy.zero_volume_mwh \
                and record.price_gbp_per_mwh \
                > index_price + policy.wide_price_margin_gbp_per_mwh:
            flags.append("BID_PRICE_ABOVE_MARKET_INDEX")
        if abs(volume) > policy.zero_volume_mwh \
                and (volume > 0) != (record.bid_offer_pair_number > 0):
            flags.append("PAIR_DIRECTION_CONTRADICTS_VOLUME")
        flags.extend(tags)
        return sorted(set(flags))

    # -- row building ------------------------------------------------------ #
    def _row(self, record: Acceptance) -> AcceptanceRow:
        view = self.views[record.acceptance_id]
        flags = self.flags[record.acceptance_id]
        unit = self.units[record.bm_unit_id]
        party = self.parties[record.party_id]
        outcome = self.outcomes[(record.settlement_date, record.settlement_period)]
        volume = view["volume_mwh"]
        zero = self.policy.zero_volume_mwh
        direction = "OFFER" if volume > zero else ("BID" if volume < -zero
                                                   else "NONE")
        severity = max((SEVERITY_OF_FLAG[f] for f in flags),
                       key=lambda name: SEVERITY_RANK[name], default=None)
        price = outcome["imbalance_price_gbp_per_mwh"]
        return AcceptanceRow(
            acceptance_id=record.acceptance_id, bm_unit_id=record.bm_unit_id,
            plant_type=unit.plant_type, gsp_group=unit.gsp_group,
            interconnector=unit.interconnector, party_id=record.party_id,
            party_name=party.name, settlement_date=record.settlement_date,
            settlement_period=record.settlement_period,
            acceptance_time_utc=record.acceptance_time_utc,
            from_time_utc=record.from_time_utc, to_time_utc=record.to_time_utc,
            so_flag=record.so_flag, deemed=record.deemed,
            replacement_reserve=record.replacement_reserve,
            volume=VolumeView(
                volume_mwh=round(volume, 6), direction=direction,
                bid_offer_pair_number=record.bid_offer_pair_number,
                pair_direction_agrees="PAIR_DIRECTION_CONTRADICTS_VOLUME"
                not in flags,
                from_minute=round(view["from_minute"], 4),
                to_minute=round(view["to_minute"], 4),
                duration_minutes=round(view["duration_minutes"], 4),
                spans_period_boundary="SPANS_PERIOD_BOUNDARY" in flags,
                fpn_from_mw=record.fpn_from_mw, fpn_to_mw=record.fpn_to_mw,
                from_level_mw=record.from_level_mw,
                to_level_mw=record.to_level_mw),
            dynamic=DynamicView(
                ramp_rate_mw_per_min=round(view["ramp_rate_mw_per_min"], 4),
                allowed_rate_mw_per_min=view["allowed_rate_mw_per_min"],
                maximum_export_limit_mw=unit.maximum_export_limit_mw,
                maximum_import_limit_mw=unit.maximum_import_limit_mw,
                stable_export_limit_mw=unit.stable_export_limit_mw,
                notice_to_deviate_minutes=unit.notice_to_deviate_minutes,
                lead_minutes=round(view["lead_minutes"], 4),
                leaving_zero=view["leaving_zero"],
                minimum_zero_time_minutes=unit.minimum_zero_time_minutes,
                minimum_non_zero_time_minutes=unit.minimum_non_zero_time_minutes,
                previous_acceptance_id=view["previous_acceptance_id"],
                previous_at_zero=view["previous_at_zero"],
                gap_from_previous_minutes=(
                    round(view["gap_from_previous_minutes"], 4)
                    if view["gap_from_previous_minutes"] is not None else None)),
            pricing=PricingView(
                price_gbp_per_mwh=record.price_gbp_per_mwh,
                market_index_price_gbp_per_mwh=view[
                    "market_index_price_gbp_per_mwh"],
                short_run_marginal_cost_gbp_per_mwh=
                unit.short_run_marginal_cost_gbp_per_mwh,
                eligible_for_pricing=self.eligible(record, view),
                excluded_by=[f for f in EXCLUSION_FLAGS if f in flags],
                arbitrage_paired="ARBITRAGE_PAIRED" in flags,
                niv_tagged="NIV_TAGGED" in flags,
                price_setting="PRICE_SETTING_ACTION" in flags,
                period_direction=outcome["system_direction"],
                period_net_imbalance_volume_mwh=outcome[
                    "net_imbalance_volume_mwh"],
                period_imbalance_price_gbp_per_mwh=price,
                cashflow_gbp=round(volume * record.price_gbp_per_mwh, 2)),
            severity=severity, flags=flags,
            flag_notes=[FLAGS[f] for f in flags])

    def _period_row(self, key: tuple[date, int]) -> PeriodRow:
        row = self.periods[key]
        outcome = self.outcomes[key]
        identifiers = self.by_period.get(key, [])
        excluded = sum(1 for identifier in identifiers
                       if not self.eligible(self.acceptances[identifier],
                                            self.views[identifier]))
        scarcity = outcome["scarcity_price_gbp_per_mwh"]
        return PeriodRow(
            settlement_date=row.settlement_date,
            settlement_period=row.settlement_period,
            period_start_utc=row.period_start_utc,
            national_demand_forecast_mw=row.national_demand_forecast_mw,
            available_capacity_mw=row.available_capacity_mw,
            margin_mw=outcome["margin_mw"],
            loss_of_load_probability=round(outcome["loss_of_load_probability"], 8),
            market_index_price_gbp_per_mwh=row.market_index_price_gbp_per_mwh,
            scarcity_price_gbp_per_mwh=scarcity,
            replacement_price_gbp_per_mwh=outcome["replacement_price_gbp_per_mwh"],
            unadjusted_price_gbp_per_mwh=outcome["unadjusted_price_gbp_per_mwh"],
            imbalance_price_gbp_per_mwh=outcome["imbalance_price_gbp_per_mwh"],
            priced_by_scarcity=outcome["system_direction"] == "SHORT"
            and scarcity > outcome["unadjusted_price_gbp_per_mwh"] + 1e-9,
            system_direction=outcome["system_direction"],
            actions=len(identifiers), eligible_actions=outcome["eligible_actions"],
            excluded_actions=excluded,
            offer_volume_mwh=outcome["offer_volume_mwh"],
            bid_volume_mwh=outcome["bid_volume_mwh"],
            arbitrage_volume_mwh=outcome["arbitrage_volume_mwh"],
            net_imbalance_volume_mwh=outcome["net_imbalance_volume_mwh"],
            par_volume_mwh=self.policy.par_volume_mwh,
            par_stack_volume_mwh=outcome["par_stack_volume_mwh"],
            par_stack=[StackEntry(**entry) for entry in outcome["par_stack"]],
            price_setting_acceptance_id=outcome["price_setting_acceptance_id"],
            note=row.note)

    # -- settlement -------------------------------------------------------- #
    def settle(self, day: date, period_from: int, period_to: int,
               par_volume: float, scarcity: bool) -> dict[str, Any]:
        """Price every period in the window and work out who owes what.

        The run closes on itself: every party's imbalance adds up to the opposite
        of the net imbalance volume, so the imbalance cashflows add up to the
        residual, and the residual reallocated across credited energy puts the sum
        of all cashflows back to zero. A settlement that does not close is a
        settlement that has lost somebody's money.
        """
        share = self.policy.loss_share_delivering
        period_rows: list[PeriodPriceRow] = []
        totals: dict[str, dict[str, float]] = defaultdict(
            lambda: defaultdict(float))
        exposure: dict[str, float] = defaultdict(float)
        counted: dict[str, int] = defaultdict(int)
        in_scope = 0
        excluded = 0
        for period in range(period_from, period_to + 1):
            key = (day, period)
            if key not in self.periods:
                continue
            outcome = self.period_outcome(key, par_volume, scarcity)
            price = outcome["imbalance_price_gbp_per_mwh"]
            identifiers = self.by_period.get(key, [])
            in_scope += len(identifiers)
            accepted: dict[str, float] = defaultdict(float)
            for identifier in identifiers:
                record = self.acceptances[identifier]
                view = self.views[identifier]
                accepted[record.party_id] += view["volume_mwh"]
                if not self.eligible(record, view):
                    excluded += 1

            positions = self.positions.get(key, [])
            delivering = sum(p.metered_volume_mwh for p in positions
                             if p.metered_volume_mwh > 0.0)
            offtaking = -sum(p.metered_volume_mwh for p in positions
                             if p.metered_volume_mwh < 0.0)
            delivering_tlm, offtaking_tlm = loss_multipliers(delivering, offtaking,
                                                             share)
            credited_total = 0.0
            imbalance_total = 0.0
            rows_this_period: list[tuple[str, float, float]] = []
            for position in positions:
                credited = position.metered_volume_mwh * (
                    delivering_tlm if position.metered_volume_mwh > 0.0
                    else offtaking_tlm)
                imbalance = (credited - position.contract_volume_mwh
                             - accepted.get(position.party_id, 0.0))
                credited_total += abs(credited)
                imbalance_total += imbalance
                rows_this_period.append((position.party_id, credited, imbalance))
                bucket = totals[position.party_id]
                bucket["metered"] += position.metered_volume_mwh
                bucket["credited"] += credited
                bucket["contract"] += position.contract_volume_mwh
                bucket["accepted"] += accepted.get(position.party_id, 0.0)
                bucket["imbalance"] += imbalance
                bucket["imbalance_cashflow"] += imbalance * price
                counted[position.party_id] += 1
                exposure[position.party_id] = max(
                    exposure[position.party_id], abs(imbalance * price))

            residual = -imbalance_total * price
            rate = residual / credited_total if credited_total > 0.0 else 0.0
            for party_id, credited, _ in rows_this_period:
                totals[party_id]["residual_cashflow"] += rate * abs(credited)

            period_rows.append(PeriodPriceRow(
                settlement_period=period,
                system_direction=outcome["system_direction"],
                net_imbalance_volume_mwh=outcome["net_imbalance_volume_mwh"],
                scarcity_price_gbp_per_mwh=outcome["scarcity_price_gbp_per_mwh"],
                unadjusted_price_gbp_per_mwh=outcome[
                    "unadjusted_price_gbp_per_mwh"],
                imbalance_price_gbp_per_mwh=price,
                priced_by_scarcity=outcome["system_direction"] == "SHORT"
                and outcome["scarcity_price_gbp_per_mwh"]
                > outcome["unadjusted_price_gbp_per_mwh"] + 1e-9,
                delivering_mwh=round(delivering, 4),
                offtaking_mwh=round(offtaking, 4),
                transmission_losses_mwh=round(delivering - offtaking, 4),
                delivering_loss_multiplier=round(delivering_tlm, 8),
                offtaking_loss_multiplier=round(offtaking_tlm, 8),
                party_imbalance_total_mwh=round(imbalance_total, 6),
                residual_cashflow_gbp=round(residual, 2)))

        party_rows: list[PartyCashflowRow] = []
        for party_id, bucket in sorted(totals.items()):
            party = self.parties[party_id]
            net = bucket["imbalance_cashflow"] + bucket["residual_cashflow"]
            utilisation = exposure[party_id] / party.credit_limit_gbp * 100.0
            party_rows.append(PartyCashflowRow(
                party_id=party_id, name=party.name, role=party.role,
                periods=counted[party_id],
                metered_volume_mwh=round(bucket["metered"], 4),
                credited_volume_mwh=round(bucket["credited"], 4),
                contract_volume_mwh=round(bucket["contract"], 4),
                accepted_bm_volume_mwh=round(bucket["accepted"], 4),
                imbalance_volume_mwh=round(bucket["imbalance"], 4),
                imbalance_cashflow_gbp=round(bucket["imbalance_cashflow"], 2),
                residual_cashflow_gbp=round(bucket["residual_cashflow"], 2),
                net_cashflow_gbp=round(net, 2),
                largest_single_period_exposure_gbp=round(exposure[party_id], 2),
                credit_limit_gbp=party.credit_limit_gbp,
                credit_utilisation_pct=round(utilisation, 2),
                credit_cover_exceeded=exposure[party_id] > party.credit_limit_gbp))
        return {"periods": period_rows, "parties": party_rows,
                "acceptances_in_scope": in_scope, "excluded": excluded}


# =========================================================================== #
# App wiring                                                                  #
# =========================================================================== #
class AppState:
    engine: Engine
    idempotency: IdempotencyCache
    payloads: dict[str, str]
    started_at: datetime


state = AppState()


@asynccontextmanager
async def lifespan(_: FastAPI):
    raw = load_dataset(settings.dataset_path)
    state.engine = Engine(raw)
    state.idempotency = IdempotencyCache()
    state.payloads = {}
    state.started_at = utcnow()
    logger.info("Loaded %d acceptances from %d units over %d settlement periods",
                len(state.engine.acceptances), len(state.engine.units),
                len(state.engine.periods))
    if settings.require_api_key and DEV_API_KEY in settings.api_keys:
        logger.warning("Default development API key is active -- set "
                       "IMBAL_API_KEYS.")
    yield


app = FastAPI(title=settings.app_name, version=settings.app_version,
              lifespan=lifespan,
              responses={401: {"model": ErrorEnvelope},
                         404: {"model": ErrorEnvelope},
                         409: {"model": ErrorEnvelope},
                         413: {"model": ErrorEnvelope},
                         422: {"model": ErrorEnvelope},
                         429: {"model": ErrorEnvelope}})
install_infra(app)


@app.get("/health", tags=["ops"])
def health() -> dict[str, Any]:
    engine = state.engine
    return {"status": "ok", "version": settings.app_version,
            "acceptances": len(engine.acceptances),
            "bm_units": len(engine.units), "parties": len(engine.parties),
            "settlement_periods": len(engine.periods),
            "party_positions": sum(len(v) for v in engine.positions.values()),
            "plant_types": len(engine.plant_types),
            "interconnectors": len(engine.interconnectors),
            "first_settlement_date": engine.policy.first_settlement_date
            .isoformat(),
            "last_settlement_date": engine.policy.last_settlement_date.isoformat(),
            "as_of_utc": engine.as_of.isoformat(),
            "settlement_runs_recorded": len(engine.committed),
            "uptime_seconds": int((utcnow() - state.started_at).total_seconds())}


def _unknown(values: list[str], known: set[str], code: str, label: str) -> None:
    missing = sorted(set(values) - known)
    if missing:
        raise api_error(404, code, f"Unknown {label}.",
                        {"unknown": missing, "known": sorted(known)[:40]})


@app.get("/api/v1/acceptances", response_model=AcceptancePage,
         tags=["acceptances"])
def acceptances(
        actor: Annotated[str, Depends(require_api_key)],
        party_id: Annotated[list[str] | None, Query()] = None,
        bm_unit_id: Annotated[list[str] | None, Query()] = None,
        plant_type: Annotated[list[str] | None, Query()] = None,
        gsp_group: Annotated[list[str] | None, Query()] = None,
        flag: Annotated[list[str] | None, Query()] = None,
        severity: Annotated[list[str] | None, Query()] = None,
        settlement_date: date | None = None,
        settlement_period: Annotated[int | None, Query(ge=1, le=96)] = None,
        direction: Annotated[str | None,
                             Query(pattern="^(OFFER|BID|NONE)$")] = None,
        eligible: bool | None = None,
        price_setting: bool | None = None,
        dynamic_breach: bool | None = None,
        min_volume_mwh: Annotated[float | None, Query(ge=0)] = None,
        sort_by: Annotated[str, Query(pattern="^(time|volume|price|cashflow|"
                                      "acceptance_id)$")] = "time",
        sort_dir: Annotated[str, Query(pattern="^(asc|desc)$")] = "asc",
        page: Annotated[int, Query(ge=1)] = 1,
        page_size: Annotated[int, Query(ge=1, le=200)] = 50) -> AcceptancePage:
    """Every acceptance against the dynamic parameters and the pricing cascade."""
    engine = state.engine
    if party_id:
        _unknown(party_id, set(engine.parties), "PARTY_NOT_FOUND", "party")
    if bm_unit_id:
        _unknown(bm_unit_id, set(engine.units), "BM_UNIT_NOT_FOUND", "unit")
    if plant_type:
        _unknown(plant_type, set(engine.plant_types), "PLANT_TYPE_NOT_FOUND",
                 "plant type")
    if gsp_group:
        _unknown(gsp_group, set(engine.zones), "GSP_GROUP_NOT_FOUND", "zone")
    if flag:
        _unknown(flag, set(FLAGS), "FLAG_NOT_FOUND", "flag")
    if severity:
        _unknown(severity, set(SEVERITY_RANK), "SEVERITY_NOT_FOUND", "severity")

    rows = list(engine.rows.values())
    if party_id:
        wanted = set(party_id)
        rows = [r for r in rows if r.party_id in wanted]
    if bm_unit_id:
        wanted = set(bm_unit_id)
        rows = [r for r in rows if r.bm_unit_id in wanted]
    if plant_type:
        wanted = set(plant_type)
        rows = [r for r in rows if r.plant_type in wanted]
    if gsp_group:
        wanted = set(gsp_group)
        rows = [r for r in rows if r.gsp_group in wanted]
    if flag:
        wanted = set(flag)
        rows = [r for r in rows if wanted & set(r.flags)]
    if severity:
        wanted = set(severity)
        rows = [r for r in rows if r.severity in wanted]
    if settlement_date:
        rows = [r for r in rows if r.settlement_date == settlement_date]
    if settlement_period:
        rows = [r for r in rows if r.settlement_period == settlement_period]
    if direction:
        rows = [r for r in rows if r.volume.direction == direction]
    if eligible is not None:
        rows = [r for r in rows if r.pricing.eligible_for_pricing == eligible]
    if price_setting is not None:
        rows = [r for r in rows if r.pricing.price_setting == price_setting]
    if dynamic_breach is not None:
        rows = [r for r in rows
                if bool(set(r.flags) & set(DYNAMIC_BREACH_FLAGS)) == dynamic_breach]
    if min_volume_mwh is not None:
        rows = [r for r in rows if abs(r.volume.volume_mwh) >= min_volume_mwh]

    keys = {
        "time": lambda r: (r.from_time_utc, r.acceptance_id),
        "volume": lambda r: (abs(r.volume.volume_mwh), r.acceptance_id),
        "price": lambda r: (r.pricing.price_gbp_per_mwh, r.acceptance_id),
        "cashflow": lambda r: (r.pricing.cashflow_gbp, r.acceptance_id),
        "acceptance_id": lambda r: r.acceptance_id,
    }
    rows.sort(key=keys[sort_by], reverse=sort_dir == "desc")
    page_rows, meta = paginate(rows, page, page_size)

    flag_counts: dict[str, int] = defaultdict(int)
    severity_counts: dict[str, int] = defaultdict(int)
    for row in rows:
        for name in row.flags:
            flag_counts[name] += 1
        if row.severity:
            severity_counts[row.severity] += 1
    summary = {
        "acceptances": len(rows),
        "offers": sum(1 for r in rows if r.volume.direction == "OFFER"),
        "bids": sum(1 for r in rows if r.volume.direction == "BID"),
        "offer_volume_mwh": round(sum(r.volume.volume_mwh for r in rows
                                      if r.volume.volume_mwh > 0), 3),
        "bid_volume_mwh": round(-sum(r.volume.volume_mwh for r in rows
                                     if r.volume.volume_mwh < 0), 3),
        "eligible_for_pricing": sum(1 for r in rows
                                    if r.pricing.eligible_for_pricing),
        "dynamic_breaches": sum(1 for r in rows
                                if set(r.flags) & set(DYNAMIC_BREACH_FLAGS)),
        "price_setting": sum(1 for r in rows if r.pricing.price_setting),
        "balancing_cost_gbp": round(sum(r.pricing.cashflow_gbp for r in rows), 2),
        "by_flag": dict(sorted(flag_counts.items())),
        "by_severity": dict(sorted(severity_counts.items())),
    }
    return AcceptancePage(as_of_utc=engine.as_of,
                          standard=engine.policy.standard,
                          first_settlement_date=engine.policy
                          .first_settlement_date,
                          last_settlement_date=engine.policy.last_settlement_date,
                          data=page_rows, pagination=meta, summary=summary)


@app.get("/api/v1/periods/prices", response_model=PeriodPage, tags=["prices"])
def period_prices(
        actor: Annotated[str, Depends(require_api_key)],
        settlement_date: date | None = None,
        system_direction: Annotated[str | None,
                                    Query(pattern="^(SHORT|LONG|BALANCED)$")]
        = None,
        priced_by_scarcity: bool | None = None,
        min_price_gbp_per_mwh: float | None = None,
        max_price_gbp_per_mwh: float | None = None,
        min_actions: Annotated[int | None, Query(ge=0)] = None,
        sort_by: Annotated[str, Query(pattern="^(time|price|niv|actions|"
                                      "scarcity)$")] = "time",
        sort_dir: Annotated[str, Query(pattern="^(asc|desc)$")] = "asc",
        page: Annotated[int, Query(ge=1)] = 1,
        page_size: Annotated[int, Query(ge=1, le=200)] = 48) -> PeriodPage:
    """Every settlement period's cascade, from the actions offered to the price."""
    engine = state.engine
    rows = list(engine.period_rows)
    if settlement_date:
        rows = [r for r in rows if r.settlement_date == settlement_date]
    if system_direction:
        rows = [r for r in rows if r.system_direction == system_direction]
    if priced_by_scarcity is not None:
        rows = [r for r in rows if r.priced_by_scarcity == priced_by_scarcity]
    if min_price_gbp_per_mwh is not None:
        rows = [r for r in rows
                if r.imbalance_price_gbp_per_mwh >= min_price_gbp_per_mwh]
    if max_price_gbp_per_mwh is not None:
        rows = [r for r in rows
                if r.imbalance_price_gbp_per_mwh <= max_price_gbp_per_mwh]
    if min_actions is not None:
        rows = [r for r in rows if r.actions >= min_actions]

    keys = {
        "time": lambda r: (r.settlement_date, r.settlement_period),
        "price": lambda r: (r.imbalance_price_gbp_per_mwh, r.settlement_date,
                            r.settlement_period),
        "niv": lambda r: (r.net_imbalance_volume_mwh, r.settlement_date,
                          r.settlement_period),
        "actions": lambda r: (r.actions, r.settlement_date, r.settlement_period),
        "scarcity": lambda r: (r.scarcity_price_gbp_per_mwh, r.settlement_date,
                               r.settlement_period),
    }
    rows.sort(key=keys[sort_by], reverse=sort_dir == "desc")
    page_rows, meta = paginate(rows, page, page_size)
    prices = [r.imbalance_price_gbp_per_mwh for r in rows]
    summary = {
        "periods": len(rows),
        "short": sum(1 for r in rows if r.system_direction == "SHORT"),
        "long": sum(1 for r in rows if r.system_direction == "LONG"),
        "balanced": sum(1 for r in rows if r.system_direction == "BALANCED"),
        "priced_by_scarcity": sum(1 for r in rows if r.priced_by_scarcity),
        "mean_price_gbp_per_mwh": round(statistics.fmean(prices), 4)
        if prices else None,
        "highest_price_gbp_per_mwh": max(prices) if prices else None,
        "lowest_price_gbp_per_mwh": min(prices) if prices else None,
        "net_imbalance_volume_mwh": round(
            sum(r.net_imbalance_volume_mwh for r in rows), 3),
        "arbitrage_volume_mwh": round(sum(r.arbitrage_volume_mwh for r in rows), 3),
        "actions": sum(r.actions for r in rows),
        "excluded_actions": sum(r.excluded_actions for r in rows),
    }
    return PeriodPage(as_of_utc=engine.as_of, standard=engine.policy.standard,
                      first_settlement_date=engine.policy.first_settlement_date,
                      last_settlement_date=engine.policy.last_settlement_date,
                      data=page_rows, pagination=meta, summary=summary)


@app.post("/api/v1/settlement/run", response_model=SettlementResponse,
          tags=["settlement"])
def settlement_run(req: SettlementRequest,
                   actor: Annotated[str, Depends(require_api_key)]
                   ) -> SettlementResponse:
    """Settle a window of periods: prices, losses, cashflows and the residual."""
    engine = state.engine
    key = str(req.request_id)
    fingerprint = hashlib.sha256(
        req.model_dump_json(exclude={"request_id"}).encode()).hexdigest()
    cached = state.idempotency.get(key)
    if cached is not None:
        if state.payloads.get(key) != fingerprint:
            raise api_error(409, "IDEMPOTENCY_KEY_REUSED",
                            "This request_id was used with a different payload.",
                            {"request_id": key})
        return cached.model_copy(update={"idempotent_replay": True})

    with engine.lock:
        if req.mode == "COMMIT" and req.run_id in engine.committed:
            previous = engine.committed[req.run_id]
            raise api_error(409, "SETTLEMENT_ALREADY_COMMITTED",
                            "This settlement run has already been committed.",
                            {"run_id": req.run_id,
                             "decided_at": previous["decided_at"]})
        wanted = req.period_to - req.period_from + 1
        if wanted > settings.max_settlement_periods:
            raise api_error(413, "TOO_MANY_PERIODS",
                            f"At most {settings.max_settlement_periods} periods "
                            "in one settlement run.", {"requested": wanted})
        available = [period for period in range(req.period_from, req.period_to + 1)
                     if (req.settlement_date, period) in engine.periods]
        if not available:
            raise api_error(422, "NO_PERIODS_IN_SCOPE",
                            "No settlement period in the window is in the file.",
                            {"settlement_date": req.settlement_date.isoformat(),
                             "period_from": req.period_from,
                             "period_to": req.period_to,
                             "known_dates": [
                                 engine.policy.first_settlement_date.isoformat(),
                                 engine.policy.last_settlement_date.isoformat()]})

        par_volume = (req.par_volume_mwh if req.par_volume_mwh is not None
                      else engine.policy.par_volume_mwh)
        result = engine.settle(req.settlement_date, req.period_from,
                               req.period_to, par_volume,
                               req.apply_scarcity_pricing)
        periods = result["periods"]
        parties = result["parties"]
        prices = [row.imbalance_price_gbp_per_mwh for row in periods]
        weights = [abs(row.net_imbalance_volume_mwh) for row in periods]
        weighted = (sum(p * w for p, w in zip(prices, weights)) / sum(weights)
                    if sum(weights) > 0 else statistics.fmean(prices))
        imbalance_cash = sum(row.imbalance_cashflow_gbp for row in parties)
        residual_cash = sum(row.residual_cashflow_gbp for row in parties)

        warnings: list[str] = []
        if not req.apply_scarcity_pricing:
            warnings.append("Scarcity pricing was switched off, so a period in "
                            "which the margin was thin is priced on the actions "
                            "taken alone and understates what the energy was "
                            "worth.")
        if req.par_volume_mwh is not None:
            warnings.append(f"The price averaging reference volume was overridden "
                            f"to {par_volume} MWh, so these prices are not the "
                            "ones the code would produce.")
        over = [row for row in parties if row.credit_cover_exceeded]
        if over:
            warnings.append(f"{len(over)} parties had a single-period exposure "
                            "above their credit limit, which is a collateral call "
                            "and not a settlement problem.")
        balanced = [row for row in periods if row.system_direction == "BALANCED"]
        if balanced:
            warnings.append(f"{len(balanced)} periods had no action that reached "
                            "the stack, so the market index price stood in for an "
                            "imbalance price.")
        if abs(imbalance_cash + residual_cash) > 0.5:
            warnings.append("The run does not close: the imbalance cashflows and "
                            "the reallocated residual do not cancel.")

        response = SettlementResponse(
            request_id=req.request_id, idempotent_replay=False, mode=req.mode,
            committed=req.mode == "COMMIT", run_id=req.run_id,
            run_name=req.run_name, requested_by=req.requested_by,
            decided_at=utcnow(), settlement_date=req.settlement_date,
            period_from=req.period_from, period_to=req.period_to,
            periods_settled=len(periods), par_volume_mwh=par_volume,
            scarcity_pricing_applied=req.apply_scarcity_pricing,
            acceptances_in_scope=result["acceptances_in_scope"],
            excluded_acceptances=result["excluded"],
            periods_short=sum(1 for r in periods
                              if r.system_direction == "SHORT"),
            periods_long=sum(1 for r in periods if r.system_direction == "LONG"),
            periods_balanced=len(balanced),
            periods_priced_by_scarcity=sum(1 for r in periods
                                           if r.priced_by_scarcity),
            total_offer_volume_mwh=round(
                sum(max(0.0, r.net_imbalance_volume_mwh) for r in periods), 3),
            total_bid_volume_mwh=round(
                sum(-min(0.0, r.net_imbalance_volume_mwh) for r in periods), 3),
            total_net_imbalance_volume_mwh=round(
                sum(r.net_imbalance_volume_mwh for r in periods), 3),
            total_transmission_losses_mwh=round(
                sum(r.transmission_losses_mwh for r in periods), 3),
            volume_weighted_price_gbp_per_mwh=round(weighted, 4),
            highest_price_gbp_per_mwh=max(prices), lowest_price_gbp_per_mwh=min(
                prices),
            total_imbalance_cashflow_gbp=round(imbalance_cash, 2),
            total_residual_cashflow_gbp=round(residual_cash, 2),
            settlement_residual_gbp=round(imbalance_cash + residual_cash, 2),
            parties_over_credit_limit=len(over),
            periods=periods, parties=parties, warnings=warnings)

        if req.mode == "COMMIT":
            engine.committed[req.run_id] = {
                "decided_at": response.decided_at.isoformat(),
                "requested_by": req.requested_by,
                "settlement_date": req.settlement_date.isoformat(),
                "periods": len(periods),
                "volume_weighted_price_gbp_per_mwh":
                    response.volume_weighted_price_gbp_per_mwh,
            }

    state.idempotency.put(key, response)
    state.payloads[key] = fingerprint
    return response
