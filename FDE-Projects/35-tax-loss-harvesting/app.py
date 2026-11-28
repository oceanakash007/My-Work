"""
app.py -- Tax-Loss Harvesting & Wash-Sale Compliance
====================================================

FastAPI + Pydantic v2 engine that values every open tax lot in a household's
brokerage accounts, decides which unrealised losses may legally be harvested,
and builds a trade plan to a loss target without tripping the wash-sale rule.

* **Lot economics.** Per lot: market value, unrealised gain or loss, and the
  holding period measured from the acquisition date -- short term at 365 days or
  fewer, long term above one year (IRC 1222). Basis that the broker is not
  required to report ("noncovered" lots, acquired before the 2011 equity and 2012
  fund reporting dates) is flagged, because the taxpayer must substantiate it.
* **Wash sales (IRC 1091).** A loss is disallowed when substantially identical
  stock or securities are acquired within the 61-day window running from 30 days
  before the sale through 30 days after it. The engine scans *every* account in
  the household, including both spouses (1091 is not account-scoped) and treats
  dividend reinvestments as purchases (IRS Publication 550). Substantially
  identical means another share class of the same fund; two different funds
  tracking one index are reported as a policy flag and never silently treated as
  safe. When the replacement is bought inside a traditional or Roth IRA the loss
  is disallowed *and* no basis adjustment is available, so it is lost for good
  (Revenue Ruling 2008-5) rather than merely deferred. Where replacement shares
  are fewer than the shares sold the disallowance is pro-rated.
* **Netting and benefit.** Harvested losses net short against short and long
  against long, then cross-net; up to the filing status' cap (3,000 USD for a
  joint return) offsets ordinary income and the rest carries forward with its
  character (IRC 1211(b), 1212(b)). Benefit is valued bracket by bracket from the
  dataset's tax profile, including the 3.8 % net investment income tax (IRC 1411)
  on the part of the loss that offsets investment gains, and the state rate.
* **Plan.** Lots are picked FIFO, LIFO, HIFO or by minimum tax, every lot a wash
  sale would disallow is excluded, the plan never buys anything substantially
  identical to anything it sells, replacements respect the correlation floor and
  the allocation drift bands, and the response carries the 31-day calendar of
  dates on which repurchasing the sold security would trigger a wash sale.

Every rate and threshold lives in ``Settings`` or in the dataset's tax profile.
The figures are illustrative synthetic data; this service is not tax advice.

Endpoints
---------
GET  /api/v1/portfolio/positions   Lot-level gain/loss, wash-sale status and harvestability.
POST /api/v1/harvest/plan          Build (and optionally execute) a loss-harvesting plan.
GET  /health                       Liveness and readiness.
"""

from collections.abc import Sequence

import hashlib
import hmac
import json
import logging
import math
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
DEV_API_KEY = "dev-taxlot-key-change-me"
CENT = Decimal("0.01")


class ServiceSettings(BaseSettings):
    """Common runtime settings. Every field can be overridden with ``TAXLOT_<FIELD_NAME>``."""

    model_config = SettingsConfigDict(env_prefix="TAXLOT_", env_file=".env", extra="ignore")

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
        logging.getLogger("security").warning("Default development API key is active -- set TAXLOT_API_KEYS.")


class Settings(ServiceSettings):
    app_name: str = "Tax-Loss Harvesting & Wash-Sale Compliance"
    dataset_path: Path = BASE_DIR / "brokerage_tax_lots.json"
    # IRC 1091: 30 days before through 30 days after the sale (61 days in all).
    wash_sale_window_days: int = Field(default=30, ge=0, le=60)
    # IRC 1222: "more than one year" is long term, so 365 days or fewer is short term.
    long_term_holding_days: int = Field(default=365, ge=1, le=1095)
    # SEC Rule 15c6-1 as amended in 2024: standard settlement is T+1.
    settlement_business_days: int = Field(default=1, ge=0, le=5)
    min_harvest_loss: Decimal = Field(default=Decimal("250.00"), ge=0, le=1_000_000)
    min_after_tax_benefit: Decimal = Field(default=Decimal("50.00"), ge=0, le=1_000_000)
    trade_cost_bps: Decimal = Field(default=Decimal("3"), ge=0, le=500)
    replacement_min_correlation: float = Field(default=0.80, ge=0, le=1)
    max_trades_per_plan: int = Field(default=100, ge=1, le=500)
    max_lots_per_plan: int = Field(default=250, ge=1, le=2000)
    max_reported_exclusions: int = Field(default=300, ge=10, le=2000)
    cash_parking_symbol: str = "HVMMF"


settings = Settings()
logger = configure_logging("taxlot")

PURCHASE_TYPES = ("BUY", "DIVIDEND_REINVEST")
AUTHORITY_1091 = "IRC 1091(a); IRS Publication 550 (dividend reinvestments are purchases)"
AUTHORITY_2008_5 = "Rev. Rul. 2008-5 (replacement bought in an IRA: loss lost, no basis adjustment)"
DISCLAIMER = ("Illustrative synthetic figures. This service performs wash-sale and loss-netting "
              "arithmetic for planning only and is not tax advice.")


# =========================================================================== #
# Dataset models                                                              #
# =========================================================================== #
class AccountType(str, Enum):
    TAXABLE = "TAXABLE"
    TRADITIONAL_IRA = "TRADITIONAL_IRA"
    ROTH_IRA = "ROTH_IRA"


class Owner(str, Enum):
    PRIMARY = "PRIMARY"
    SPOUSE = "SPOUSE"


class HoldingPeriod(str, Enum):
    SHORT_TERM = "SHORT_TERM"
    LONG_TERM = "LONG_TERM"


class WashStatus(str, Enum):
    NOT_APPLICABLE = "NOT_APPLICABLE"
    CLEAR = "CLEAR"
    BLOCKED_PRIOR_PURCHASE = "BLOCKED_PRIOR_PURCHASE"
    PERMANENTLY_DISALLOWED_IRA = "PERMANENTLY_DISALLOWED_IRA"
    AT_RISK_FORWARD_WINDOW = "AT_RISK_FORWARD_WINDOW"


class LotMethod(str, Enum):
    FIFO = "FIFO"
    LIFO = "LIFO"
    HIFO = "HIFO"
    MIN_TAX = "MIN_TAX"


class Security(StrictModel):
    symbol: str = Field(pattern=r"^[A-Z]{3,5}$")
    name: str
    asset_class: str = Field(pattern=r"^[A-Z_]{3,20}$")
    index_tracked: str | None = None
    index_name: str | None = None
    substantially_identical_group: str
    expense_ratio: float = Field(ge=0, le=0.1)
    last_price: Decimal = Field(gt=0)
    next_dividend_date: date | None = None
    correlation_30d: dict[str, float]


class IdentityGroup(StrictModel):
    group_id: str
    basis: str
    symbols: list[str] = Field(min_length=1)
    wash_sale_treatment: str
    authority: str


class AccountRestrictions(StrictModel):
    do_not_sell: list[str]
    concentrated_employer_stock: str | None = None
    max_single_position_pct: float = Field(gt=0, le=1)
    note: str


class AutomaticInvestment(StrictModel):
    symbol: str
    frequency: Literal["WEEKLY", "BIWEEKLY", "MONTHLY", "QUARTERLY"]
    amount: Decimal = Field(ge=0)
    next_purchase_date: date


class Account(StrictModel):
    account_id: str = Field(pattern=r"^ACCT-[A-Z0-9-]{3,20}$")
    name: str
    account_type: AccountType
    owner: Owner
    tax_deferred: bool
    dividend_reinvestment: bool
    restrictions: AccountRestrictions
    automatic_investment: AutomaticInvestment | None = None


class Transaction(StrictModel):
    txn_id: str = Field(pattern=r"^TXN-\d{5}$")
    account_id: str
    symbol: str
    type: Literal["BUY", "SELL", "DIVIDEND_REINVEST", "DIVIDEND_CASH", "CONTRIBUTION_CASH"]
    trade_date: date
    settlement_date: date
    quantity: Decimal = Field(ge=0)
    price: Decimal = Field(ge=0)
    amount: Decimal = Field(ge=0)
    lot_id: str | None = None
    note: str

    @model_validator(mode="after")
    def _purchases_have_shares(self) -> "Transaction":
        if self.type in PURCHASE_TYPES and self.quantity <= 0:
            raise ValueError("a purchase must carry a positive quantity")
        if self.settlement_date < self.trade_date:
            raise ValueError("settlement cannot precede the trade date")
        return self


class ScheduledPurchase(StrictModel):
    schedule_id: str = Field(pattern=r"^SCH-\d{4}$")
    account_id: str
    symbol: str
    scheduled_date: date
    kind: Literal["AUTO_INVEST", "DIVIDEND_REINVEST", "IRA_CONTRIBUTION_INVESTMENT"]
    estimated_amount: Decimal = Field(ge=0)
    note: str


class Bracket(StrictModel):
    rate: Decimal = Field(ge=0, le=1)
    upper: Decimal | None = Field(default=None, gt=0)


class NetInvestmentIncomeTax(StrictModel):
    applies: bool
    rate: Decimal = Field(ge=0, le=1)
    magi_threshold: Decimal = Field(ge=0)
    statute: str


class StateTax(StrictModel):
    code: str = Field(pattern=r"^[A-Z]{2}$")
    marginal_rate: Decimal = Field(ge=0, le=1)
    capital_gains_treated_as_ordinary_income: bool
    allows_capital_loss_carryforward: bool


class RealizedYearToDate(StrictModel):
    short_term_gain: Decimal
    long_term_gain: Decimal


class Carryforward(StrictModel):
    short_term_loss: Decimal = Field(ge=0)
    long_term_loss: Decimal = Field(ge=0)


class TaxProfile(StrictModel):
    filing_status: Literal["SINGLE", "MARRIED_FILING_JOINTLY", "MARRIED_FILING_SEPARATELY",
                           "HEAD_OF_HOUSEHOLD"]
    tax_year: int = Field(ge=2000, le=2100)
    taxable_income_estimate: Decimal = Field(ge=0)
    modified_agi_estimate: Decimal = Field(ge=0)
    ordinary_income_brackets: list[Bracket] = Field(min_length=1)
    long_term_capital_gains_brackets: list[Bracket] = Field(min_length=1)
    net_investment_income_tax: NetInvestmentIncomeTax
    state: StateTax
    year_to_date_realized: RealizedYearToDate
    prior_year_carryforward: Carryforward
    ordinary_income_offset_cap: Decimal = Field(ge=0)
    disclaimer: str


class AllocationTarget(StrictModel):
    asset_class: str
    target_weight: float = Field(ge=0, le=1)
    drift_tolerance: float = Field(ge=0, le=1)


class TaxLot(StrictModel):
    lot_id: str = Field(pattern=r"^LOT-\d{5}$")
    account_id: str
    symbol: str
    acquisition_date: date
    quantity: Decimal = Field(gt=0)
    cost_per_share: Decimal = Field(gt=0)
    cost_basis_total: Decimal = Field(gt=0)
    basis_reported_by_broker: bool
    current_price: Decimal = Field(gt=0)
    acquisition_type: Literal["BUY", "DIVIDEND_REINVEST", "REPLACEMENT_PURCHASE"]
    synthetic_scenario: str | None = None
    synthetic_same_index_purchase: bool = False


# =========================================================================== #
# Output models                                                               #
# =========================================================================== #
class ReplacementPurchaseView(BaseModel):
    source: Literal["TRANSACTION", "SCHEDULED"]
    reference_id: str
    account_id: str
    account_type: AccountType
    owner: Owner
    tax_deferred: bool
    symbol: str
    substantially_identical_group: str
    kind: str
    event_date: date
    days_from_sale: int
    quantity: Decimal
    same_symbol: bool


class WashSaleView(BaseModel):
    status: WashStatus
    window_start: date
    window_end: date
    prior_replacement_shares: Decimal
    forward_scheduled_shares: Decimal
    disallowed_shares: Decimal
    disallowed_loss: Decimal
    allowed_loss: Decimal
    permanently_disallowed: bool
    replacement_purchases: list[ReplacementPurchaseView]
    same_index_purchases: list[ReplacementPurchaseView]
    flags: list[str]
    authority: str


class LotView(BaseModel):
    lot_id: str
    account_id: str
    account_name: str
    account_type: AccountType
    owner: Owner
    tax_deferred: bool
    symbol: str
    security_name: str
    asset_class: str
    index_tracked: str | None
    substantially_identical_group: str
    acquisition_date: date
    days_held: int
    holding_period: HoldingPeriod
    quantity: Decimal
    cost_per_share: Decimal
    cost_basis_total: Decimal
    basis_reported_by_broker: bool
    current_price: Decimal
    market_value: Decimal
    unrealized_gain_loss: Decimal
    unrealized_pct: float
    is_loss: bool
    wash_sale: WashSaleView
    estimated_trade_cost: Decimal
    after_tax_benefit: Decimal
    harvestable: bool
    blocking_reasons: list[str]
    restrictions: list[str]
    policy_flags: list[str]


class PositionView(BaseModel):
    account_id: str
    symbol: str
    security_name: str
    asset_class: str
    lots: int
    quantity: Decimal
    cost_basis_total: Decimal
    market_value: Decimal
    unrealized_gain_loss: Decimal
    harvestable_loss: Decimal
    wash_blocked_loss: Decimal


class PositionsPage(BaseModel):
    as_of: date
    data: list[LotView]
    positions: list[PositionView]
    pagination: PageMeta
    summary: dict[str, Any]
    disclaimer: str


class HarvestPlanRequest(StrictModel):
    request_id: uuid.UUID
    mode: Literal["PLAN", "EXECUTE"] = "PLAN"
    target_loss: Decimal | None = Field(default=None, gt=0, max_digits=14, decimal_places=2)
    lot_selection_method: LotMethod = LotMethod.HIFO
    lot_ids: list[str] | None = Field(default=None, max_length=200)
    account_ids: list[str] | None = Field(default=None, max_length=10)
    symbols: list[str] | None = Field(default=None, max_length=50)
    exclude_symbols: list[str] | None = Field(default=None, max_length=50)
    holding_period: HoldingPeriod | None = None
    max_trades: int | None = Field(default=None, ge=1, le=500)
    allow_partial_lots: bool = True
    respect_drift_tolerance: bool = True
    replacement_policy: Literal["AVOID_SAME_INDEX", "ALLOW_SAME_INDEX_FLAGGED"] = "AVOID_SAME_INDEX"
    min_loss_override: Decimal | None = Field(default=None, ge=0, max_digits=12, decimal_places=2)
    note: str | None = Field(default=None, max_length=240)

    @field_validator("symbols", "exclude_symbols")
    @classmethod
    def _upper(cls, value: list[str] | None) -> list[str] | None:
        return [v.upper() for v in value] if value else value

    @model_validator(mode="after")
    def _scope(self) -> "HarvestPlanRequest":
        if self.lot_ids is not None and len(self.lot_ids) != len(set(self.lot_ids)):
            raise ValueError("lot_ids must be unique")
        if self.lot_ids is None and self.target_loss is None and self.symbols is None \
                and self.account_ids is None:
            raise ValueError("provide target_loss, lot_ids, account_ids or symbols to scope the plan")
        return self


class HarvestTrade(BaseModel):
    trade_id: str
    action: Literal["SELL"]
    account_id: str
    account_name: str
    symbol: str
    security_name: str
    asset_class: str
    lot_id: str
    acquisition_date: date
    days_held: int
    holding_period: HoldingPeriod
    quantity: Decimal
    full_lot: bool
    price: Decimal
    proceeds: Decimal
    cost_basis: Decimal
    realized_loss: Decimal
    basis_reported_by_broker: bool
    estimated_trade_cost: Decimal
    after_tax_benefit: Decimal
    trade_date: date
    settlement_date: date
    wash_sale_status: WashStatus
    flags: list[str]


class ReplacementTrade(BaseModel):
    trade_id: str
    action: Literal["BUY"]
    account_id: str
    replaces_symbol: str
    replaces_group: str
    symbol: str
    security_name: str
    asset_class: str
    index_tracked: str | None
    substantially_identical: bool
    same_index_as_sold: bool
    correlation_30d: float | None
    expense_ratio: float
    quantity: Decimal
    price: Decimal
    amount: Decimal
    trade_date: date
    settlement_date: date
    policy_flags: list[str]
    blocks_existing_loss_lots: list[str]


class BenefitComponent(BaseModel):
    bucket: str
    loss_amount: Decimal
    federal_rate: Decimal
    state_rate: Decimal
    niit_rate: Decimal
    federal_benefit: Decimal
    state_benefit: Decimal
    niit_benefit: Decimal
    benefit: Decimal


class NettingView(BaseModel):
    ytd_short_term_gain: Decimal
    ytd_long_term_gain: Decimal
    prior_carryforward_short: Decimal
    prior_carryforward_long: Decimal
    harvested_short_term_loss: Decimal
    harvested_long_term_loss: Decimal
    available_short_term_loss: Decimal
    available_long_term_loss: Decimal
    short_loss_against_short_gain: Decimal
    long_loss_against_long_gain: Decimal
    short_loss_against_long_gain: Decimal
    long_loss_against_short_gain: Decimal
    net_capital_loss: Decimal
    ordinary_income_offset: Decimal
    ordinary_income_offset_cap: Decimal
    carryforward_short_next_year: Decimal
    carryforward_long_next_year: Decimal
    remaining_short_term_gain: Decimal
    remaining_long_term_gain: Decimal
    reconciles: bool
    authority: str


class TaxBenefitView(BaseModel):
    federal_ordinary_marginal_rate: Decimal
    federal_long_term_rate: Decimal
    net_investment_income_tax_rate: Decimal
    state_marginal_rate: Decimal
    short_term_effective_rate: Decimal
    long_term_effective_rate: Decimal
    components: list[BenefitComponent]
    federal_benefit: Decimal
    state_benefit: Decimal
    niit_benefit: Decimal
    total_current_year_benefit: Decimal
    estimated_trade_costs: Decimal
    net_benefit: Decimal
    deferred_benefit_on_carryforward: Decimal


class WashCalendarEntry(BaseModel):
    substantially_identical_group: str
    symbols_in_group: list[str]
    symbols_sold: list[str]
    sale_date: date
    blocked_from: date
    blocked_through: date
    clear_to_repurchase_on: date
    blocked_dates: list[date]
    trading_days_blocked: int
    scheduled_purchases_to_suspend: list[str]
    authority: str


class ExclusionView(BaseModel):
    lot_id: str
    account_id: str
    symbol: str
    holding_period: HoldingPeriod
    unrealized_loss: Decimal
    reasons: list[str]
    wash_sale_status: WashStatus


class AllocationClassView(BaseModel):
    asset_class: str
    target_weight: float
    drift_tolerance: float
    weight_before: float
    weight_after: float
    drift_before: float
    drift_after: float
    within_tolerance_before: bool
    within_tolerance_after: bool


class HarvestPlanResponse(BaseModel):
    request_id: uuid.UUID
    idempotent_replay: bool
    mode: Literal["PLAN", "EXECUTE"]
    executed: bool
    as_of: date
    trade_date: date
    settlement_date: date
    lot_selection_method: LotMethod
    target_loss: Decimal | None
    realized_short_term_loss: Decimal
    realized_long_term_loss: Decimal
    realized_loss_total: Decimal
    target_met: bool
    shortfall: Decimal
    trades: list[HarvestTrade]
    replacements: list[ReplacementTrade]
    netting: NettingView
    tax_benefit: TaxBenefitView
    wash_sale_calendar: list[WashCalendarEntry]
    excluded_lots: list[ExclusionView]
    exclusion_counts: dict[str, int]
    allocation: list[AllocationClassView]
    policy_flags: list[str]
    disclaimer: str


# =========================================================================== #
# Tax arithmetic                                                              #
# =========================================================================== #
def bracket_rate(brackets: list[Bracket], income: Decimal) -> Decimal:
    """Marginal rate of the bracket that contains ``income`` (open top bracket)."""
    for bracket in brackets:
        if bracket.upper is None or income <= bracket.upper:
            return bracket.rate
    return brackets[-1].rate


class EffectiveRates(BaseModel):
    ordinary: Decimal
    long_term: Decimal
    niit: Decimal
    state: Decimal
    short_term_effective: Decimal
    long_term_effective: Decimal
    ordinary_offset_effective: Decimal


def effective_rates(profile: TaxProfile) -> EffectiveRates:
    ordinary = bracket_rate(profile.ordinary_income_brackets, profile.taxable_income_estimate)
    long_term = bracket_rate(profile.long_term_capital_gains_brackets, profile.taxable_income_estimate)
    niit = profile.net_investment_income_tax.rate if profile.net_investment_income_tax.applies \
        and profile.modified_agi_estimate > profile.net_investment_income_tax.magi_threshold \
        else Decimal("0")
    state = profile.state.marginal_rate
    return EffectiveRates(
        ordinary=ordinary, long_term=long_term, niit=niit, state=state,
        short_term_effective=ordinary + state + niit,
        long_term_effective=long_term + state + niit,
        # The capital-loss deduction against ordinary income does not reduce net investment
        # income below zero, so no NIIT benefit attaches to the 3,000 USD offset.
        ordinary_offset_effective=ordinary + state)


def net_capital_losses(profile: TaxProfile, harvested_short: Decimal,
                       harvested_long: Decimal) -> NettingView:
    """IRC 1211(b) and 1212(b): net by character, cross-net, then offset ordinary income."""
    short_gain = max(Decimal("0"), profile.year_to_date_realized.short_term_gain)
    long_gain = max(Decimal("0"), profile.year_to_date_realized.long_term_gain)
    available_short = harvested_short + profile.prior_year_carryforward.short_term_loss
    available_long = harvested_long + profile.prior_year_carryforward.long_term_loss
    short_vs_short = min(available_short, short_gain)
    long_vs_long = min(available_long, long_gain)
    short_left = available_short - short_vs_short
    long_left = available_long - long_vs_long
    short_gain_left = short_gain - short_vs_short
    long_gain_left = long_gain - long_vs_long
    short_vs_long = min(short_left, long_gain_left)
    short_left -= short_vs_long
    long_gain_left -= short_vs_long
    long_vs_short = min(long_left, short_gain_left)
    long_left -= long_vs_short
    short_gain_left -= long_vs_short
    net_loss = short_left + long_left
    cap = profile.ordinary_income_offset_cap
    offset = min(cap, net_loss)
    # 1212(b)(2): the ordinary-income deduction is treated as absorbing short-term loss first.
    from_short = min(short_left, offset)
    from_long = offset - from_short
    carry_short = short_left - from_short
    carry_long = long_left - from_long
    reconciles = (available_short + available_long
                  == short_vs_short + long_vs_long + short_vs_long + long_vs_short
                  + offset + carry_short + carry_long)
    return NettingView(
        ytd_short_term_gain=money(short_gain), ytd_long_term_gain=money(long_gain),
        prior_carryforward_short=money(profile.prior_year_carryforward.short_term_loss),
        prior_carryforward_long=money(profile.prior_year_carryforward.long_term_loss),
        harvested_short_term_loss=money(harvested_short), harvested_long_term_loss=money(harvested_long),
        available_short_term_loss=money(available_short), available_long_term_loss=money(available_long),
        short_loss_against_short_gain=money(short_vs_short),
        long_loss_against_long_gain=money(long_vs_long),
        short_loss_against_long_gain=money(short_vs_long),
        long_loss_against_short_gain=money(long_vs_short),
        net_capital_loss=money(net_loss), ordinary_income_offset=money(offset),
        ordinary_income_offset_cap=money(cap),
        carryforward_short_next_year=money(carry_short),
        carryforward_long_next_year=money(carry_long),
        remaining_short_term_gain=money(short_gain_left),
        remaining_long_term_gain=money(long_gain_left), reconciles=reconciles,
        authority="IRC 1211(b) annual limit; IRC 1212(b) carryover with character preserved")


def _component(bucket: str, amount: Decimal, federal: Decimal, state: Decimal,
               niit: Decimal) -> BenefitComponent:
    federal_benefit = money(amount * federal)
    state_benefit = money(amount * state)
    niit_benefit = money(amount * niit)
    return BenefitComponent(bucket=bucket, loss_amount=money(amount), federal_rate=federal,
                            state_rate=state, niit_rate=niit, federal_benefit=federal_benefit,
                            state_benefit=state_benefit, niit_benefit=niit_benefit,
                            benefit=federal_benefit + state_benefit + niit_benefit)


def tax_benefit(profile: TaxProfile, rates: EffectiveRates, netting: NettingView,
                trade_costs: Decimal) -> TaxBenefitView:
    """Value each netting bucket at the rate of the income it displaces."""
    against_gains = (netting.short_loss_against_short_gain + netting.long_loss_against_long_gain
                     + netting.short_loss_against_long_gain + netting.long_loss_against_short_gain)
    magi_excess = max(Decimal("0"), profile.modified_agi_estimate
                      - profile.net_investment_income_tax.magi_threshold)
    coverage = Decimal("1")
    if rates.niit > 0 and against_gains > 0:
        coverage = min(Decimal("1"), magi_excess / against_gains)
    niit_rate = (rates.niit * coverage).quantize(Decimal("0.000001"), rounding=ROUND_HALF_UP)
    components = [
        _component("SHORT_TERM_LOSS_VS_SHORT_TERM_GAIN", netting.short_loss_against_short_gain,
                   rates.ordinary, rates.state, niit_rate),
        _component("LONG_TERM_LOSS_VS_LONG_TERM_GAIN", netting.long_loss_against_long_gain,
                   rates.long_term, rates.state, niit_rate),
        _component("SHORT_TERM_LOSS_VS_LONG_TERM_GAIN", netting.short_loss_against_long_gain,
                   rates.long_term, rates.state, niit_rate),
        _component("LONG_TERM_LOSS_VS_SHORT_TERM_GAIN", netting.long_loss_against_short_gain,
                   rates.ordinary, rates.state, niit_rate),
        _component("ORDINARY_INCOME_OFFSET", netting.ordinary_income_offset,
                   rates.ordinary, rates.state, Decimal("0")),
    ]
    federal = sum((c.federal_benefit for c in components), Decimal("0"))
    state_total = sum((c.state_benefit for c in components), Decimal("0"))
    niit_total = sum((c.niit_benefit for c in components), Decimal("0"))
    total = federal + state_total + niit_total
    deferred = money(netting.carryforward_short_next_year * rates.short_term_effective
                     + netting.carryforward_long_next_year * rates.long_term_effective)
    return TaxBenefitView(
        federal_ordinary_marginal_rate=rates.ordinary, federal_long_term_rate=rates.long_term,
        net_investment_income_tax_rate=rates.niit, state_marginal_rate=rates.state,
        short_term_effective_rate=rates.short_term_effective,
        long_term_effective_rate=rates.long_term_effective, components=components,
        federal_benefit=money(federal), state_benefit=money(state_total),
        niit_benefit=money(niit_total), total_current_year_benefit=money(total),
        estimated_trade_costs=money(trade_costs), net_benefit=money(total - trade_costs),
        deferred_benefit_on_carryforward=deferred)


def business_days_forward(start: date, days: int) -> date:
    """Add whole business days (weekends skipped; exchange holidays are out of scope)."""
    day = start
    added = 0
    while added < days:
        day = day + timedelta(days=1)
        if day.weekday() < 5:
            added += 1
    return day


# =========================================================================== #
# Household engine                                                            #
# =========================================================================== #
class PurchaseEvent(BaseModel):
    source: Literal["TRANSACTION", "SCHEDULED"]
    reference_id: str
    account_id: str
    symbol: str
    group: str
    index_tracked: str | None
    kind: str
    event_date: date
    quantity: Decimal
    lot_id: str | None


class Household:
    def __init__(self, securities: list[Security], identical: list[IdentityGroup],
                 similar: list[IdentityGroup], accounts: list[Account],
                 transactions: list[Transaction], scheduled: list[ScheduledPurchase],
                 lots: list[TaxLot], profile: TaxProfile, allocation: list[AllocationTarget],
                 metadata: dict[str, Any], as_of: date) -> None:
        self.lock = threading.RLock()
        self.metadata = metadata
        self.as_of = as_of
        self.securities = {s.symbol: s for s in securities}
        self.identical_groups = {g.group_id: g for g in identical}
        self.similar_groups = {g.group_id: g for g in similar}
        self.accounts = {a.account_id: a for a in accounts}
        self.profile = profile
        self.allocation = {a.asset_class: a for a in allocation}
        self.rates = effective_rates(profile)
        self.transactions = list(transactions)
        self.scheduled = list(scheduled)
        self.lots: dict[str, TaxLot] = {}
        self.sold_lot_ids: set[str] = set()
        self.executed_trades: list[dict[str, Any]] = []
        self.repurchase_blocks: dict[str, dict[str, Any]] = {}
        self._sequence = 0
        for lot in lots:
            if lot.lot_id in self.lots:
                raise ValueError(f"duplicate lot {lot.lot_id}")
            if lot.account_id not in self.accounts:
                raise ValueError(f"{lot.lot_id}: unknown account {lot.account_id}")
            if lot.symbol not in self.securities:
                raise ValueError(f"{lot.lot_id}: unknown security {lot.symbol}")
            self.lots[lot.lot_id] = lot
        for txn in self.transactions:
            if txn.account_id not in self.accounts or txn.symbol not in self.securities:
                raise ValueError(f"{txn.txn_id}: unknown account or security")
        for row in self.scheduled:
            if row.account_id not in self.accounts or row.symbol not in self.securities:
                raise ValueError(f"{row.schedule_id}: unknown account or security")
        self.reindex()

    # -- indexes ----------------------------------------------------------- #
    def reindex(self) -> None:
        """Index every acquisition (settled or scheduled) by substantially-identical group."""
        by_group: dict[str, list[PurchaseEvent]] = defaultdict(list)
        by_index: dict[str, list[PurchaseEvent]] = defaultdict(list)
        for txn in self.transactions:
            if txn.type not in PURCHASE_TYPES:
                continue
            sec = self.securities[txn.symbol]
            event = PurchaseEvent(source="TRANSACTION", reference_id=txn.txn_id,
                                  account_id=txn.account_id, symbol=txn.symbol,
                                  group=sec.substantially_identical_group,
                                  index_tracked=sec.index_tracked, kind=txn.type,
                                  event_date=txn.trade_date, quantity=txn.quantity,
                                  lot_id=txn.lot_id)
            by_group[event.group].append(event)
            if sec.index_tracked:
                by_index[sec.index_tracked].append(event)
        for row in self.scheduled:
            sec = self.securities[row.symbol]
            quantity = (row.estimated_amount / sec.last_price).quantize(
                Decimal("0.0001"), rounding=ROUND_HALF_UP)
            event = PurchaseEvent(source="SCHEDULED", reference_id=row.schedule_id,
                                  account_id=row.account_id, symbol=row.symbol,
                                  group=sec.substantially_identical_group,
                                  index_tracked=sec.index_tracked, kind=row.kind,
                                  event_date=row.scheduled_date, quantity=quantity, lot_id=None)
            by_group[event.group].append(event)
            if sec.index_tracked:
                by_index[sec.index_tracked].append(event)
        self.purchases_by_group = by_group
        self.purchases_by_index = by_index
        values: dict[str, Decimal] = defaultdict(Decimal)
        for lot in self.lots.values():
            values[self.securities[lot.symbol].asset_class] += money(lot.current_price * lot.quantity)
        self.class_values = dict(values)
        self.portfolio_value = sum(values.values(), Decimal("0"))

    def next_id(self, prefix: str) -> str:
        self._sequence += 1
        return f"{prefix}-{self._sequence:05d}"

    def group_of(self, symbol: str) -> str:
        return self.securities[symbol].substantially_identical_group

    def symbols_in_group(self, group: str) -> list[str]:
        if group in self.identical_groups:
            return list(self.identical_groups[group].symbols)
        return sorted(s for s, sec in self.securities.items()
                      if sec.substantially_identical_group == group)

    def restrictions_for(self, lot: TaxLot) -> list[str]:
        account = self.accounts[lot.account_id]
        flags: list[str] = []
        if lot.symbol in account.restrictions.do_not_sell:
            flags.append("DO_NOT_SELL")
        if account.restrictions.concentrated_employer_stock == lot.symbol:
            flags.append("CONCENTRATED_EMPLOYER_STOCK_RESTRICTED")
        if account.tax_deferred:
            flags.append("TAX_DEFERRED_ACCOUNT")
        if not lot.basis_reported_by_broker:
            flags.append("BASIS_NOT_BROKER_REPORTED")
        return flags

    # -- wash sale --------------------------------------------------------- #
    def _event_view(self, event: PurchaseEvent, sale_date: date, symbol: str) -> ReplacementPurchaseView:
        account = self.accounts[event.account_id]
        return ReplacementPurchaseView(
            source=event.source, reference_id=event.reference_id, account_id=event.account_id,
            account_type=account.account_type, owner=account.owner,
            tax_deferred=account.tax_deferred, symbol=event.symbol,
            substantially_identical_group=event.group, kind=event.kind,
            event_date=event.event_date, days_from_sale=(event.event_date - sale_date).days,
            quantity=event.quantity, same_symbol=event.symbol == symbol)

    def assess_wash_sale(self, lot: TaxLot, sale_date: date, loss: Decimal) -> WashSaleView:
        """IRC 1091 status of selling ``lot`` on ``sale_date``, household-wide."""
        window = timedelta(days=settings.wash_sale_window_days)
        start, end = sale_date - window, sale_date + window
        group = self.group_of(lot.symbol)
        events = [e for e in self.purchases_by_group.get(group, [])
                  if start <= e.event_date <= end and e.lot_id != lot.lot_id]
        prior = [e for e in events if e.event_date <= sale_date]
        forward = [e for e in events if e.event_date > sale_date]
        ira_prior = [e for e in prior if self.accounts[e.account_id].tax_deferred]
        ira_forward = [e for e in forward if self.accounts[e.account_id].tax_deferred]
        prior_shares = sum((e.quantity for e in prior), Decimal("0"))
        forward_shares = sum((e.quantity for e in forward), Decimal("0"))
        index_events: list[PurchaseEvent] = []
        sec = self.securities[lot.symbol]
        if sec.index_tracked:
            index_events = [e for e in self.purchases_by_index.get(sec.index_tracked, [])
                            if start <= e.event_date <= end and e.group != group]
        flags: list[str] = []
        authority = AUTHORITY_1091
        if loss <= 0:
            status = WashStatus.NOT_APPLICABLE
            disallowed_shares = Decimal("0")
            disallowed_loss = Decimal("0.00")
            allowed_loss = Decimal("0.00")
        else:
            disallowed_shares = min(lot.quantity, prior_shares)
            disallowed_loss = money(loss * disallowed_shares / lot.quantity)
            allowed_loss = money(loss) - disallowed_loss
            if ira_prior:
                status = WashStatus.PERMANENTLY_DISALLOWED_IRA
                flags.append("IRA_REPLACEMENT_NO_BASIS_ADJUSTMENT")
                authority = f"{AUTHORITY_1091}; {AUTHORITY_2008_5}"
            elif prior:
                status = WashStatus.BLOCKED_PRIOR_PURCHASE
                flags.append("LOSS_DEFERRED_INTO_REPLACEMENT_BASIS")
            elif forward:
                status = WashStatus.AT_RISK_FORWARD_WINDOW
                flags.append("SUSPEND_THE_SCHEDULED_PURCHASE_OR_THE_LOSS_IS_DISALLOWED")
            else:
                status = WashStatus.CLEAR
            if ira_forward and not ira_prior:
                flags.append("FORWARD_IRA_PURCHASE_WOULD_PERMANENTLY_DISALLOW")
                authority = f"{AUTHORITY_1091}; {AUTHORITY_2008_5}"
            if Decimal("0") < disallowed_shares < lot.quantity:
                flags.append("PARTIAL_WASH_SALE_PRO_RATED")
            if any(self.accounts[e.account_id].owner == Owner.SPOUSE for e in prior + forward):
                flags.append("SPOUSE_ACCOUNT_REPLACEMENT")
            if any(e.kind == "DIVIDEND_REINVEST" for e in prior + forward):
                flags.append("DIVIDEND_REINVESTMENT_COUNTS_AS_A_PURCHASE")
            if index_events:
                flags.append("SAME_INDEX_PURCHASE_IN_WINDOW_NOT_SUBSTANTIALLY_IDENTICAL")
        return WashSaleView(
            status=status, window_start=start, window_end=end,
            prior_replacement_shares=prior_shares, forward_scheduled_shares=forward_shares,
            disallowed_shares=disallowed_shares, disallowed_loss=disallowed_loss,
            allowed_loss=allowed_loss, permanently_disallowed=bool(ira_prior and loss > 0),
            replacement_purchases=[self._event_view(e, sale_date, lot.symbol)
                                   for e in sorted(events, key=lambda e: e.event_date)],
            same_index_purchases=[self._event_view(e, sale_date, lot.symbol)
                                  for e in sorted(index_events, key=lambda e: e.event_date)],
            flags=flags, authority=authority)

    # -- lot view ---------------------------------------------------------- #
    def lot_view(self, lot: TaxLot, today: date, min_loss: Decimal) -> LotView:
        sec = self.securities[lot.symbol]
        account = self.accounts[lot.account_id]
        market = money(lot.current_price * lot.quantity)
        unrealized = market - lot.cost_basis_total
        days_held = (today - lot.acquisition_date).days
        period = HoldingPeriod.SHORT_TERM if days_held <= settings.long_term_holding_days \
            else HoldingPeriod.LONG_TERM
        loss = -unrealized if unrealized < 0 else Decimal("0.00")
        wash = self.assess_wash_sale(lot, today, loss)
        rate = self.rates.short_term_effective if period == HoldingPeriod.SHORT_TERM \
            else self.rates.long_term_effective
        trade_cost = money(market * settings.trade_cost_bps / Decimal("10000"))
        benefit = money(wash.allowed_loss * rate) - trade_cost
        restrictions = self.restrictions_for(lot)
        reasons: list[str] = []
        if loss <= 0:
            reasons.append("NOT_A_LOSS")
        if account.tax_deferred:
            reasons.append("TAX_DEFERRED_ACCOUNT_LOSS_NOT_DEDUCTIBLE")
        if "DO_NOT_SELL" in restrictions:
            reasons.append("DO_NOT_SELL")
        if "CONCENTRATED_EMPLOYER_STOCK_RESTRICTED" in restrictions:
            reasons.append("CONCENTRATED_EMPLOYER_STOCK_RESTRICTED")
        if wash.status == WashStatus.PERMANENTLY_DISALLOWED_IRA:
            reasons.append("WASH_IRA_REPLACEMENT_PERMANENT")
        elif wash.status == WashStatus.BLOCKED_PRIOR_PURCHASE:
            reasons.append("WASH_BLOCKED_PRIOR_PURCHASE")
        elif wash.status == WashStatus.AT_RISK_FORWARD_WINDOW:
            reasons.append("WASH_FORWARD_WINDOW_SCHEDULED")
        if loss > 0 and wash.allowed_loss < min_loss:
            reasons.append("LOSS_BELOW_MINIMUM")
        if loss > 0 and benefit < settings.min_after_tax_benefit:
            reasons.append("BENEFIT_BELOW_MINIMUM")
        if lot.lot_id in self.sold_lot_ids and lot.lot_id not in self.lots:
            reasons.append("ALREADY_SOLD")
        policy = [f for f in wash.flags
                  if f.startswith("SAME_INDEX") or f.startswith("FORWARD_IRA")]
        return LotView(
            lot_id=lot.lot_id, account_id=lot.account_id, account_name=account.name,
            account_type=account.account_type, owner=account.owner,
            tax_deferred=account.tax_deferred, symbol=lot.symbol, security_name=sec.name,
            asset_class=sec.asset_class, index_tracked=sec.index_tracked,
            substantially_identical_group=sec.substantially_identical_group,
            acquisition_date=lot.acquisition_date, days_held=days_held, holding_period=period,
            quantity=lot.quantity, cost_per_share=lot.cost_per_share,
            cost_basis_total=lot.cost_basis_total,
            basis_reported_by_broker=lot.basis_reported_by_broker,
            current_price=lot.current_price, market_value=market, unrealized_gain_loss=unrealized,
            unrealized_pct=round(float(unrealized / lot.cost_basis_total) * 100, 3),
            is_loss=loss > 0, wash_sale=wash, estimated_trade_cost=trade_cost,
            after_tax_benefit=benefit, harvestable=not reasons, blocking_reasons=reasons,
            restrictions=restrictions, policy_flags=policy)

    # -- replacement selection --------------------------------------------- #
    def pick_replacement(self, lot: TaxLot, forbidden_groups: set[str],
                         policy: str) -> tuple[Security | None, list[str]]:
        """Highest-correlation same-asset-class security that is not substantially identical."""
        sec = self.securities[lot.symbol]
        account = self.accounts[lot.account_id]
        flags: list[str] = []
        candidates: list[tuple[float, int, float, str]] = []
        for other in self.securities.values():
            if other.symbol == lot.symbol or other.asset_class != sec.asset_class:
                continue
            if other.substantially_identical_group == sec.substantially_identical_group:
                continue
            if other.substantially_identical_group in forbidden_groups:
                continue
            if other.symbol in account.restrictions.do_not_sell:
                continue
            if other.substantially_identical_group in self.repurchase_blocks:
                continue
            same_index = bool(sec.index_tracked) and other.index_tracked == sec.index_tracked
            if same_index and policy == "AVOID_SAME_INDEX":
                continue
            correlation = sec.correlation_30d.get(other.symbol, 0.0)
            if correlation < settings.replacement_min_correlation:
                continue
            blocks = sum(1 for other_lot in self.lots.values()
                         if other_lot.symbol == other.symbol
                         and money(other_lot.current_price * other_lot.quantity) < other_lot.cost_basis_total)
            candidates.append((-correlation, blocks, other.expense_ratio, other.symbol))
        if not candidates:
            cash = self.securities.get(settings.cash_parking_symbol)
            if cash is None:
                return None, ["NO_ELIGIBLE_REPLACEMENT"]
            return cash, ["PARKED_IN_CASH_UNTIL_THE_WINDOW_CLEARS"]
        candidates.sort()
        chosen = self.securities[candidates[0][3]]
        if bool(sec.index_tracked) and chosen.index_tracked == sec.index_tracked:
            flags.append("REPLACEMENT_TRACKS_THE_SAME_INDEX_POLICY_REVIEW_REQUIRED")
        return chosen, flags


# =========================================================================== #
# Harvest planning                                                            #
# =========================================================================== #
def order_key(method: LotMethod, view: LotView) -> Sequence[Any]:
    if method == LotMethod.FIFO:
        return (view.acquisition_date.toordinal(), view.lot_id)
    if method == LotMethod.LIFO:
        return (-view.acquisition_date.toordinal(), view.lot_id)
    if method == LotMethod.HIFO:
        return (-view.cost_per_share, view.lot_id)
    density = view.after_tax_benefit / view.market_value if view.market_value > 0 else Decimal("0")
    return (-density, -view.after_tax_benefit, view.lot_id)


def allocation_views(hh: Household, before: dict[str, Decimal], after: dict[str, Decimal],
                     total: Decimal) -> list[AllocationClassView]:
    rows: list[AllocationClassView] = []
    for asset_class, target in sorted(hh.allocation.items()):
        weight_before = float(before.get(asset_class, Decimal("0")) / total) if total > 0 else 0.0
        weight_after = float(after.get(asset_class, Decimal("0")) / total) if total > 0 else 0.0
        drift_before = weight_before - target.target_weight
        drift_after = weight_after - target.target_weight
        rows.append(AllocationClassView(
            asset_class=asset_class, target_weight=target.target_weight,
            drift_tolerance=target.drift_tolerance, weight_before=round(weight_before, 6),
            weight_after=round(weight_after, 6), drift_before=round(drift_before, 6),
            drift_after=round(drift_after, 6),
            within_tolerance_before=abs(drift_before) <= target.drift_tolerance + 1e-12,
            within_tolerance_after=abs(drift_after) <= target.drift_tolerance + 1e-12))
    return rows


def drift_breaches(hh: Household, before: dict[str, Decimal], after: dict[str, Decimal],
                   total: Decimal) -> list[tuple[float, str, bool]]:
    """Classes outside their band after the plan and no closer to target than before."""
    out: list[tuple[float, str, bool]] = []
    if total <= 0:
        return out
    for asset_class, target in hh.allocation.items():
        weight_before = float(before.get(asset_class, Decimal("0")) / total)
        weight_after = float(after.get(asset_class, Decimal("0")) / total)
        drift_before = weight_before - target.target_weight
        drift_after = weight_after - target.target_weight
        if abs(drift_after) <= target.drift_tolerance + 1e-12:
            continue
        if abs(drift_after) <= abs(drift_before) + 1e-12:
            continue  # already outside the band but moving back toward target
        out.append((abs(drift_after) - target.drift_tolerance, asset_class, drift_after < 0))
    out.sort(reverse=True)
    return out


class Selection(BaseModel):
    view: LotView
    quantity: Decimal
    full_lot: bool
    cost_basis: Decimal
    proceeds: Decimal
    realized_loss: Decimal
    trade_cost: Decimal
    benefit: Decimal
    replacement_symbol: str | None = None
    replacement_flags: list[str] = Field(default_factory=list)


def build_plan(hh: Household, req: HarvestPlanRequest, today: date) -> dict[str, Any]:
    """Select lots, choose replacements, enforce drift bands. Mutates nothing."""
    min_loss = req.min_loss_override if req.min_loss_override is not None else settings.min_harvest_loss
    if req.lot_ids is not None:
        unknown = [lid for lid in req.lot_ids if lid not in hh.lots and lid not in hh.sold_lot_ids]
        if unknown:
            raise api_error(404, "LOT_NOT_FOUND", "Unknown lot ids.", {"unknown": unknown[:20]})
        sold = [lid for lid in req.lot_ids if lid not in hh.lots]
        if sold:
            raise api_error(409, "LOT_ALREADY_SOLD", "Those lots have already been sold.",
                            {"sold": sold[:20]})
        candidates = [hh.lots[lid] for lid in req.lot_ids]
    else:
        candidates = list(hh.lots.values())
    if req.account_ids:
        unknown_accounts = [a for a in req.account_ids if a not in hh.accounts]
        if unknown_accounts:
            raise api_error(404, "ACCOUNT_NOT_FOUND", "Unknown account ids.",
                            {"unknown": unknown_accounts})
        candidates = [lot for lot in candidates if lot.account_id in set(req.account_ids)]
    if req.symbols:
        unknown_symbols = [s for s in req.symbols if s not in hh.securities]
        if unknown_symbols:
            raise api_error(404, "SECURITY_NOT_FOUND", "Unknown symbols.",
                            {"unknown": unknown_symbols})
        candidates = [lot for lot in candidates if lot.symbol in set(req.symbols)]
    if req.exclude_symbols:
        candidates = [lot for lot in candidates if lot.symbol not in set(req.exclude_symbols)]
    if not candidates:
        raise api_error(404, "NO_LOTS_IN_SCOPE", "No tax lots match the requested scope.")
    if len(candidates) > settings.max_lots_per_plan:
        raise api_error(413, "TOO_MANY_LOTS",
                        f"At most {settings.max_lots_per_plan} lots per plan; narrow the scope.",
                        {"lots_in_scope": len(candidates)})

    views = [hh.lot_view(lot, today, min_loss) for lot in candidates]
    if req.holding_period is not None:
        views = [v for v in views if v.holding_period == req.holding_period]
    exclusions: dict[str, list[str]] = {}
    harvestable: list[LotView] = []
    for view in views:
        if view.harvestable:
            harvestable.append(view)
        elif view.is_loss:
            exclusions[view.lot_id] = list(view.blocking_reasons)
    harvestable.sort(key=lambda v: order_key(req.lot_selection_method, v))

    max_trades = min(req.max_trades or settings.max_trades_per_plan, settings.max_trades_per_plan)
    selections: list[Selection] = []
    cumulative = Decimal("0.00")
    for view in harvestable:
        if len(selections) >= max_trades:
            exclusions[view.lot_id] = ["MAX_TRADES_REACHED"]
            continue
        if req.target_loss is not None and cumulative >= req.target_loss:
            exclusions[view.lot_id] = ["TARGET_LOSS_ALREADY_MET"]
            continue
        lot = hh.lots[view.lot_id]
        quantity, full_lot = lot.quantity, True
        if req.target_loss is not None and req.allow_partial_lots:
            needed = req.target_loss - cumulative
            per_share = lot.cost_per_share - lot.current_price
            if per_share > 0 and view.wash_sale.allowed_loss > needed:
                partial = (needed / per_share).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)
                partial = min(max(partial, Decimal("0.0001")), lot.quantity)
                if money(lot.cost_per_share * partial) - money(lot.current_price * partial) >= min_loss:
                    quantity, full_lot = partial, partial == lot.quantity
        if full_lot:
            cost_basis = lot.cost_basis_total
            proceeds = money(lot.current_price * lot.quantity)
        else:
            cost_basis = money(lot.cost_per_share * quantity)
            proceeds = money(lot.current_price * quantity)
        realized = cost_basis - proceeds
        if realized <= 0:
            exclusions[view.lot_id] = ["NOT_A_LOSS"]
            continue
        rate = hh.rates.short_term_effective if view.holding_period == HoldingPeriod.SHORT_TERM \
            else hh.rates.long_term_effective
        trade_cost = money(proceeds * settings.trade_cost_bps / Decimal("10000"))
        selections.append(Selection(view=view, quantity=quantity, full_lot=full_lot,
                                    cost_basis=cost_basis, proceeds=proceeds,
                                    realized_loss=realized, trade_cost=trade_cost,
                                    benefit=money(realized * rate) - trade_cost))
        cumulative += realized

    # A replacement may never be substantially identical to anything this plan sells, in any
    # account and for either spouse -- that would be a wash sale created by the plan itself.
    sold_groups = {hh.group_of(s.view.symbol) for s in selections}
    policy_flags: set[str] = set()
    for selection in selections:
        lot = hh.lots[selection.view.lot_id]
        replacement, flags = hh.pick_replacement(lot, sold_groups, req.replacement_policy)
        selection.replacement_symbol = replacement.symbol if replacement else None
        selection.replacement_flags = flags
        policy_flags.update(flags)

    before = dict(hh.class_values)
    total = hh.portfolio_value

    def project(chosen: list[Selection]) -> dict[str, Decimal]:
        after = dict(before)
        for item in chosen:
            sold_class = hh.securities[item.view.symbol].asset_class
            after[sold_class] = after.get(sold_class, Decimal("0")) - item.proceeds
            if item.replacement_symbol:
                buy_class = hh.securities[item.replacement_symbol].asset_class
                after[buy_class] = after.get(buy_class, Decimal("0")) + item.proceeds
        return after

    if req.respect_drift_tolerance:
        for _ in range(len(selections) + 1):
            breaches = drift_breaches(hh, before, project(selections), total)
            if not breaches:
                break
            _, asset_class, too_low = breaches[0]
            droppable = [s for s in selections
                         if (hh.securities[s.view.symbol].asset_class == asset_class and too_low)
                         or (s.replacement_symbol is not None and not too_low
                             and hh.securities[s.replacement_symbol].asset_class == asset_class)]
            if not droppable:
                break
            victim = min(droppable, key=lambda s: (s.benefit, s.view.lot_id))
            selections.remove(victim)
            exclusions[victim.view.lot_id] = ["ALLOCATION_DRIFT_TOLERANCE"]
            policy_flags.add("TRADES_DROPPED_TO_RESPECT_ALLOCATION_DRIFT")
    after = project(selections)
    return {"selections": selections, "exclusions": exclusions, "views": views,
            "before": before, "after": after, "total": total, "min_loss": min_loss,
            "policy_flags": policy_flags}


def render_plan(hh: Household, req: HarvestPlanRequest, today: date, plan: dict[str, Any],
                executed: bool) -> HarvestPlanResponse:
    selections: list[Selection] = plan["selections"]
    settlement = business_days_forward(today, settings.settlement_business_days)
    trades: list[HarvestTrade] = []
    for selection in selections:
        view = selection.view
        flags = list(selection.replacement_flags)
        if not view.basis_reported_by_broker:
            flags.append("BASIS_NOT_BROKER_REPORTED_SUBSTANTIATE_IT")
        if not selection.full_lot:
            flags.append("PARTIAL_LOT_SPECIFIC_IDENTIFICATION")
        trades.append(HarvestTrade(
            trade_id=f"TRD-{uuid.uuid5(req.request_id, view.lot_id).hex[:12].upper()}",
            action="SELL", account_id=view.account_id, account_name=view.account_name,
            symbol=view.symbol, security_name=view.security_name, asset_class=view.asset_class,
            lot_id=view.lot_id, acquisition_date=view.acquisition_date, days_held=view.days_held,
            holding_period=view.holding_period, quantity=selection.quantity,
            full_lot=selection.full_lot, price=view.current_price, proceeds=selection.proceeds,
            cost_basis=selection.cost_basis, realized_loss=selection.realized_loss,
            basis_reported_by_broker=view.basis_reported_by_broker,
            estimated_trade_cost=selection.trade_cost, after_tax_benefit=selection.benefit,
            trade_date=today, settlement_date=settlement,
            wash_sale_status=view.wash_sale.status, flags=flags))

    grouped: dict[tuple[str, str, str], list[Selection]] = defaultdict(list)
    for selection in selections:
        if selection.replacement_symbol is None:
            continue
        grouped[(selection.view.account_id, hh.group_of(selection.view.symbol),
                 selection.replacement_symbol)].append(selection)
    replacements: list[ReplacementTrade] = []
    for (account_id, sold_group, symbol), items in sorted(grouped.items()):
        sec = hh.securities[symbol]
        sold_symbol = items[0].view.symbol
        sold_sec = hh.securities[sold_symbol]
        amount = money(sum((i.proceeds for i in items), Decimal("0")))
        flags = sorted({f for i in items for f in i.replacement_flags})
        blocks = sorted(lot.lot_id for lot in hh.lots.values() if lot.symbol == symbol
                        and money(lot.current_price * lot.quantity) < lot.cost_basis_total)
        if blocks:
            flags.append("REPLACEMENT_PURCHASE_BLOCKS_EXISTING_LOSS_LOTS_FOR_31_DAYS")
        replacements.append(ReplacementTrade(
            trade_id=f"TRD-{uuid.uuid5(req.request_id, account_id + symbol + sold_group).hex[:12].upper()}",
            action="BUY", account_id=account_id, replaces_symbol=sold_symbol,
            replaces_group=sold_group, symbol=symbol, security_name=sec.name,
            asset_class=sec.asset_class, index_tracked=sec.index_tracked,
            substantially_identical=False,
            same_index_as_sold=bool(sold_sec.index_tracked)
            and sec.index_tracked == sold_sec.index_tracked,
            correlation_30d=sold_sec.correlation_30d.get(symbol),
            expense_ratio=sec.expense_ratio,
            quantity=(amount / sec.last_price).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP),
            price=sec.last_price, amount=amount, trade_date=today, settlement_date=settlement,
            policy_flags=flags, blocks_existing_loss_lots=blocks[:20]))

    short_loss = money(sum((s.realized_loss for s in selections
                            if s.view.holding_period == HoldingPeriod.SHORT_TERM), Decimal("0")))
    long_loss = money(sum((s.realized_loss for s in selections
                           if s.view.holding_period == HoldingPeriod.LONG_TERM), Decimal("0")))
    trade_costs = money(sum((s.trade_cost for s in selections), Decimal("0")))
    netting = net_capital_losses(hh.profile, short_loss, long_loss)
    benefit = tax_benefit(hh.profile, hh.rates, netting, trade_costs)

    calendar: list[WashCalendarEntry] = []
    window = settings.wash_sale_window_days
    by_group: dict[str, list[Selection]] = defaultdict(list)
    for selection in selections:
        by_group[hh.group_of(selection.view.symbol)].append(selection)
    for group, items in sorted(by_group.items()):
        sale_date = max(today for _ in items)
        blocked = [sale_date + timedelta(days=d) for d in range(window + 1)]
        suspend = [row.schedule_id for row in hh.scheduled
                   if hh.group_of(row.symbol) == group
                   and sale_date <= row.scheduled_date <= sale_date + timedelta(days=window)]
        calendar.append(WashCalendarEntry(
            substantially_identical_group=group, symbols_in_group=hh.symbols_in_group(group),
            symbols_sold=sorted({i.view.symbol for i in items}), sale_date=sale_date,
            blocked_from=blocked[0], blocked_through=blocked[-1],
            clear_to_repurchase_on=blocked[-1] + timedelta(days=1), blocked_dates=blocked,
            trading_days_blocked=sum(1 for d in blocked if d.weekday() < 5),
            scheduled_purchases_to_suspend=suspend, authority=AUTHORITY_1091))

    views: list[LotView] = plan["views"]
    by_id = {v.lot_id: v for v in views}
    exclusions: dict[str, list[str]] = plan["exclusions"]
    counts: dict[str, int] = {}
    for reasons in exclusions.values():
        for reason in reasons:
            counts[reason] = counts.get(reason, 0) + 1
    excluded = [ExclusionView(lot_id=lot_id, account_id=by_id[lot_id].account_id,
                              symbol=by_id[lot_id].symbol,
                              holding_period=by_id[lot_id].holding_period,
                              unrealized_loss=-by_id[lot_id].unrealized_gain_loss
                              if by_id[lot_id].unrealized_gain_loss < 0 else Decimal("0.00"),
                              reasons=reasons, wash_sale_status=by_id[lot_id].wash_sale.status)
                for lot_id, reasons in sorted(exclusions.items()) if lot_id in by_id]
    excluded.sort(key=lambda e: (-e.unrealized_loss, e.lot_id))
    total_loss = short_loss + long_loss
    shortfall = Decimal("0.00")
    if req.target_loss is not None and total_loss < req.target_loss:
        shortfall = money(req.target_loss - total_loss)
    return HarvestPlanResponse(
        request_id=req.request_id, idempotent_replay=False, mode=req.mode, executed=executed,
        as_of=hh.as_of, trade_date=today, settlement_date=settlement,
        lot_selection_method=req.lot_selection_method, target_loss=req.target_loss,
        realized_short_term_loss=short_loss, realized_long_term_loss=long_loss,
        realized_loss_total=total_loss,
        target_met=req.target_loss is None or total_loss >= req.target_loss, shortfall=shortfall,
        trades=sorted(trades, key=lambda t: (-t.realized_loss, t.lot_id)),
        replacements=replacements, netting=netting, tax_benefit=benefit,
        wash_sale_calendar=calendar,
        excluded_lots=excluded[:settings.max_reported_exclusions], exclusion_counts=counts,
        allocation=allocation_views(hh, plan["before"], plan["after"], plan["total"]),
        policy_flags=sorted(plan["policy_flags"]), disclaimer=DISCLAIMER)


def apply_plan(hh: Household, plan: dict[str, Any], response: HarvestPlanResponse,
               today: date) -> None:
    """Record the trades, move the lots and block the repurchase window. Caller holds the lock."""
    window = settings.wash_sale_window_days
    for trade in response.trades:
        lot = hh.lots.get(trade.lot_id)
        if lot is None:
            raise api_error(409, "LOT_ALREADY_SOLD", "A selected lot was sold concurrently.",
                            {"lot_id": trade.lot_id})
        hh.transactions.append(Transaction(
            txn_id=f"TXN-{len(hh.transactions) + 1:05d}", account_id=lot.account_id,
            symbol=lot.symbol, type="SELL", trade_date=today, settlement_date=trade.settlement_date,
            quantity=trade.quantity, price=lot.current_price, amount=trade.proceeds,
            lot_id=lot.lot_id, note=f"Harvest sale under plan {response.request_id}."))
        if trade.full_lot:
            hh.lots.pop(lot.lot_id)
            hh.sold_lot_ids.add(lot.lot_id)
        else:
            remaining = lot.quantity - trade.quantity
            hh.lots[lot.lot_id] = lot.model_copy(update={
                "quantity": remaining,
                "cost_basis_total": lot.cost_basis_total - trade.cost_basis})
        hh.executed_trades.append({"trade_id": trade.trade_id, "lot_id": lot.lot_id,
                                   "symbol": lot.symbol, "account_id": lot.account_id,
                                   "quantity": str(trade.quantity),
                                   "realized_loss": str(trade.realized_loss),
                                   "holding_period": trade.holding_period.value,
                                   "trade_date": today.isoformat(),
                                   "request_id": str(response.request_id)})
        group = hh.group_of(lot.symbol)
        block = hh.repurchase_blocks.get(group)
        blocked_through = today + timedelta(days=window)
        if block is None or date.fromisoformat(block["blocked_through"]) < blocked_through:
            hh.repurchase_blocks[group] = {
                "substantially_identical_group": group,
                "symbols": hh.symbols_in_group(group),
                "last_sale_date": today.isoformat(),
                "blocked_through": blocked_through.isoformat(),
                "clear_to_repurchase_on": (blocked_through + timedelta(days=1)).isoformat(),
                "authority": AUTHORITY_1091}
    for buy in response.replacements:
        lot_id = f"LOT-{90000 + len(hh.executed_trades) + len(hh.lots) % 1000:05d}"
        while lot_id in hh.lots or lot_id in hh.sold_lot_ids:
            lot_id = f"LOT-{int(lot_id.split('-')[1]) + 1:05d}"
        sec = hh.securities[buy.symbol]
        hh.transactions.append(Transaction(
            txn_id=f"TXN-{len(hh.transactions) + 1:05d}", account_id=buy.account_id,
            symbol=buy.symbol, type="BUY", trade_date=today, settlement_date=buy.settlement_date,
            quantity=buy.quantity, price=buy.price, amount=buy.amount, lot_id=lot_id,
            note=f"Replacement purchase under plan {response.request_id}."))
        hh.lots[lot_id] = TaxLot(
            lot_id=lot_id, account_id=buy.account_id, symbol=buy.symbol, acquisition_date=today,
            quantity=buy.quantity, cost_per_share=sec.last_price,
            cost_basis_total=money(sec.last_price * buy.quantity), basis_reported_by_broker=True,
            current_price=sec.last_price, acquisition_type="REPLACEMENT_PURCHASE")
    hh.reindex()


# =========================================================================== #
# App wiring                                                                  #
# =========================================================================== #
class AppState:
    household: Household
    idempotency: IdempotencyCache
    started_at: datetime


state = AppState()


@asynccontextmanager
async def lifespan(_: FastAPI):
    raw = load_dataset(settings.dataset_path)
    metadata = raw.get("metadata", {})
    as_of = date.fromisoformat(raw["as_of_date"]) if raw.get("as_of_date") \
        else utcnow().date()
    state.household = Household(
        parse_rows(Security, raw, "securities"),
        parse_rows(IdentityGroup, raw, "substantially_identical_groups"),
        parse_rows(IdentityGroup, raw, "similar_not_identical_groups"),
        parse_rows(Account, raw, "accounts"),
        parse_rows(Transaction, raw, "transactions"),
        parse_rows(ScheduledPurchase, raw, "scheduled_purchases"),
        parse_rows(TaxLot, raw, "tax_lots"),
        TaxProfile.model_validate(raw["tax_profile"]),
        parse_rows(AllocationTarget, raw, "target_allocation"),
        metadata, as_of)
    state.idempotency = IdempotencyCache()
    state.started_at = utcnow()
    logger.info("Loaded %d lots across %d accounts, %d securities, %d transactions as of %s",
                len(state.household.lots), len(state.household.accounts),
                len(state.household.securities), len(state.household.transactions), as_of)
    yield


app = FastAPI(title=settings.app_name, version=settings.app_version, lifespan=lifespan,
              responses={401: {"model": ErrorEnvelope}, 422: {"model": ErrorEnvelope},
                         429: {"model": ErrorEnvelope}})
install_infra(app)


@app.get("/health", tags=["ops"])
def health() -> dict[str, Any]:
    household = state.household
    return {"status": "ok", "version": settings.app_version, "tax_lots": len(household.lots),
            "accounts": len(household.accounts), "securities": len(household.securities),
            "transactions": len(household.transactions),
            "scheduled_purchases": len(household.scheduled), "as_of": household.as_of.isoformat(),
            "data_age_days": (utcnow().date() - household.as_of).days,
            "wash_sale_window_days": settings.wash_sale_window_days,
            "executed_trades": len(household.executed_trades),
            "repurchase_blocks": len(household.repurchase_blocks),
            "uptime_seconds": int((utcnow() - state.started_at).total_seconds())}


@app.get("/api/v1/portfolio/positions", response_model=PositionsPage, tags=["portfolio"])
def portfolio_positions(
    _: Annotated[str, Depends(require_api_key)],
    account_id: Annotated[list[str] | None, Query()] = None,
    account_type: Annotated[list[AccountType] | None, Query()] = None,
    owner: Annotated[Owner | None, Query()] = None,
    symbol: Annotated[list[str] | None, Query()] = None,
    asset_class: Annotated[list[str] | None, Query()] = None,
    holding_period: Annotated[HoldingPeriod | None, Query()] = None,
    wash_status: Annotated[list[WashStatus] | None, Query()] = None,
    loss_only: Annotated[bool, Query()] = False,
    wash_blocked: Annotated[bool | None, Query()] = None,
    harvestable_only: Annotated[bool, Query()] = False,
    broker_reported_basis: Annotated[bool | None, Query()] = None,
    min_loss: Annotated[Decimal | None, Query(ge=0)] = None,
    sort_by: Annotated[Literal["loss", "benefit", "acquisition_date", "days_held",
                               "market_value", "symbol", "unrealized_pct"], Query()] = "loss",
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=200)] = 50,
) -> PositionsPage:
    household = state.household
    today = household.as_of
    symbols = {s.upper() for s in symbol} if symbol else None
    classes = {c.upper() for c in asset_class} if asset_class else None
    accounts = set(account_id) if account_id else None
    # A mistyped filter must not read back as "no losses to harvest", which in a tax context is an
    # answer someone would act on.
    if accounts:
        unknown = sorted(accounts - set(household.accounts))
        if unknown:
            raise api_error(404, "ACCOUNT_NOT_FOUND", "Unknown account id.",
                            {"unknown": unknown, "known": sorted(household.accounts)})
    if symbols:
        unknown = sorted(symbols - set(household.securities))
        if unknown:
            raise api_error(404, "SECURITY_NOT_FOUND", "Unknown security symbol.", {"unknown": unknown})
    types = set(account_type) if account_type else None
    statuses = set(wash_status) if wash_status else None
    rows: list[LotView] = []
    with household.lock:
        for lot in household.lots.values():
            if accounts and lot.account_id not in accounts:
                continue
            if symbols and lot.symbol not in symbols:
                continue
            account = household.accounts[lot.account_id]
            if types and account.account_type not in types:
                continue
            if owner is not None and account.owner != owner:
                continue
            if classes and household.securities[lot.symbol].asset_class not in classes:
                continue
            view = household.lot_view(lot, today, settings.min_harvest_loss)
            if holding_period is not None and view.holding_period != holding_period:
                continue
            if loss_only and not view.is_loss:
                continue
            if harvestable_only and not view.harvestable:
                continue
            if statuses and view.wash_sale.status not in statuses:
                continue
            blocked = view.wash_sale.status in (WashStatus.BLOCKED_PRIOR_PURCHASE,
                                                WashStatus.PERMANENTLY_DISALLOWED_IRA,
                                                WashStatus.AT_RISK_FORWARD_WINDOW)
            if wash_blocked is not None and blocked != wash_blocked:
                continue
            if broker_reported_basis is not None \
                    and view.basis_reported_by_broker != broker_reported_basis:
                continue
            if min_loss is not None and (not view.is_loss
                                         or -view.unrealized_gain_loss < min_loss):
                continue
            rows.append(view)
        allocation = allocation_views(household, household.class_values, household.class_values,
                                      household.portfolio_value)
        blocks = [dict(b) for b in household.repurchase_blocks.values()]
    keys: dict[str, Any] = {
        "loss": lambda v: (v.unrealized_gain_loss, v.lot_id),
        "benefit": lambda v: (-v.after_tax_benefit, v.lot_id),
        "acquisition_date": lambda v: (v.acquisition_date, v.lot_id),
        "days_held": lambda v: (-v.days_held, v.lot_id),
        "market_value": lambda v: (-v.market_value, v.lot_id),
        "symbol": lambda v: (v.symbol, v.lot_id),
        "unrealized_pct": lambda v: (v.unrealized_pct, v.lot_id)}
    rows.sort(key=keys[sort_by])
    window, meta = paginate(rows, page, page_size)

    aggregates: dict[tuple[str, str], PositionView] = {}
    for view in rows:
        key = (view.account_id, view.symbol)
        position = aggregates.get(key)
        if position is None:
            position = PositionView(account_id=view.account_id, symbol=view.symbol,
                                    security_name=view.security_name, asset_class=view.asset_class,
                                    lots=0, quantity=Decimal("0"),
                                    cost_basis_total=Decimal("0.00"), market_value=Decimal("0.00"),
                                    unrealized_gain_loss=Decimal("0.00"),
                                    harvestable_loss=Decimal("0.00"),
                                    wash_blocked_loss=Decimal("0.00"))
            aggregates[key] = position
        position.lots += 1
        position.quantity += view.quantity
        position.cost_basis_total += view.cost_basis_total
        position.market_value += view.market_value
        position.unrealized_gain_loss += view.unrealized_gain_loss
        if view.harvestable:
            position.harvestable_loss += view.wash_sale.allowed_loss
        elif view.is_loss and view.wash_sale.status != WashStatus.CLEAR:
            position.wash_blocked_loss += -view.unrealized_gain_loss

    gains = money(sum((v.unrealized_gain_loss for v in rows if v.unrealized_gain_loss > 0),
                      Decimal("0")))
    losses = money(sum((-v.unrealized_gain_loss for v in rows if v.unrealized_gain_loss < 0),
                       Decimal("0")))
    by_period: dict[str, dict[str, Any]] = {}
    for period in HoldingPeriod:
        subset = [v for v in rows if v.holding_period == period]
        by_period[period.value] = {
            "lots": len(subset),
            "unrealized_gain": str(money(sum((v.unrealized_gain_loss for v in subset
                                              if v.unrealized_gain_loss > 0), Decimal("0")))),
            "unrealized_loss": str(money(sum((-v.unrealized_gain_loss for v in subset
                                              if v.unrealized_gain_loss < 0), Decimal("0")))),
            "harvestable_loss": str(money(sum((v.wash_sale.allowed_loss for v in subset
                                               if v.harvestable), Decimal("0"))))}
    harvest_short = money(sum((v.wash_sale.allowed_loss for v in rows if v.harvestable
                               and v.holding_period == HoldingPeriod.SHORT_TERM), Decimal("0")))
    harvest_long = money(sum((v.wash_sale.allowed_loss for v in rows if v.harvestable
                              and v.holding_period == HoldingPeriod.LONG_TERM), Decimal("0")))
    costs = money(sum((v.estimated_trade_cost for v in rows if v.harvestable), Decimal("0")))
    netting = net_capital_losses(household.profile, harvest_short, harvest_long)
    benefit = tax_benefit(household.profile, household.rates, netting, costs)
    status_counts: dict[str, int] = {s.value: 0 for s in WashStatus}
    reason_counts: dict[str, int] = {}
    for view in rows:
        status_counts[view.wash_sale.status.value] += 1
        for reason in view.blocking_reasons:
            reason_counts[reason] = reason_counts.get(reason, 0) + 1
    profile = household.profile
    capacity = (profile.year_to_date_realized.short_term_gain
                + profile.year_to_date_realized.long_term_gain
                + profile.ordinary_income_offset_cap
                - profile.prior_year_carryforward.short_term_loss
                - profile.prior_year_carryforward.long_term_loss)
    summary = {
        "lots_in_scope": len(rows),
        "positions_in_scope": len(aggregates),
        "market_value": str(money(sum((v.market_value for v in rows), Decimal("0")))),
        "cost_basis": str(money(sum((v.cost_basis_total for v in rows), Decimal("0")))),
        "unrealized_gain": str(gains),
        "unrealized_loss": str(losses),
        "net_unrealized": str(money(gains - losses)),
        "by_holding_period": by_period,
        "gross_loss_before_wash_sale_exclusions": str(losses),
        "wash_blocked_loss": str(money(sum(
            (-v.unrealized_gain_loss for v in rows if v.unrealized_gain_loss < 0
             and v.wash_sale.status == WashStatus.BLOCKED_PRIOR_PURCHASE), Decimal("0")))),
        "permanently_disallowed_loss": str(money(sum(
            (-v.unrealized_gain_loss for v in rows if v.unrealized_gain_loss < 0
             and v.wash_sale.status == WashStatus.PERMANENTLY_DISALLOWED_IRA), Decimal("0")))),
        "at_risk_forward_window_loss": str(money(sum(
            (-v.unrealized_gain_loss for v in rows if v.unrealized_gain_loss < 0
             and v.wash_sale.status == WashStatus.AT_RISK_FORWARD_WINDOW), Decimal("0")))),
        "tax_deferred_loss_not_deductible": str(money(sum(
            (-v.unrealized_gain_loss for v in rows
             if v.unrealized_gain_loss < 0 and v.tax_deferred), Decimal("0")))),
        "harvestable_loss": str(money(harvest_short + harvest_long)),
        "harvestable_loss_short_term": str(harvest_short),
        "harvestable_loss_long_term": str(harvest_long),
        "harvestable_lots": sum(1 for v in rows if v.harvestable),
        "estimated_tax_benefit": str(benefit.total_current_year_benefit),
        "estimated_net_benefit_after_costs": str(benefit.net_benefit),
        "by_wash_status": status_counts,
        "by_blocking_reason": dict(sorted(reason_counts.items())),
        "allocation_drift": [row.model_dump(mode="json") for row in allocation],
        "carryforward_position": {
            "prior_year_short_term_loss": str(money(profile.prior_year_carryforward.short_term_loss)),
            "prior_year_long_term_loss": str(money(profile.prior_year_carryforward.long_term_loss)),
            "ytd_realized_short_term_gain": str(money(profile.year_to_date_realized.short_term_gain)),
            "ytd_realized_long_term_gain": str(money(profile.year_to_date_realized.long_term_gain)),
            "ordinary_income_offset_cap": str(money(profile.ordinary_income_offset_cap)),
            "loss_absorption_capacity_this_year": str(money(max(Decimal("0"), capacity))),
            "carryforward_short_next_year": str(netting.carryforward_short_next_year),
            "carryforward_long_next_year": str(netting.carryforward_long_next_year)},
        "restrictions": {
            "do_not_sell_lots": sum(1 for v in rows if "DO_NOT_SELL" in v.restrictions),
            "concentrated_employer_stock_lots": sum(
                1 for v in rows if "CONCENTRATED_EMPLOYER_STOCK_RESTRICTED" in v.restrictions),
            "noncovered_basis_lots": sum(1 for v in rows if not v.basis_reported_by_broker)},
        "same_index_purchase_in_window_lots": sum(
            1 for v in rows if v.wash_sale.same_index_purchases),
        "repurchase_blocks": blocks,
        "executed_trades": len(household.executed_trades),
    }
    return PositionsPage(as_of=today, data=window,
                         positions=sorted(aggregates.values(),
                                          key=lambda p: (p.account_id, p.symbol))[:200],
                         pagination=meta, summary=summary, disclaimer=DISCLAIMER)


@app.post("/api/v1/harvest/plan", response_model=HarvestPlanResponse, tags=["harvest"])
def harvest_plan(req: HarvestPlanRequest, actor: Annotated[str, Depends(require_api_key)]) -> HarvestPlanResponse:
    digest = hashlib.sha256(
        req.model_dump_json(exclude={"request_id"}).encode("utf-8")).hexdigest()
    cached = state.idempotency.get(str(req.request_id))
    if cached is not None:
        if cached["digest"] != digest:
            raise api_error(409, "IDEMPOTENCY_KEY_REUSED",
                            "This request_id was used with a different payload.",
                            {"request_id": str(req.request_id)})
        return cached["response"].model_copy(update={"idempotent_replay": True})
    household = state.household
    today = household.as_of
    with household.lock:
        plan = build_plan(household, req, today)
        response = render_plan(household, req, today, plan, req.mode == "EXECUTE")
        if req.mode == "EXECUTE":
            if not response.trades:
                raise api_error(409, "NOTHING_TO_EXECUTE",
                                "No lot in scope can be harvested, so there is nothing to execute.",
                                {"exclusion_counts": response.exclusion_counts})
            apply_plan(household, plan, response, today)
    state.idempotency.put(str(req.request_id), {"digest": digest, "response": response})
    logger.info("harvest %s mode=%s method=%s trades=%d loss=%s benefit=%s carryforward=%s/%s actor=%s",
                req.request_id, req.mode, req.lot_selection_method.value, len(response.trades),
                response.realized_loss_total, response.tax_benefit.total_current_year_benefit,
                response.netting.carryforward_short_next_year,
                response.netting.carryforward_long_next_year, actor)
    return response


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000)
