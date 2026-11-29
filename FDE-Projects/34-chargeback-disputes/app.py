"""
app.py -- Card Chargeback Dispute Lifecycle
===========================================

FastAPI + Pydantic v2 decision engine for a card-accepting merchant's open
chargeback inventory. It answers the two questions a disputes team asks about
every case: *when must this be answered* and *is it worth answering*.

* **Deadline arithmetic.** Each network states its response window in calendar
  days from the date the dispute was received, and the window depends on the
  stage the case is in (inquiry, first chargeback, representment,
  pre-arbitration, arbitration). The engine adds the window to the received
  date, rolls the result **back** to the previous banking day when it lands on
  a weekend or a Federal Reserve bank holiday (networks do not extend a
  window), takes the earlier of that date and the date the acquirer stated on
  the case, and reports the remaining **business** days plus an internal
  target date one buffer short of the binding deadline.
* **Liability shift.** Before any evidence is weighed, the engine works out
  whether the issuer already owns the loss. For a chip-liability-shift code
  (Visa 10.1/10.2, Mastercard 4870/4871, Amex F30, Discover UA05) a chip-read
  transaction on an EMV-certified terminal leaves liability with the issuer,
  while a magnetic-stripe fallback on a terminal that was never certified
  shifts it to the merchant. For a card-absent fraud code (Visa 10.4,
  Mastercard 4837/4863, Amex F24/F29, Discover UA02) a 3-D Secure
  authentication with an authenticated ECI shifts liability to the issuer, and
  an attempted authentication shifts it on the networks that honour attempts.
* **Evidence matrix.** Every reason code carries its own required and
  supporting evidence set, and every exhibit is **verified against the
  transaction record** rather than taken on trust: proof of delivery needs a
  tracking number and a delivery confirmation, the compelling-evidence set for
  a 10.4 needs cardholder identifiers plus prior undisputed transactions on
  the same card, a 13.2 needs the cancellation policy, its acceptance and the
  cancellation record. Exhibits the case file claims but the data cannot back
  are reported and excluded from completeness.
* **Win probability and cost-benefit.** A transparent additive log-odds model
  starts from the base win rate for the reason-code category and network, then
  adds named contributions for evidence completeness, each missing required
  exhibit, AVS and CVV results, 3-D Secure, EMV, delivery and access proof,
  prior undisputed transactions, terms acceptance and every detected defect.
  The recommendation is the action with the lowest expected loss among the
  transitions the stage allows, subject to probability floors -- ACCEPT_LIABILITY,
  REPRESENT, PRE_ARBITRATION, REFUND_AND_CLOSE or ESCALATE_TO_ISSUER.

All response windows, fees and network monitoring-programme thresholds in the
dataset are **illustrative**. Refresh them from the current Visa, Mastercard,
American Express and Discover rule books before operational use.

Endpoints
---------
GET  /api/v1/disputes/queue     Work queue with deadlines, evidence gaps, win odds and recommended action.
POST /api/v1/disputes/respond   Decide and assemble the response packet for one dispute (DRAFT or SUBMIT).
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
DEV_API_KEY = "dev-chargeback-key-change-me"
CENT = Decimal("0.01")


class ServiceSettings(BaseSettings):
    """Common runtime settings. Every field can be overridden with ``CHARGEBACK_<FIELD_NAME>``."""

    model_config = SettingsConfigDict(env_prefix="CHARGEBACK_", env_file=".env", extra="ignore")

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
        logging.getLogger("security").warning("Default development API key is active -- set CHARGEBACK_API_KEYS.")


class Settings(ServiceSettings):
    app_name: str = "Card Chargeback Dispute Lifecycle"
    dataset_path: Path = BASE_DIR / "disputes_ledger.json"
    internal_buffer_business_days: int = Field(default=3, ge=0, le=10)
    deadline_warning_business_days: int = Field(default=3, ge=1, le=15)
    min_win_probability_to_represent: float = Field(default=0.20, gt=0, lt=1)
    min_win_probability_pre_arbitration: float = Field(default=0.50, gt=0, lt=1)
    min_net_benefit_usd: Decimal = Field(default=Decimal("5.00"), ge=0, max_digits=10, decimal_places=2)
    arbitration_escalation_rate: float = Field(default=0.25, ge=0, le=1)
    max_additional_evidence_items: int = Field(default=20, ge=1, le=64)
    win_probability_floor: float = Field(default=0.02, gt=0, lt=0.5)
    win_probability_ceiling: float = Field(default=0.97, gt=0.5, lt=1)


settings = Settings()
logger = configure_logging("chargeback")
ZERO = Decimal("0")
ONE = Decimal("1")

# --------------------------------------------------------------------------- #
# Stage machine. Every merchant filing either advances the case one step in    #
# the network's dispute cycle or closes it.                                    #
# --------------------------------------------------------------------------- #
ACTION_TRANSITIONS: dict[tuple[str, str], tuple[str, str]] = {
    ("INQUIRY", "REPRESENT"): ("INQUIRY_ANSWERED", "INQUIRY_ANSWERED"),
    ("INQUIRY", "ESCALATE_TO_ISSUER"): ("INQUIRY_ANSWERED", "ISSUER_LIABILITY_ASSERTED"),
    ("INQUIRY", "REFUND_AND_CLOSE"): ("CLOSED", "REFUNDED"),
    ("INQUIRY", "ACCEPT_LIABILITY"): ("CLOSED", "ACCEPTED"),
    ("FIRST_CHARGEBACK", "REPRESENT"): ("REPRESENTMENT", "REPRESENTED"),
    ("FIRST_CHARGEBACK", "ESCALATE_TO_ISSUER"): ("REPRESENTMENT", "ISSUER_LIABILITY_ASSERTED"),
    ("FIRST_CHARGEBACK", "ACCEPT_LIABILITY"): ("CLOSED", "ACCEPTED"),
    ("REPRESENTMENT", "PRE_ARBITRATION"): ("PRE_ARBITRATION", "PRE_ARB_FILED"),
    ("REPRESENTMENT", "ACCEPT_LIABILITY"): ("CLOSED", "ACCEPTED"),
    ("PRE_ARBITRATION", "PRE_ARBITRATION"): ("ARBITRATION", "ARBITRATION_FILED"),
    ("PRE_ARBITRATION", "ACCEPT_LIABILITY"): ("CLOSED", "ACCEPTED"),
    ("ARBITRATION", "ACCEPT_LIABILITY"): ("CLOSED", "ACCEPTED"),
}
ACTION_ORDER = ("REPRESENT", "ESCALATE_TO_ISSUER", "PRE_ARBITRATION", "REFUND_AND_CLOSE", "ACCEPT_LIABILITY")
FIGHTING_ACTIONS = frozenset({"REPRESENT", "ESCALATE_TO_ISSUER", "PRE_ARBITRATION"})
OPEN_STAGES = ("INQUIRY", "FIRST_CHARGEBACK", "REPRESENTMENT", "PRE_ARBITRATION", "ARBITRATION")

# Base log-odds of winning a representment, by reason-code category and network.
# Illustrative starting points; recalibrate on the merchant's own outcome history.
BASE_LOGIT = {"FRAUD": -0.95, "AUTHORIZATION": -1.25, "PROCESSING_ERROR": -0.20, "CONSUMER_DISPUTE": -0.50}
NETWORK_LOGIT = {"VISA": 0.0, "MASTERCARD": 0.10, "AMEX": -0.25, "DISCOVER": -0.05}
TRUSTED_EVIDENCE = frozenset({"REBUTTAL_LETTER", "TRANSACTION_RECEIPT", "CLEARING_RECORD", "MERCHANDISE_DESCRIPTION",
                              "CURRENCY_CONVERSION_RECORD", "FRAUD_MONITORING_EXIT_PROOF"})
EVIDENCE_KEYS = (
    "REBUTTAL_LETTER", "TRANSACTION_RECEIPT", "AUTHORIZATION_RECORD", "CLEARING_RECORD", "DESCRIPTOR_EVIDENCE",
    "AVS_CVV_MATCH_RECORD", "THREE_DS_AUTHENTICATION_LOG", "IP_DEVICE_MATCH_EVIDENCE", "CARDHOLDER_IDENTIFICATION",
    "PRIOR_UNDISPUTED_TRANSACTIONS", "PROOF_OF_DELIVERY", "SIGNED_DELIVERY_RECEIPT", "DIGITAL_GOODS_ACCESS_LOG",
    "SERVICE_PROVIDED_PROOF", "MERCHANDISE_DESCRIPTION", "TERMS_AND_CONDITIONS_ACCEPTANCE",
    "CANCELLATION_POLICY_DISCLOSURE", "CANCELLATION_RECORD", "REFUND_PROOF", "DUPLICATE_CHECK_RECORD",
    "CURRENCY_CONVERSION_RECORD", "EMV_TERMINAL_CERTIFICATION", "CARD_IMPRINT_OR_PIN_RECORD",
    "FRAUD_MONITORING_EXIT_PROOF",
)


# =========================================================================== #
# Banking calendar: business days and Federal Reserve bank holidays            #
# =========================================================================== #
_HOLIDAYS: dict[int, frozenset[date]] = {}


def _nth_weekday(year: int, month: int, weekday: int, nth: int) -> date:
    first = date(year, month, 1)
    return first + timedelta(days=(weekday - first.weekday()) % 7 + 7 * (nth - 1))


def bank_holidays(year: int) -> frozenset[date]:
    """US Federal Reserve bank holidays. A Sunday holiday is observed on the Monday;
    a Saturday holiday is not observed (Federal Reserve Bank holiday schedule)."""
    cached = _HOLIDAYS.get(year)
    if cached is not None:
        return cached
    days: set[date] = set()
    for fixed in (date(year, 1, 1), date(year, 6, 19), date(year, 7, 4), date(year, 11, 11), date(year, 12, 25)):
        days.add(fixed)
        if fixed.weekday() == 6:
            days.add(fixed + timedelta(days=1))
    days.add(_nth_weekday(year, 1, 0, 3))    # Birthday of Martin Luther King, Jr.
    days.add(_nth_weekday(year, 2, 0, 3))    # Washington's Birthday
    may_end = date(year, 5, 31)
    days.add(may_end - timedelta(days=may_end.weekday()))  # Memorial Day (last Monday in May)
    days.add(_nth_weekday(year, 9, 0, 1))    # Labor Day
    days.add(_nth_weekday(year, 10, 0, 2))   # Columbus Day
    days.add(_nth_weekday(year, 11, 3, 4))   # Thanksgiving Day
    frozen = frozenset(days)
    _HOLIDAYS[year] = frozen
    return frozen


def is_business_day(day: date) -> bool:
    return day.weekday() < 5 and day not in bank_holidays(day.year)


def roll_back_to_business_day(day: date) -> date:
    """Networks do not extend a window over a non-banking day, so a deadline that
    lands on a weekend or holiday is effectively the previous banking day."""
    guard = 0
    while not is_business_day(day) and guard < 30:
        day -= timedelta(days=1)
        guard += 1
    return day


def business_days_between(start: date, end: date) -> int:
    """Signed count of business days in the half-open interval (start, end]."""
    if start == end:
        return 0
    step = 1 if end > start else -1
    count, cursor = 0, start
    while cursor != end:
        cursor += timedelta(days=step)
        if is_business_day(cursor):
            count += 1
    return count * step


def shift_business_days(day: date, count: int) -> date:
    """Move ``count`` business days forward (positive) or back (negative) from ``day``."""
    step = 1 if count >= 0 else -1
    remaining, cursor = abs(count), day
    while remaining > 0:
        cursor += timedelta(days=step)
        if is_business_day(cursor):
            remaining -= 1
    return cursor


# =========================================================================== #
# Dataset models                                                              #
# =========================================================================== #
class NetworkMix(StrictModel):
    network: str
    monthly_transaction_count: int = Field(gt=0)
    monthly_sales_volume_usd: Decimal = Field(gt=0)


class ReportedRatio(StrictModel):
    network: str
    dispute_count_ratio: float = Field(ge=0, le=1)
    fraud_volume_ratio: float = Field(ge=0, le=1)


class MerchantProfile(StrictModel):
    merchant_id: str
    legal_name: str
    dba_name: str
    statement_descriptor: str
    descriptor_phone: str
    descriptor_url: str
    mcc: str = Field(pattern=r"^\d{4}$")
    mcc_description: str
    acquirer_name: str
    acquirer_id: str
    acquirer_bin: str
    settlement_currency: str = Field(pattern=r"^[A-Z]{3}$")
    monitoring_window_days: int = Field(gt=0, le=120)
    monthly_transaction_count: int = Field(gt=0)
    monthly_sales_volume_usd: Decimal = Field(gt=0)
    card_present_share: float = Field(ge=0, le=1)
    ecommerce_share: float = Field(ge=0, le=1)
    three_ds_coverage: float = Field(ge=0, le=1)
    estate_emv_certified_share: float = Field(ge=0, le=1)
    network_mix: list[NetworkMix]
    prior_month_reported_ratios: list[ReportedRatio]


class NetworkFees(StrictModel):
    chargeback_fee_usd: Decimal = Field(ge=0)
    representment_fee_usd: Decimal = Field(ge=0)
    pre_arbitration_fee_usd: Decimal = Field(ge=0)
    arbitration_fee_usd: Decimal = Field(ge=0)
    refund_processing_fee_usd: Decimal = Field(ge=0)


class NetworkRules(StrictModel):
    network: str
    rules_reference: str
    response_windows_days: dict[str, int]
    fees: NetworkFees
    authenticated_eci: list[str]
    attempted_eci: list[str]

    @field_validator("response_windows_days")
    @classmethod
    def _stages(cls, value: dict[str, int]) -> dict[str, int]:
        missing = [s for s in OPEN_STAGES if s not in value]
        if missing:
            raise ValueError(f"response windows missing stages {missing}")
        if any(v <= 0 or v > 180 for v in value.values()):
            raise ValueError("response windows must be between 1 and 180 calendar days")
        return value


class ReasonCode(StrictModel):
    network: str
    reason_code: str
    title: str
    category: Literal["FRAUD", "AUTHORIZATION", "PROCESSING_ERROR", "CONSUMER_DISPUTE"]
    response_window_days: int = Field(gt=0, le=180)
    representment_permitted: bool
    liability_shift_applies: bool
    liability_shift_mechanism: Literal["EMV_CHIP", "THREE_DS"] | None = None
    late_presentment_rule_days: int | None = Field(default=None, gt=0, le=180)
    required_evidence: list[str] = Field(min_length=1)
    supporting_evidence: list[str]
    rules_reference: str


class MonitoringProgramme(StrictModel):
    programme: str
    network: str
    name: str
    metric: Literal["DISPUTE_COUNT_RATIO", "FRAUD_VOLUME_RATIO"]
    early_warning_ratio: float = Field(gt=0, lt=1)
    standard_ratio: float = Field(gt=0, lt=1)
    excessive_ratio: float = Field(gt=0, lt=1)
    min_dispute_count: int = Field(ge=0)
    min_fraud_volume_usd: Decimal = Field(ge=0)
    reference: str


class ThreeDS(StrictModel):
    attempted: bool
    authentication_status: Literal["Y", "A", "N", "U", "R"] | None = None
    eci: str | None = None
    version: str | None = None
    acs_transaction_id: str | None = None


class Transaction(StrictModel):
    transaction_id: str
    auth_code: str | None = None
    auth_response: Literal["APPROVED", "DECLINED", "NO_AUTH"]
    transaction_date: date
    settlement_date: date
    amount: Decimal = Field(gt=0)
    currency: str = Field(pattern=r"^[A-Z]{3}$")
    entry_mode: Literal["ECOMMERCE", "CARD_PRESENT_CHIP", "CARD_PRESENT_CONTACTLESS", "CARD_PRESENT_SWIPE",
                        "MOTO", "RECURRING"]
    emv_chip_read: bool
    terminal_emv_capable: bool
    terminal_id: str | None = None
    pin_verified: bool
    avs_result: Literal["Y", "A", "Z", "N", "U", "P", "R", "S"]
    cvv_result: Literal["M", "N", "P", "U", "S"]
    three_ds: ThreeDS
    card_token: str
    card_bin: str
    card_last4: str = Field(pattern=r"^\d{4}$")
    card_product: str
    recurring: bool
    descriptor_used: str
    ip_address_country: str
    billing_country: str
    device_fingerprint: str | None = None
    customer_id: str


class Refund(StrictModel):
    refund_id: str
    amount: Decimal = Field(gt=0)
    currency: str = Field(pattern=r"^[A-Z]{3}$")
    refunded_on: date
    method: str
    acquirer_reference_number: str


class Subscription(StrictModel):
    plan: str
    active: bool
    billing_interval_days: int = Field(gt=0)
    started_on: date
    cancellation_requested_at: datetime | None = None
    cancelled_at: datetime | None = None
    billed_after_cancellation: bool


class Order(StrictModel):
    order_id: str
    order_date: date
    item_count: int = Field(ge=1)
    item_description: str
    digital_goods: bool
    ship_to_country: str
    delivery_address_matches_billing: bool
    carrier: str | None = None
    tracking_number: str | None = None
    delivery_confirmed: bool
    delivery_date: date | None = None
    signature_captured: bool
    access_log_events: int = Field(ge=0)
    last_access_at: datetime | None = None
    terms_accepted: bool
    terms_accepted_at: datetime | None = None
    terms_version: str | None = None
    cancellation_policy_shown: bool
    credit_promised_at: datetime | None = None
    prior_successful_transactions_same_card: int = Field(ge=0)
    prior_dispute_count_same_card: int = Field(ge=0)
    refund_history: list[Refund]
    subscription: Subscription | None = None


class DuplicateClearing(StrictModel):
    is_duplicate: bool
    duplicate_transaction_id: str | None = None
    duplicate_cleared_on: date | None = None


class Dispute(StrictModel):
    dispute_id: str = Field(pattern=r"^DSP-\d{5}$")
    case_number: str
    acquirer_reference_number: str
    network: str
    reason_code: str
    reason_category: Literal["FRAUD", "AUTHORIZATION", "PROCESSING_ERROR", "CONSUMER_DISPUTE"]
    dispute_stage: Literal["INQUIRY", "FIRST_CHARGEBACK", "REPRESENTMENT", "PRE_ARBITRATION", "ARBITRATION",
                           "INQUIRY_ANSWERED", "CLOSED"]
    dispute_amount: Decimal = Field(gt=0)
    currency: str = Field(pattern=r"^[A-Z]{3}$")
    received_date: date
    network_deadline: date
    issuer_name: str
    issuer_bin: str
    cardholder_claim: str
    prior_dispute_responses: int = Field(ge=0)
    transaction: Transaction
    order: Order
    duplicate_clearing: DuplicateClearing
    evidence_held: list[str]
    response_status: str
    synthetic_scenario: str


# =========================================================================== #
# Output models                                                               #
# =========================================================================== #
class RecommendedAction(str, Enum):
    ACCEPT_LIABILITY = "ACCEPT_LIABILITY"
    REPRESENT = "REPRESENT"
    PRE_ARBITRATION = "PRE_ARBITRATION"
    REFUND_AND_CLOSE = "REFUND_AND_CLOSE"
    ESCALATE_TO_ISSUER = "ESCALATE_TO_ISSUER"


class LiableParty(str, Enum):
    ISSUER = "ISSUER"
    MERCHANT = "MERCHANT"
    UNDETERMINED = "UNDETERMINED"


class DeadlineView(BaseModel):
    received_date: date
    stage: str
    window_calendar_days: int
    computed_deadline: date
    network_stated_deadline: date
    binding_deadline: date
    deadline_source: Literal["COMPUTED", "NETWORK_STATED"]
    rolled_back_from: date | None
    business_days_to_deadline: int
    calendar_days_to_deadline: int
    internal_target_date: date
    past_deadline: bool
    inside_warning_window: bool


class LiabilityView(BaseModel):
    liable_party: LiableParty
    basis: str
    mechanism: Literal["EMV_CHIP", "THREE_DS"] | None
    liability_shift_applies: bool
    three_ds_status: str | None
    three_ds_eci: str | None
    emv_chip_read: bool
    terminal_emv_capable: bool
    reference: str


class RefundCheck(BaseModel):
    refunds_on_file: int
    refunded_amount: Decimal
    refunded_amount_usd: Decimal
    fully_refunded: bool
    partially_refunded: bool
    credit_promised_at: datetime | None
    credit_promised_not_issued: bool
    credit_issued_before_dispute: bool
    double_credit_risk: bool


class DuplicateCheck(BaseModel):
    is_duplicate: bool
    duplicate_transaction_id: str | None
    duplicate_cleared_on: date | None
    settlement_lag_days: int
    late_presentment_limit_days: int | None
    late_presentment_breach: bool


class EvidenceItem(BaseModel):
    evidence_key: str
    requirement: Literal["REQUIRED", "SUPPORTING"]
    held: bool
    verified: bool
    source: str
    note: str | None = None


class Factor(BaseModel):
    factor: str
    weight: float


class CostBenefitOption(BaseModel):
    action: RecommendedAction
    legal: bool
    blocked_reason: str | None
    expected_loss: Decimal
    net_benefit_versus_accept: Decimal


class CostBenefit(BaseModel):
    dispute_amount: Decimal
    currency: str
    fx_rate_to_usd: Decimal
    dispute_amount_usd: Decimal
    chargeback_fee_usd: Decimal
    representment_fee_usd: Decimal
    pre_arbitration_fee_usd: Decimal
    arbitration_fee_usd: Decimal
    refund_processing_fee_usd: Decimal
    arbitration_escalation_rate: float
    sunk_fees_usd: Decimal
    win_probability: float
    expected_recovery_usd: Decimal
    expected_loss_if_accept_usd: Decimal
    expected_loss_if_recommended_usd: Decimal
    net_benefit_of_recommended_usd: Decimal
    break_even_win_probability: float
    options: list[CostBenefitOption]


class QueueRow(BaseModel):
    dispute_id: str
    case_number: str
    network: str
    reason_code: str
    reason_title: str
    category: str
    stage: str
    response_status: str
    answered: bool
    dispute_amount: Decimal
    currency: str
    dispute_amount_usd: Decimal
    amount_band: str
    issuer_name: str
    deadline: DeadlineView
    liability: LiabilityView
    evidence_required: int
    evidence_held_for_code: int
    evidence_completeness: float
    missing_required_evidence: list[str]
    evidence_claimed_not_verifiable: list[str]
    evidence_gap: bool
    fatal_defects: list[str]
    advisories: list[str]
    win_probability: float
    expected_recovery_usd: Decimal
    net_benefit_of_recommended_usd: Decimal
    recommended_action: RecommendedAction | None
    action_rationale: list[str]


class QueuePage(BaseModel):
    as_of: date
    data: list[QueueRow]
    pagination: PageMeta
    summary: dict[str, Any]


class RespondRequest(StrictModel):
    request_id: uuid.UUID
    dispute_id: str = Field(pattern=r"^DSP-\d{5}$")
    mode: Literal["DRAFT", "SUBMIT"] = "DRAFT"
    action: RecommendedAction | None = None
    additional_evidence: list[str] | None = Field(default=None, max_length=64)
    note: str | None = Field(default=None, max_length=2000)
    override_reason: str | None = Field(default=None, max_length=500)

    @field_validator("additional_evidence")
    @classmethod
    def _known_evidence(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        unknown = sorted({v for v in value if v not in EVIDENCE_KEYS})
        if unknown:
            raise ValueError(f"unknown evidence keys {unknown}")
        return sorted(dict.fromkeys(value))

    @model_validator(mode="after")
    def _override_needs_reason(self) -> "RespondRequest":
        if self.action is not None and not self.override_reason:
            raise ValueError("override_reason is required when action is supplied")
        return self


class ResponsePacket(BaseModel):
    dispute_id: str
    case_number: str
    network: str
    reason_code: str
    reason_title: str
    category: str
    rules_reference: str
    stage_before: str
    stage_after: str
    response_status_after: str
    action: RecommendedAction
    recommended_action: RecommendedAction | None
    overridden: bool
    override_reason: str | None
    deadline: DeadlineView
    liability: LiabilityView
    refund_check: RefundCheck
    duplicate_check: DuplicateCheck
    evidence_packet: list[EvidenceItem]
    missing_required_evidence: list[str]
    evidence_claimed_not_verifiable: list[str]
    evidence_completeness: float
    additional_evidence_accepted: list[str]
    additional_evidence_rejected: list[str]
    fatal_defects: list[str]
    advisories: list[str]
    win_probability: float
    win_probability_factors: list[Factor]
    cost_benefit: CostBenefit
    notes: list[str]
    packet_sha256: str


class RespondResponse(BaseModel):
    request_id: uuid.UUID
    idempotent_replay: bool
    mode: Literal["DRAFT", "SUBMIT"]
    committed: bool
    as_of: date
    submitted_at: datetime | None
    packet: ResponsePacket


class ResponseRecord(BaseModel):
    dispute_id: str
    action: RecommendedAction
    recommended_action: RecommendedAction | None
    overridden: bool
    stage_before: str
    stage_after: str
    response_status: str
    win_probability: float
    expected_loss_usd: Decimal
    packet_sha256: str
    note: str | None
    submitted_at: datetime
    submitted_by: str


# =========================================================================== #
# Evidence verification                                                       #
# =========================================================================== #
def verify_evidence(key: str, d: Dispute, descriptor: str) -> bool:
    """Can the merchant's own records actually back this exhibit?"""
    t, o = d.transaction, d.order
    if key == "PROOF_OF_DELIVERY":
        return bool(o.tracking_number) and o.delivery_confirmed
    if key == "SIGNED_DELIVERY_RECEIPT":
        return bool(o.tracking_number) and o.delivery_confirmed and o.signature_captured
    if key == "AVS_CVV_MATCH_RECORD":
        return t.avs_result in ("Y", "A") and t.cvv_result == "M"
    if key == "THREE_DS_AUTHENTICATION_LOG":
        return t.three_ds.attempted and t.three_ds.authentication_status in ("Y", "A")
    if key == "IP_DEVICE_MATCH_EVIDENCE":
        return t.ip_address_country == t.billing_country and bool(t.device_fingerprint)
    if key == "CARDHOLDER_IDENTIFICATION":
        return bool(t.customer_id) and t.avs_result in ("Y", "A", "Z", "P")
    if key == "PRIOR_UNDISPUTED_TRANSACTIONS":
        return o.prior_successful_transactions_same_card >= 2
    if key == "DIGITAL_GOODS_ACCESS_LOG":
        return o.digital_goods and o.access_log_events > 0
    if key == "TERMS_AND_CONDITIONS_ACCEPTANCE":
        return o.terms_accepted
    if key == "CANCELLATION_POLICY_DISCLOSURE":
        return o.cancellation_policy_shown
    if key == "CANCELLATION_RECORD":
        return o.subscription is None or not o.subscription.billed_after_cancellation
    if key == "REFUND_PROOF":
        return bool(o.refund_history)
    if key == "DUPLICATE_CHECK_RECORD":
        return not d.duplicate_clearing.is_duplicate
    if key == "EMV_TERMINAL_CERTIFICATION":
        return t.terminal_emv_capable
    if key == "AUTHORIZATION_RECORD":
        return bool(t.auth_code) and t.auth_response == "APPROVED"
    if key == "CARD_IMPRINT_OR_PIN_RECORD":
        return t.entry_mode.startswith("CARD_PRESENT") and (t.emv_chip_read or t.pin_verified)
    if key == "DESCRIPTOR_EVIDENCE":
        return t.descriptor_used == descriptor
    if key == "SERVICE_PROVIDED_PROOF":
        return o.digital_goods or o.delivery_confirmed or o.subscription is not None
    return key in TRUSTED_EVIDENCE


EVIDENCE_SOURCE = {
    "PROOF_OF_DELIVERY": "carrier tracking and delivery confirmation",
    "SIGNED_DELIVERY_RECEIPT": "carrier signature capture",
    "AVS_CVV_MATCH_RECORD": "authorisation response (AVS and CVV2 result codes)",
    "THREE_DS_AUTHENTICATION_LOG": "3-D Secure authentication log (ACS transaction id and ECI)",
    "IP_DEVICE_MATCH_EVIDENCE": "checkout session (IP geolocation and device fingerprint)",
    "CARDHOLDER_IDENTIFICATION": "customer account record and billing address verification",
    "PRIOR_UNDISPUTED_TRANSACTIONS": "prior undisputed transactions on the same card token",
    "DIGITAL_GOODS_ACCESS_LOG": "entitlement and access log",
    "TERMS_AND_CONDITIONS_ACCEPTANCE": "checkout terms acceptance record",
    "CANCELLATION_POLICY_DISCLOSURE": "cancellation and refund policy as displayed at checkout",
    "CANCELLATION_RECORD": "subscription cancellation and billing record",
    "REFUND_PROOF": "credit transaction and acquirer reference number",
    "DUPLICATE_CHECK_RECORD": "clearing file comparison of the two presentments",
    "EMV_TERMINAL_CERTIFICATION": "terminal EMV certification record",
    "AUTHORIZATION_RECORD": "authorisation approval log",
    "CARD_IMPRINT_OR_PIN_RECORD": "card-present entry data (chip or PIN verification)",
    "DESCRIPTOR_EVIDENCE": "statement descriptor as billed",
    "SERVICE_PROVIDED_PROOF": "service delivery record",
    "REBUTTAL_LETTER": "merchant rebuttal letter",
    "TRANSACTION_RECEIPT": "transaction receipt or invoice",
    "CLEARING_RECORD": "clearing and settlement record",
    "MERCHANDISE_DESCRIPTION": "product description as advertised",
    "CURRENCY_CONVERSION_RECORD": "currency and conversion disclosure",
    "FRAUD_MONITORING_EXIT_PROOF": "network fraud-monitoring programme exit confirmation",
}


# =========================================================================== #
# Assessment                                                                  #
# =========================================================================== #
class Assessment(BaseModel):
    dispute_id: str
    code: ReasonCode
    deadline: DeadlineView
    liability: LiabilityView
    refund_check: RefundCheck
    duplicate_check: DuplicateCheck
    evidence_packet: list[EvidenceItem]
    missing_required: list[str]
    claimed_not_verifiable: list[str]
    completeness: float
    fatal_defects: list[str]
    advisories: list[str]
    win_probability: float
    factors: list[Factor]
    cost_benefit: CostBenefit
    recommended_action: RecommendedAction | None
    rationale: list[str]
    amount_usd: Decimal
    answered: bool


def amount_band(usd: Decimal) -> str:
    if usd < Decimal("50"):
        return "UNDER_50"
    if usd < Decimal("250"):
        return "50_250"
    if usd < Decimal("1000"):
        return "250_1000"
    if usd < Decimal("5000"):
        return "1000_5000"
    return "OVER_5000"


class Engine:
    def __init__(self, profile: MerchantProfile, networks: list[NetworkRules], codes: list[ReasonCode],
                 programmes: list[MonitoringProgramme], disputes: list[Dispute], metadata: dict[str, Any]) -> None:
        self.metadata = metadata
        self.profile = profile
        self.networks = {n.network: n for n in networks}
        self.codes: dict[tuple[str, str], ReasonCode] = {}
        self.programmes = programmes
        self.mix = {m.network: m for m in profile.network_mix}
        self.fx = {k: Decimal(str(v)) for k, v in metadata.get("fx_rates_to_usd", {}).items()}
        self.disputes: dict[str, Dispute] = {}
        self.responses: dict[str, ResponseRecord] = {}
        self.lock = threading.RLock()
        for c in codes:
            if c.network not in self.networks:
                raise ValueError(f"reason code {c.reason_code} cites unknown network {c.network}")
            self.codes[(c.network, c.reason_code)] = c
        for d in disputes:
            if d.dispute_id in self.disputes:
                raise ValueError(f"duplicate dispute {d.dispute_id}")
            if (d.network, d.reason_code) not in self.codes:
                raise ValueError(f"{d.dispute_id}: unknown reason code {d.network}/{d.reason_code}")
            if d.currency not in self.fx:
                raise ValueError(f"{d.dispute_id}: no FX rate for {d.currency}")
            self.disputes[d.dispute_id] = d

    # ---- money ---------------------------------------------------------- #
    def to_usd(self, amount: Decimal, currency: str) -> Decimal:
        return money(amount * self.fx[currency])

    # ---- deadlines ------------------------------------------------------ #
    def deadline_for(self, d: Dispute, today: date) -> DeadlineView:
        rules = self.networks[d.network]
        code = self.codes[(d.network, d.reason_code)]
        stage = d.dispute_stage
        if stage in ("INQUIRY", "FIRST_CHARGEBACK"):
            window = code.response_window_days
        elif stage in rules.response_windows_days:
            window = rules.response_windows_days[stage]
        else:
            window = code.response_window_days
        raw = d.received_date + timedelta(days=window)
        rolled = roll_back_to_business_day(raw)
        stated = roll_back_to_business_day(d.network_deadline)
        binding = min(rolled, stated)
        source = "COMPUTED" if binding == rolled and rolled <= stated else "NETWORK_STATED"
        business_left = business_days_between(today, binding)
        return DeadlineView(
            received_date=d.received_date, stage=stage, window_calendar_days=window, computed_deadline=rolled,
            network_stated_deadline=stated, binding_deadline=binding, deadline_source=source,
            rolled_back_from=raw if rolled != raw else None, business_days_to_deadline=business_left,
            calendar_days_to_deadline=(binding - today).days,
            internal_target_date=shift_business_days(binding, -settings.internal_buffer_business_days),
            past_deadline=binding < today,
            inside_warning_window=0 <= business_left <= settings.deadline_warning_business_days)

    # ---- liability shift ------------------------------------------------ #
    def liability_for(self, d: Dispute, code: ReasonCode) -> LiabilityView:
        rules = self.networks[d.network]
        t = d.transaction
        party, basis = LiableParty.UNDETERMINED, "No liability shift applies to this reason code."
        if code.liability_shift_mechanism == "EMV_CHIP":
            if t.emv_chip_read and t.terminal_emv_capable:
                party = LiableParty.ISSUER
                basis = ("Chip-read transaction on an EMV-certified terminal: the chip liability shift leaves the "
                         "counterfeit loss with the issuer, so the chargeback is invalid.")
            elif not t.terminal_emv_capable:
                party = LiableParty.MERCHANT
                basis = ("Transaction accepted on a terminal that is not EMV-certified: the chip liability shift "
                         "moves the counterfeit loss to the merchant.")
            else:
                basis = "Chip liability shift code, but the transaction was not chip-read on a certified terminal."
        elif code.liability_shift_mechanism == "THREE_DS":
            tds = t.three_ds
            if tds.attempted and tds.authentication_status == "Y" and (tds.eci or "") in rules.authenticated_eci:
                party = LiableParty.ISSUER
                basis = (f"Fully authenticated 3-D Secure e-commerce transaction (ECI {tds.eci}): liability for "
                         "an unauthorised-use claim sits with the issuer.")
            elif tds.attempted and tds.authentication_status == "A" and (tds.eci or "") in rules.attempted_eci:
                party = LiableParty.ISSUER
                basis = (f"Attempted 3-D Secure authentication (ECI {tds.eci}): {d.network} honours the attempt, so "
                         "liability sits with the issuer.")
            elif tds.attempted:
                basis = (f"3-D Secure was attempted but the result (status {tds.authentication_status}, "
                         f"ECI {tds.eci}) does not carry a liability shift on {d.network}.")
            else:
                basis = "Card-absent fraud claim with no 3-D Secure authentication: the merchant carries liability."
        return LiabilityView(liable_party=party, basis=basis, mechanism=code.liability_shift_mechanism,
                             liability_shift_applies=code.liability_shift_applies,
                             three_ds_status=t.three_ds.authentication_status, three_ds_eci=t.three_ds.eci,
                             emv_chip_read=t.emv_chip_read, terminal_emv_capable=t.terminal_emv_capable,
                             reference=rules.rules_reference)

    # ---- evidence ------------------------------------------------------- #
    def evidence_for(self, d: Dispute, code: ReasonCode,
                     extra: list[str] | None = None) -> tuple[list[EvidenceItem], list[str], list[str], list[str],
                                                              list[str], float, bool]:
        descriptor = self.profile.statement_descriptor
        claimed = set(d.evidence_held)
        accepted_extra: list[str] = []
        rejected_extra: list[str] = []
        for key in extra or []:
            if key in claimed:
                rejected_extra.append(key)
            elif verify_evidence(key, d, descriptor):
                claimed.add(key)
                accepted_extra.append(key)
            else:
                rejected_extra.append(key)
        required = list(dict.fromkeys(code.required_evidence))
        supporting = [k for k in code.supporting_evidence if k not in required]
        items: list[EvidenceItem] = []
        satisfied: set[str] = set()
        claimed_bad: list[str] = []
        substitute = False
        for key in required + supporting:
            requirement = "REQUIRED" if key in required else "SUPPORTING"
            held = key in claimed
            verified = held and verify_evidence(key, d, descriptor)
            note = None
            if held and not verified:
                claimed_bad.append(key)
                note = "Claimed in the case file but the transaction record cannot support it."
            if (key == "PROOF_OF_DELIVERY" and not verified and d.order.digital_goods
                    and d.order.access_log_events > 0):
                # Digital fulfilment: the entitlement and access log stands in for carrier delivery proof.
                verified = True
                held = True
                substitute = True
                note = "Satisfied by the digital-goods access log in place of carrier delivery proof."
            if verified:
                satisfied.add(key)
            items.append(EvidenceItem(evidence_key=key, requirement=requirement, held=held, verified=verified,
                                      source=EVIDENCE_SOURCE.get(key, "merchant case file"), note=note))
        missing = [k for k in required if k not in satisfied]
        completeness = round(len([k for k in required if k in satisfied]) / len(required), 4)
        if substitute:
            items.sort(key=lambda i: (i.requirement != "REQUIRED", i.evidence_key))
        return items, missing, sorted(set(claimed_bad)), accepted_extra, rejected_extra, completeness, substitute

    # ---- defects -------------------------------------------------------- #
    def defects_for(self, d: Dispute, code: ReasonCode, satisfied_required: set[str], liability: LiabilityView,
                    substitute: bool) -> tuple[list[str], list[str], RefundCheck, DuplicateCheck]:
        fatal: list[str] = []
        advisories: list[str] = []
        t, o = d.transaction, d.order
        required = set(code.required_evidence)
        refunded = sum((r.amount for r in o.refund_history if r.currency == d.currency), ZERO)
        fully = refunded >= d.dispute_amount
        credit_required = "REFUND_PROOF" in required
        promised_not_issued = o.credit_promised_at is not None and not o.refund_history
        # A credit issued BEFORE the dispute arrived is the "credit previously issued" remedy: it is the
        # strongest exhibit there is. A credit issued AFTER it is a duplicate the acquirer must reverse.
        last_credit = max((r.refunded_on for r in o.refund_history), default=None)
        credit_predates_dispute = bool(fully and last_credit is not None and last_credit <= d.received_date)
        double_credit = fully and not credit_required and not credit_predates_dispute
        if credit_required and not o.refund_history:
            fatal.append("PROMISED_CREDIT_NOT_ISSUED" if o.credit_promised_at else "CREDIT_NOT_ISSUED")
        elif credit_required and o.refund_history:
            advisories.append("CREDIT_PROOF_ON_FILE")
        elif fully and credit_predates_dispute:
            advisories.append("FULL_CREDIT_ISSUED_BEFORE_DISPUTE")
        elif fully:
            fatal.append("FULL_CREDIT_ALREADY_ISSUED")
        elif refunded > 0:
            advisories.append("PARTIAL_CREDIT_ALREADY_ISSUED")
        if promised_not_issued and "PROMISED_CREDIT_NOT_ISSUED" not in fatal:
            fatal.append("PROMISED_CREDIT_NOT_ISSUED")
        if d.duplicate_clearing.is_duplicate:
            if "DUPLICATE_CHECK_RECORD" in required:
                fatal.append("DUPLICATE_CLEARING_CONFIRMED")
            else:
                advisories.append("DUPLICATE_CLEARING_DETECTED")
        if o.subscription is not None and o.subscription.billed_after_cancellation:
            fatal.append("BILLED_AFTER_CANCELLATION")
        lag = (t.settlement_date - t.transaction_date).days
        breach = code.late_presentment_rule_days is not None and lag > code.late_presentment_rule_days
        if breach:
            fatal.append("LATE_PRESENTMENT_OUT_OF_WINDOW")
        if "PROOF_OF_DELIVERY" in required and "PROOF_OF_DELIVERY" not in satisfied_required:
            fatal.append("NO_ACCESS_LOG_FOR_DIGITAL_GOODS" if o.digital_goods else "NO_PROOF_OF_DELIVERY")
        if substitute:
            advisories.append("DELIVERY_PROVEN_BY_ACCESS_LOG")
        if liability.liable_party == LiableParty.MERCHANT:
            fatal.append("EMV_LIABILITY_SHIFTED_TO_MERCHANT")
        if not code.representment_permitted:
            fatal.append("REPRESENTMENT_NOT_PERMITTED_BY_NETWORK")
        if t.descriptor_used != self.profile.statement_descriptor:
            advisories.append("DESCRIPTOR_DIFFERS_FROM_REGISTERED_PROFILE")
        if o.prior_dispute_count_same_card >= 2:
            advisories.append("REPEAT_DISPUTER_ON_THIS_CARD")
        if not o.delivery_address_matches_billing:
            advisories.append("DELIVERY_ADDRESS_DIFFERS_FROM_BILLING")
        refund_check = RefundCheck(refunds_on_file=len(o.refund_history), refunded_amount=money(refunded),
                                   refunded_amount_usd=self.to_usd(refunded, d.currency), fully_refunded=fully,
                                   partially_refunded=refunded > 0 and not fully,
                                   credit_promised_at=o.credit_promised_at,
                                   credit_promised_not_issued=promised_not_issued,
                                   credit_issued_before_dispute=credit_predates_dispute,
                                   double_credit_risk=double_credit)
        duplicate_check = DuplicateCheck(is_duplicate=d.duplicate_clearing.is_duplicate,
                                         duplicate_transaction_id=d.duplicate_clearing.duplicate_transaction_id,
                                         duplicate_cleared_on=d.duplicate_clearing.duplicate_cleared_on,
                                         settlement_lag_days=lag,
                                         late_presentment_limit_days=code.late_presentment_rule_days,
                                         late_presentment_breach=breach)
        return sorted(dict.fromkeys(fatal)), sorted(dict.fromkeys(advisories)), refund_check, duplicate_check

    # ---- win probability ------------------------------------------------ #
    def win_probability(self, d: Dispute, code: ReasonCode, satisfied: set[str], missing: list[str],
                        liability: LiabilityView, fatal: list[str], completeness: float,
                        amount_usd: Decimal, past_deadline: bool) -> tuple[float, list[Factor]]:
        t, o = d.transaction, d.order
        factors: list[Factor] = []

        def add(name: str, weight: float) -> None:
            if abs(weight) >= 0.005:
                factors.append(Factor(factor=name, weight=round(weight, 3)))

        add(f"BASE_RATE_{code.category}", BASE_LOGIT[code.category])
        add(f"NETWORK_{d.network}", NETWORK_LOGIT[d.network])
        add("EVIDENCE_COMPLETENESS", 1.2 * (completeness - 0.5))
        if missing:
            add("MISSING_REQUIRED_EVIDENCE", max(-2.4, -0.6 * len(missing)))
        avs_weight = {"Y": 0.35, "A": 0.05, "Z": 0.0, "P": 0.0, "S": -0.2, "R": -0.1, "U": -0.15, "N": -0.55}
        add(f"AVS_{t.avs_result}", avs_weight[t.avs_result])
        cvv_weight = {"M": 0.45, "N": -0.70, "P": 0.0, "U": -0.10, "S": -0.25}
        add(f"CVV_{t.cvv_result}", cvv_weight[t.cvv_result])
        if liability.liable_party == LiableParty.ISSUER and code.liability_shift_mechanism == "THREE_DS":
            add("THREE_DS_LIABILITY_SHIFT", 1.9 if t.three_ds.authentication_status == "Y" else 0.9)
        elif t.three_ds.attempted and t.three_ds.authentication_status in ("Y", "A"):
            add("THREE_DS_AUTHENTICATION_ON_FILE", 0.5)
        if liability.liable_party == LiableParty.ISSUER and code.liability_shift_mechanism == "EMV_CHIP":
            add("EMV_CHIP_LIABILITY_SHIFT", 2.1)
        if liability.liable_party == LiableParty.MERCHANT:
            add("EMV_TERMINAL_NOT_CERTIFIED", -2.3)
        if "PROOF_OF_DELIVERY" in satisfied:
            add("DELIVERY_CONFIRMED", 0.95)
        if "SIGNED_DELIVERY_RECEIPT" in satisfied:
            add("DELIVERY_SIGNATURE", 0.45)
        if "PROOF_OF_DELIVERY" in code.required_evidence and "PROOF_OF_DELIVERY" not in satisfied:
            add("NO_DELIVERY_PROOF", -2.2)
        if o.digital_goods and o.access_log_events > 0:
            add("DIGITAL_ACCESS_LOG", 0.85)
        if o.prior_successful_transactions_same_card >= 2:
            add("PRIOR_UNDISPUTED_TRANSACTIONS", 0.65)
        if o.prior_successful_transactions_same_card >= 5:
            add("LONG_UNDISPUTED_HISTORY", 0.25)
        if code.category == "CONSUMER_DISPUTE":
            add("TERMS_ACCEPTED" if o.terms_accepted else "TERMS_NOT_ACCEPTED", 0.30 if o.terms_accepted else -0.40)
            add("CANCELLATION_POLICY_DISCLOSED" if o.cancellation_policy_shown else "NO_CANCELLATION_POLICY",
                0.25 if o.cancellation_policy_shown else -0.35)
        if code.category == "FRAUD" and o.prior_dispute_count_same_card >= 2:
            add("REPEAT_DISPUTER_PATTERN", 0.30)
        if code.category == "FRAUD" and t.ip_address_country != t.billing_country:
            add("IP_COUNTRY_MISMATCH", -0.45)
        if code.category == "FRAUD" and not o.delivery_address_matches_billing:
            add("DELIVERY_ADDRESS_MISMATCH", -0.35)
        if t.descriptor_used != self.profile.statement_descriptor:
            add("DESCRIPTOR_MISMATCH", -0.85 if "DESCRIPTOR_EVIDENCE" in code.required_evidence else -0.20)
        if "BILLED_AFTER_CANCELLATION" in fatal:
            add("BILLED_AFTER_CANCELLATION", -2.6)
        if "DUPLICATE_CLEARING_CONFIRMED" in fatal:
            add("DUPLICATE_CLEARING_CONFIRMED", -2.8)
        if "LATE_PRESENTMENT_OUT_OF_WINDOW" in fatal:
            add("LATE_PRESENTMENT_OUT_OF_WINDOW", -2.5)
        if "PROMISED_CREDIT_NOT_ISSUED" in fatal or "CREDIT_NOT_ISSUED" in fatal:
            add("CREDIT_NOT_ISSUED", -2.4)
        if "FULL_CREDIT_ALREADY_ISSUED" in fatal:
            add("FULL_CREDIT_ALREADY_ISSUED", -1.8)
        refunded_total = sum((r.amount for r in o.refund_history if r.currency == d.currency), ZERO)
        last_credit_on = max((r.refunded_on for r in o.refund_history), default=None)
        if refunded_total >= d.dispute_amount and last_credit_on is not None \
                and last_credit_on <= d.received_date and "REFUND_PROOF" not in code.required_evidence:
            # The cardholder already has their money back; the dispute is invalid on its face.
            add("FULL_CREDIT_ISSUED_BEFORE_DISPUTE", 2.6)
        if "REFUND_PROOF" in satisfied and "REFUND_PROOF" in code.required_evidence:
            add("CREDIT_PROOF_ON_FILE", 2.2)
        if d.dispute_stage in ("PRE_ARBITRATION", "ARBITRATION"):
            add("ISSUER_ALREADY_PUSHED_BACK", -0.35)
        if amount_usd > Decimal("1000"):
            add("HIGH_VALUE_EXTRA_SCRUTINY", -0.15)
        logit = sum(f.weight for f in factors)
        p = 1.0 / (1.0 + math.exp(-logit))
        if past_deadline:
            p = 0.0
        elif liability.liable_party == LiableParty.ISSUER:
            p = max(p, 0.90)
        elif liability.liable_party == LiableParty.MERCHANT or fatal:
            p = min(p, 0.06)
        if not past_deadline:
            p = min(max(p, settings.win_probability_floor), settings.win_probability_ceiling)
        factors.sort(key=lambda f: -abs(f.weight))
        return round(p, 4), factors

    # ---- cost-benefit --------------------------------------------------- #
    def expected_losses(self, stage: str, amount_usd: Decimal, fees: NetworkFees,
                        p: Decimal) -> dict[str, Decimal]:
        cb, rep = fees.chargeback_fee_usd, fees.representment_fee_usd
        pre, arb, refund = fees.pre_arbitration_fee_usd, fees.arbitration_fee_usd, fees.refund_processing_fee_usd
        lose = ONE - p
        out: dict[str, Decimal] = {"ACCEPT_LIABILITY": money(amount_usd + cb)}
        if stage == "INQUIRY":
            out["REFUND_AND_CLOSE"] = money(amount_usd + refund)
            fight = money(rep + lose * (amount_usd + cb))
            out["REPRESENT"] = fight
            out["ESCALATE_TO_ISSUER"] = fight
        elif stage == "FIRST_CHARGEBACK":
            fight = money(rep + cb + lose * amount_usd)
            out["REPRESENT"] = fight
            out["ESCALATE_TO_ISSUER"] = fight
        elif stage == "REPRESENTMENT":
            escalation = Decimal(str(settings.arbitration_escalation_rate)) * arb
            out["PRE_ARBITRATION"] = money(pre + cb + lose * (amount_usd + escalation))
        elif stage == "PRE_ARBITRATION":
            out["PRE_ARBITRATION"] = money(arb + cb + lose * amount_usd)
        return out

    def break_even(self, stage: str, amount_usd: Decimal, fees: NetworkFees) -> float:
        """Win probability at which fighting costs the same as accepting."""
        if amount_usd <= 0:
            return 1.0
        if stage == "INQUIRY":
            return round(min(1.0, float(fees.representment_fee_usd / (amount_usd + fees.chargeback_fee_usd))), 4)
        if stage == "FIRST_CHARGEBACK":
            return round(min(1.0, float(fees.representment_fee_usd / amount_usd)), 4)
        if stage == "REPRESENTMENT":
            escalation = Decimal(str(settings.arbitration_escalation_rate)) * fees.arbitration_fee_usd
            return round(min(1.0, float((fees.pre_arbitration_fee_usd + escalation) / (amount_usd + escalation))), 4)
        if stage == "PRE_ARBITRATION":
            return round(min(1.0, float(fees.arbitration_fee_usd / amount_usd)), 4)
        return 1.0

    # ---- recommendation ------------------------------------------------- #
    def recommend(self, d: Dispute, code: ReasonCode, liability: LiabilityView, fatal: list[str],
                  refund_check: RefundCheck, missing: list[str], completeness: float, p: float,
                  losses: dict[str, Decimal], past_deadline: bool) -> tuple[RecommendedAction | None,
                                                                            list[str], dict[str, str]]:
        stage = d.dispute_stage
        legal = [a for a in ACTION_ORDER if (stage, a) in ACTION_TRANSITIONS]
        blocked: dict[str, str] = {}
        for action in legal:
            if action in FIGHTING_ACTIONS and not code.representment_permitted:
                blocked[action] = "REPRESENTMENT_NOT_PERMITTED"
            elif action == "ESCALATE_TO_ISSUER" and liability.liable_party != LiableParty.ISSUER:
                blocked[action] = "NO_LIABILITY_SHIFT"
            elif action in FIGHTING_ACTIONS and completeness <= 0:
                blocked[action] = "NO_VERIFIABLE_EVIDENCE"
            elif past_deadline and action != "ACCEPT_LIABILITY":
                blocked[action] = "RESPONSE_WINDOW_CLOSED"
        rationale: list[str] = []
        if not legal:
            return None, ["The case is closed to further merchant filings."], blocked
        if past_deadline:
            rationale.append("The binding response deadline has passed: the network will not accept a filing, so "
                             "the chargeback stands.")
            return RecommendedAction.ACCEPT_LIABILITY, rationale, blocked
        if liability.liable_party == LiableParty.ISSUER and blocked.get("ESCALATE_TO_ISSUER") is None \
                and "ESCALATE_TO_ISSUER" in legal:
            rationale.append(liability.basis)
            rationale.append("Assert the liability shift rather than arguing the merits: the chargeback was raised "
                             "against the network's own rules.")
            return RecommendedAction.ESCALATE_TO_ISSUER, rationale, blocked
        if fatal:
            rationale.append("Disqualifying defects on this case: " + ", ".join(fatal) + ".")
            if refund_check.double_credit_risk:
                rationale.append("A full credit was already issued, so the claim cannot be defended on the merits. "
                                 "Accept and have the acquirer reverse the duplicate credit -- do not refund again.")
                return RecommendedAction.ACCEPT_LIABILITY, rationale, blocked
            if stage == "INQUIRY" and "REFUND_AND_CLOSE" in legal:
                rationale.append("Resolve it at the inquiry stage: a credit now avoids the chargeback fee and keeps "
                                 "the case out of the dispute ratio.")
                return RecommendedAction.REFUND_AND_CLOSE, rationale, blocked
            rationale.append("Accept liability rather than spend a representment fee on an indefensible case.")
            return RecommendedAction.ACCEPT_LIABILITY, rationale, blocked
        accept_loss = losses["ACCEPT_LIABILITY"]
        best: tuple[Decimal, int, str] | None = None
        for index, action in enumerate(ACTION_ORDER):
            if action not in legal or action in blocked or action not in losses:
                continue
            if action in FIGHTING_ACTIONS:
                floor = settings.min_win_probability_pre_arbitration if action == "PRE_ARBITRATION" \
                    else settings.min_win_probability_to_represent
                if p < floor:
                    blocked[action] = f"WIN_PROBABILITY_BELOW_{int(round(floor * 100))}_PERCENT"
                    continue
                if accept_loss - losses[action] < settings.min_net_benefit_usd:
                    blocked[action] = "NET_BENEFIT_BELOW_THRESHOLD"
                    continue
            candidate = (losses[action], index, action)
            if best is None or candidate[:2] < best[:2]:
                best = candidate
        if best is None or best[2] == "ACCEPT_LIABILITY":
            if stage == "INQUIRY" and "REFUND_AND_CLOSE" in legal and "REFUND_AND_CLOSE" not in blocked:
                rationale.append(f"Fighting is not worth it at a {p:.0%} win probability; a credit at the inquiry "
                                 "stage costs less than a chargeback plus its fee.")
                return RecommendedAction.REFUND_AND_CLOSE, rationale, blocked
            rationale.append(f"No filing beats accepting: win probability {p:.0%}, expected loss if accepted "
                             f"USD {accept_loss}.")
            return RecommendedAction.ACCEPT_LIABILITY, rationale, blocked
        action = best[2]
        if action == "REFUND_AND_CLOSE":
            rationale.append("A credit at the inquiry stage is the cheapest outcome and avoids the chargeback fee.")
        else:
            rationale.append(f"Win probability {p:.0%} on {len(code.required_evidence) - len(missing)} of "
                             f"{len(code.required_evidence)} required exhibits; expected loss USD {best[0]} against "
                             f"USD {accept_loss} if accepted.")
            if missing:
                rationale.append("Gather before filing: " + ", ".join(missing) + ".")
        return RecommendedAction(action), rationale, blocked

    # ---- full assessment ------------------------------------------------ #
    def assess(self, d: Dispute, today: date, extra: list[str] | None = None) -> tuple[Assessment, list[str], list[str]]:
        code = self.codes[(d.network, d.reason_code)]
        rules = self.networks[d.network]
        deadline = self.deadline_for(d, today)
        liability = self.liability_for(d, code)
        items, missing, claimed_bad, accepted, rejected, completeness, substitute = self.evidence_for(d, code, extra)
        satisfied = {i.evidence_key for i in items if i.verified}
        required_satisfied = {i.evidence_key for i in items if i.verified and i.requirement == "REQUIRED"}
        fatal, advisories, refund_check, duplicate_check = self.defects_for(d, code, required_satisfied, liability,
                                                                            substitute)
        amount_usd = self.to_usd(d.dispute_amount, d.currency)
        p, factors = self.win_probability(d, code, satisfied, missing, liability, fatal, completeness, amount_usd,
                                          deadline.past_deadline)
        losses = self.expected_losses(d.dispute_stage, amount_usd, rules.fees, Decimal(str(p)))
        action, rationale, blocked = self.recommend(d, code, liability, fatal, refund_check, missing, completeness,
                                                    p, losses, deadline.past_deadline)
        legal = [a for a in ACTION_ORDER if (d.dispute_stage, a) in ACTION_TRANSITIONS]
        accept_loss = losses["ACCEPT_LIABILITY"]
        options = [CostBenefitOption(action=RecommendedAction(a), legal=a in legal and a not in blocked,
                                     blocked_reason=blocked.get(a), expected_loss=losses[a],
                                     net_benefit_versus_accept=money(accept_loss - losses[a]))
                   for a in ACTION_ORDER if a in losses and a in legal]
        chosen_loss = losses.get(action.value, accept_loss) if action is not None else accept_loss
        cost_benefit = CostBenefit(
            dispute_amount=money(d.dispute_amount), currency=d.currency, fx_rate_to_usd=self.fx[d.currency],
            dispute_amount_usd=amount_usd, chargeback_fee_usd=rules.fees.chargeback_fee_usd,
            representment_fee_usd=rules.fees.representment_fee_usd,
            pre_arbitration_fee_usd=rules.fees.pre_arbitration_fee_usd,
            arbitration_fee_usd=rules.fees.arbitration_fee_usd,
            refund_processing_fee_usd=rules.fees.refund_processing_fee_usd,
            arbitration_escalation_rate=settings.arbitration_escalation_rate,
            sunk_fees_usd=rules.fees.chargeback_fee_usd if d.dispute_stage != "INQUIRY" else ZERO,
            win_probability=p, expected_recovery_usd=money(Decimal(str(p)) * amount_usd),
            expected_loss_if_accept_usd=accept_loss, expected_loss_if_recommended_usd=chosen_loss,
            net_benefit_of_recommended_usd=money(accept_loss - chosen_loss),
            break_even_win_probability=self.break_even(d.dispute_stage, amount_usd, rules.fees), options=options)
        assessment = Assessment(
            dispute_id=d.dispute_id, code=code, deadline=deadline, liability=liability, refund_check=refund_check,
            duplicate_check=duplicate_check, evidence_packet=items, missing_required=missing,
            claimed_not_verifiable=claimed_bad, completeness=completeness, fatal_defects=fatal,
            advisories=advisories, win_probability=p, factors=factors, cost_benefit=cost_benefit,
            recommended_action=action, rationale=rationale, amount_usd=amount_usd,
            answered=d.dispute_id in self.responses)
        return assessment, accepted, rejected

    def row(self, d: Dispute, a: Assessment) -> QueueRow:
        return QueueRow(
            dispute_id=d.dispute_id, case_number=d.case_number, network=d.network, reason_code=d.reason_code,
            reason_title=a.code.title, category=a.code.category, stage=d.dispute_stage,
            response_status=d.response_status, answered=a.answered, dispute_amount=money(d.dispute_amount),
            currency=d.currency, dispute_amount_usd=a.amount_usd, amount_band=amount_band(a.amount_usd),
            issuer_name=d.issuer_name, deadline=a.deadline, liability=a.liability,
            evidence_required=len(a.code.required_evidence),
            evidence_held_for_code=len(a.code.required_evidence) - len(a.missing_required),
            evidence_completeness=a.completeness, missing_required_evidence=a.missing_required,
            evidence_claimed_not_verifiable=a.claimed_not_verifiable, evidence_gap=bool(a.missing_required),
            fatal_defects=a.fatal_defects, advisories=a.advisories, win_probability=a.win_probability,
            expected_recovery_usd=a.cost_benefit.expected_recovery_usd,
            net_benefit_of_recommended_usd=a.cost_benefit.net_benefit_of_recommended_usd,
            recommended_action=a.recommended_action, action_rationale=a.rationale)

    # ---- monitoring programmes ------------------------------------------ #
    def monitoring(self) -> list[dict[str, Any]]:
        counts: dict[str, int] = defaultdict(int)
        fraud_usd: dict[str, Decimal] = defaultdict(lambda: ZERO)
        for d in self.disputes.values():
            counts[d.network] += 1
            if self.codes[(d.network, d.reason_code)].category == "FRAUD":
                fraud_usd[d.network] += self.to_usd(d.dispute_amount, d.currency)
        out: list[dict[str, Any]] = []
        for prog in self.programmes:
            mix = self.mix.get(prog.network)
            if mix is None:
                continue
            if prog.metric == "DISPUTE_COUNT_RATIO":
                numerator: Decimal | int = counts[prog.network]
                value = counts[prog.network] / mix.monthly_transaction_count
                gated = counts[prog.network] >= prog.min_dispute_count
                headroom = f"{max(0, int(prog.standard_ratio * mix.monthly_transaction_count) - counts[prog.network])} disputes"
            else:
                numerator = money(fraud_usd[prog.network])
                value = float(fraud_usd[prog.network] / mix.monthly_sales_volume_usd)
                gated = fraud_usd[prog.network] >= prog.min_fraud_volume_usd
                limit = money(Decimal(str(prog.standard_ratio)) * mix.monthly_sales_volume_usd)
                headroom = f"USD {money(max(ZERO, limit - fraud_usd[prog.network]))}"
            if gated and value >= prog.excessive_ratio:
                status = "EXCESSIVE"
            elif gated and value >= prog.standard_ratio:
                status = "STANDARD"
            elif value >= prog.early_warning_ratio:
                status = "EARLY_WARNING"
            else:
                status = "OK"
            out.append({"programme": prog.programme, "network": prog.network, "name": prog.name,
                        "metric": prog.metric, "numerator": str(numerator),
                        "denominator": (mix.monthly_transaction_count if prog.metric == "DISPUTE_COUNT_RATIO"
                                        else str(mix.monthly_sales_volume_usd)),
                        "ratio": round(value, 6), "early_warning_ratio": prog.early_warning_ratio,
                        "standard_ratio": prog.standard_ratio, "excessive_ratio": prog.excessive_ratio,
                        "threshold_gate_met": gated, "status": status, "headroom_to_standard": headroom,
                        "reference": prog.reference})
        return out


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
    metadata = dict(raw.get("metadata", {}))
    metadata["fx_rates_to_usd"] = raw.get("fx_rates_to_usd", {})
    state.engine = Engine(MerchantProfile.model_validate(raw["merchant_profile"]),
                          parse_rows(NetworkRules, raw, "networks"),
                          parse_rows(ReasonCode, raw, "reason_codes"),
                          parse_rows(MonitoringProgramme, raw, "monitoring_programmes"),
                          parse_rows(Dispute, raw, "disputes"), metadata)
    state.idempotency = IdempotencyCache()
    state.started_at = utcnow()
    logger.info("Loaded %d disputes, %d reason codes across %d networks", len(state.engine.disputes),
                len(state.engine.codes), len(state.engine.networks))
    yield


app = FastAPI(title=settings.app_name, version=settings.app_version, lifespan=lifespan,
              responses={401: {"model": ErrorEnvelope}, 422: {"model": ErrorEnvelope}, 429: {"model": ErrorEnvelope}})
install_infra(app)


@app.get("/health", tags=["ops"])
def health() -> dict[str, Any]:
    as_of = state.engine.metadata.get("as_of_date")
    age = (utcnow().date() - date.fromisoformat(as_of)).days if as_of else None
    return {"status": "ok", "version": settings.app_version, "disputes": len(state.engine.disputes),
            "reason_codes": len(state.engine.codes), "networks": sorted(state.engine.networks),
            "responses_recorded": len(state.engine.responses), "as_of_date": as_of, "data_age_days": age,
            "uptime_seconds": int((utcnow() - state.started_at).total_seconds())}


@app.get("/api/v1/disputes/queue", response_model=QueuePage, tags=["disputes"])
def dispute_queue(
    _: Annotated[str, Depends(require_api_key)],
    network: Annotated[list[Literal["VISA", "MASTERCARD", "AMEX", "DISCOVER"]] | None, Query()] = None,
    reason_code: Annotated[list[str] | None, Query(max_length=12)] = None,
    category: Annotated[list[Literal["FRAUD", "AUTHORIZATION", "PROCESSING_ERROR", "CONSUMER_DISPUTE"]] | None,
                        Query()] = None,
    stage: Annotated[list[Literal["INQUIRY", "FIRST_CHARGEBACK", "REPRESENTMENT", "PRE_ARBITRATION", "ARBITRATION",
                                  "INQUIRY_ANSWERED", "CLOSED"]] | None, Query()] = None,
    currency: Annotated[list[str] | None, Query()] = None,
    amount_band_filter: Annotated[list[Literal["UNDER_50", "50_250", "250_1000", "1000_5000", "OVER_5000"]] | None,
                                  Query(alias="amount_band")] = None,
    min_amount_usd: Annotated[Decimal | None, Query(ge=0)] = None,
    max_amount_usd: Annotated[Decimal | None, Query(ge=0)] = None,
    max_business_days_to_deadline: Annotated[int | None, Query(ge=-365, le=365)] = None,
    action: Annotated[list[RecommendedAction] | None, Query()] = None,
    evidence_gap: Annotated[bool | None, Query()] = None,
    liability_shift: Annotated[list[LiableParty] | None, Query()] = None,
    answered: Annotated[bool | None, Query()] = None,
    min_win_probability: Annotated[float | None, Query(ge=0, le=1)] = None,
    sort_by: Annotated[Literal["deadline", "amount", "win_probability", "net_benefit", "expected_recovery"],
                       Query()] = "deadline",
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=200)] = 50,
) -> QueuePage:
    if min_amount_usd is not None and max_amount_usd is not None and max_amount_usd < min_amount_usd:
        raise api_error(422, "INVALID_RANGE", "max_amount_usd must be at least min_amount_usd.",
                        {"min_amount_usd": str(min_amount_usd), "max_amount_usd": str(max_amount_usd)})
    engine = state.engine
    if reason_code:
        known = {c.reason_code for c in engine.codes.values()}
        unknown = sorted({c for c in reason_code if c not in known})
        if unknown:
            raise api_error(404, "REASON_CODE_NOT_FOUND", "Unknown reason code(s).",
                            {"unknown": unknown, "known_sample": sorted(known)[:12]})
    if currency:
        unknown_cur = sorted({c.upper() for c in currency if c.upper() not in engine.fx})
        if unknown_cur:
            raise api_error(404, "CURRENCY_NOT_FOUND", "No FX rate on file for the requested currency.",
                            {"unknown": unknown_cur, "known": sorted(engine.fx)})
    today = utcnow().date()
    networks = set(network) if network else None
    codes = set(reason_code) if reason_code else None
    categories = set(category) if category else None
    stages = set(stage) if stage else None
    currencies = {c.upper() for c in currency} if currency else None
    bands = set(amount_band_filter) if amount_band_filter else None
    actions = {a.value for a in action} if action else None
    parties = {p.value for p in liability_shift} if liability_shift else None
    rows: list[QueueRow] = []
    with engine.lock:
        for d in engine.disputes.values():
            if networks and d.network not in networks:
                continue
            if codes and d.reason_code not in codes:
                continue
            if stages and d.dispute_stage not in stages:
                continue
            if currencies and d.currency not in currencies:
                continue
            if categories and d.reason_category not in categories:
                continue
            assessment, _accepted, _rejected = engine.assess(d, today)
            row = engine.row(d, assessment)
            if bands and row.amount_band not in bands:
                continue
            if min_amount_usd is not None and row.dispute_amount_usd < min_amount_usd:
                continue
            if max_amount_usd is not None and row.dispute_amount_usd > max_amount_usd:
                continue
            if max_business_days_to_deadline is not None \
                    and row.deadline.business_days_to_deadline > max_business_days_to_deadline:
                continue
            if actions is not None and (row.recommended_action is None
                                        or row.recommended_action.value not in actions):
                continue
            if evidence_gap is not None and row.evidence_gap != evidence_gap:
                continue
            if parties and row.liability.liable_party.value not in parties:
                continue
            if answered is not None and row.answered != answered:
                continue
            if min_win_probability is not None and row.win_probability < min_win_probability:
                continue
            rows.append(row)
        monitoring = engine.monitoring()
    keys = {
        "deadline": lambda r: (r.deadline.business_days_to_deadline, -r.dispute_amount_usd),
        "amount": lambda r: (-r.dispute_amount_usd, r.deadline.business_days_to_deadline),
        "win_probability": lambda r: (-r.win_probability, -r.dispute_amount_usd),
        "net_benefit": lambda r: (-r.net_benefit_of_recommended_usd, r.deadline.business_days_to_deadline),
        "expected_recovery": lambda r: (-r.expected_recovery_usd, r.deadline.business_days_to_deadline),
    }
    rows.sort(key=keys[sort_by])
    window, meta = paginate(rows, page, page_size)
    exposure_total = sum((r.dispute_amount_usd for r in rows), ZERO)
    fightable = [r for r in rows if r.recommended_action is not None
                 and r.recommended_action.value in FIGHTING_ACTIONS]
    weighted = sum((Decimal(str(r.win_probability)) * r.dispute_amount_usd for r in fightable), ZERO)
    fight_exposure = sum((r.dispute_amount_usd for r in fightable), ZERO)
    by = lambda attr: {k: str(money(v)) for k, v in sorted(  # noqa: E731 - small local aggregation helper
        _group_amounts(rows, attr).items())}
    summary = {
        "disputes": len(rows),
        "exposure_usd_total": str(money(exposure_total)),
        "exposure_by_category": by("category"),
        "exposure_by_stage": by("stage"),
        "exposure_by_network": by("network"),
        "exposure_by_action": {k: str(money(v)) for k, v in sorted(_group_amounts(rows, "action").items())},
        "counts_by_category": _group_counts(rows, "category"),
        "counts_by_stage": _group_counts(rows, "stage"),
        "counts_by_network": _group_counts(rows, "network"),
        "counts_by_action": _group_counts(rows, "action"),
        "deadlines_within_3_business_days": sum(1 for r in rows if 0 <= r.deadline.business_days_to_deadline <= 3),
        "deadlines_inside_warning_window": sum(1 for r in rows if r.deadline.inside_warning_window),
        "overdue": sum(1 for r in rows if r.deadline.past_deadline),
        "answered": sum(1 for r in rows if r.answered),
        "evidence_gap": sum(1 for r in rows if r.evidence_gap),
        "issuer_liability": sum(1 for r in rows if r.liability.liable_party == LiableParty.ISSUER),
        "merchant_liability_emv": sum(1 for r in rows if r.liability.liable_party == LiableParty.MERCHANT),
        "fightable_disputes": len(fightable),
        "estimated_win_rate_amount_weighted": round(float(weighted / fight_exposure), 4) if fight_exposure else None,
        "mean_win_probability": round(statistics.fmean(r.win_probability for r in rows), 4) if rows else None,
        "expected_recovery_usd": str(money(sum((r.expected_recovery_usd for r in fightable), ZERO))),
        "expected_loss_if_all_accepted_usd": str(money(sum(
            (r.dispute_amount_usd for r in rows), ZERO))),
        "net_benefit_of_recommended_plan_usd": str(money(sum(
            (r.net_benefit_of_recommended_usd for r in rows), ZERO))),
        "merchant": {"merchant_id": state.engine.profile.merchant_id,
                     "descriptor": state.engine.profile.statement_descriptor,
                     "mcc": state.engine.profile.mcc,
                     "acquirer": state.engine.profile.acquirer_name,
                     "monitoring_window_days": state.engine.profile.monitoring_window_days},
        "monitoring_programmes": monitoring,
        "monitoring_note": "Ratios cover the whole ledger as the current monitoring month and ignore the query "
                           "filters. Thresholds are illustrative; refresh them from the network rule books.",
    }
    return QueuePage(as_of=today, data=window, pagination=meta, summary=summary)


def _group_amounts(rows: list[QueueRow], attr: str) -> dict[str, Decimal]:
    out: dict[str, Decimal] = defaultdict(lambda: ZERO)
    for r in rows:
        key = r.recommended_action.value if attr == "action" and r.recommended_action else (
            "NONE" if attr == "action" else getattr(r, attr))
        out[key] += r.dispute_amount_usd
    return dict(out)


def _group_counts(rows: list[QueueRow], attr: str) -> dict[str, int]:
    out: dict[str, int] = defaultdict(int)
    for r in rows:
        key = r.recommended_action.value if attr == "action" and r.recommended_action else (
            "NONE" if attr == "action" else getattr(r, attr))
        out[key] += 1
    return dict(sorted(out.items()))


@app.post("/api/v1/disputes/respond", response_model=RespondResponse, tags=["disputes"])
def respond(req: RespondRequest, actor: Annotated[str, Depends(require_api_key)]) -> RespondResponse:
    fingerprint = hashlib.sha256(req.model_dump_json().encode()).hexdigest()
    cached = state.idempotency.get(str(req.request_id))
    if cached is not None:
        prior_fingerprint, prior = cached
        if prior_fingerprint != fingerprint:
            raise api_error(409, "IDEMPOTENCY_KEY_REUSED", "This request_id was used with a different payload.")
        return prior.model_copy(update={"idempotent_replay": True})
    if req.additional_evidence and len(req.additional_evidence) > settings.max_additional_evidence_items:
        raise api_error(413, "TOO_MANY_EVIDENCE_ITEMS",
                        f"At most {settings.max_additional_evidence_items} additional evidence items per request.",
                        {"supplied": len(req.additional_evidence)})
    engine = state.engine
    commit = req.mode == "SUBMIT"
    today = utcnow().date()
    submitted_at: datetime | None = None
    with engine.lock:
        dispute = engine.disputes.get(req.dispute_id)
        if dispute is None:
            raise api_error(404, "DISPUTE_NOT_FOUND", f"Unknown dispute {req.dispute_id}.")
        prior_record = engine.responses.get(req.dispute_id)
        if prior_record is not None:
            raise api_error(409, "DISPUTE_ALREADY_ANSWERED",
                            f"{req.dispute_id} was already answered with {prior_record.action.value}.",
                            {"action": prior_record.action.value, "stage": prior_record.stage_after,
                             "submitted_at": prior_record.submitted_at.isoformat()})
        assessment, accepted, rejected = engine.assess(dispute, today, req.additional_evidence)
        stage_before = dispute.dispute_stage
        legal = [a for a in ACTION_ORDER if (stage_before, a) in ACTION_TRANSITIONS]
        if not legal:
            raise api_error(409, "DISPUTE_CLOSED", f"{req.dispute_id} is {stage_before} and takes no further filing.",
                            {"stage": stage_before})
        action = req.action or assessment.recommended_action
        if action is None:
            raise api_error(409, "NO_ACTION_AVAILABLE", f"No filing is available for {req.dispute_id}.",
                            {"stage": stage_before})
        if action.value not in legal:
            raise api_error(422, "STAGE_TRANSITION_ILLEGAL",
                            f"{action.value} is not a legal filing from stage {stage_before}.",
                            {"stage": stage_before, "allowed_actions": legal})
        code = assessment.code
        if action.value in FIGHTING_ACTIONS and not code.representment_permitted:
            raise api_error(422, "REPRESENTMENT_NOT_PERMITTED",
                            f"{d_label(dispute)} does not permit a merchant filing on the merits.",
                            {"reason_code": code.reason_code, "title": code.title,
                             "allowed_actions": [a for a in legal if a not in FIGHTING_ACTIONS]})
        if action == RecommendedAction.ESCALATE_TO_ISSUER \
                and assessment.liability.liable_party != LiableParty.ISSUER:
            raise api_error(422, "NO_LIABILITY_SHIFT",
                            "Liability does not sit with the issuer, so there is nothing to escalate.",
                            {"liable_party": assessment.liability.liable_party.value,
                             "basis": assessment.liability.basis})
        if action.value in FIGHTING_ACTIONS and assessment.completeness <= 0:
            raise api_error(422, "NO_VERIFIABLE_EVIDENCE",
                            "No required exhibit on this case can be verified, so a filing cannot be assembled.",
                            {"missing_required_evidence": assessment.missing_required})
        if commit and assessment.deadline.past_deadline:
            raise api_error(409, "PAST_RESPONSE_DEADLINE",
                            f"The binding deadline for {req.dispute_id} was {assessment.deadline.binding_deadline}; "
                            "the network will not accept a filing.",
                            {"binding_deadline": assessment.deadline.binding_deadline.isoformat(),
                             "business_days_overdue": -assessment.deadline.business_days_to_deadline})
        if commit and action.value in FIGHTING_ACTIONS and assessment.deadline.past_deadline:
            raise api_error(409, "PAST_RESPONSE_DEADLINE", "The response window is closed.")
        stage_after, status_after = ACTION_TRANSITIONS[(stage_before, action.value)]
        overridden = req.action is not None and req.action != assessment.recommended_action
        notes = list(assessment.rationale)
        if action.value in FIGHTING_ACTIONS:
            notes.append(f"File by {assessment.deadline.internal_target_date} (internal target) and no later than "
                         f"{assessment.deadline.binding_deadline}; "
                         f"{assessment.deadline.business_days_to_deadline} business day(s) remain.")
        if assessment.claimed_not_verifiable:
            notes.append("Remove from the packet -- the case file claims these but the transaction record cannot "
                         "support them: " + ", ".join(assessment.claimed_not_verifiable) + ".")
        if rejected:
            notes.append("Additional evidence rejected (already on file or unsupported by the record): "
                         + ", ".join(rejected) + ".")
        if overridden:
            notes.append(f"Operator override: the engine recommended "
                         f"{assessment.recommended_action.value if assessment.recommended_action else 'nothing'}.")
        if action == RecommendedAction.REFUND_AND_CLOSE:
            notes.append("Issue the credit through the original card and keep the acquirer reference number: a "
                         "refund after a chargeback has been raised would credit the cardholder twice.")
        if req.note:
            notes.append(req.note)
        packet_body = json.dumps({"dispute_id": dispute.dispute_id, "action": action.value,
                                  "reason_code": f"{dispute.network}/{dispute.reason_code}",
                                  "evidence": sorted(i.evidence_key for i in assessment.evidence_packet if i.verified),
                                  "amount": str(dispute.dispute_amount), "currency": dispute.currency,
                                  "deadline": assessment.deadline.binding_deadline.isoformat()}, sort_keys=True)
        packet_hash = hashlib.sha256(packet_body.encode()).hexdigest()
        packet = ResponsePacket(
            dispute_id=dispute.dispute_id, case_number=dispute.case_number, network=dispute.network,
            reason_code=dispute.reason_code, reason_title=code.title, category=code.category,
            rules_reference=code.rules_reference, stage_before=stage_before, stage_after=stage_after,
            response_status_after=status_after, action=action,
            recommended_action=assessment.recommended_action, overridden=overridden,
            override_reason=req.override_reason, deadline=assessment.deadline, liability=assessment.liability,
            refund_check=assessment.refund_check, duplicate_check=assessment.duplicate_check,
            evidence_packet=assessment.evidence_packet, missing_required_evidence=assessment.missing_required,
            evidence_claimed_not_verifiable=assessment.claimed_not_verifiable,
            evidence_completeness=assessment.completeness, additional_evidence_accepted=accepted,
            additional_evidence_rejected=rejected, fatal_defects=assessment.fatal_defects,
            advisories=assessment.advisories, win_probability=assessment.win_probability,
            win_probability_factors=assessment.factors, cost_benefit=assessment.cost_benefit, notes=notes,
            packet_sha256=packet_hash)
        if commit:
            submitted_at = utcnow()
            engine.responses[dispute.dispute_id] = ResponseRecord(
                dispute_id=dispute.dispute_id, action=action,
                recommended_action=assessment.recommended_action, overridden=overridden,
                stage_before=stage_before, stage_after=stage_after, response_status=status_after,
                win_probability=assessment.win_probability,
                expected_loss_usd=assessment.cost_benefit.expected_loss_if_recommended_usd,
                packet_sha256=packet_hash, note=req.note, submitted_at=submitted_at, submitted_by=actor)
            engine.disputes[dispute.dispute_id] = dispute.model_copy(update={
                "dispute_stage": stage_after, "response_status": status_after,
                "prior_dispute_responses": dispute.prior_dispute_responses + 1})
    response = RespondResponse(request_id=req.request_id, idempotent_replay=False, mode=req.mode, committed=commit,
                               as_of=today, submitted_at=submitted_at, packet=packet)
    state.idempotency.put(str(req.request_id), (fingerprint, response))
    logger.info("respond %s mode=%s action=%s recommended=%s stage=%s->%s p=%.3f loss=%s defects=%s actor=%s",
                dispute.dispute_id, req.mode, action.value,
                assessment.recommended_action.value if assessment.recommended_action else None,
                stage_before, stage_after, assessment.win_probability,
                assessment.cost_benefit.expected_loss_if_recommended_usd, ",".join(assessment.fatal_defects) or "-",
                actor)
    return response


def d_label(d: Dispute) -> str:
    return f"{d.network} reason code {d.reason_code}"


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000)
