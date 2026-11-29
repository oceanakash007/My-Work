"""
app.py -- Subscription Leak Tracker
===================================

FastAPI + Pydantic v2 microservice that finds money leaking out through
recurring charges. It turns raw bank and card transactions into a clean
subscription inventory and raises alerts on:

* new recurring charges nobody asked for;
* silent price increases;
* free trials that converted into paid plans;
* "zombie" subscriptions that are paid for but unused;
* duplicate services in the same category;
* annual renewals about to hit, with a cancel-by date that honours notice periods;
* charges that arrive after a cancellation (dispute candidates).

Endpoints
---------
GET  /api/v1/subscriptions          Inventory with normalised monthly cost, waste score and flags.
POST /api/v1/transactions/scan      Detect recurring merchants in a transaction batch and raise alerts.
GET  /health                        Liveness and readiness.
"""

import hashlib
import hmac
import json
import logging
import math
import re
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
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict
from starlette.exceptions import HTTPException as StarletteHTTPException

BASE_DIR = Path(__file__).resolve().parent

# =========================================================================== #
# Service infrastructure: settings base, errors, security, dataset IO         #
# =========================================================================== #
DEV_API_KEY = "dev-subs-key-change-me"
CENT = Decimal("0.01")


class ServiceSettings(BaseSettings):
    """Common runtime settings. Every field can be overridden with ``SUBS_<FIELD_NAME>``."""

    model_config = SettingsConfigDict(env_prefix="SUBS_", env_file=".env", extra="ignore")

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
        logging.getLogger("security").warning("Default development API key is active -- set SUBS_API_KEYS.")


class Settings(ServiceSettings):
    app_name: str = "Subscription Leak Tracker"
    dataset_path: Path = BASE_DIR / "subscription_ledger.json"
    unused_after_days: int = Field(default=45, ge=7, le=365)
    renewal_warning_days: int = Field(default=14, ge=1, le=90)
    price_increase_threshold_pct: float = Field(default=5.0, ge=0, le=100)
    min_recurring_confidence: float = Field(default=0.55, ge=0, le=1)
    max_transactions_per_scan: int = Field(default=5000, ge=1, le=100_000)
    trial_max_amount: Decimal = Field(default=Decimal("1.00"), ge=0)


settings = Settings()
logger = configure_logging("subs")

CADENCE_DAYS: dict[str, float] = {"WEEKLY": 7.0, "MONTHLY": 30.4375, "QUARTERLY": 91.3125, "ANNUAL": 365.25}
CADENCE_TOLERANCE: dict[str, float] = {"WEEKLY": 2.0, "MONTHLY": 4.0, "QUARTERLY": 10.0, "ANNUAL": 15.0}
DESCRIPTOR_PREFIXES = ("PAYPAL *", "SQ *", "TST* ", "GOOGLE *", "APPLE.COM/BILL ", "MSFT *", "PADDLE.NET* ",
                       "ACH ", "POS ", "DEBIT ", "RECURRING ", "CHECKCARD ")
US_STATES = {"AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "FL", "GA", "HI", "ID", "IL", "IN", "IA", "KS", "KY",
             "LA", "ME", "MD", "MA", "MI", "MN", "MS", "MO", "MT", "NE", "NV", "NH", "NJ", "NM", "NY", "NC", "ND",
             "OH", "OK", "OR", "PA", "RI", "SC", "SD", "TN", "TX", "UT", "VT", "VA", "WA", "WV", "WI", "WY", "USA"}


# =========================================================================== #
# Models                                                                      #
# =========================================================================== #
class Cadence(str, Enum):
    WEEKLY = "WEEKLY"
    MONTHLY = "MONTHLY"
    QUARTERLY = "QUARTERLY"
    ANNUAL = "ANNUAL"


class SubStatus(str, Enum):
    ACTIVE = "ACTIVE"
    TRIAL = "TRIAL"
    PAUSED = "PAUSED"
    CANCELLED = "CANCELLED"


class CatalogPlan(StrictModel):
    name: str
    price: Decimal = Field(ge=0)
    cadence: Cadence


class Merchant(StrictModel):
    merchant_id: str
    name: str
    category: str
    plans: list[CatalogPlan]
    descriptor_patterns: list[str] = Field(min_length=1)
    cancel_notice_days: int = Field(ge=0, le=180)


class PricePoint(StrictModel):
    effective: date
    price: Decimal = Field(ge=0)


class Charge(StrictModel):
    date: date
    amount: Decimal = Field(ge=0)
    descriptor: str


class Trial(StrictModel):
    started_at: date
    ends_at: date
    converts_to_price: Decimal = Field(ge=0)
    authorization_amount: Decimal = Field(ge=0)


class Cancellation(StrictModel):
    notice_days: int = Field(ge=0, le=180)
    method: Literal["IN_APP", "WEBSITE", "PHONE_ONLY", "EMAIL"]
    cancelled_at: date | None


class Usage(StrictModel):
    last_used_at: date | None
    sessions_30d: int = Field(ge=0)


class Subscription(StrictModel):
    subscription_id: str = Field(pattern=r"^SUB-\d{5}$")
    user_id: str = Field(pattern=r"^USR-[0-9A-F]{8}$")
    merchant_id: str
    merchant_name: str
    category: str
    plan_name: str
    cadence: Cadence
    status: SubStatus
    current_price: Decimal = Field(ge=0)
    currency: Literal["USD"]
    price_history: list[PricePoint] = Field(min_length=1)
    charges: list[Charge] = Field(min_length=1)
    trial: Trial | None
    next_renewal_date: date | None
    auto_renew: bool
    cancellation: Cancellation
    usage: Usage
    payment_method_last4: str = Field(pattern=r"^\d{4}$")
    synthetic_scenario: str


class SubscriptionView(BaseModel):
    subscription_id: str
    user_id: str
    merchant_name: str
    category: str
    plan_name: str
    cadence: Cadence
    status: SubStatus
    current_price: Decimal
    monthly_cost: Decimal
    annual_cost: Decimal
    next_renewal_date: date | None
    cancel_by_date: date | None
    days_since_last_use: int | None
    sessions_30d: int
    price_change_pct: float | None
    waste_score: int
    flags: list[str]


class SubscriptionPage(BaseModel):
    data: list[SubscriptionView]
    pagination: PageMeta
    totals: dict[str, Any]
    filters_applied: dict[str, Any]


class Transaction(StrictModel):
    transaction_id: str = Field(min_length=1, max_length=64)
    posted_date: date
    amount: Decimal = Field(gt=Decimal("-100000"), lt=Decimal("100000"), max_digits=12, decimal_places=2,
                            description="Positive = debit/charge, negative = refund/credit")
    descriptor: str = Field(min_length=2, max_length=120)
    mcc: str | None = Field(default=None, pattern=r"^\d{4}$")


class ScanRequest(StrictModel):
    scan_id: uuid.UUID
    user_id: str = Field(pattern=r"^USR-[0-9A-F]{8}$")
    as_of: date | None = None
    transactions: list[Transaction] = Field(min_length=1)


class DetectedRecurring(BaseModel):
    merchant_key: str
    merchant_id: str | None
    merchant_name: str
    category: str
    cadence: Cadence
    confidence: float
    charge_count: int
    median_interval_days: float
    typical_amount: Decimal
    last_amount: Decimal
    first_charge_date: date
    last_charge_date: date
    next_expected_date: date
    monthly_cost: Decimal
    annual_cost: Decimal
    match: Literal["KNOWN_SUBSCRIPTION", "NEW_SUBSCRIPTION"]
    subscription_id: str | None
    flags: list[str]


class ScanAlert(BaseModel):
    code: str
    severity: Literal["INFO", "WARNING", "CRITICAL"]
    merchant_name: str
    message: str
    annual_impact: Decimal | None = None
    action_by: date | None = None


class ScanResponse(BaseModel):
    scan_id: uuid.UUID
    idempotent_replay: bool
    user_id: str
    as_of: date
    transactions_received: int
    debits_analyzed: int
    refunds_ignored: int
    duplicates_ignored: int
    recurring: list[DetectedRecurring]
    non_recurring_merchants: int
    alerts: list[ScanAlert]
    totals: dict[str, Decimal]


# =========================================================================== #
# Domain engine                                                               #
# =========================================================================== #
def normalize_descriptor(raw: str) -> str:
    """Strip processor prefixes, phone numbers, store numbers, state codes and noise from card descriptors."""
    s = raw.upper().strip()
    changed = True
    while changed:
        changed = False
        for prefix in DESCRIPTOR_PREFIXES:
            if s.startswith(prefix):
                s = s[len(prefix):].strip()
                changed = True
    s = re.sub(r"\d{3}[-.]\d{3}[-.]\d{4}", " ", s)
    s = re.sub(r"#\s*\d+", " ", s)
    s = s.replace(".COM", " ").replace(".NET", " ").replace(".TV", " ")
    s = re.sub(r"[*/_]", " ", s)
    tokens = [t for t in s.split() if not any(ch.isdigit() for ch in t)]
    while tokens and tokens[-1] in US_STATES:
        tokens.pop()
    return " ".join(tokens)


def monthly_equivalent(price: Decimal, cadence: Cadence) -> Decimal:
    return money(price * Decimal(str(CADENCE_DAYS["MONTHLY"])) / Decimal(str(CADENCE_DAYS[cadence.value])))


def classify_cadence(median_interval: float) -> Cadence | None:
    for cadence, nominal in CADENCE_DAYS.items():
        if abs(median_interval - nominal) <= CADENCE_TOLERANCE[cadence] * 1.5:
            return Cadence(cadence)
    return None


class Ledger:
    def __init__(self, catalog: list[Merchant], subs: list[Subscription], metadata: dict[str, Any]) -> None:
        self.metadata = metadata
        self.catalog = {m.merchant_id: m for m in catalog}
        self.subs: dict[str, Subscription] = {}
        self.by_user: dict[str, list[str]] = defaultdict(list)
        self.lock = threading.RLock()
        self.first_word_index: dict[str, str] = {}
        for m in catalog:
            for pattern in m.descriptor_patterns + [m.name]:
                norm = normalize_descriptor(pattern)
                if norm:
                    self.first_word_index.setdefault(norm.split()[0], m.merchant_id)
                    self.first_word_index.setdefault(norm.replace(" ", ""), m.merchant_id)
        for s in subs:
            if s.subscription_id in self.subs:
                raise ValueError(f"duplicate subscription {s.subscription_id}")
            if s.merchant_id not in self.catalog:
                raise ValueError(f"{s.subscription_id}: unknown merchant {s.merchant_id}")
            self.subs[s.subscription_id] = s
            self.by_user[s.user_id].append(s.subscription_id)

    def match_merchant(self, normalized: str) -> Merchant | None:
        if not normalized:
            return None
        words = normalized.split()
        for key in (normalized.replace(" ", ""), words[0], "".join(words[:2])):
            mid = self.first_word_index.get(key)
            if mid:
                return self.catalog[mid]
        return None


def price_change_pct(sub: Subscription) -> float | None:
    if len(sub.price_history) < 2:
        return None
    old, new = sub.price_history[-2].price, sub.price_history[-1].price
    return round(float((new - old) / old * 100), 2) if old > 0 else None


def view_subscription(sub: Subscription, ledger: Ledger, today: date) -> SubscriptionView:
    flags: list[str] = []
    monthly = monthly_equivalent(sub.current_price, sub.cadence) if sub.status != SubStatus.CANCELLED else Decimal("0.00")
    days_unused = (today - sub.usage.last_used_at).days if sub.usage.last_used_at else None
    cancel_by = None
    if sub.next_renewal_date and sub.status in (SubStatus.ACTIVE, SubStatus.TRIAL):
        cancel_by = sub.next_renewal_date - timedelta(days=sub.cancellation.notice_days + 1)
    pct = price_change_pct(sub)
    if pct is not None and pct >= settings.price_increase_threshold_pct:
        flags.append("PRICE_INCREASE")
    if sub.status == SubStatus.ACTIVE and days_unused is not None and days_unused >= settings.unused_after_days:
        flags.append("UNUSED")
    if sub.status in (SubStatus.ACTIVE, SubStatus.TRIAL) and sub.next_renewal_date and \
            0 <= (sub.next_renewal_date - today).days <= settings.renewal_warning_days:
        flags.append("TRIAL_ENDING" if sub.status == SubStatus.TRIAL else "RENEWAL_DUE_SOON")
    if sub.trial and sub.status == SubStatus.ACTIVE and len(sub.charges) >= 2 \
            and sub.charges[0].amount <= settings.trial_max_amount:
        flags.append("CONVERTED_FROM_TRIAL")
    active_same_cat = [ledger.subs[s] for s in ledger.by_user[sub.user_id]
                       if ledger.subs[s].category == sub.category and ledger.subs[s].status == SubStatus.ACTIVE]
    if sub.status == SubStatus.ACTIVE and len(active_same_cat) >= 2:
        flags.append("DUPLICATE_CATEGORY")
    if sub.status == SubStatus.CANCELLED and sub.cancellation.cancelled_at and \
            any(c.date > sub.cancellation.cancelled_at and c.amount > 0 for c in sub.charges):
        flags.append("CHARGED_AFTER_CANCELLATION")
    # Waste score 0-100: unused weight 50, duplicate 20, price hike 15, upcoming annual renewal 15.
    score = 0
    if "UNUSED" in flags:
        score += 50 if (days_unused or 0) >= 90 else 35
    if "DUPLICATE_CATEGORY" in flags:
        score += 20
    if "PRICE_INCREASE" in flags:
        score += 15
    if "RENEWAL_DUE_SOON" in flags and sub.cadence == Cadence.ANNUAL:
        score += 15
    if sub.status == SubStatus.ACTIVE and sub.usage.sessions_30d == 0 and "UNUSED" not in flags:
        score += 10
    return SubscriptionView(
        subscription_id=sub.subscription_id, user_id=sub.user_id, merchant_name=sub.merchant_name,
        category=sub.category, plan_name=sub.plan_name, cadence=sub.cadence, status=sub.status,
        current_price=sub.current_price, monthly_cost=monthly, annual_cost=money(monthly * 12),
        next_renewal_date=sub.next_renewal_date, cancel_by_date=cancel_by, days_since_last_use=days_unused,
        sessions_30d=sub.usage.sessions_30d, price_change_pct=pct, waste_score=min(100, score), flags=flags)


def detect_recurring(ledger: Ledger, user_id: str, txns: list[Transaction], today: date) -> tuple[
        list[DetectedRecurring], list[ScanAlert], int]:
    groups: dict[str, list[Transaction]] = defaultdict(list)
    names: dict[str, Merchant | None] = {}
    for t in txns:
        norm = normalize_descriptor(t.descriptor)
        merchant = ledger.match_merchant(norm)
        key = merchant.merchant_id if merchant else (norm or t.descriptor.upper())
        groups[key].append(t)
        names[key] = merchant
    known_by_merchant = {ledger.subs[s].merchant_id: ledger.subs[s] for s in ledger.by_user.get(user_id, [])}
    detected: list[DetectedRecurring] = []
    alerts: list[ScanAlert] = []
    non_recurring = 0
    for key, items in groups.items():
        items.sort(key=lambda t: t.posted_date)
        merchant = names[key]
        display = merchant.name if merchant else key.title()
        category = merchant.category if merchant else "UNCATEGORIZED"
        paid = [t for t in items if t.amount > settings.trial_max_amount]
        dates = sorted({t.posted_date for t in items})
        if len(dates) < 2:
            non_recurring += 1
            continue
        intervals = [(b - a).days for a, b in zip(dates, dates[1:])]
        paid_dates = sorted({t.posted_date for t in paid})
        paid_intervals = [(b - a).days for a, b in zip(paid_dates, paid_dates[1:])] or intervals
        median_interval = float(statistics.median(paid_intervals))
        cadence = classify_cadence(median_interval)
        if cadence is None:
            non_recurring += 1
            continue
        tol = CADENCE_TOLERANCE[cadence.value]
        regular = sum(abs(i - CADENCE_DAYS[cadence.value]) <= tol for i in paid_intervals) / len(paid_intervals)
        amounts = [float(t.amount) for t in paid] or [float(items[-1].amount)]
        mean_amt = statistics.fmean(amounts)
        cv = (statistics.pstdev(amounts) / mean_amt) if mean_amt > 0 and len(amounts) > 1 else 0.0
        confidence = round(regular * (1 - min(cv, 1.0)) * min(1.0, len(paid_dates) / 4) ** 0.5, 3)
        if merchant is not None:
            confidence = round(min(1.0, confidence + 0.15), 3)  # known subscription merchant
        if confidence < settings.min_recurring_confidence:
            non_recurring += 1
            continue
        typical = Decimal(str(round(statistics.median([float(t.amount) for t in paid[:-1]] or amounts), 2)))
        last = paid[-1] if paid else items[-1]
        next_expected = last.posted_date + timedelta(days=round(CADENCE_DAYS[cadence.value]))
        monthly = monthly_equivalent(last.amount, cadence)
        flags: list[str] = []
        known = known_by_merchant.get(merchant.merchant_id) if merchant else None

        if len(paid) >= 2 and typical > 0 and last.amount > typical * (1 + Decimal(str(settings.price_increase_threshold_pct)) / 100):
            flags.append("PRICE_INCREASE")
            impact = money((last.amount - typical) * Decimal(str(365.25 / CADENCE_DAYS[cadence.value])))
            alerts.append(ScanAlert(code="PRICE_INCREASE", severity="WARNING", merchant_name=display,
                                    message=f"{display} went from {typical} to {last.amount} per "
                                            f"{cadence.value.lower()} charge.", annual_impact=impact))
        first = items[0]
        if first.amount <= settings.trial_max_amount and paid and 3 <= (paid[0].posted_date - first.posted_date).days <= 35:
            flags.append("TRIAL_CONVERTED")
            alerts.append(ScanAlert(code="TRIAL_CONVERTED_TO_PAID", severity="WARNING", merchant_name=display,
                                    message=f"A {first.amount} trial authorisation on {first.posted_date} became a "
                                            f"{paid[0].amount} charge on {paid[0].posted_date}.",
                                    annual_impact=money(monthly * 12)))
        if known is None and (today - dates[0]).days <= 60:
            flags.append("NEW_SUBSCRIPTION")
            alerts.append(ScanAlert(code="NEW_RECURRING_CHARGE", severity="INFO", merchant_name=display,
                                    message=f"New {cadence.value.lower()} charge of {last.amount} detected; "
                                            f"next expected {next_expected}.", annual_impact=money(monthly * 12)))
        if known is not None:
            if known.status == SubStatus.CANCELLED and known.cancellation.cancelled_at and \
                    any(t.posted_date > known.cancellation.cancelled_at and t.amount > 0 for t in items):
                flags.append("CHARGED_AFTER_CANCELLATION")
                alerts.append(ScanAlert(code="CHARGED_AFTER_CANCELLATION", severity="CRITICAL", merchant_name=display,
                                        message=f"Charged after cancellation on {known.cancellation.cancelled_at}; "
                                                f"dispute with the card issuer (card ending "
                                                f"{known.payment_method_last4}).",
                                        annual_impact=money(monthly * 12)))
            if known.usage.last_used_at and (today - known.usage.last_used_at).days >= settings.unused_after_days \
                    and known.status == SubStatus.ACTIVE:
                flags.append("UNUSED")
                alerts.append(ScanAlert(code="PAYING_BUT_UNUSED", severity="WARNING", merchant_name=display,
                                        message=f"Not used for {(today - known.usage.last_used_at).days} days.",
                                        annual_impact=money(monthly * 12)))
        if cadence == Cadence.ANNUAL and 0 <= (next_expected - today).days <= settings.renewal_warning_days * 2:
            notice = merchant.cancel_notice_days if merchant else 0
            flags.append("ANNUAL_RENEWAL_DUE")
            alerts.append(ScanAlert(code="ANNUAL_RENEWAL_DUE", severity="WARNING", merchant_name=display,
                                    message=f"Annual renewal of about {last.amount} expected on {next_expected}.",
                                    annual_impact=last.amount,
                                    action_by=next_expected - timedelta(days=notice + 1)))
        detected.append(DetectedRecurring(
            merchant_key=key, merchant_id=merchant.merchant_id if merchant else None, merchant_name=display,
            category=category, cadence=cadence, confidence=confidence, charge_count=len(items),
            median_interval_days=round(median_interval, 1), typical_amount=typical, last_amount=last.amount,
            first_charge_date=dates[0], last_charge_date=dates[-1], next_expected_date=next_expected,
            monthly_cost=monthly, annual_cost=money(monthly * 12),
            match="KNOWN_SUBSCRIPTION" if known else "NEW_SUBSCRIPTION",
            subscription_id=known.subscription_id if known else None, flags=flags))

    by_cat: dict[str, list[DetectedRecurring]] = defaultdict(list)
    for d in detected:
        if d.category != "UNCATEGORIZED" and (today - d.last_charge_date).days <= CADENCE_DAYS[d.cadence.value] * 1.5:
            by_cat[d.category].append(d)
    for cat, items in by_cat.items():
        if len(items) >= 2:
            cheapest = min(items, key=lambda d: d.monthly_cost)
            redundant = money(sum((d.monthly_cost for d in items if d is not cheapest), Decimal("0")))
            for d in items:
                if "DUPLICATE_CATEGORY" not in d.flags:
                    d.flags.append("DUPLICATE_CATEGORY")
            alerts.append(ScanAlert(code="DUPLICATE_SERVICES", severity="INFO", merchant_name=", ".join(d.merchant_name for d in items),
                                    message=f"{len(items)} active {cat.replace('_', ' ').lower()} services; keeping only "
                                            f"{cheapest.merchant_name} saves about {redundant}/month.",
                                    annual_impact=money(redundant * 12)))
    detected.sort(key=lambda d: -d.monthly_cost)
    severity_order = {"CRITICAL": 0, "WARNING": 1, "INFO": 2}
    alerts.sort(key=lambda a: (severity_order[a.severity], -(a.annual_impact or Decimal(0))))
    return detected, alerts, non_recurring


# =========================================================================== #
# App wiring                                                                  #
# =========================================================================== #
class AppState:
    ledger: Ledger
    idempotency: IdempotencyCache
    started_at: datetime


state = AppState()


@asynccontextmanager
async def lifespan(_: FastAPI):
    raw = load_dataset(settings.dataset_path)
    state.ledger = Ledger(parse_rows(Merchant, raw, "merchant_catalog"), parse_rows(Subscription, raw, "subscriptions"),
                          raw.get("metadata", {}))
    state.idempotency = IdempotencyCache()
    state.started_at = utcnow()
    logger.info("Loaded %d subscriptions for %d users", len(state.ledger.subs), len(state.ledger.by_user))
    yield


app = FastAPI(title=settings.app_name, version=settings.app_version, lifespan=lifespan,
              responses={401: {"model": ErrorEnvelope}, 422: {"model": ErrorEnvelope}, 429: {"model": ErrorEnvelope}})
install_infra(app)


@app.get("/health", tags=["ops"])
def health() -> dict[str, Any]:
    return {"status": "ok", "version": settings.app_version, "subscriptions": len(state.ledger.subs),
            "users": len(state.ledger.by_user), "merchants": len(state.ledger.catalog),
            "uptime_seconds": int((utcnow() - state.started_at).total_seconds())}


@app.get("/api/v1/subscriptions", response_model=SubscriptionPage, tags=["subscriptions"])
def list_subscriptions(
    _: Annotated[str, Depends(require_api_key)],
    user_id: Annotated[str | None, Query(pattern=r"^USR-[0-9A-F]{8}$")] = None,
    category: Annotated[list[str] | None, Query()] = None,
    status: Annotated[list[SubStatus] | None, Query()] = None,
    cadence: Annotated[list[Cadence] | None, Query()] = None,
    flag: Annotated[list[str] | None, Query(description="e.g. UNUSED, PRICE_INCREASE, RENEWAL_DUE_SOON")] = None,
    renewing_within_days: Annotated[int | None, Query(ge=0, le=400)] = None,
    min_monthly_cost: Annotated[Decimal | None, Query(ge=0)] = None,
    min_waste_score: Annotated[int | None, Query(ge=0, le=100)] = None,
    sort_by: Annotated[Literal["monthly_cost", "next_renewal", "waste_score", "merchant"], Query()] = "waste_score",
    order: Annotated[Literal["asc", "desc"], Query()] = "desc",
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=200)] = 25,
) -> SubscriptionPage:
    today = utcnow().date()
    if user_id and user_id not in state.ledger.by_user:
        raise api_error(404, "USER_NOT_FOUND", "No subscriptions for this user.")
    cats = {c.upper() for c in category} if category else None
    statuses = set(status) if status else None
    cadences = set(cadence) if cadence else None
    flags_wanted = {f.upper() for f in flag} if flag else None
    with state.ledger.lock:
        ids = state.ledger.by_user[user_id] if user_id else list(state.ledger.subs)
        views = [view_subscription(state.ledger.subs[i], state.ledger, today) for i in ids]
    rows = []
    for v in views:
        if cats and v.category not in cats:
            continue
        if statuses and v.status not in statuses:
            continue
        if cadences and v.cadence not in cadences:
            continue
        if flags_wanted and not flags_wanted.issubset(set(v.flags)):
            continue
        if renewing_within_days is not None and (v.next_renewal_date is None or
                                                 not 0 <= (v.next_renewal_date - today).days <= renewing_within_days):
            continue
        if min_monthly_cost is not None and v.monthly_cost < min_monthly_cost:
            continue
        if min_waste_score is not None and v.waste_score < min_waste_score:
            continue
        rows.append(v)
    keys = {"monthly_cost": lambda v: (v.monthly_cost, v.subscription_id),
            "next_renewal": lambda v: (v.next_renewal_date or date.max, v.subscription_id),
            "waste_score": lambda v: (v.waste_score, v.monthly_cost),
            "merchant": lambda v: (v.merchant_name, v.subscription_id)}
    rows.sort(key=keys[sort_by], reverse=(order == "desc"))
    active = [v for v in rows if v.status in (SubStatus.ACTIVE, SubStatus.TRIAL)]
    savings = money(sum((v.monthly_cost for v in active if "UNUSED" in v.flags), Decimal("0")))
    window, meta = paginate(rows, page, page_size)
    return SubscriptionPage(
        data=window, pagination=meta,
        totals={"monthly_recurring_spend": str(money(sum((v.monthly_cost for v in active), Decimal("0")))),
                "annual_recurring_spend": str(money(sum((v.annual_cost for v in active), Decimal("0")))),
                "potential_monthly_savings_unused": str(savings),
                "flag_counts": {f: sum(f in v.flags for v in rows) for f in
                                ("UNUSED", "PRICE_INCREASE", "DUPLICATE_CATEGORY", "RENEWAL_DUE_SOON", "TRIAL_ENDING",
                                 "CONVERTED_FROM_TRIAL", "CHARGED_AFTER_CANCELLATION")}},
        filters_applied={"user_id": user_id, "category": sorted(cats) if cats else None,
                         "status": sorted(s.value for s in statuses) if statuses else None,
                         "cadence": sorted(c.value for c in cadences) if cadences else None,
                         "flag": sorted(flags_wanted) if flags_wanted else None,
                         "renewing_within_days": renewing_within_days,
                         "min_monthly_cost": str(min_monthly_cost) if min_monthly_cost is not None else None,
                         "min_waste_score": min_waste_score, "sort_by": sort_by, "order": order})


@app.post("/api/v1/transactions/scan", response_model=ScanResponse, tags=["transactions"])
def scan_transactions(req: ScanRequest, actor: Annotated[str, Depends(require_api_key)]) -> ScanResponse:
    cached = state.idempotency.get(str(req.scan_id))
    if cached is not None:
        return cached.model_copy(update={"idempotent_replay": True})
    if len(req.transactions) > settings.max_transactions_per_scan:
        raise api_error(413, "TOO_MANY_TRANSACTIONS", f"At most {settings.max_transactions_per_scan} per scan.")
    today = req.as_of or utcnow().date()
    if any(t.posted_date > today for t in req.transactions):
        raise api_error(422, "TRANSACTION_AFTER_AS_OF", "Transactions cannot be dated after as_of.")
    seen: set[str] = set()
    debits: list[Transaction] = []
    refunds = duplicates = 0
    for t in req.transactions:
        if t.transaction_id in seen:
            duplicates += 1
            continue
        seen.add(t.transaction_id)
        if t.amount <= 0:
            refunds += 1
            continue
        debits.append(t)
    with state.ledger.lock:
        detected, alerts, non_recurring = detect_recurring(state.ledger, req.user_id, debits, today)
    monthly = money(sum((d.monthly_cost for d in detected if (today - d.last_charge_date).days
                         <= CADENCE_DAYS[d.cadence.value] * 1.5), Decimal("0")))
    potential = money(sum((d.monthly_cost for d in detected if {"UNUSED", "CHARGED_AFTER_CANCELLATION"} & set(d.flags)),
                          Decimal("0")))
    response = ScanResponse(
        scan_id=req.scan_id, idempotent_replay=False, user_id=req.user_id, as_of=today,
        transactions_received=len(req.transactions), debits_analyzed=len(debits), refunds_ignored=refunds,
        duplicates_ignored=duplicates, recurring=detected, non_recurring_merchants=non_recurring, alerts=alerts,
        totals={"monthly_recurring_spend": monthly, "annual_recurring_spend": money(monthly * 12),
                "potential_monthly_savings": potential})
    state.idempotency.put(str(req.scan_id), response)
    logger.info("scan %s user=%s recurring=%d alerts=%d actor=%s", req.scan_id, req.user_id, len(detected),
                len(alerts), actor)
    return response


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000)
