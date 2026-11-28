"""
app.py -- Invoice Three-Way Match & Fraud Screening
===================================================

FastAPI + Pydantic v2 accounts-payable control service. Every supplier invoice
is matched against its purchase order (what was ordered, at what price) and
its goods receipt (what actually arrived). The service then screens the
invoice for the patterns behind most AP losses:

* duplicate invoices, including reformatted invoice numbers ("INV-04512" vs "4512");
* remit-to bank details that differ from the vendor master (business email
  compromise and vendor impersonation);
* bank details changed recently on the vendor master;
* invoices split to stay under the approval threshold;
* round-amount and no-PO invoices, invoices that predate the PO, blocked vendors;
* price, quantity, tax and arithmetic variances outside tolerance.

Each invoice gets a risk score and a decision: AUTO_APPROVE, ROUTE_FOR_REVIEW,
HOLD or BLOCK_PAYMENT. For approved invoices the service also gives early-payment
discount guidance (for example "2/10 NET30").

Endpoints
---------
GET  /api/v1/invoices/exceptions   Exception queue with filters, aging and amounts on hold.
POST /api/v1/invoices/match        Match and screen a new (or existing) invoice.
GET  /health                       Liveness and readiness.
"""

import hashlib
import hmac
import json
import logging
import math
import re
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
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from starlette.exceptions import HTTPException as StarletteHTTPException

BASE_DIR = Path(__file__).resolve().parent

# =========================================================================== #
# Service infrastructure: settings base, errors, security, dataset IO         #
# =========================================================================== #
DEV_API_KEY = "dev-ap-key-change-me"
CENT = Decimal("0.01")


class ServiceSettings(BaseSettings):
    """Common runtime settings. Every field can be overridden with ``AP_<FIELD_NAME>``."""

    model_config = SettingsConfigDict(env_prefix="AP_", env_file=".env", extra="ignore")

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
        logging.getLogger("security").warning("Default development API key is active -- set AP_API_KEYS.")


class Settings(ServiceSettings):
    app_name: str = "Invoice Three-Way Match & Fraud Screening"
    dataset_path: Path = BASE_DIR / "ap_invoice_ledger.json"
    price_tolerance_pct: Decimal = Field(default=Decimal("2.0"), ge=0, le=50)
    price_tolerance_abs: Decimal = Field(default=Decimal("5.00"), ge=0)
    tax_tolerance_abs: Decimal = Field(default=Decimal("0.05"), ge=0)
    approval_threshold: Decimal = Field(default=Decimal("10000.00"), gt=0)
    split_window_days: int = Field(default=5, ge=1, le=60)
    duplicate_amount_window_days: int = Field(default=30, ge=1, le=365)
    bank_change_alert_days: int = Field(default=45, ge=1, le=365)
    round_amount_min: Decimal = Field(default=Decimal("1000.00"), ge=0)
    review_risk_threshold: int = Field(default=20, ge=0, le=100)


settings = Settings()
logger = configure_logging("ap")


# =========================================================================== #
# Models                                                                      #
# =========================================================================== #
class RemitTo(StrictModel):
    account_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    last4: str = Field(pattern=r"^\d{4}$")
    routing_last4: str = Field(pattern=r"^\d{4}$")


class Vendor(StrictModel):
    vendor_id: str = Field(pattern=r"^V\d{5}$")
    name: str
    tax_id: str
    country: str
    currency: str
    remit_to: RemitTo
    bank_changed_at: date
    payment_terms: str = Field(pattern=r"^(NET\d{1,3}|\d+(\.\d+)?/\d{1,3} NET\d{1,3})$")
    status: Literal["ACTIVE", "BLOCKED", "INACTIVE"]
    risk_tier: Literal["LOW", "MEDIUM", "HIGH"]
    onboarded_at: date


class POLine(StrictModel):
    line_no: int = Field(ge=1)
    sku: str
    description: str
    uom: str
    quantity: int = Field(gt=0)
    unit_price: Decimal = Field(ge=0)


class PurchaseOrder(StrictModel):
    po_number: str
    vendor_id: str
    currency: str
    created_at: date
    approved_by: str
    status: Literal["OPEN", "CLOSED", "CANCELLED"]
    lines: list[POLine] = Field(min_length=1)
    total: Decimal


class GRNLine(StrictModel):
    line_no: int = Field(ge=1)
    quantity_received: int = Field(ge=0)
    quantity_rejected: int = Field(ge=0)


class GoodsReceipt(StrictModel):
    grn_id: str
    po_number: str
    received_at: date
    received_by: str
    lines: list[GRNLine]


class InvoiceLine(StrictModel):
    po_line_no: int | None = Field(default=None, ge=1)
    description: str = Field(min_length=1, max_length=200)
    quantity: int = Field(gt=0, le=1_000_000)
    unit_price: Decimal = Field(ge=0, max_digits=14, decimal_places=4)
    tax_rate: Decimal = Field(ge=0, le=Decimal("0.30"))


class Invoice(StrictModel):
    invoice_id: str
    vendor_id: str
    vendor_invoice_number: str = Field(min_length=1, max_length=40)
    po_number: str | None
    invoice_date: date
    received_at: date
    currency: Literal["USD", "CAD", "MXN", "EUR", "GBP"]
    payment_terms: str
    lines: list[InvoiceLine] = Field(min_length=1)
    subtotal: Decimal
    tax: Decimal
    total: Decimal
    remit_to: RemitTo
    status: Literal["RECEIVED", "MATCHED", "EXCEPTION", "APPROVED", "PAID", "REJECTED"]
    synthetic_scenario: str = "LIVE"


class Severity(str, Enum):
    FRAUD = "FRAUD"
    HARD = "HARD"
    SOFT = "SOFT"


class Decision(str, Enum):
    AUTO_APPROVE = "AUTO_APPROVE"
    ROUTE_FOR_REVIEW = "ROUTE_FOR_REVIEW"
    HOLD = "HOLD"
    BLOCK_PAYMENT = "BLOCK_PAYMENT"


class MatchException(BaseModel):
    code: str
    severity: Severity
    message: str
    line_no: int | None = None
    expected: str | None = None
    actual: str | None = None
    related_invoice_ids: list[str] = Field(default_factory=list)


class LineResult(BaseModel):
    line_index: int
    po_line_no: int | None
    status: Literal["MATCHED", "WITHIN_TOLERANCE", "PRICE_VARIANCE", "QTY_EXCEEDS_RECEIPT", "QTY_EXCEEDS_PO",
                    "UNMATCHED", "NON_PO"]
    po_unit_price: Decimal | None
    invoice_unit_price: Decimal
    price_variance_pct: float | None
    po_quantity: int | None
    received_net_quantity: int | None
    previously_invoiced_quantity: int | None
    invoiced_quantity: int
    line_amount: Decimal


class EarlyPayment(BaseModel):
    terms: str
    discount_pct: Decimal
    discount_deadline: date | None
    discount_amount: Decimal
    net_due_date: date
    annualized_return_pct: float | None


class MatchResult(BaseModel):
    invoice_id: str
    vendor_id: str
    vendor_name: str | None
    vendor_invoice_number: str
    po_number: str | None
    invoice_date: date
    received_at: date
    total: Decimal
    currency: str
    match_type: Literal["THREE_WAY", "TWO_WAY", "NON_PO"]
    lines: list[LineResult]
    computed_subtotal: Decimal
    computed_tax: Decimal
    exceptions: list[MatchException]
    risk_score: int
    decision: Decision
    approvals_required: list[str]
    early_payment: EarlyPayment | None
    aging_days: int


class ExceptionPage(BaseModel):
    data: list[MatchResult]
    pagination: PageMeta
    summary: dict[str, Any]
    filters_applied: dict[str, Any]


class InvoiceSubmission(StrictModel):
    vendor_id: str = Field(pattern=r"^V\d{5}$")
    vendor_invoice_number: str = Field(min_length=1, max_length=40)
    po_number: str | None = Field(default=None, max_length=40)
    invoice_date: date
    currency: Literal["USD", "CAD", "MXN", "EUR", "GBP"] = "USD"
    payment_terms: str | None = Field(default=None, pattern=r"^(NET\d{1,3}|\d+(\.\d+)?/\d{1,3} NET\d{1,3})$")
    lines: list[InvoiceLine] = Field(min_length=1, max_length=500)
    subtotal: Decimal = Field(ge=0, max_digits=14, decimal_places=2)
    tax: Decimal = Field(ge=0, max_digits=14, decimal_places=2)
    total: Decimal = Field(ge=0, max_digits=14, decimal_places=2)
    remit_to_account_number: str = Field(pattern=r"^\d{6,17}$",
                                         description="Hashed on arrival; only the hash and last 4 digits are kept")
    remit_to_routing_number: str = Field(pattern=r"^\d{9}$")


class MatchRequest(StrictModel):
    submission_id: uuid.UUID
    invoice_id: str | None = Field(default=None, description="Re-screen an existing invoice instead of submitting one")
    invoice: InvoiceSubmission | None = None
    persist: bool = True

    @model_validator(mode="after")
    def _one(self) -> "MatchRequest":
        if (self.invoice_id is None) == (self.invoice is None):
            raise ValueError("provide exactly one of invoice_id or invoice")
        return self


class MatchResponse(BaseModel):
    submission_id: uuid.UUID
    idempotent_replay: bool
    persisted: bool
    result: MatchResult


# =========================================================================== #
# Domain engine                                                               #
# =========================================================================== #
RISK_WEIGHTS = {"VENDOR_BLOCKED": 50, "BANK_ACCOUNT_MISMATCH": 45, "DUPLICATE_INVOICE_NUMBER": 40,
                "SPLIT_BELOW_APPROVAL_THRESHOLD": 30, "POSSIBLE_DUPLICATE_AMOUNT": 25, "BANK_RECENTLY_CHANGED": 20,
                "NO_PO": 15, "QTY_EXCEEDS_RECEIPT": 15, "QTY_EXCEEDS_PO": 15, "FUTURE_DATED": 15,
                "PRICE_VARIANCE": 12, "PO_VENDOR_MISMATCH": 30, "PO_NOT_FOUND": 20, "TAX_MISMATCH": 10,
                "TOTAL_MISMATCH": 15, "INVOICE_PREDATES_PO": 10, "ROUND_AMOUNT": 8, "UNMATCHED_LINE": 10,
                "CURRENCY_MISMATCH": 20, "PO_NOT_OPEN": 15, "NO_GOODS_RECEIPT": 12}


def normalize_invoice_number(raw: str) -> str:
    digits = "".join(ch for ch in raw if ch.isdigit())
    stripped = digits.lstrip("0")
    return stripped or "".join(ch for ch in raw.upper() if ch.isalnum())


def parse_terms(terms: str) -> tuple[Decimal, int | None, int]:
    """'2/10 NET30' -> (2, 10, 30); 'NET45' -> (0, None, 45)."""
    m = re.match(r"^(?:(\d+(?:\.\d+)?)/(\d{1,3}) )?NET(\d{1,3})$", terms)
    if not m:
        return Decimal("0"), None, 30
    pct = Decimal(m.group(1)) if m.group(1) else Decimal("0")
    return pct, (int(m.group(2)) if m.group(2) else None), int(m.group(3))


class APLedger:
    def __init__(self, vendors: list[Vendor], pos: list[PurchaseOrder], grns: list[GoodsReceipt],
                 invoices: list[Invoice], metadata: dict[str, Any]) -> None:
        self.metadata = metadata
        self.vendors = {v.vendor_id: v for v in vendors}
        self.pos = {p.po_number: p for p in pos}
        self.grns: dict[str, list[GoodsReceipt]] = defaultdict(list)
        for g in grns:
            if g.po_number not in self.pos:
                raise ValueError(f"{g.grn_id}: unknown PO {g.po_number}")
            self.grns[g.po_number].append(g)
        self.invoices: dict[str, Invoice] = {}
        self.by_vendor: dict[str, list[str]] = defaultdict(list)
        self.by_po: dict[str, list[str]] = defaultdict(list)
        self.lock = threading.RLock()
        for inv in invoices:
            self.add(inv)

    def add(self, inv: Invoice) -> None:
        if inv.invoice_id in self.invoices:
            raise ValueError(f"duplicate invoice id {inv.invoice_id}")
        if inv.vendor_id not in self.vendors:
            raise ValueError(f"{inv.invoice_id}: unknown vendor {inv.vendor_id}")
        self.invoices[inv.invoice_id] = inv
        self.by_vendor[inv.vendor_id].append(inv.invoice_id)
        if inv.po_number:
            self.by_po[inv.po_number].append(inv.invoice_id)

    def received_net(self, po_number: str, line_no: int) -> int:
        return sum(l.quantity_received - l.quantity_rejected for g in self.grns.get(po_number, [])
                   for l in g.lines if l.line_no == line_no)

    def previously_invoiced(self, po_number: str, line_no: int, exclude: str) -> int:
        total = 0
        for iid in self.by_po.get(po_number, []):
            other = self.invoices[iid]
            if iid == exclude or other.status == "REJECTED":
                continue
            if other.received_at > self.invoices.get(exclude, other).received_at and exclude in self.invoices:
                continue  # only invoices that arrived earlier consume the receipt first (FIFO)
            total += sum(l.quantity for l in other.lines if l.po_line_no == line_no)
        return total


def evaluate(inv: Invoice, ledger: APLedger, today: date) -> MatchResult:
    exc: list[MatchException] = []
    vendor = ledger.vendors.get(inv.vendor_id)
    vendor_name = vendor.name if vendor else None
    if vendor is None:
        exc.append(MatchException(code="VENDOR_UNKNOWN", severity=Severity.FRAUD, message="Vendor not in master file."))
    else:
        if vendor.status != "ACTIVE":
            exc.append(MatchException(code="VENDOR_BLOCKED", severity=Severity.FRAUD,
                                      message=f"Vendor status is {vendor.status}; payments are prohibited."))
        if not hmac.compare_digest(inv.remit_to.account_hash, vendor.remit_to.account_hash):
            exc.append(MatchException(code="BANK_ACCOUNT_MISMATCH", severity=Severity.FRAUD,
                                      message="Remit-to account on the invoice differs from the vendor master. Verify "
                                              "by calling the vendor on a number from the master file, never one "
                                              "printed on the invoice.",
                                      expected=f"****{vendor.remit_to.last4}", actual=f"****{inv.remit_to.last4}"))
        if (today - vendor.bank_changed_at).days <= settings.bank_change_alert_days:
            exc.append(MatchException(code="BANK_RECENTLY_CHANGED", severity=Severity.SOFT,
                                      message=f"Vendor bank details changed on {vendor.bank_changed_at}; confirm the "
                                              f"change was independently verified."))
        if inv.currency != vendor.currency:
            exc.append(MatchException(code="CURRENCY_MISMATCH", severity=Severity.HARD,
                                      message="Invoice currency differs from the vendor's contracted currency.",
                                      expected=vendor.currency, actual=inv.currency))

    # --- PO / GRN matching -------------------------------------------------
    po = ledger.pos.get(inv.po_number) if inv.po_number else None
    line_results: list[LineResult] = []
    match_type = "NON_PO"
    if inv.po_number is None:
        exc.append(MatchException(code="NO_PO", severity=Severity.SOFT,
                                  message="Non-PO invoice; requires budget-owner approval."))
    elif po is None:
        exc.append(MatchException(code="PO_NOT_FOUND", severity=Severity.HARD, message=f"PO {inv.po_number} not found."))
    else:
        match_type = "THREE_WAY" if ledger.grns.get(po.po_number) else "TWO_WAY"
        if po.vendor_id != inv.vendor_id:
            exc.append(MatchException(code="PO_VENDOR_MISMATCH", severity=Severity.FRAUD,
                                      message="PO belongs to a different vendor.", expected=po.vendor_id,
                                      actual=inv.vendor_id))
        if po.status != "OPEN":
            exc.append(MatchException(code="PO_NOT_OPEN", severity=Severity.HARD, message=f"PO is {po.status}."))
        if inv.invoice_date < po.created_at:
            exc.append(MatchException(code="INVOICE_PREDATES_PO", severity=Severity.SOFT,
                                      message="Invoice is dated before the PO was raised (possible after-the-fact PO).",
                                      expected=f">= {po.created_at}", actual=str(inv.invoice_date)))
        if match_type == "TWO_WAY":
            exc.append(MatchException(code="NO_GOODS_RECEIPT", severity=Severity.HARD,
                                      message="No goods receipt recorded; cannot confirm delivery."))
    po_lines = {l.line_no: l for l in po.lines} if po else {}
    for idx, line in enumerate(inv.lines, start=1):
        amount = money(line.unit_price * line.quantity)
        if po is None:
            line_results.append(LineResult(line_index=idx, po_line_no=line.po_line_no, status="NON_PO",
                                           po_unit_price=None, invoice_unit_price=line.unit_price,
                                           price_variance_pct=None, po_quantity=None, received_net_quantity=None,
                                           previously_invoiced_quantity=None, invoiced_quantity=line.quantity,
                                           line_amount=amount))
            continue
        pl = po_lines.get(line.po_line_no or -1)
        if pl is None:
            exc.append(MatchException(code="UNMATCHED_LINE", severity=Severity.HARD, line_no=idx,
                                      message="Invoice line does not reference a valid PO line."))
            line_results.append(LineResult(line_index=idx, po_line_no=line.po_line_no, status="UNMATCHED",
                                           po_unit_price=None, invoice_unit_price=line.unit_price,
                                           price_variance_pct=None, po_quantity=None, received_net_quantity=None,
                                           previously_invoiced_quantity=None, invoiced_quantity=line.quantity,
                                           line_amount=amount))
            continue
        variance = line.unit_price - pl.unit_price
        pct = float(variance / pl.unit_price * 100) if pl.unit_price > 0 else 0.0
        allowed = max(pl.unit_price * settings.price_tolerance_pct / 100, settings.price_tolerance_abs / max(line.quantity, 1))
        received = ledger.received_net(po.po_number, pl.line_no)
        prior = ledger.previously_invoiced(po.po_number, pl.line_no, inv.invoice_id)
        status = "MATCHED" if variance == 0 else "WITHIN_TOLERANCE"
        if variance > allowed:
            status = "PRICE_VARIANCE"
            exc.append(MatchException(code="PRICE_VARIANCE", severity=Severity.HARD, line_no=idx,
                                      message=f"Unit price {line.unit_price} exceeds PO price {pl.unit_price} by "
                                              f"{pct:.2f}% (tolerance {settings.price_tolerance_pct}%).",
                                      expected=str(pl.unit_price), actual=str(line.unit_price)))
        if prior + line.quantity > pl.quantity:
            status = "QTY_EXCEEDS_PO"
            exc.append(MatchException(code="QTY_EXCEEDS_PO", severity=Severity.HARD, line_no=idx,
                                      message=f"Cumulative invoiced quantity {prior + line.quantity} exceeds ordered "
                                              f"{pl.quantity}.", expected=str(pl.quantity), actual=str(prior + line.quantity)))
        elif match_type == "THREE_WAY" and prior + line.quantity > received:
            status = "QTY_EXCEEDS_RECEIPT"
            exc.append(MatchException(code="QTY_EXCEEDS_RECEIPT", severity=Severity.HARD, line_no=idx,
                                      message=f"Billing for {prior + line.quantity} but only {received} received net of "
                                              f"rejections.", expected=str(received), actual=str(prior + line.quantity)))
        line_results.append(LineResult(line_index=idx, po_line_no=pl.line_no, status=status, po_unit_price=pl.unit_price,
                                       invoice_unit_price=line.unit_price, price_variance_pct=round(pct, 3),
                                       po_quantity=pl.quantity, received_net_quantity=received,
                                       previously_invoiced_quantity=prior, invoiced_quantity=line.quantity,
                                       line_amount=amount))

    # --- arithmetic --------------------------------------------------------
    computed_subtotal = money(sum((l.unit_price * l.quantity for l in inv.lines), Decimal("0")))
    computed_tax = money(sum((l.unit_price * l.quantity * l.tax_rate for l in inv.lines), Decimal("0")))
    if abs(computed_subtotal - inv.subtotal) > Decimal("0.01"):
        exc.append(MatchException(code="TOTAL_MISMATCH", severity=Severity.HARD, message="Subtotal does not equal sum of lines.",
                                  expected=str(computed_subtotal), actual=str(inv.subtotal)))
    if abs(computed_tax - inv.tax) > settings.tax_tolerance_abs:
        exc.append(MatchException(code="TAX_MISMATCH", severity=Severity.HARD, message="Tax does not match line tax rates.",
                                  expected=str(computed_tax), actual=str(inv.tax)))
    if abs(inv.subtotal + inv.tax - inv.total) > Decimal("0.01"):
        exc.append(MatchException(code="TOTAL_MISMATCH", severity=Severity.HARD, message="Total != subtotal + tax.",
                                  expected=str(money(inv.subtotal + inv.tax)), actual=str(inv.total)))
    if inv.invoice_date > today:
        exc.append(MatchException(code="FUTURE_DATED", severity=Severity.HARD, message="Invoice is dated in the future."))

    # --- duplicate & fraud screens -----------------------------------------
    norm = normalize_invoice_number(inv.vendor_invoice_number)
    dup_numbers, dup_amounts, split_peers = [], [], []
    for other_id in ledger.by_vendor.get(inv.vendor_id, []):
        if other_id == inv.invoice_id:
            continue
        other = ledger.invoices[other_id]
        if other.status == "REJECTED":
            continue
        if normalize_invoice_number(other.vendor_invoice_number) == norm:
            dup_numbers.append(other_id)
        elif other.total == inv.total and abs((other.invoice_date - inv.invoice_date).days) <= settings.duplicate_amount_window_days:
            dup_amounts.append(other_id)
        same_purchase = (inv.po_number is None or other.po_number is None or inv.po_number == other.po_number)
        if same_purchase and other.total < settings.approval_threshold and inv.total < settings.approval_threshold \
                and abs((other.invoice_date - inv.invoice_date).days) <= settings.split_window_days \
                and other.total + inv.total >= settings.approval_threshold and other.total >= settings.approval_threshold * Decimal("0.5") \
                and inv.total >= settings.approval_threshold * Decimal("0.5"):
            split_peers.append(other_id)
    if dup_numbers:
        exc.append(MatchException(code="DUPLICATE_INVOICE_NUMBER", severity=Severity.FRAUD,
                                  message=f"Invoice number matches {len(dup_numbers)} prior invoice(s) after normalisation "
                                          f"({inv.vendor_invoice_number} -> {norm}).", related_invoice_ids=dup_numbers))
    if dup_amounts:
        exc.append(MatchException(code="POSSIBLE_DUPLICATE_AMOUNT", severity=Severity.HARD,
                                  message=f"Same vendor and identical total within {settings.duplicate_amount_window_days} days.",
                                  related_invoice_ids=dup_amounts))
    if split_peers:
        exc.append(MatchException(code="SPLIT_BELOW_APPROVAL_THRESHOLD", severity=Severity.FRAUD,
                                  message=f"Invoices from this vendor within {settings.split_window_days} days sum above "
                                          f"the {settings.approval_threshold} approval threshold while each stays below it.",
                                  related_invoice_ids=split_peers))
    if inv.total >= settings.round_amount_min and inv.total % 100 == 0:
        exc.append(MatchException(code="ROUND_AMOUNT", severity=Severity.SOFT, message="Round-dollar total (fraud indicator)."))

    risk = sum(RISK_WEIGHTS.get(e.code, 10) for e in exc)
    if vendor and vendor.risk_tier == "HIGH":
        risk += 5
    risk = min(100, risk)
    severities = {e.severity for e in exc}
    if Severity.FRAUD in severities:
        decision = Decision.BLOCK_PAYMENT
    elif Severity.HARD in severities:
        decision = Decision.HOLD
    elif Severity.SOFT in severities or risk >= settings.review_risk_threshold:
        decision = Decision.ROUTE_FOR_REVIEW
    else:
        decision = Decision.AUTO_APPROVE
    approvals: list[str] = []
    if decision != Decision.BLOCK_PAYMENT:
        if inv.total >= settings.approval_threshold:
            approvals += ["BUDGET_OWNER", "FINANCE_CONTROLLER"]
        elif decision != Decision.AUTO_APPROVE:
            approvals.append("AP_SPECIALIST")
        if inv.po_number is None:
            approvals.append("COST_CENTER_OWNER")
    else:
        approvals.append("FRAUD_REVIEW_TEAM")

    early = None
    pct, disc_days, net_days = parse_terms(inv.payment_terms)
    net_due = inv.invoice_date + timedelta(days=net_days)
    if decision in (Decision.AUTO_APPROVE, Decision.ROUTE_FOR_REVIEW):
        deadline = inv.invoice_date + timedelta(days=disc_days) if disc_days is not None else None
        amount = money(inv.subtotal * pct / 100) if pct > 0 else Decimal("0.00")
        annual = None
        if pct > 0 and disc_days is not None and net_days > disc_days:
            annual = round(float(pct / (100 - pct)) * 365 / (net_days - disc_days) * 100, 2)
        early = EarlyPayment(terms=inv.payment_terms, discount_pct=pct, discount_deadline=deadline, discount_amount=amount,
                             net_due_date=net_due, annualized_return_pct=annual)
    return MatchResult(
        invoice_id=inv.invoice_id, vendor_id=inv.vendor_id, vendor_name=vendor_name,
        vendor_invoice_number=inv.vendor_invoice_number, po_number=inv.po_number, invoice_date=inv.invoice_date,
        received_at=inv.received_at, total=inv.total, currency=inv.currency, match_type=match_type,  # type: ignore[arg-type]
        lines=line_results, computed_subtotal=computed_subtotal, computed_tax=computed_tax, exceptions=exc,
        risk_score=risk, decision=decision, approvals_required=approvals, early_payment=early,
        aging_days=(today - inv.received_at).days)


# =========================================================================== #
# App wiring                                                                  #
# =========================================================================== #
class AppState:
    ledger: APLedger
    idempotency: IdempotencyCache
    started_at: datetime


state = AppState()


@asynccontextmanager
async def lifespan(_: FastAPI):
    raw = load_dataset(settings.dataset_path)
    state.ledger = APLedger(parse_rows(Vendor, raw, "vendors"), parse_rows(PurchaseOrder, raw, "purchase_orders"),
                            parse_rows(GoodsReceipt, raw, "goods_receipts"), parse_rows(Invoice, raw, "invoices"),
                            raw.get("metadata", {}))
    state.idempotency = IdempotencyCache()
    state.started_at = utcnow()
    logger.info("Loaded %d invoices, %d POs, %d vendors", len(state.ledger.invoices), len(state.ledger.pos),
                len(state.ledger.vendors))
    yield


app = FastAPI(title=settings.app_name, version=settings.app_version, lifespan=lifespan,
              responses={401: {"model": ErrorEnvelope}, 422: {"model": ErrorEnvelope}, 429: {"model": ErrorEnvelope}})
install_infra(app)


@app.get("/health", tags=["ops"])
def health() -> dict[str, Any]:
    return {"status": "ok", "version": settings.app_version, "invoices": len(state.ledger.invoices),
            "purchase_orders": len(state.ledger.pos), "vendors": len(state.ledger.vendors),
            "uptime_seconds": int((utcnow() - state.started_at).total_seconds())}


@app.get("/api/v1/invoices/exceptions", response_model=ExceptionPage, tags=["invoices"])
def invoice_exceptions(
    _: Annotated[str, Depends(require_api_key)],
    vendor_id: Annotated[str | None, Query(pattern=r"^V\d{5}$")] = None,
    decision: Annotated[list[Decision] | None, Query()] = None,
    exception_code: Annotated[list[str] | None, Query()] = None,
    min_amount: Annotated[Decimal | None, Query(ge=0)] = None,
    min_risk: Annotated[int | None, Query(ge=0, le=100)] = None,
    min_aging_days: Annotated[int | None, Query(ge=0)] = None,
    include_clean: Annotated[bool, Query()] = False,
    sort_by: Annotated[Literal["risk", "amount", "aging", "invoice_date"], Query()] = "risk",
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=200)] = 25,
) -> ExceptionPage:
    today = utcnow().date()
    decisions = set(decision) if decision else None
    codes = {c.upper() for c in exception_code} if exception_code else None
    rows: list[MatchResult] = []
    with state.ledger.lock:
        ids = state.ledger.by_vendor.get(vendor_id, []) if vendor_id else list(state.ledger.invoices)
        for iid in ids:
            r = evaluate(state.ledger.invoices[iid], state.ledger, today)
            if not include_clean and r.decision == Decision.AUTO_APPROVE:
                continue
            if decisions and r.decision not in decisions:
                continue
            if codes and not codes & {e.code for e in r.exceptions}:
                continue
            if min_amount is not None and r.total < min_amount:
                continue
            if min_risk is not None and r.risk_score < min_risk:
                continue
            if min_aging_days is not None and r.aging_days < min_aging_days:
                continue
            rows.append(r)
    keys = {"risk": lambda r: (-r.risk_score, -r.total), "amount": lambda r: (-r.total, -r.risk_score),
            "aging": lambda r: (-r.aging_days, -r.risk_score), "invoice_date": lambda r: (r.invoice_date, r.invoice_id)}
    rows.sort(key=keys[sort_by])
    code_counts: dict[str, int] = defaultdict(int)
    for r in rows:
        for e in {e.code for e in r.exceptions}:
            code_counts[e] += 1
    on_hold = money(sum((r.total for r in rows if r.decision in (Decision.HOLD, Decision.BLOCK_PAYMENT)), Decimal("0")))
    window, meta = paginate(rows, page, page_size)
    return ExceptionPage(
        data=window, pagination=meta,
        summary={"by_decision": {d.value: sum(r.decision == d for r in rows) for d in Decision},
                 "by_exception_code": dict(sorted(code_counts.items(), key=lambda kv: -kv[1])),
                 "amount_on_hold_or_blocked": str(on_hold)},
        filters_applied={"vendor_id": vendor_id, "decision": sorted(d.value for d in decisions) if decisions else None,
                         "exception_code": sorted(codes) if codes else None,
                         "min_amount": str(min_amount) if min_amount is not None else None, "min_risk": min_risk,
                         "min_aging_days": min_aging_days, "include_clean": include_clean, "sort_by": sort_by})


@app.post("/api/v1/invoices/match", response_model=MatchResponse, tags=["invoices"])
def match_invoice(req: MatchRequest, actor: Annotated[str, Depends(require_api_key)]) -> MatchResponse:
    cached = state.idempotency.get(str(req.submission_id))
    if cached is not None:
        return cached.model_copy(update={"idempotent_replay": True})
    today = utcnow().date()
    with state.ledger.lock:
        persisted = False
        if req.invoice_id is not None:
            inv = state.ledger.invoices.get(req.invoice_id)
            if inv is None:
                raise api_error(404, "INVOICE_NOT_FOUND", f"Unknown invoice {req.invoice_id}")
        else:
            sub = req.invoice
            assert sub is not None
            vendor = state.ledger.vendors.get(sub.vendor_id)
            if vendor is None:
                raise api_error(404, "VENDOR_NOT_FOUND", f"Unknown vendor {sub.vendor_id}")
            inv = Invoice(
                invoice_id=f"API-{uuid.uuid4().hex[:10].upper()}", vendor_id=sub.vendor_id,
                vendor_invoice_number=sub.vendor_invoice_number, po_number=sub.po_number, invoice_date=sub.invoice_date,
                received_at=today, currency=sub.currency, payment_terms=sub.payment_terms or vendor.payment_terms,
                lines=sub.lines, subtotal=sub.subtotal, tax=sub.tax, total=sub.total,
                remit_to=RemitTo(account_hash=hashlib.sha256(f"acct|{sub.remit_to_account_number}".encode()).hexdigest(),
                                 last4=sub.remit_to_account_number[-4:], routing_last4=sub.remit_to_routing_number[-4:]),
                status="RECEIVED", synthetic_scenario="LIVE")
            if req.persist:
                state.ledger.add(inv)
                persisted = True
        result = evaluate(inv, state.ledger, today)
        if persisted or req.invoice_id is not None:
            status = {"AUTO_APPROVE": "APPROVED", "ROUTE_FOR_REVIEW": "MATCHED"}.get(result.decision.value, "EXCEPTION")
            if state.ledger.invoices[inv.invoice_id].status not in ("PAID", "REJECTED"):
                state.ledger.invoices[inv.invoice_id] = state.ledger.invoices[inv.invoice_id].model_copy(update={"status": status})
    response = MatchResponse(submission_id=req.submission_id, idempotent_replay=False, persisted=persisted, result=result)
    state.idempotency.put(str(req.submission_id), response)
    logger.info("match %s invoice=%s decision=%s risk=%d actor=%s", req.submission_id, inv.invoice_id,
                result.decision.value, result.risk_score, actor)
    return response


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000)
