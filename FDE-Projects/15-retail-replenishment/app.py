"""
app.py -- Retail Stockout Risk & Replenishment
==============================================

FastAPI + Pydantic v2 replenishment engine for store x SKU inventory positions.

* **Forecast.** A day-of-week seasonal index multiplies a de-seasonalised
  exponentially weighted level with a damped trend, and promotion uplift is
  applied on promo days. Forecast error is the standard deviation of one-step
  residuals.
* **Risk.** Safety stock ``SS = z * sqrt(L*sd_d^2 + mu_d^2*sd_L^2)``
  (demand and lead-time uncertainty combined), the reorder point, inventory
  position, days of supply, a projected stockout date simulated day by day
  with open PO receipts, the probability of stocking out within the lead time,
  and expected lost units via the standard normal loss function.
* **Replenishment.** Order-up-to quantities over the protection interval
  (lead time + review cycle) are blended with EOQ, rounded to case pack and
  MOQ, and capped by shelf space and perishable shelf life. Lines are ranked
  by expected lost margin under a budget cap and grouped into supplier PO
  drafts with minimum-order-value checks.

Endpoints
---------
GET  /api/v1/inventory/stockout-risk   Ranked stockout and overstock risk by position.
POST /api/v1/replenishment/order       Compute (and optionally submit) replenishment orders.
GET  /health                           Liveness and readiness.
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
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from starlette.exceptions import HTTPException as StarletteHTTPException

BASE_DIR = Path(__file__).resolve().parent

# =========================================================================== #
# Service infrastructure: settings base, errors, security, dataset IO         #
# =========================================================================== #
DEV_API_KEY = "dev-replen-key-change-me"
CENT = Decimal("0.01")


class ServiceSettings(BaseSettings):
    """Common runtime settings. Every field can be overridden with ``REPLEN_<FIELD_NAME>``."""

    model_config = SettingsConfigDict(env_prefix="REPLEN_", env_file=".env", extra="ignore")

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
        logging.getLogger("security").warning("Default development API key is active -- set REPLEN_API_KEYS.")


class Settings(ServiceSettings):
    app_name: str = "Retail Stockout Risk & Replenishment"
    dataset_path: Path = BASE_DIR / "store_inventory_positions.json"
    ewma_alpha: float = Field(default=0.2, gt=0, le=1)
    trend_damping: float = Field(default=0.9, gt=0, le=1)
    forecast_window_days: int = Field(default=28, ge=7, le=56)
    overstock_days_floor: int = Field(default=30, ge=7)
    perishable_sell_through_fraction: float = Field(default=0.8, gt=0, le=1)
    max_order_lines: int = Field(default=500, ge=1)


settings = Settings()
logger = configure_logging("replen")
NORMAL = statistics.NormalDist()


# =========================================================================== #
# Models                                                                      #
# =========================================================================== #
class Supplier(StrictModel):
    supplier_id: str
    name: str
    lead_time_days_mean: float = Field(gt=0, le=120)
    lead_time_days_std: float = Field(ge=0, le=60)
    order_cycle_days: int = Field(ge=1, le=60)
    min_order_value: Decimal = Field(ge=0)
    fill_rate: float = Field(gt=0, le=1)


class OpenPO(StrictModel):
    po_id: str
    quantity: int = Field(gt=0)
    eta: date


class Promotion(StrictModel):
    promo_id: str
    start: date
    end: date
    uplift_pct: float = Field(ge=0, le=500)


class Position(StrictModel):
    position_id: str = Field(pattern=r"^POS-\d{5}$")
    store_id: str
    region: str
    sku: str
    product_name: str
    category: str
    supplier_id: str
    abc_class: Literal["A", "B", "C"]
    service_level_target: float = Field(gt=0.5, lt=1)
    on_hand: int = Field(ge=0)
    reserved: int = Field(ge=0)
    backorders: int = Field(ge=0)
    on_order: list[OpenPO]
    shelf_capacity: int = Field(gt=0)
    case_pack: int = Field(ge=1)
    moq_units: int = Field(ge=1)
    unit_cost: Decimal = Field(gt=0)
    unit_price: Decimal = Field(gt=0)
    holding_cost_rate_annual: float = Field(gt=0, le=1)
    ordering_cost: Decimal = Field(ge=0)
    shelf_life_days: int | None = Field(default=None, ge=1)
    shrink_rate: float = Field(ge=0, le=0.5)
    last_cycle_count: date
    daily_sales_history: list[int] = Field(min_length=14)
    promotions: list[Promotion]
    synthetic_scenario: str


class RiskTier(str, Enum):
    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"
    OVERSTOCK = "OVERSTOCK"


class RiskView(BaseModel):
    position_id: str
    store_id: str
    sku: str
    product_name: str
    category: str
    abc_class: str
    supplier_id: str
    on_hand: int
    available: int
    on_order: int
    inventory_position: int
    forecast_daily_mean: float
    forecast_daily_std: float
    lead_time_days: float
    lead_time_demand: float
    safety_stock: int
    reorder_point: int
    days_of_supply: float | None
    projected_stockout_date: date | None
    stockout_probability_in_lead_time: float
    expected_lost_units: float
    expected_lost_margin: Decimal
    perishable_waste_risk_units: int
    risk_tier: RiskTier
    below_reorder_point: bool


class RiskPage(BaseModel):
    as_of: date
    data: list[RiskView]
    pagination: PageMeta
    summary: dict[str, Any]


class OrderRequest(StrictModel):
    request_id: uuid.UUID
    position_ids: list[str] | None = Field(default=None, max_length=2000)
    store_id: str | None = None
    category: str | None = None
    budget_cap: Decimal | None = Field(default=None, gt=0, max_digits=14, decimal_places=2)
    include_not_due: bool = Field(default=False, description="Also top up positions above their reorder point")
    submit: bool = False

    @model_validator(mode="after")
    def _scope(self) -> "OrderRequest":
        if not self.position_ids and not self.store_id:
            raise ValueError("provide position_ids or store_id")
        return self


class OrderLine(BaseModel):
    position_id: str
    store_id: str
    sku: str
    product_name: str
    supplier_id: str
    status: Literal["ORDER", "CONSTRAINED", "DEFERRED_BUDGET", "NOT_NEEDED"]
    inventory_position: int
    reorder_point: int
    order_up_to: int
    eoq_units: int
    raw_need_units: int
    order_units: int
    cases: int
    line_cost: Decimal
    expected_lost_margin_avoided: Decimal
    constraints_applied: list[str]
    expected_delivery: date


class PODraft(BaseModel):
    po_draft_id: str
    supplier_id: str
    supplier_name: str
    store_id: str
    lines: int
    total_units: int
    total_cost: Decimal
    min_order_value: Decimal
    meets_minimum: bool
    expected_delivery: date


class OrderResponse(BaseModel):
    request_id: uuid.UUID
    idempotent_replay: bool
    submitted: bool
    as_of: date
    lines: list[OrderLine]
    purchase_orders: list[PODraft]
    total_cost: Decimal
    budget_cap: Decimal | None
    deferred_value: Decimal


# =========================================================================== #
# Forecast & risk maths                                                       #
# =========================================================================== #
class Forecast(BaseModel):
    level: float
    trend: float
    dow_index: list[float]
    sigma: float


def fit_forecast(history: list[int], history_end: date) -> Forecast:
    n = len(history)
    dates = [history_end - timedelta(days=n - 1 - i) for i in range(n)]
    overall = statistics.fmean(history) or 0.01
    sums = [0.0] * 7
    counts = [0] * 7
    for d, v in zip(dates, history):
        sums[d.weekday()] += v
        counts[d.weekday()] += 1
    raw_idx = [(sums[k] / counts[k] / overall) if counts[k] else 1.0 for k in range(7)]
    weight = min(1.0, min(counts) / 6) if min(counts) else 0.0
    idx = [weight * r + (1 - weight) * 1.0 for r in raw_idx]
    norm = statistics.fmean(idx)
    idx = [i / norm for i in idx]
    window = list(zip(dates, history))[-settings.forecast_window_days:]
    deseason = [v / max(idx[d.weekday()], 0.05) for d, v in window]
    level = deseason[0]
    residuals = []
    for x in deseason[1:]:
        residuals.append(x - level)
        level = settings.ewma_alpha * x + (1 - settings.ewma_alpha) * level
    xs = list(range(len(deseason)))
    mean_x, mean_y = statistics.fmean(xs), statistics.fmean(deseason)
    denom = sum((x - mean_x) ** 2 for x in xs) or 1.0
    slope = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, deseason)) / denom
    slope = max(-0.05 * max(level, 0.1), min(0.05 * max(level, 0.1), slope))
    sigma = statistics.pstdev(residuals) if len(residuals) > 1 else math.sqrt(max(level, 0.1))
    return Forecast(level=max(level, 0.0), trend=slope, dow_index=idx, sigma=max(sigma, 0.3))


def daily_forecast(fc: Forecast, pos: Position, day: date, history_end: date) -> float:
    k = (day - history_end).days
    damped = sum(settings.trend_damping ** j for j in range(1, max(k, 0) + 1))
    base = max(0.0, fc.level + fc.trend * damped) * fc.dow_index[day.weekday()]
    for promo in pos.promotions:
        if promo.start <= day <= promo.end:
            base *= 1 + promo.uplift_pct / 100
    return base


def loss_function(k: float) -> float:
    """Standard normal loss G(k) = phi(k) - k * (1 - Phi(k))."""
    return NORMAL.pdf(k) - k * (1 - NORMAL.cdf(k))


class Store:
    def __init__(self, suppliers: list[Supplier], positions: list[Position], metadata: dict[str, Any]) -> None:
        self.metadata = metadata
        self.suppliers = {s.supplier_id: s for s in suppliers}
        self.positions: dict[str, Position] = {}
        self.lock = threading.RLock()
        self.history_end = date.fromisoformat(metadata.get("history_end_date")) if metadata.get("history_end_date") \
            else utcnow().date() - timedelta(days=1)
        for p in positions:
            if p.position_id in self.positions:
                raise ValueError(f"duplicate position {p.position_id}")
            if p.supplier_id not in self.suppliers:
                raise ValueError(f"{p.position_id}: unknown supplier {p.supplier_id}")
            self.positions[p.position_id] = p


def assess(pos: Position, store: Store, today: date) -> tuple[RiskView, dict[str, Any]]:
    sup = store.suppliers[pos.supplier_id]
    fc = fit_forecast(pos.daily_sales_history, store.history_end)
    L = sup.lead_time_days_mean
    L_days = max(1, math.ceil(L))
    lt_window = [today + timedelta(days=i) for i in range(L_days)]
    mu_l = sum(daily_forecast(fc, pos, d, store.history_end) for d in lt_window)
    mu_d = mu_l / L_days
    sigma_l = math.sqrt(L * fc.sigma ** 2 + (mu_d ** 2) * sup.lead_time_days_std ** 2) or 0.5
    z = NORMAL.inv_cdf(pos.service_level_target)
    ss = z * sigma_l
    rop = mu_l + ss
    on_order = sum(o.quantity for o in pos.on_order)
    available = pos.on_hand - pos.reserved - pos.backorders
    ip = available + on_order
    arriving_in_lt = sum(o.quantity for o in pos.on_order if o.eta <= today + timedelta(days=L_days))
    ip_eff = available + arriving_in_lt
    k = (ip_eff - mu_l) / sigma_l
    prob = 1 - NORMAL.cdf(k)
    lost_units = sigma_l * loss_function(k)
    margin = pos.unit_price - pos.unit_cost
    lost_margin = money(Decimal(str(round(lost_units, 4))) * margin)
    # Day-by-day projection with scheduled receipts.
    stock = float(available)
    stockout_date = None
    receipts: dict[date, int] = defaultdict(int)
    for o in pos.on_order:
        receipts[max(o.eta, today)] += o.quantity
    for i in range(0, 120):
        d = today + timedelta(days=i)
        stock += receipts.get(d, 0)
        stock -= daily_forecast(fc, pos, d, store.history_end)
        if stock < 0:
            stockout_date = d
            break
    dos = round(available / mu_d, 1) if mu_d > 0.01 else None
    waste = 0
    if pos.shelf_life_days:
        sell_through = sum(daily_forecast(fc, pos, today + timedelta(days=i), store.history_end)
                           for i in range(pos.shelf_life_days))
        waste = max(0, int(available - sell_through))
    protection = L + sup.order_cycle_days
    overstock_limit = max(settings.overstock_days_floor, 3 * protection)
    if prob >= 0.5 or (stockout_date is not None and stockout_date < today + timedelta(days=L_days)):
        tier = RiskTier.CRITICAL
    elif prob >= 0.2:
        tier = RiskTier.HIGH
    elif prob >= 0.05:
        tier = RiskTier.MEDIUM
    elif (dos is not None and dos > overstock_limit) or waste > 0:
        tier = RiskTier.OVERSTOCK
    else:
        tier = RiskTier.LOW
    view = RiskView(
        position_id=pos.position_id, store_id=pos.store_id, sku=pos.sku, product_name=pos.product_name,
        category=pos.category, abc_class=pos.abc_class, supplier_id=pos.supplier_id, on_hand=pos.on_hand,
        available=available, on_order=on_order, inventory_position=ip, forecast_daily_mean=round(mu_d, 2),
        forecast_daily_std=round(fc.sigma, 2), lead_time_days=L, lead_time_demand=round(mu_l, 1),
        safety_stock=int(math.ceil(ss)), reorder_point=int(math.ceil(rop)), days_of_supply=dos,
        projected_stockout_date=stockout_date, stockout_probability_in_lead_time=round(prob, 4),
        expected_lost_units=round(lost_units, 2), expected_lost_margin=lost_margin, perishable_waste_risk_units=waste,
        risk_tier=tier, below_reorder_point=ip <= rop)
    return view, {"fc": fc, "sup": sup, "z": z, "mu_d": mu_d}


def plan_line(pos: Position, view: RiskView, ctx: dict[str, Any], store: Store, today: date, include_not_due: bool) -> OrderLine:
    sup: Supplier = ctx["sup"]
    fc: Forecast = ctx["fc"]
    protection_days = max(1, math.ceil(sup.lead_time_days_mean + sup.order_cycle_days))
    demand_prot = sum(daily_forecast(fc, pos, today + timedelta(days=i), store.history_end) for i in range(protection_days))
    sigma_prot = math.sqrt(protection_days * fc.sigma ** 2 + ctx["mu_d"] ** 2 * sup.lead_time_days_std ** 2)
    order_up_to = int(math.ceil(demand_prot + ctx["z"] * sigma_prot))
    annual_demand = max(ctx["mu_d"] * 365, 1.0)
    h = float(pos.unit_cost) * pos.holding_cost_rate_annual
    eoq = int(math.ceil(math.sqrt(2 * annual_demand * float(pos.ordering_cost) / h))) if h > 0 else 0
    raw = max(0, order_up_to - view.inventory_position)
    expected_delivery = today + timedelta(days=math.ceil(sup.lead_time_days_mean))
    constraints: list[str] = []
    due = view.below_reorder_point or view.risk_tier in (RiskTier.CRITICAL, RiskTier.HIGH)
    if raw == 0 or (not due and not include_not_due):
        return OrderLine(position_id=pos.position_id, store_id=pos.store_id, sku=pos.sku, product_name=pos.product_name,
                         supplier_id=pos.supplier_id, status="NOT_NEEDED", inventory_position=view.inventory_position,
                         reorder_point=view.reorder_point, order_up_to=order_up_to, eoq_units=eoq, raw_need_units=raw,
                         order_units=0, cases=0, line_cost=Decimal("0.00"), expected_lost_margin_avoided=Decimal("0.00"),
                         constraints_applied=[], expected_delivery=expected_delivery)
    qty = raw
    if pos.shelf_life_days is None and eoq > qty:
        qty = eoq
        constraints.append("EOQ_APPLIED")
    if qty < pos.moq_units:
        qty = pos.moq_units
        constraints.append("MOQ_APPLIED")
    lt_sales = view.lead_time_demand
    space = int(pos.shelf_capacity - (view.available + view.on_order - lt_sales))
    if qty > space:
        qty = max(0, space)
        constraints.append("SHELF_CAPACITY_CAP")
    if pos.shelf_life_days:
        sell = sum(daily_forecast(fc, pos, expected_delivery + timedelta(days=i), store.history_end)
                   for i in range(int(pos.shelf_life_days * settings.perishable_sell_through_fraction)))
        remaining_at_arrival = max(0.0, view.available + view.on_order - lt_sales)
        perish_cap = int(max(0.0, sell - remaining_at_arrival))
        if qty > perish_cap:
            qty = perish_cap
            constraints.append("PERISHABLE_SHELF_LIFE_CAP")
    cases = math.ceil(qty / pos.case_pack) if qty > 0 else 0
    if "SHELF_CAPACITY_CAP" in constraints or "PERISHABLE_SHELF_LIFE_CAP" in constraints:
        cases = qty // pos.case_pack  # never round up past a hard cap
    units = cases * pos.case_pack
    status = "ORDER"
    if units == 0:
        status = "CONSTRAINED"
    elif units < pos.moq_units:
        # A hard cap pushed the quantity below the supplier minimum: the supplier would reject the line.
        status = "CONSTRAINED"
        constraints.append("BELOW_MOQ_AFTER_CAP")
    return OrderLine(position_id=pos.position_id, store_id=pos.store_id, sku=pos.sku, product_name=pos.product_name,
                     supplier_id=pos.supplier_id, status=status, inventory_position=view.inventory_position,  # type: ignore[arg-type]
                     reorder_point=view.reorder_point, order_up_to=order_up_to, eoq_units=eoq, raw_need_units=raw,
                     order_units=units, cases=cases, line_cost=money(pos.unit_cost * units),
                     expected_lost_margin_avoided=view.expected_lost_margin, constraints_applied=constraints,
                     expected_delivery=expected_delivery)


# =========================================================================== #
# App wiring                                                                  #
# =========================================================================== #
class AppState:
    store: Store
    idempotency: IdempotencyCache
    started_at: datetime


state = AppState()


@asynccontextmanager
async def lifespan(_: FastAPI):
    raw = load_dataset(settings.dataset_path)
    state.store = Store(parse_rows(Supplier, raw, "suppliers"), parse_rows(Position, raw, "positions"),
                        raw.get("metadata", {}))
    state.idempotency = IdempotencyCache()
    state.started_at = utcnow()
    logger.info("Loaded %d positions, %d suppliers", len(state.store.positions), len(state.store.suppliers))
    yield


app = FastAPI(title=settings.app_name, version=settings.app_version, lifespan=lifespan,
              responses={401: {"model": ErrorEnvelope}, 422: {"model": ErrorEnvelope}, 429: {"model": ErrorEnvelope}})
install_infra(app)


@app.get("/health", tags=["ops"])
def health() -> dict[str, Any]:
    return {"status": "ok", "version": settings.app_version, "positions": len(state.store.positions),
            "suppliers": len(state.store.suppliers), "history_end_date": state.store.history_end.isoformat(),
            "uptime_seconds": int((utcnow() - state.started_at).total_seconds())}


@app.get("/api/v1/inventory/stockout-risk", response_model=RiskPage, tags=["inventory"])
def stockout_risk(
    _: Annotated[str, Depends(require_api_key)],
    store_id: Annotated[str | None, Query(max_length=20)] = None,
    category: Annotated[list[str] | None, Query()] = None,
    abc_class: Annotated[list[Literal["A", "B", "C"]] | None, Query()] = None,
    supplier_id: Annotated[str | None, Query(max_length=20)] = None,
    risk_tier: Annotated[list[RiskTier] | None, Query()] = None,
    min_probability: Annotated[float | None, Query(ge=0, le=1)] = None,
    below_reorder_point: Annotated[bool | None, Query()] = None,
    sort_by: Annotated[Literal["probability", "lost_margin", "days_of_supply", "stockout_date"], Query()] = "lost_margin",
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=200)] = 50,
) -> RiskPage:
    today = utcnow().date()
    cats = {c.upper() for c in category} if category else None
    abcs = set(abc_class) if abc_class else None
    tiers = set(risk_tier) if risk_tier else None
    rows: list[RiskView] = []
    with state.store.lock:
        for pos in state.store.positions.values():
            if store_id and pos.store_id != store_id:
                continue
            if cats and pos.category not in cats:
                continue
            if abcs and pos.abc_class not in abcs:
                continue
            if supplier_id and pos.supplier_id != supplier_id:
                continue
            view, _ = assess(pos, state.store, today)
            if tiers and view.risk_tier not in tiers:
                continue
            if min_probability is not None and view.stockout_probability_in_lead_time < min_probability:
                continue
            if below_reorder_point is not None and view.below_reorder_point != below_reorder_point:
                continue
            rows.append(view)
    keys = {"probability": lambda v: (-v.stockout_probability_in_lead_time, -v.expected_lost_margin),
            "lost_margin": lambda v: (-v.expected_lost_margin, -v.stockout_probability_in_lead_time),
            "days_of_supply": lambda v: (v.days_of_supply if v.days_of_supply is not None else 1e9),
            "stockout_date": lambda v: (v.projected_stockout_date or date.max, -v.stockout_probability_in_lead_time)}
    rows.sort(key=keys[sort_by])
    window, meta = paginate(rows, page, page_size)
    return RiskPage(as_of=today, data=window, pagination=meta, summary={
        "by_tier": {t.value: sum(v.risk_tier == t for v in rows) for t in RiskTier},
        "below_reorder_point": sum(v.below_reorder_point for v in rows),
        "expected_lost_margin_total": str(money(sum((v.expected_lost_margin for v in rows), Decimal("0")))),
        "perishable_waste_risk_units": sum(v.perishable_waste_risk_units for v in rows)})


@app.post("/api/v1/replenishment/order", response_model=OrderResponse, tags=["replenishment"])
def replenishment_order(req: OrderRequest, actor: Annotated[str, Depends(require_api_key)]) -> OrderResponse:
    cached = state.idempotency.get(str(req.request_id))
    if cached is not None:
        return cached.model_copy(update={"idempotent_replay": True})
    today = utcnow().date()
    with state.store.lock:
        if req.position_ids:
            unknown = [p for p in req.position_ids if p not in state.store.positions]
            if unknown:
                raise api_error(404, "POSITION_NOT_FOUND", "Unknown position ids.", {"unknown": unknown[:20]})
            targets = [state.store.positions[p] for p in dict.fromkeys(req.position_ids)]
        else:
            targets = [p for p in state.store.positions.values() if p.store_id == req.store_id
                       and (req.category is None or p.category == req.category.upper())]
            if not targets:
                raise api_error(404, "NO_POSITIONS", "No positions match the store/category scope.")
        if len(targets) > settings.max_order_lines:
            raise api_error(413, "TOO_MANY_POSITIONS", f"At most {settings.max_order_lines} positions per request.")
        lines = []
        for pos in targets:
            view, ctx = assess(pos, state.store, today)
            lines.append(plan_line(pos, view, ctx, state.store, today, req.include_not_due))
        # Budget allocation: highest expected lost margin first.
        spend = Decimal("0")
        deferred = Decimal("0")
        for line in sorted((l for l in lines if l.status == "ORDER"), key=lambda l: -l.expected_lost_margin_avoided):
            if req.budget_cap is not None and spend + line.line_cost > req.budget_cap:
                line.status = "DEFERRED_BUDGET"
                deferred += line.line_cost
                continue
            spend += line.line_cost
        drafts: dict[tuple[str, str], list[OrderLine]] = defaultdict(list)
        for line in lines:
            if line.status == "ORDER":
                drafts[(line.supplier_id, line.store_id)].append(line)
        pos_out = []
        for (sid, store_id), group in sorted(drafts.items()):
            sup = state.store.suppliers[sid]
            total = money(sum((l.line_cost for l in group), Decimal("0")))
            draft_id = f"POD-{uuid.uuid4().hex[:10].upper()}"
            pos_out.append(PODraft(po_draft_id=draft_id, supplier_id=sid, supplier_name=sup.name, store_id=store_id,
                                   lines=len(group), total_units=sum(l.order_units for l in group), total_cost=total,
                                   min_order_value=sup.min_order_value, meets_minimum=total >= sup.min_order_value,
                                   expected_delivery=max(l.expected_delivery for l in group)))
            if req.submit:
                for l in group:
                    p = state.store.positions[l.position_id]
                    state.store.positions[p.position_id] = p.model_copy(update={"on_order": p.on_order + [
                        OpenPO(po_id=draft_id, quantity=l.order_units, eta=l.expected_delivery)]})
    response = OrderResponse(request_id=req.request_id, idempotent_replay=False, submitted=req.submit, as_of=today,
                             lines=sorted(lines, key=lambda l: (l.status != "ORDER", -l.expected_lost_margin_avoided)),
                             purchase_orders=pos_out, total_cost=money(spend), budget_cap=req.budget_cap,
                             deferred_value=money(deferred))
    state.idempotency.put(str(req.request_id), response)
    logger.info("replenishment %s lines=%d POs=%d cost=%s submitted=%s actor=%s", req.request_id, len(lines),
                len(pos_out), response.total_cost, req.submit, actor)
    return response


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000)
