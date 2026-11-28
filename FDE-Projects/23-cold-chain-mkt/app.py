"""
app.py -- Pharma Cold-Chain Excursion Monitoring (MKT)
======================================================

FastAPI + Pydantic v2 service that reviews data-logger records from
temperature-controlled pharmaceutical shipments and proposes a disposition
in line with Good Distribution Practice (EU GDP 2013/C 343/01, WHO TRS 961
Annex 9) and USP <1079> / <1079.2>.

* **Data integrity.** Late logger start and early stop against the
  pack-out and delivery times; gaps longer than 30 minutes; flat-lined
  sensors (identical readings for 6 h or more); isolated physically
  implausible samples (removed and flagged); and logger calibration expired
  at delivery.
* **Excursions.** Runs outside the labelled range (merged across a single
  in-range sample), with duration, minimum and maximum, degree-minutes beyond
  the limit, and the journey leg where most of the time was spent (root-cause
  hint). Severity is CRITICAL for freezing of a freeze-sensitive product or
  any temperature outside the allowance window covered by stability data;
  otherwise the time is charged to the lot's remaining stability budget.
* **Mean kinetic temperature.** Tk = (dH/R) / -ln(mean(exp(-dH/(R x Ti))))
  with the product's activation energy (USP default 83.144 kJ/mol, so
  dH/R = 10,000 K).
* **Disposition.** REJECT (critical excursion, or a budget overrun on
  products where that means automatic rejection), QUARANTINE (budget
  exceeded, MKT above the limit, or data integrity not demonstrated),
  RELEASE_WITH_DEVIATION (excursions within budget) or RELEASE. RECORD mode
  consumes the lot budget and appends a hash-chained audit record.

Endpoints
---------
GET  /api/v1/shipments/excursions   Assessed shipments with excursions, dispositions and lane/carrier analytics.
POST /api/v1/shipments/assess       Assess a logger upload (PREVIEW, or RECORD to the audit trail).
GET  /health                        Liveness and readiness.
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
DEV_API_KEY = "dev-coldchain-key-change-me"
CENT = Decimal("0.01")


class ServiceSettings(BaseSettings):
    """Common runtime settings. Every field can be overridden with ``COLDCHAIN_<FIELD_NAME>``."""

    model_config = SettingsConfigDict(env_prefix="COLDCHAIN_", env_file=".env", extra="ignore")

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
        logging.getLogger("security").warning("Default development API key is active -- set COLDCHAIN_API_KEYS.")


class Settings(ServiceSettings):
    app_name: str = "Pharma Cold-Chain Excursion Monitoring (MKT)"
    dataset_path: Path = BASE_DIR / "cold_chain_shipments.json"
    coverage_tolerance_minutes: int = Field(default=15, ge=0)
    max_gap_minutes: int = Field(default=30, ge=10)
    flatline_minutes: int = Field(default=360, ge=60)
    spike_delta_c: float = Field(default=8.0, gt=0)
    lot_low_budget_fraction: float = Field(default=0.2, gt=0, lt=1)


settings = Settings()
logger = configure_logging("coldchain")
R_GAS = 8.314462618  # J mol-1 K-1
BLOCKING_FLAGS = {"LATE_START", "EARLY_STOP", "DATA_GAP", "SENSOR_FLATLINE", "CALIBRATION_EXPIRED"}


# =========================================================================== #
# Models                                                                      #
# =========================================================================== #
class Product(StrictModel):
    product_code: str
    name: str
    category: Literal["REFRIGERATED", "FROZEN", "ULTRA_COLD", "CRT"]
    range_low_c: float
    range_high_c: float
    freeze_sensitive: bool
    freeze_threshold_c: float
    allowance_low_c: float
    allowance_high_c: float
    stability_budget_minutes: int = Field(ge=0)
    mkt_limit_c: float
    activation_energy_kj_mol: float = Field(gt=10, le=300)
    label_storage: str
    reject_on_budget_exceeded: bool

    @model_validator(mode="after")
    def _ranges(self) -> "Product":
        if not (self.allowance_low_c <= self.range_low_c < self.range_high_c <= self.allowance_high_c):
            raise ValueError("require allowance_low <= range_low < range_high <= allowance_high")
        return self


class Lot(StrictModel):
    lot_id: str
    product_code: str
    expiry_date: date
    stability_budget_remaining_minutes: int = Field(ge=0)


class Packaging(StrictModel):
    packaging_id: str
    description: str
    type: Literal["PASSIVE", "ACTIVE"]
    qualified_hours: float = Field(gt=0)
    for_category: str


class LaneLeg(StrictModel):
    leg: str
    typical_hours: float = Field(gt=0)


class Lane(StrictModel):
    lane_id: str
    description: str
    legs: list[LaneLeg] = Field(min_length=1)


class ShipLeg(StrictModel):
    leg: str
    start_utc: datetime
    end_utc: datetime

    @model_validator(mode="after")
    def _order(self) -> "ShipLeg":
        require_aware(self.start_utc, "start_utc")
        require_aware(self.end_utc, "end_utc")
        if self.end_utc < self.start_utc:
            raise ValueError("leg end before start")
        return self


class LoggerRecord(StrictModel):
    logger_id: str = Field(min_length=3, max_length=40)
    calibration_due: date
    start_utc: datetime
    interval_minutes: int = Field(ge=1, le=60)
    values_c: list[float | None] = Field(min_length=2, max_length=50_000)

    @field_validator("start_utc")
    @classmethod
    def _aware(cls, value: datetime) -> datetime:
        return require_aware(value, "start_utc")  # type: ignore[return-value]

    @field_validator("values_c")
    @classmethod
    def _plausible(cls, values: list[float | None]) -> list[float | None]:
        for v in values:
            if v is not None and not -120 <= v <= 80:
                raise ValueError(f"reading {v} C is outside the logger's physical range (-120 to 80 C)")
        return values


class Shipment(StrictModel):
    shipment_id: str = Field(pattern=r"^SHP-[A-Z0-9-]{3,30}$")
    lot_id: str
    product_code: str
    quantity_units: int = Field(gt=0)
    lane_id: str
    carrier: str = Field(min_length=1, max_length=80)
    packaging_id: str
    pack_time_utc: datetime
    delivery_time_utc: datetime
    legs: list[ShipLeg] = Field(default_factory=list)
    logger: LoggerRecord
    synthetic_scenario: str | None = None

    @model_validator(mode="after")
    def _times(self) -> "Shipment":
        require_aware(self.pack_time_utc, "pack_time_utc")
        require_aware(self.delivery_time_utc, "delivery_time_utc")
        if self.delivery_time_utc <= self.pack_time_utc:
            raise ValueError("delivery_time_utc must be after pack_time_utc")
        return self


class Excursion(BaseModel):
    direction: Literal["HIGH", "LOW"]
    start_utc: datetime
    end_utc: datetime
    duration_minutes: int
    min_c: float
    max_c: float
    degree_minutes: float
    leg: str | None
    severity: Literal["CRITICAL", "BUDGETED"]
    reason: str


class Assessment(BaseModel):
    shipment_id: str
    product_code: str
    product_name: str
    category: str
    label_storage: str
    lot_id: str
    quantity_units: int
    lane_id: str
    carrier: str
    packaging_id: str
    pack_time_utc: datetime
    delivery_time_utc: datetime
    transit_hours: float
    packaging_qualified_hours: float
    readings: int
    valid_readings: int
    min_c: float | None
    max_c: float | None
    mean_c: float | None
    mkt_c: float | None
    mkt_limit_c: float
    time_out_of_range_minutes: int
    budgeted_minutes: int
    lot_budget_before_minutes: int
    lot_budget_after_minutes: int
    excursions: list[Excursion]
    flags: list[str]
    disposition: Literal["RELEASE", "RELEASE_WITH_DEVIATION", "QUARANTINE", "REJECT"]
    rationale: list[str]
    root_cause_hints: list[str]
    data_sha256: str


class AuditRecord(BaseModel):
    sequence: int
    shipment_id: str
    record_sha256: str
    previous_sha256: str | None
    recorded_at: datetime
    recorded_by: str


class ExcursionPage(BaseModel):
    data: list[Assessment]
    pagination: PageMeta
    summary: dict[str, Any]


class AssessRequest(StrictModel):
    idempotency_key: uuid.UUID
    mode: Literal["PREVIEW", "RECORD"] = "PREVIEW"
    shipment: Shipment


class AssessResponse(BaseModel):
    idempotency_key: uuid.UUID
    idempotent_replay: bool
    mode: str
    recorded: bool
    assessment: Assessment
    audit: AuditRecord | None


# =========================================================================== #
# Engine                                                                      #
# =========================================================================== #
def mkt_celsius(temps_c: list[float], dh_kj_mol: float) -> float | None:
    if not temps_c:
        return None
    k = dh_kj_mol * 1000 / R_GAS
    mean = statistics.fmean(math.exp(-k / (t + 273.15)) for t in temps_c)
    return k / -math.log(mean) - 273.15


def canonical_hash(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


class ColdChain:
    def __init__(self, products: list[Product], lots: list[Lot], packaging: list[Packaging], lanes: list[Lane]) -> None:
        self.products = {p.product_code: p for p in products}
        self.lots = {l.lot_id: l for l in lots}
        self.packaging = {p.packaging_id: p for p in packaging}
        self.lanes = {l.lane_id: l for l in lanes}
        self.lock = threading.RLock()
        self.assessments: dict[str, Assessment] = {}
        self.audit: list[AuditRecord] = []
        for l in lots:
            if l.product_code not in self.products:
                raise ValueError(f"{l.lot_id}: unknown product {l.product_code}")

    def check_refs(self, s: Shipment) -> tuple[Product, Lot, Packaging]:
        lot = self.lots.get(s.lot_id)
        if lot is None:
            raise api_error(404, "LOT_NOT_FOUND", f"Unknown lot {s.lot_id}.")
        prod = self.products.get(s.product_code)
        if prod is None:
            raise api_error(404, "PRODUCT_NOT_FOUND", f"Unknown product {s.product_code}.")
        if lot.product_code != prod.product_code:
            raise api_error(422, "LOT_PRODUCT_MISMATCH", f"Lot {lot.lot_id} is {lot.product_code}, not {prod.product_code}.")
        pack = self.packaging.get(s.packaging_id)
        if pack is None:
            raise api_error(404, "PACKAGING_NOT_FOUND", f"Unknown packaging {s.packaging_id}.")
        if s.lane_id not in self.lanes:
            raise api_error(404, "LANE_NOT_FOUND", f"Unknown lane {s.lane_id}.")
        return prod, lot, pack

    def assess(self, s: Shipment) -> Assessment:
        prod, lot, pack = self.check_refs(s)
        lg = s.logger
        step = timedelta(minutes=lg.interval_minutes)
        times = [lg.start_utc + step * k for k in range(len(lg.values_c))]
        vals: list[float | None] = list(lg.values_c)
        flags: list[str] = []
        rationale: list[str] = []
        hints: list[str] = []
        tol = timedelta(minutes=settings.coverage_tolerance_minutes)
        # Coverage.
        if lg.start_utc - s.pack_time_utc > tol:
            flags.append("LATE_START")
            rationale.append(f"Logger started {int((lg.start_utc - s.pack_time_utc).total_seconds() // 60)} min after "
                             "pack-out; product temperature for that period is undocumented.")
        if s.delivery_time_utc - times[-1] > tol + step:
            flags.append("EARLY_STOP")
            rationale.append(f"Logger stopped {int((s.delivery_time_utc - times[-1]).total_seconds() // 60)} min before "
                             "delivery.")
        if lg.calibration_due < s.delivery_time_utc.date():
            flags.append("CALIBRATION_EXPIRED")
            rationale.append(f"Logger calibration was due {lg.calibration_due}; the measurements are not traceable.")
        # Isolated implausible samples.
        removed = 0
        for k in range(1, len(vals) - 1):
            a, v, b = vals[k - 1], vals[k], vals[k + 1]
            if a is None or v is None or b is None:
                continue
            if abs(v - a) > settings.spike_delta_c and abs(v - b) > settings.spike_delta_c and abs(a - b) <= 2.0:
                vals[k] = None
                removed += 1
        if removed:
            flags.append("SPIKE_REMOVED")
        # Gaps.
        longest = run = 0
        for v in vals:
            if v is None:
                run += 1
                longest = max(longest, run)
            else:
                run = 0
        gap_min = longest * lg.interval_minutes
        if gap_min > settings.max_gap_minutes:
            flags.append("DATA_GAP")
            rationale.append(f"Longest data gap {gap_min} min (limit {settings.max_gap_minutes}).")
        # Flatline.
        flat = best = 1
        for k in range(1, len(vals)):
            if vals[k] is not None and vals[k] == vals[k - 1]:
                flat += 1
                best = max(best, flat)
            else:
                flat = 1
        if best * lg.interval_minutes >= settings.flatline_minutes:
            flags.append("SENSOR_FLATLINE")
            rationale.append(f"Identical readings for {best * lg.interval_minutes} min: probable sensor fault.")
        # Excursions.
        legs = s.legs

        def leg_of(t0: datetime, t1: datetime) -> str | None:
            best_leg, best_overlap = None, 0.0
            for g in legs:
                ov = (min(t1, g.end_utc) - max(t0, g.start_utc)).total_seconds()
                if ov > best_overlap:
                    best_leg, best_overlap = g.leg, ov
            return best_leg

        out_idx = [k for k, v in enumerate(vals) if v is not None and (v < prod.range_low_c or v > prod.range_high_c)]
        runs: list[list[int]] = []
        for k in out_idx:
            v = vals[k]
            direction = "LOW" if v < prod.range_low_c else "HIGH"  # type: ignore[operator]
            if runs and k - runs[-1][-1] <= 2 and runs[-1][0] == direction:
                runs[-1].append(k)
            else:
                runs.append([direction, k])  # type: ignore[list-item]
        excursions: list[Excursion] = []
        for r in runs:
            direction, idx = r[0], r[1:]
            temps = [vals[k] for k in idx if vals[k] is not None]
            limit = prod.range_low_c if direction == "LOW" else prod.range_high_c
            t0, t1 = times[idx[0]], times[idx[-1]] + step
            dur = len(idx) * lg.interval_minutes
            dm = sum(abs(v - limit) for v in temps) * lg.interval_minutes  # type: ignore[operator]
            lo, hi = min(temps), max(temps)  # type: ignore[type-var]
            if direction == "LOW" and prod.freeze_sensitive and lo <= prod.freeze_threshold_c:
                sev, why = "CRITICAL", f"Freezing ({lo} C) of a freeze-sensitive product."
            elif direction == "LOW" and lo < prod.allowance_low_c:
                sev, why = "CRITICAL", f"{lo} C is below the stability-supported limit {prod.allowance_low_c} C."
            elif direction == "HIGH" and hi > prod.allowance_high_c:
                sev, why = "CRITICAL", f"{hi} C is above the stability-supported limit {prod.allowance_high_c} C."
            else:
                sev, why = "BUDGETED", f"Within the {prod.allowance_low_c} to {prod.allowance_high_c} C allowance; charged to the lot budget."
            excursions.append(Excursion(direction=direction, start_utc=t0, end_utc=t1, duration_minutes=dur,  # type: ignore[arg-type]
                                        min_c=lo, max_c=hi, degree_minutes=round(dm, 1), leg=leg_of(t0, t1),  # type: ignore[arg-type]
                                        severity=sev, reason=why))  # type: ignore[arg-type]
        valid = [v for v in vals if v is not None]
        mkt = mkt_celsius(valid, prod.activation_energy_kj_mol)  # type: ignore[arg-type]
        tor = sum(e.duration_minutes for e in excursions)
        budgeted = sum(e.duration_minutes for e in excursions if e.severity == "BUDGETED")
        before = lot.stability_budget_remaining_minutes
        exceeded = budgeted > before
        if exceeded:
            flags.append("BUDGET_EXCEEDED")
            rationale.append(f"Budgeted excursion time {budgeted} min exceeds the lot's remaining stability budget "
                             f"{before} min.")
        if mkt is not None and mkt > prod.mkt_limit_c:
            flags.append("MKT_EXCEEDED")
            rationale.append(f"MKT {mkt:.2f} C exceeds the {prod.mkt_limit_c} C limit.")
        transit_h = (s.delivery_time_utc - s.pack_time_utc).total_seconds() / 3600
        if transit_h > pack.qualified_hours:
            flags.append("PACKAGING_QUALIFICATION_EXCEEDED")
            hints.append(f"Transit {transit_h:.1f} h exceeded the shipper's qualified {pack.qualified_hours:g} h; "
                         "the coolant was likely exhausted.")
        if pack.for_category not in (prod.category, "ANY"):
            flags.append("PACKAGING_NOT_QUALIFIED_FOR_PRODUCT")
            rationale.append(f"{pack.packaging_id} is qualified for {pack.for_category}, not {prod.category}.")
        by_leg: dict[str, int] = defaultdict(int)
        for e in excursions:
            by_leg[e.leg or "UNKNOWN"] += e.duration_minutes
        if by_leg:
            top = max(by_leg, key=by_leg.get)  # type: ignore[arg-type]
            hints.append(f"Most excursion time ({by_leg[top]} min) occurred during {top}.")
            if top in ("TARMAC_HUB", "AIRPORT_HANDLING"):
                hints.append("Review ramp-handling time and the use of thermal covers or cool-dolly transfer at the hub.")
            if top == "LAST_MILE":
                hints.append("Review last-mile vehicle pre-conditioning and door-open time.")
            if top == "CUSTOMS":
                hints.append("Customs dwell exceeded plan; pre-clear the lane or use a bonded cold room.")
        crit = [e for e in excursions if e.severity == "CRITICAL"]
        if crit:
            disposition = "REJECT"
            rationale.insert(0, crit[0].reason)
        elif exceeded and prod.reject_on_budget_exceeded:
            disposition = "REJECT"
        elif exceeded or "MKT_EXCEEDED" in flags or (BLOCKING_FLAGS | {"PACKAGING_NOT_QUALIFIED_FOR_PRODUCT"}) & set(flags):
            disposition = "QUARANTINE"
        elif excursions:
            disposition = "RELEASE_WITH_DEVIATION"
            rationale.append(f"{len(excursions)} excursion(s), {budgeted} min charged to the lot budget; document a "
                             "deviation.")
        else:
            disposition = "RELEASE"
            rationale.append("All valid readings within the labelled range; data integrity demonstrated.")
        after = before if disposition == "REJECT" else max(0, before - budgeted)
        data_hash = canonical_hash({"shipment_id": s.shipment_id, "logger_id": lg.logger_id,
                                    "start": lg.start_utc.isoformat(), "interval": lg.interval_minutes,
                                    "values": lg.values_c})
        return Assessment(
            shipment_id=s.shipment_id, product_code=prod.product_code, product_name=prod.name, category=prod.category,
            label_storage=prod.label_storage, lot_id=lot.lot_id, quantity_units=s.quantity_units, lane_id=s.lane_id, carrier=s.carrier,
            packaging_id=pack.packaging_id, pack_time_utc=s.pack_time_utc, delivery_time_utc=s.delivery_time_utc,
            transit_hours=round(transit_h, 1), packaging_qualified_hours=pack.qualified_hours, readings=len(vals),
            valid_readings=len(valid), min_c=min(valid) if valid else None, max_c=max(valid) if valid else None,  # type: ignore[type-var]
            mean_c=round(statistics.fmean(valid), 2) if valid else None,  # type: ignore[arg-type]
            mkt_c=None if mkt is None else round(mkt, 2), mkt_limit_c=prod.mkt_limit_c, time_out_of_range_minutes=tor,
            budgeted_minutes=budgeted, lot_budget_before_minutes=before, lot_budget_after_minutes=after,
            excursions=excursions, flags=flags, disposition=disposition, rationale=rationale,  # type: ignore[arg-type]
            root_cause_hints=hints, data_sha256=data_hash)

    def record(self, a: Assessment, actor: str) -> AuditRecord:
        lot = self.lots[a.lot_id]
        self.lots[a.lot_id] = lot.model_copy(update={"stability_budget_remaining_minutes": a.lot_budget_after_minutes})
        self.assessments[a.shipment_id] = a
        prev = self.audit[-1].record_sha256 if self.audit else None
        now = utcnow()
        payload = {"seq": len(self.audit) + 1, "assessment": a.model_dump(mode="json"), "prev": prev,
                   "at": now.isoformat(), "by": actor}
        rec = AuditRecord(sequence=len(self.audit) + 1, shipment_id=a.shipment_id, record_sha256=canonical_hash(payload),
                          previous_sha256=prev, recorded_at=now, recorded_by=actor)
        self.audit.append(rec)
        return rec


# =========================================================================== #
# App wiring                                                                  #
# =========================================================================== #
class AppState:
    chain: ColdChain
    idempotency: IdempotencyCache
    started_at: datetime


state = AppState()


@asynccontextmanager
async def lifespan(_: FastAPI):
    raw = load_dataset(settings.dataset_path)
    chain = ColdChain(parse_rows(Product, raw, "products"), parse_rows(Lot, raw, "lots"),
                      parse_rows(Packaging, raw, "packaging"), parse_rows(Lane, raw, "lanes"))
    shipments = sorted(parse_rows(Shipment, raw, "shipments"), key=lambda s: (s.delivery_time_utc, s.shipment_id))
    for s in shipments:
        if s.shipment_id in chain.assessments:
            raise RuntimeError(f"duplicate shipment {s.shipment_id}")
        chain.record(chain.assess(s), "dataset-import")
    state.chain = chain
    state.idempotency = IdempotencyCache()
    state.started_at = utcnow()
    logger.info("Assessed %d historical shipments in delivery order; audit chain head %s", len(chain.assessments),
                chain.audit[-1].record_sha256[:12] if chain.audit else None)
    yield


app = FastAPI(title=settings.app_name, version=settings.app_version, lifespan=lifespan,
              responses={401: {"model": ErrorEnvelope}, 422: {"model": ErrorEnvelope}, 429: {"model": ErrorEnvelope}})
install_infra(app)


@app.get("/health", tags=["ops"])
def health() -> dict[str, Any]:
    c = state.chain
    return {"status": "ok", "version": settings.app_version, "shipments": len(c.assessments), "lots": len(c.lots),
            "audit_records": len(c.audit), "audit_head_sha256": c.audit[-1].record_sha256 if c.audit else None,
            "uptime_seconds": int((utcnow() - state.started_at).total_seconds())}


@app.get("/api/v1/shipments/excursions", response_model=ExcursionPage, tags=["shipments"])
def list_excursions(
    _: Annotated[str, Depends(require_api_key)],
    disposition: Annotated[list[Literal["RELEASE", "RELEASE_WITH_DEVIATION", "QUARANTINE", "REJECT"]] | None, Query()] = None,
    product_code: Annotated[str | None, Query(max_length=20)] = None,
    lot_id: Annotated[str | None, Query(max_length=40)] = None,
    lane_id: Annotated[str | None, Query(max_length=30)] = None,
    carrier: Annotated[str | None, Query(max_length=80)] = None,
    leg: Annotated[str | None, Query(max_length=30, description="Only shipments with an excursion in this leg")] = None,
    flag: Annotated[str | None, Query(max_length=40)] = None,
    critical_only: Annotated[bool, Query()] = False,
    delivered_from: Annotated[date | None, Query()] = None,
    delivered_to: Annotated[date | None, Query()] = None,
    sort_by: Annotated[Literal["delivery", "tor", "mkt_margin", "severity"], Query()] = "severity",
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=200)] = 50,
) -> ExcursionPage:
    c = state.chain
    if delivered_from and delivered_to and delivered_to < delivered_from:
        raise api_error(422, "INVALID_RANGE", "delivered_to must be on or after delivered_from.")
    disp = set(disposition) if disposition else None
    with c.lock:
        items = list(c.assessments.values())
        lots = dict(c.lots)
    rows = []
    for a in items:
        if disp and a.disposition not in disp:
            continue
        if product_code and a.product_code != product_code.upper():
            continue
        if lot_id and a.lot_id != lot_id:
            continue
        if lane_id and a.lane_id != lane_id:
            continue
        if carrier and a.carrier.lower() != carrier.lower():
            continue
        if leg and not any(e.leg == leg.upper() for e in a.excursions):
            continue
        if flag and flag.upper() not in a.flags:
            continue
        if critical_only and not any(e.severity == "CRITICAL" for e in a.excursions):
            continue
        d = a.delivery_time_utc.date()
        if (delivered_from and d < delivered_from) or (delivered_to and d > delivered_to):
            continue
        rows.append(a)
    rank = {"REJECT": 0, "QUARANTINE": 1, "RELEASE_WITH_DEVIATION": 2, "RELEASE": 3}
    keys = {"delivery": lambda a: a.delivery_time_utc, "tor": lambda a: -a.time_out_of_range_minutes,
            "mkt_margin": lambda a: -((a.mkt_c if a.mkt_c is not None else -999) - a.mkt_limit_c),
            "severity": lambda a: (rank[a.disposition], -a.time_out_of_range_minutes)}
    rows.sort(key=keys[sort_by], reverse=sort_by == "delivery")
    window, meta = paginate(rows, page, page_size)
    by_leg: dict[str, int] = defaultdict(int)
    lane_stats: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    carrier_stats: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for a in rows:
        for e in a.excursions:
            by_leg[e.leg or "UNKNOWN"] += e.duration_minutes
        hit = 1 if a.excursions else 0
        lane_stats[a.lane_id][0] += hit
        lane_stats[a.lane_id][1] += 1
        carrier_stats[a.carrier][0] += hit
        carrier_stats[a.carrier][1] += 1
    low_lots = [{"lot_id": l.lot_id, "product_code": l.product_code, "remaining_minutes": l.stability_budget_remaining_minutes,
                 "budget_minutes": c.products[l.product_code].stability_budget_minutes}
                for l in lots.values()
                if l.stability_budget_remaining_minutes < settings.lot_low_budget_fraction * c.products[l.product_code].stability_budget_minutes]
    return ExcursionPage(data=window, pagination=meta, summary={
        "shipments": len(rows),
        "by_disposition": {k: sum(1 for a in rows if a.disposition == k) for k in rank},
        "excursion_minutes_by_leg": dict(sorted(by_leg.items(), key=lambda kv: -kv[1])),
        "lane_excursion_rate": {k: round(v[0] / v[1], 3) for k, v in sorted(lane_stats.items(), key=lambda kv: -kv[1][0] / kv[1][1])},
        "carrier_excursion_rate": {k: round(v[0] / v[1], 3) for k, v in sorted(carrier_stats.items(), key=lambda kv: -kv[1][0] / kv[1][1])},
        "lots_low_on_budget": sorted(low_lots, key=lambda x: x["remaining_minutes"] / max(1, x["budget_minutes"]))[:10],
        "units_rejected": sum(a.quantity_units for a in rows if a.disposition == "REJECT"),
        "units_quarantined": sum(a.quantity_units for a in rows if a.disposition == "QUARANTINE"),
    })


@app.post("/api/v1/shipments/assess", response_model=AssessResponse, tags=["shipments"])
def assess_shipment(req: AssessRequest, actor: Annotated[str, Depends(require_api_key)]) -> AssessResponse:
    fingerprint = hashlib.sha256(req.model_dump_json().encode()).hexdigest()
    cached = state.idempotency.get(str(req.idempotency_key))
    if cached is not None:
        prior_fp, prior = cached
        if prior_fp != fingerprint:
            raise api_error(409, "IDEMPOTENCY_KEY_REUSED", "This idempotency_key was used with a different payload.")
        return prior.model_copy(update={"idempotent_replay": True})
    c = state.chain
    s = req.shipment
    if s.synthetic_scenario is not None:
        raise api_error(422, "FIELD_NOT_ALLOWED", "synthetic_scenario is dataset-only and cannot be submitted.")
    record = req.mode == "RECORD"
    with c.lock:
        if record and s.shipment_id in c.assessments:
            raise api_error(409, "SHIPMENT_ALREADY_RECORDED", f"{s.shipment_id} is already in the audit trail.")
        a = c.assess(s)
        audit = c.record(a, actor) if record else None
    response = AssessResponse(idempotency_key=req.idempotency_key, idempotent_replay=False, mode=req.mode,
                              recorded=record, assessment=a, audit=audit)
    state.idempotency.put(str(req.idempotency_key), (fingerprint, response))
    logger.info("assess %s mode=%s disposition=%s tor=%d mkt=%s actor=%s", s.shipment_id, req.mode, a.disposition,
                a.time_out_of_range_minutes, a.mkt_c, actor)
    return response


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000)
