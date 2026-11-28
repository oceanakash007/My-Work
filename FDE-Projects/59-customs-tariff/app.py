"""
app.py -- Customs Tariff: Valuation, Rules of Origin, Tariff-Rate Quotas & Duty
    Assessment
=============================================================================

A service over six months of import declarations into a European-style customs
territory: 6,500 entries from 380 importers buying from 320 suppliers in 26
origins, against a tariff of 28 commodity codes, eight preferential agreements
with their own product-specific rules of origin, twelve tariff-rate quotas run
first come first served, three definitive anti-dumping measures and a steel
safeguard.

A duty figure is the end of a chain, not a lookup.

The customs value has to be built up: the price actually paid, plus the
additions the valuation agreement requires -- assists, royalties that are a
condition of sale, proceeds, packing, and carriage to the frontier -- minus the
deductions it allows, which are carriage after the frontier, a buying commission
and any duty already in the price. The code has to exist and match the goods. A
preference, if claimed, has to survive an agreement in force on the day, a
product-specific rule, a de minimis tolerance that rescues some rules and not
others, and a proof of an accepted type that has not expired. A quota, if
claimed, has to still have a balance on the day the entry was accepted -- which
depends on every entry accepted before it, so the file is assessed in date order
and in no other.

Only then is there a rate to multiply by, and even then the anti-dumping duty and
the safeguard sit on top of it, because a preference removes the customs duty and
does not remove a trade defence measure.

Endpoints
---------
GET  /api/v1/declarations      Per entry: the value built up line by line, the
                               classification, the origin assessment, the quota
                               position on its own date, and every duty and tax.
POST /api/v1/quotas/allocate   Re-run one quota's allocation, with or without the
                               reduction coefficient that applies on the day it
                               runs out; SIMULATE or COMMIT.
GET  /api/v1/quotas/balances   Per quota: volume, drawn, balance, critical
                               status, who claimed and what it was worth.
GET  /health                   Liveness and readiness.
"""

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
DEV_API_KEY = "dev-customs-key-change-me"
CENT = Decimal("0.01")


class ServiceSettings(BaseSettings):
    """Common runtime settings. Every field can be overridden with ``CUSTOMS_<FIELD_NAME>``."""

    model_config = SettingsConfigDict(env_prefix="CUSTOMS_", env_file=".env", extra="ignore")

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
        logging.getLogger("security").warning("Default development API key is active -- set CUSTOMS_API_KEYS.")


class Settings(ServiceSettings):
    app_name: str = ("Customs Tariff: Valuation, Rules of Origin, Tariff-Rate "
                     "Quotas & Duty Assessment")
    dataset_path: Path = BASE_DIR / "customs_declarations.json"
    max_allocation_claims: int = Field(default=2_000, ge=1, le=50_000)


settings = Settings()
logger = configure_logging("customs")

FLAGS = {
    "COMMODITY_CODE_NOT_IN_TARIFF": "The code declared is not in the tariff, so "
                                    "no rate can be applied to the goods at all.",
    "MISCLASSIFICATION_SUSPECTED": "The goods category declared is not the one "
                                   "the code belongs to.",
    "SUPPLEMENTARY_UNIT_MISSING": "A rate is quoted in a measure the declaration "
                                  "does not carry, so it cannot be applied.",
    "CUSTOMS_VALUE_BELOW_BENCHMARK": "The value per kilogram is well under the "
                                     "benchmark for these goods, which is a "
                                     "valuation question before it is anything "
                                     "else.",
    "ROYALTY_NOT_ADDED_TO_VALUE": "A royalty is declared as a condition of the "
                                  "sale and nothing was added to the value for "
                                  "it.",
    "NON_DUTIABLE_DEDUCTION_CLAIMED": "The entry deducts carriage beyond the "
                                      "frontier, a buying commission or duty in "
                                      "the price -- allowed, and worth "
                                      "recording.",
    "FREIGHT_IMPLAUSIBLE": "The freight per kilogram is outside any plausible "
                           "band for moving goods.",
    "PREFERENCE_CLAIMED_WITHOUT_AGREEMENT": "A preference is claimed from an "
                                            "origin with no agreement.",
    "PREFERENCE_AGREEMENT_NOT_IN_FORCE": "The agreement did not apply on the day "
                                         "the entry was accepted.",
    "ORIGIN_RULE_NOT_MET": "The goods do not meet the product-specific rule, and "
                           "the tolerance does not reach far enough.",
    "TOLERANCE_RULE_APPLIED": "The rule was not met on its own terms and the de "
                              "minimis tolerance carried it.",
    "ORIGIN_PROOF_MISSING": "A preference is claimed with no proof of origin.",
    "ORIGIN_PROOF_EXPIRED": "The proof is older than its validity allows.",
    "ORIGIN_PROOF_TYPE_NOT_ACCEPTED": "The proof is of a type this agreement does "
                                      "not accept.",
    "PREFERENCE_GRANTED": "The preference holds and the preferential rate "
                          "applies.",
    "QUOTA_NOT_APPLICABLE": "The quota claimed does not cover this code, this "
                            "origin or this date.",
    "QUOTA_EXHAUSTED": "The quota had no balance left on the day the entry was "
                       "accepted, so the third country rate applies.",
    "QUOTA_CRITICAL": "The quota was drawn down past its critical threshold, so "
                      "a security is required against the balance.",
    "ANTI_DUMPING_DUTY_APPLIES": "A definitive anti-dumping duty covers this code "
                                 "and origin.",
    "RESIDUAL_ANTI_DUMPING_RATE_APPLIED": "The supplier is not named in the "
                                          "measure, so the residual rate applies "
                                          "-- always the highest one.",
    "SAFEGUARD_OUT_OF_QUOTA_DUTY": "The goods are under a safeguard and did not "
                                   "come in under its quota.",
    "DUTY_UNDERPAID": "Less was tendered than the assessment comes to.",
}

SEVERITY_OF_FLAG = {
    "COMMODITY_CODE_NOT_IN_TARIFF": "CRITICAL",
    "DUTY_UNDERPAID": "CRITICAL",
    "MISCLASSIFICATION_SUSPECTED": "HIGH",
    "CUSTOMS_VALUE_BELOW_BENCHMARK": "HIGH",
    "ROYALTY_NOT_ADDED_TO_VALUE": "HIGH",
    "SUPPLEMENTARY_UNIT_MISSING": "HIGH",
    "ORIGIN_RULE_NOT_MET": "HIGH",
    "ORIGIN_PROOF_MISSING": "HIGH",
    "PREFERENCE_CLAIMED_WITHOUT_AGREEMENT": "HIGH",
    "PREFERENCE_AGREEMENT_NOT_IN_FORCE": "HIGH",
    "RESIDUAL_ANTI_DUMPING_RATE_APPLIED": "HIGH",
    "ORIGIN_PROOF_EXPIRED": "MEDIUM",
    "ORIGIN_PROOF_TYPE_NOT_ACCEPTED": "MEDIUM",
    "FREIGHT_IMPLAUSIBLE": "MEDIUM",
    "QUOTA_NOT_APPLICABLE": "MEDIUM",
    "QUOTA_EXHAUSTED": "MEDIUM",
    "QUOTA_CRITICAL": "MEDIUM",
    "SAFEGUARD_OUT_OF_QUOTA_DUTY": "MEDIUM",
    "ANTI_DUMPING_DUTY_APPLIES": "LOW",
    "PREFERENCE_GRANTED": "LOW",
    "TOLERANCE_RULE_APPLIED": "LOW",
    "NON_DUTIABLE_DEDUCTION_CLAIMED": "LOW",
}
SEVERITY_RANK = {"CRITICAL": 4, "HIGH": 3, "MEDIUM": 2, "LOW": 1}

# An entry carrying one of these cannot be assessed at all until it is corrected.
BLOCKING_FLAGS = ("COMMODITY_CODE_NOT_IN_TARIFF", "SUPPLEMENTARY_UNIT_MISSING")
# These say the preference was claimed and did not hold, which is a revenue
# question rather than a paperwork one.
PREFERENCE_REFUSED_FLAGS = ("PREFERENCE_CLAIMED_WITHOUT_AGREEMENT",
                            "PREFERENCE_AGREEMENT_NOT_IN_FORCE",
                            "ORIGIN_RULE_NOT_MET", "ORIGIN_PROOF_MISSING",
                            "ORIGIN_PROOF_EXPIRED",
                            "ORIGIN_PROOF_TYPE_NOT_ACCEPTED")


# =========================================================================== #
# Dataset models                                                              #
# =========================================================================== #
class Policy(StrictModel):
    name: str
    standard: str
    as_of_utc: datetime
    period_start: date
    period_end: date
    general_tolerance_pct: float = Field(gt=0, le=100)
    textile_tolerance_pct: float = Field(gt=0, le=100)
    textile_chapters: list[str] = Field(min_length=1)
    origin_proof_validity_days: int = Field(gt=0)
    quota_critical_share: float = Field(gt=0, lt=1)
    quota_critical_security_pct: float = Field(ge=0)
    safeguard_out_of_quota_pct: float = Field(ge=0)
    safeguard_commodity_codes: list[str]
    safeguard_quota_order: str
    freight_low_per_kg: float = Field(ge=0)
    freight_high_per_kg: float = Field(gt=0)
    value_benchmark_tolerance: float = Field(gt=0, le=1)
    duty_underpayment_tolerance_eur: float = Field(ge=0)
    gsp_ad_valorem_reduction_points: float = Field(ge=0)
    gsp_specific_reduction_share: float = Field(ge=0, le=1)
    standard_vat_pct: float = Field(ge=0)
    notes: str

    @field_validator("as_of_utc")
    @classmethod
    def _aware(cls, value: datetime) -> datetime:
        return require_aware(value, "as_of_utc")


class TariffLine(StrictModel):
    commodity_code: str = Field(pattern=r"^\d{8}$")
    description: str
    chapter: str
    heading: str
    subheading: str
    goods_category: str
    duty_type: Literal["AD_VALOREM", "SPECIFIC", "COMPOUND"]
    third_country_ad_valorem_pct: float = Field(ge=0)
    third_country_specific_amount: float = Field(ge=0)
    specific_unit: str | None = None
    excise_code: str | None = None
    benchmark_value_eur_per_kg: float = Field(gt=0)
    vat_treatment: str
    note: str


class ExciseRate(StrictModel):
    excise_code: str
    basis: str
    rate_eur: float = Field(ge=0)
    note: str


class VatTreatment(StrictModel):
    treatment: str
    rate_pct: float = Field(ge=0)
    note: str


class Country(StrictModel):
    country_code: str = Field(min_length=2, max_length=2)
    name: str
    note: str


class Currency(StrictModel):
    currency: str
    rate_to_eur: float = Field(gt=0)
    note: str


class Agreement(StrictModel):
    agreement: str
    name: str
    origins: list[str] = Field(min_length=1)
    applies_from: date
    accepted_proofs: list[str] = Field(min_length=1)
    general_tolerance_pct: float = Field(gt=0)
    textile_tolerance_pct: float = Field(gt=0)
    note: str


class OriginRule(StrictModel):
    agreement: str
    chapter: str | None = None
    rule_type: Literal["CTH", "CTSH", "WO", "MAXNOM"]
    max_non_originating_pct: float | None = None
    note: str


class PreferentialRate(StrictModel):
    agreement: str
    commodity_code: str | None = None
    ad_valorem_pct: float | None = None
    specific_amount: float | None = None
    note: str


class Quota(StrictModel):
    order_number: str
    description: str
    commodity_codes: list[str] = Field(min_length=1)
    origins: list[str] = Field(min_length=1)
    volume: float = Field(gt=0)
    unit: str
    period_start: date
    period_end: date
    in_quota_ad_valorem_pct: float = Field(ge=0)
    in_quota_specific_amount: float = Field(ge=0)
    critical_share: float = Field(gt=0, lt=1)
    note: str


class AntiDumpingMeasure(StrictModel):
    measure_id: str
    commodity_code: str
    origin: str
    exporter_rates_pct: dict[str, float]
    residual_rate_pct: float = Field(ge=0)
    applies_from: date
    note: str


class Importer(StrictModel):
    importer_id: str
    name: str
    eori: str
    trader_type: str
    authorised_economic_operator: bool
    note: str


class Exporter(StrictModel):
    exporter_id: str
    name: str
    country_code: str
    named_in_measure: bool
    note: str


class Declaration(StrictModel):
    declaration_id: str
    declaration_date: date
    importer_id: str
    exporter_id: str
    commodity_code: str
    declared_goods_category: str
    country_of_origin: str
    country_of_dispatch: str
    invoice_value: float = Field(gt=0)
    invoice_currency: str
    assists_value: float = Field(ge=0)
    royalties_value: float = Field(ge=0)
    royalties_condition_of_sale: bool
    proceeds_value: float = Field(ge=0)
    packing_value: float = Field(ge=0)
    freight_to_border: float = Field(ge=0)
    insurance_value: float = Field(ge=0)
    post_import_transport: float = Field(ge=0)
    buying_commission: float = Field(ge=0)
    duties_included_in_price: float = Field(ge=0)
    net_mass_kg: float = Field(gt=0)
    supplementary_units: float | None = None
    claims_preference: bool
    origin_proof_type: str | None = None
    origin_proof_date: date | None = None
    non_originating_value: float = Field(ge=0)
    non_originating_input_code: str | None = None
    quota_order_claimed: str | None = None
    duty_tendered_eur: float = Field(ge=0)
    synthetic_scenario: str
    synthetic_expected_flags: list[str]


# =========================================================================== #
# The assessment rules                                                        #
# =========================================================================== #
def customs_value_eur(record: Declaration, rate: float) -> dict[str, float]:
    """Build the customs value up from the invoice, the way Article 8 says.

    The transaction value is the price actually paid, but the price is not the
    value. Whatever the buyer supplied free of charge, whatever royalty is a
    condition of the sale, whatever proceeds flow back, the packing and the cost
    of getting the goods to the frontier all go on. What is taken off is what the
    price includes but the value does not: carriage after the frontier, a buying
    commission, and any duty already in the price.
    """
    transaction = record.invoice_value * rate
    additions = (record.assists_value + record.royalties_value
                 + record.proceeds_value + record.packing_value
                 + record.freight_to_border + record.insurance_value)
    deductions = (record.post_import_transport + record.buying_commission
                  + record.duties_included_in_price)
    return {"transaction_value_eur": transaction, "additions_eur": additions,
            "deductions_eur": deductions,
            "customs_value_eur": transaction + additions - deductions}


def specific_duty_eur(unit: str | None, amount: float, net_mass_kg: float,
                      supplementary_units: float | None) -> float | None:
    """A specific duty needs the measure the rate is quoted in.

    Nothing comes back when the declaration does not carry the unit the rate is
    expressed in. Falling back to the mass would be an assessment, and it would
    be wrong by whatever the relationship between litres and kilograms happens to
    be for these goods.
    """
    if unit is None:
        return 0.0
    if unit == "EUR_PER_100KG":
        return net_mass_kg / 100.0 * amount
    if unit == "EUR_PER_1000KG":
        return net_mass_kg / 1000.0 * amount
    if supplementary_units is None:
        return None
    if unit == "EUR_PER_HL":
        return supplementary_units / 100.0 * amount
    if unit == "EUR_PER_1000_ITEMS":
        return supplementary_units / 1000.0 * amount
    return supplementary_units * amount


def duty_from_rate(line: TariffLine, value: float, net_mass_kg: float,
                   supplementary_units: float | None, ad_valorem: float,
                   specific: float) -> float | None:
    """What a given pair of rates comes to on these goods."""
    total = value * ad_valorem / 100.0
    if line.duty_type in ("SPECIFIC", "COMPOUND") and specific > 0.0:
        part = specific_duty_eur(line.specific_unit, specific, net_mass_kg,
                                 supplementary_units)
        if part is None:
            return None
        total += part
    return total


def excise_eur(row: ExciseRate | None, net_mass_kg: float,
               supplementary_units: float | None) -> float | None:
    if row is None:
        return 0.0
    if row.basis in ("EUR_PER_HL", "EUR_PER_HL_PURE_ALCOHOL"):
        if supplementary_units is None:
            return None
        return supplementary_units / 100.0 * row.rate_eur
    if row.basis in ("EUR_PER_1000_ITEMS", "EUR_PER_1000_LITRES"):
        if supplementary_units is None:
            return None
        return supplementary_units / 1000.0 * row.rate_eur
    return net_mass_kg / 1000.0 * row.rate_eur


def tolerance_for(policy: Policy, chapter: str) -> float:
    return (policy.textile_tolerance_pct if chapter in policy.textile_chapters
            else policy.general_tolerance_pct)


def origin_rule_met(policy: Policy, rule: OriginRule, record: Declaration,
                    line: TariffLine, ex_works: float) -> tuple[bool, bool]:
    """Whether the goods meet the rule, and whether the tolerance saved them.

    The three rules in the agreements work on different things. A change of
    heading asks what the non-originating materials were classified as before the
    processing; a value rule asks how much of the ex-works price they account for;
    wholly obtained asks whether there were any at all. Only the first and the
    last can be rescued by the tolerance -- a value rule that has already been
    tested against a percentage cannot be given a second percentage.
    """
    share = (record.non_originating_value / ex_works * 100.0
             if ex_works > 0 else 100.0)
    if rule.rule_type == "MAXNOM":
        return share <= (rule.max_non_originating_pct or 0.0) + 1e-9, False
    if rule.rule_type == "WO":
        met = record.non_originating_value <= 1e-9
    elif rule.rule_type == "CTSH":
        met = (record.non_originating_input_code is None
               or record.non_originating_input_code[:6]
               != line.commodity_code[:6])
    else:
        met = (record.non_originating_input_code is None
               or record.non_originating_input_code[:4]
               != line.commodity_code[:4])
    if met:
        return True, False
    if share <= tolerance_for(policy, line.chapter) + 1e-9:
        return True, True
    return False, False


def quota_covers(quota: Quota, record: Declaration) -> bool:
    return (record.commodity_code in quota.commodity_codes
            and record.country_of_origin in quota.origins)


# =========================================================================== #
# Response models                                                             #
# =========================================================================== #
class ValueView(BaseModel):
    invoice_value: float
    invoice_currency: str
    exchange_rate: float
    transaction_value_eur: float
    assists_value: float
    royalties_value: float
    royalties_condition_of_sale: bool
    proceeds_value: float
    packing_value: float
    freight_to_border: float
    insurance_value: float
    additions_eur: float
    post_import_transport: float
    buying_commission: float
    duties_included_in_price: float
    deductions_eur: float
    customs_value_eur: float
    ex_works_eur: float
    value_per_kg_eur: float
    benchmark_value_eur_per_kg: float | None
    freight_per_kg_eur: float


class OriginView(BaseModel):
    claims_preference: bool
    country_of_origin: str
    country_of_dispatch: str
    agreement: str | None
    agreement_applies: bool
    rule_type: str | None
    max_non_originating_pct: float | None
    non_originating_value: float
    non_originating_input_code: str | None
    non_originating_share_pct: float | None
    tolerance_pct: float
    rule_met: bool | None
    tolerance_applied: bool
    proof_type: str | None
    proof_date: date | None
    proof_problem: str | None
    preference_granted: bool


class QuotaView(BaseModel):
    order_number: str | None
    applicable: bool
    granted: bool
    requested_volume: float
    balance_before: float | None
    balance_after: float | None
    critical: bool
    critical_share: float
    security_pct: float


class DutyView(BaseModel):
    duty_type: str | None
    duty_basis: str
    ad_valorem_pct: float | None
    specific_amount: float | None
    specific_unit: str | None
    supplementary_units: float | None
    supplementary_unit_required: bool
    customs_duty_eur: float | None
    anti_dumping_measure: str | None
    anti_dumping_rate_pct: float | None
    anti_dumping_residual: bool
    anti_dumping_duty_eur: float
    safeguard_applies: bool
    safeguard_duty_eur: float
    excise_code: str | None
    excise_duty_eur: float | None
    vat_treatment: str | None
    vat_rate_pct: float | None
    vat_eur: float | None
    total_payable_eur: float | None
    duty_tendered_eur: float
    shortfall_eur: float | None
    third_country_duty_eur: float | None
    preference_worth_eur: float | None


class DeclarationRow(BaseModel):
    declaration_id: str
    declaration_date: date
    importer_id: str
    importer_name: str
    exporter_id: str
    commodity_code: str
    description: str | None
    chapter: str | None
    goods_category: str | None
    declared_goods_category: str
    net_mass_kg: float
    value: ValueView
    origin: OriginView
    quota: QuotaView
    duty: DutyView
    assessable: bool
    severity: str | None
    flags: list[str]
    flag_notes: list[str]


class DeclarationPage(BaseModel):
    as_of_utc: datetime
    standard: str
    period_start: date
    period_end: date
    data: list[DeclarationRow]
    pagination: PageMeta
    summary: dict[str, Any]


class QuotaBalanceRow(BaseModel):
    order_number: str
    description: str
    commodity_codes: list[str]
    origins: list[str]
    volume: float
    unit: str
    period_start: date
    period_end: date
    in_quota_ad_valorem_pct: float
    in_quota_specific_amount: float
    claims: int
    applicable_claims: int
    granted_claims: int
    exhausted_claims: int
    volume_requested: float
    volume_drawn: float
    balance: float
    utilisation_pct: float
    critical: bool
    critical_from_date: date | None
    exhausted_on_date: date | None
    duty_saved_eur: float
    duty_forgone_eur: float
    note: str


class QuotaBalancePage(BaseModel):
    as_of_utc: datetime
    standard: str
    period_start: date
    period_end: date
    data: list[QuotaBalanceRow]
    pagination: PageMeta
    summary: dict[str, Any]


class AllocationRequest(StrictModel):
    request_id: uuid.UUID
    mode: Literal["SIMULATE", "COMMIT"] = "SIMULATE"
    allocation_id: str = Field(pattern=r"^TRQ-[A-Z0-9-]{3,24}$")
    allocation_name: str = Field(min_length=3, max_length=160)
    requested_by: str = Field(min_length=2, max_length=80)
    order_number: str = Field(min_length=3, max_length=12)
    date_from: date | None = None
    date_to: date | None = None
    apply_reduction_coefficient: bool = True
    note: str | None = Field(default=None, max_length=500)

    @model_validator(mode="after")
    def _ordered(self) -> "AllocationRequest":
        if self.date_from and self.date_to and self.date_to < self.date_from:
            raise ValueError("date_to must not be before date_from")
        return self


class AllocationRow(BaseModel):
    declaration_id: str
    declaration_date: date
    importer_id: str
    importer_name: str
    requested_volume: float
    allocated_volume: float
    reduction_coefficient: float | None
    outcome: Literal["ALLOCATED_IN_FULL", "ALLOCATED_IN_PART", "REFUSED"]
    in_quota_duty_eur: float
    third_country_duty_eur: float
    duty_payable_eur: float
    duty_saved_eur: float
    security_required_eur: float


class AllocationResponse(BaseModel):
    request_id: uuid.UUID
    idempotent_replay: bool
    mode: str
    committed: bool
    allocation_id: str
    allocation_name: str
    requested_by: str
    decided_at: datetime
    order_number: str
    description: str
    volume: float
    unit: str
    date_from: date
    date_to: date
    claims_in_scope: int
    allocated_in_full: int
    allocated_in_part: int
    refused: int
    volume_requested: float
    volume_allocated: float
    balance: float
    utilisation_pct: float
    reduction_coefficient_applied: bool
    reduction_coefficient: float | None
    reduction_date: date | None
    critical_from_date: date | None
    exhausted_on_date: date | None
    duty_saved_eur: float
    duty_payable_eur: float
    security_required_eur: float
    strict_order_allocated_volume: float
    strict_order_claims_allocated: int
    rows: list[AllocationRow]
    warnings: list[str]


# =========================================================================== #
# Engine                                                                      #
# =========================================================================== #
class Engine:
    """The tariff, the agreements, the quotas, and six months of entries.

    The entries are assessed in date order and in no other, because a
    tariff-rate quota is first come first served: what an entry pays depends on
    every entry accepted before it. Assessing the file in any other order gives a
    different and wrong answer for everybody near the point at which a quota runs
    out.
    """

    def __init__(self, raw: dict[str, Any]) -> None:
        self.metadata = raw.get("metadata", {})
        self.policy = Policy.model_validate(raw["policy"])
        self.lines = {line.commodity_code: line
                      for line in parse_rows(TariffLine, raw, "tariff_lines")}
        self.excise = {row.excise_code: row
                       for row in parse_rows(ExciseRate, raw, "excise_rates")}
        self.vat = {row.treatment: row
                    for row in parse_rows(VatTreatment, raw, "vat_treatments")}
        self.countries = {row.country_code: row
                          for row in parse_rows(Country, raw, "countries")}
        self.currencies = {row.currency: row
                           for row in parse_rows(Currency, raw, "currencies")}
        self.agreements = {row.agreement: row
                           for row in parse_rows(Agreement, raw, "agreements")}
        self.rules: dict[tuple[str, str | None], OriginRule] = {}
        for rule in parse_rows(OriginRule, raw, "origin_rules"):
            self.rules[(rule.agreement, rule.chapter)] = rule
        self.preferential = {row.agreement: row
                             for row in parse_rows(PreferentialRate, raw,
                                                   "preferential_rates")}
        self.quotas = {row.order_number: row
                       for row in parse_rows(Quota, raw, "quotas")}
        self.measures = parse_rows(AntiDumpingMeasure, raw,
                                   "anti_dumping_measures")
        self.importers = {row.importer_id: row
                          for row in parse_rows(Importer, raw, "importers")}
        self.exporters = {row.exporter_id: row
                          for row in parse_rows(Exporter, raw, "exporters")}
        self.declarations = {row.declaration_id: row
                             for row in parse_rows(Declaration, raw,
                                                   "declarations")}
        self.agreement_by_origin: dict[str, Agreement] = {}
        for agreement in self.agreements.values():
            for origin in agreement.origins:
                self.agreement_by_origin.setdefault(origin, agreement)
        self.as_of = self.policy.as_of_utc
        self.lock = threading.RLock()
        self.committed: dict[str, dict[str, Any]] = {}
        self.order = sorted(self.declarations,
                            key=lambda identifier: (
                                self.declarations[identifier].declaration_date,
                                identifier))
        self._evaluate()
        self.rows = {identifier: self._row(identifier)
                     for identifier in self.declarations}
        self.quota_rows = [self._quota_row(order) for order in sorted(self.quotas)]

    def assess(self, record: Declaration,
               balances: dict[str, float]) -> dict[str, Any]:
        policy = self.policy
        line = self.lines.get(record.commodity_code)
        rate = self.currencies[record.invoice_currency].rate_to_eur
        value = customs_value_eur(record, rate)
        day = record.declaration_date
        net_mass = record.net_mass_kg
        supplementary = record.supplementary_units
        view: dict[str, Any] = {
            "exchange_rate": rate, "line_known": line is not None,
            "goods_category": line.goods_category if line else None,
            "benchmark_value_eur_per_kg": (line.benchmark_value_eur_per_kg
                                           if line else None),
            "freight_per_kg": record.freight_to_border / net_mass,
            "value_per_kg": value["customs_value_eur"] / net_mass,
            "agreement": None, "agreement_applies": False, "rule": None,
            "rule_met": None, "tolerance_applied": False, "proof_problem": None,
            "preference_granted": False, "non_originating_share_pct": None,
            "ex_works_eur": (value["transaction_value_eur"]
                             + record.assists_value + record.royalties_value
                             + record.proceeds_value + record.packing_value),
            "quota": None, "quota_applicable": False, "quota_granted": False,
            "quota_balance_before": None, "quota_balance_after": None,
            "quota_critical": False, "measure": None,
            "anti_dumping_rate_pct": None, "anti_dumping_residual": False,
            "safeguard_applies": False, "needs_supplementary_unit": False,
            "duty_basis": "THIRD_COUNTRY", "ad_valorem_pct": None,
            "specific_amount": None, "customs_duty_eur": None,
            "anti_dumping_duty_eur": 0.0, "safeguard_duty_eur": 0.0,
            "excise_duty_eur": 0.0, "vat_treatment": None, "vat_rate_pct": None,
            "vat_eur": None, "total_payable_eur": None,
            "third_country_duty_eur": None,
        }
        view.update(value)
        if line is None:
            return view

        agreement = self.agreement_by_origin.get(record.country_of_origin)
        view["agreement"] = agreement.agreement if agreement else None
        if agreement is not None:
            view["agreement_applies"] = day >= agreement.applies_from
        if record.claims_preference and agreement is not None \
                and view["agreement_applies"]:
            rule = (self.rules.get((agreement.agreement, line.chapter))
                    or self.rules.get((agreement.agreement, None)))
            view["rule"] = rule
            met, by_tolerance = origin_rule_met(policy, rule, record, line,
                                                view["ex_works_eur"])
            view["rule_met"] = met
            view["tolerance_applied"] = by_tolerance
            view["non_originating_share_pct"] = (
                record.non_originating_value / view["ex_works_eur"] * 100.0
                if view["ex_works_eur"] > 0 else 100.0)
            if record.origin_proof_type is None:
                view["proof_problem"] = "MISSING"
            elif record.origin_proof_type not in agreement.accepted_proofs:
                view["proof_problem"] = "TYPE"
            elif record.origin_proof_date is None or (
                    day - record.origin_proof_date).days \
                    > policy.origin_proof_validity_days:
                view["proof_problem"] = "EXPIRED"
            view["preference_granted"] = met and view["proof_problem"] is None

        claimed = record.quota_order_claimed
        if claimed is not None:
            quota = self.quotas.get(claimed)
            view["quota"] = claimed
            if quota is not None and quota_covers(quota, record) \
                    and quota.period_start <= day <= quota.period_end:
                view["quota_applicable"] = True
                balance = balances[claimed]
                view["quota_balance_before"] = balance
                if balance >= net_mass:
                    balances[claimed] = balance - net_mass
                    view["quota_granted"] = True
                view["quota_balance_after"] = balances[claimed]
                view["quota_critical"] = (view["quota_granted"]
                                          and balances[claimed]
                                          < quota.volume * quota.critical_share)

        ad_valorem = line.third_country_ad_valorem_pct
        specific = line.third_country_specific_amount
        view["third_country_duty_eur"] = duty_from_rate(
            line, view["customs_value_eur"], net_mass, supplementary,
            ad_valorem, specific)
        if view["preference_granted"]:
            preferential = self.preferential[agreement.agreement]
            if preferential.ad_valorem_pct is None:
                ad_valorem = max(0.0, ad_valorem
                                 - policy.gsp_ad_valorem_reduction_points)
                specific = specific * (1.0 - policy.gsp_specific_reduction_share)
            else:
                ad_valorem = preferential.ad_valorem_pct
                specific = preferential.specific_amount
            view["duty_basis"] = "PREFERENTIAL"
        elif view["quota_granted"]:
            quota = self.quotas[claimed]
            ad_valorem = quota.in_quota_ad_valorem_pct
            specific = quota.in_quota_specific_amount
            view["duty_basis"] = "IN_QUOTA"
        view["ad_valorem_pct"] = ad_valorem
        view["specific_amount"] = specific

        needs = ((line.duty_type in ("SPECIFIC", "COMPOUND")
                  and line.specific_unit in ("EUR_PER_HL", "EUR_PER_1000_ITEMS"))
                 or line.excise_code is not None)
        view["needs_supplementary_unit"] = needs and supplementary is None
        duty = duty_from_rate(line, view["customs_value_eur"], net_mass,
                              supplementary, ad_valorem, specific)
        view["customs_duty_eur"] = duty

        for measure in self.measures:
            if measure.commodity_code != record.commodity_code:
                continue
            if measure.origin != record.country_of_origin:
                continue
            if day < measure.applies_from:
                continue
            view["measure"] = measure.measure_id
            named = measure.exporter_rates_pct.get(record.exporter_id)
            if named is None:
                view["anti_dumping_rate_pct"] = measure.residual_rate_pct
                view["anti_dumping_residual"] = True
            else:
                view["anti_dumping_rate_pct"] = named
            view["anti_dumping_duty_eur"] = (view["customs_value_eur"]
                                             * view["anti_dumping_rate_pct"]
                                             / 100.0)
            break
        if record.commodity_code in policy.safeguard_commodity_codes \
                and not view["quota_granted"]:
            view["safeguard_applies"] = True
            view["safeguard_duty_eur"] = (view["customs_value_eur"]
                                          * policy.safeguard_out_of_quota_pct
                                          / 100.0)

        excise = excise_eur(self.excise.get(line.excise_code) if line.excise_code
                            else None, net_mass, supplementary)
        view["excise_duty_eur"] = excise
        treatment = self.vat[line.vat_treatment]
        view["vat_treatment"] = treatment.treatment
        view["vat_rate_pct"] = treatment.rate_pct
        if duty is None or excise is None:
            return view
        base = (view["customs_value_eur"] + duty + view["anti_dumping_duty_eur"]
                + view["safeguard_duty_eur"] + excise)
        view["vat_eur"] = base * treatment.rate_pct / 100.0
        view["total_payable_eur"] = (duty + view["anti_dumping_duty_eur"]
                                     + view["safeguard_duty_eur"] + excise
                                     + view["vat_eur"])
        return view

    def _flags(self, record: Declaration, view: dict[str, Any]) -> list[str]:
        policy = self.policy
        flags: list[str] = []
        if not view["line_known"]:
            flags.append("COMMODITY_CODE_NOT_IN_TARIFF")
        else:
            if record.declared_goods_category != view["goods_category"]:
                flags.append("MISCLASSIFICATION_SUSPECTED")
            if view["needs_supplementary_unit"]:
                flags.append("SUPPLEMENTARY_UNIT_MISSING")
            if view["value_per_kg"] < view["benchmark_value_eur_per_kg"] \
                    * policy.value_benchmark_tolerance:
                flags.append("CUSTOMS_VALUE_BELOW_BENCHMARK")
        if record.royalties_condition_of_sale and record.royalties_value <= 0.0:
            flags.append("ROYALTY_NOT_ADDED_TO_VALUE")
        if view["deductions_eur"] > 0.0:
            flags.append("NON_DUTIABLE_DEDUCTION_CLAIMED")
        if not (policy.freight_low_per_kg <= view["freight_per_kg"]
                <= policy.freight_high_per_kg):
            flags.append("FREIGHT_IMPLAUSIBLE")
        if record.claims_preference:
            if view["agreement"] is None:
                flags.append("PREFERENCE_CLAIMED_WITHOUT_AGREEMENT")
            elif not view["agreement_applies"]:
                flags.append("PREFERENCE_AGREEMENT_NOT_IN_FORCE")
            else:
                if view["rule_met"] is False:
                    flags.append("ORIGIN_RULE_NOT_MET")
                if view["tolerance_applied"]:
                    flags.append("TOLERANCE_RULE_APPLIED")
                if view["proof_problem"] == "MISSING":
                    flags.append("ORIGIN_PROOF_MISSING")
                elif view["proof_problem"] == "TYPE":
                    flags.append("ORIGIN_PROOF_TYPE_NOT_ACCEPTED")
                elif view["proof_problem"] == "EXPIRED":
                    flags.append("ORIGIN_PROOF_EXPIRED")
                if view["preference_granted"]:
                    flags.append("PREFERENCE_GRANTED")
        if record.quota_order_claimed is not None:
            if not view["quota_applicable"]:
                flags.append("QUOTA_NOT_APPLICABLE")
            elif not view["quota_granted"]:
                flags.append("QUOTA_EXHAUSTED")
            elif view["quota_critical"]:
                flags.append("QUOTA_CRITICAL")
        if view["measure"] is not None:
            flags.append("ANTI_DUMPING_DUTY_APPLIES")
            if view["anti_dumping_residual"]:
                flags.append("RESIDUAL_ANTI_DUMPING_RATE_APPLIED")
        if view["safeguard_applies"]:
            flags.append("SAFEGUARD_OUT_OF_QUOTA_DUTY")
        if view["total_payable_eur"] is not None \
                and record.duty_tendered_eur < view["total_payable_eur"] \
                - policy.duty_underpayment_tolerance_eur:
            flags.append("DUTY_UNDERPAID")
        return sorted(set(flags))

    def _evaluate(self) -> None:
        balances = {order: quota.volume for order, quota in self.quotas.items()}
        self.views: dict[str, dict[str, Any]] = {}
        self.flags: dict[str, list[str]] = {}
        for identifier in self.order:
            record = self.declarations[identifier]
            view = self.assess(record, balances)
            self.views[identifier] = view
            self.flags[identifier] = self._flags(record, view)
        self.final_balances = balances

    # -- row building ------------------------------------------------------ #
    def _row(self, identifier: str) -> DeclarationRow:
        record = self.declarations[identifier]
        view = self.views[identifier]
        flags = self.flags[identifier]
        line = self.lines.get(record.commodity_code)
        policy = self.policy
        severity = max((SEVERITY_OF_FLAG[f] for f in flags),
                       key=lambda name: SEVERITY_RANK[name], default=None)
        rule = view["rule"]
        shortfall = (None if view["total_payable_eur"] is None
                     else round(max(0.0, view["total_payable_eur"]
                                    - record.duty_tendered_eur), 2))
        worth = None
        if view["third_country_duty_eur"] is not None \
                and view["customs_duty_eur"] is not None:
            worth = round(view["third_country_duty_eur"]
                          - view["customs_duty_eur"], 2)
        return DeclarationRow(
            declaration_id=identifier, declaration_date=record.declaration_date,
            importer_id=record.importer_id,
            importer_name=self.importers[record.importer_id].name,
            exporter_id=record.exporter_id,
            commodity_code=record.commodity_code,
            description=line.description if line else None,
            chapter=line.chapter if line else None,
            goods_category=view["goods_category"],
            declared_goods_category=record.declared_goods_category,
            net_mass_kg=record.net_mass_kg,
            value=ValueView(
                invoice_value=record.invoice_value,
                invoice_currency=record.invoice_currency,
                exchange_rate=view["exchange_rate"],
                transaction_value_eur=round(view["transaction_value_eur"], 2),
                assists_value=record.assists_value,
                royalties_value=record.royalties_value,
                royalties_condition_of_sale=record.royalties_condition_of_sale,
                proceeds_value=record.proceeds_value,
                packing_value=record.packing_value,
                freight_to_border=record.freight_to_border,
                insurance_value=record.insurance_value,
                additions_eur=round(view["additions_eur"], 2),
                post_import_transport=record.post_import_transport,
                buying_commission=record.buying_commission,
                duties_included_in_price=record.duties_included_in_price,
                deductions_eur=round(view["deductions_eur"], 2),
                customs_value_eur=round(view["customs_value_eur"], 2),
                ex_works_eur=round(view["ex_works_eur"], 2),
                value_per_kg_eur=round(view["value_per_kg"], 4),
                benchmark_value_eur_per_kg=view["benchmark_value_eur_per_kg"],
                freight_per_kg_eur=round(view["freight_per_kg"], 5)),
            origin=OriginView(
                claims_preference=record.claims_preference,
                country_of_origin=record.country_of_origin,
                country_of_dispatch=record.country_of_dispatch,
                agreement=view["agreement"],
                agreement_applies=view["agreement_applies"],
                rule_type=rule.rule_type if rule else None,
                max_non_originating_pct=(rule.max_non_originating_pct if rule
                                         else None),
                non_originating_value=record.non_originating_value,
                non_originating_input_code=record.non_originating_input_code,
                non_originating_share_pct=(
                    round(view["non_originating_share_pct"], 4)
                    if view["non_originating_share_pct"] is not None else None),
                tolerance_pct=tolerance_for(policy,
                                            line.chapter if line else "99"),
                rule_met=view["rule_met"],
                tolerance_applied=view["tolerance_applied"],
                proof_type=record.origin_proof_type,
                proof_date=record.origin_proof_date,
                proof_problem=view["proof_problem"],
                preference_granted=view["preference_granted"]),
            quota=QuotaView(
                order_number=view["quota"], applicable=view["quota_applicable"],
                granted=view["quota_granted"],
                requested_volume=record.net_mass_kg,
                balance_before=(round(view["quota_balance_before"], 3)
                                if view["quota_balance_before"] is not None
                                else None),
                balance_after=(round(view["quota_balance_after"], 3)
                               if view["quota_balance_after"] is not None
                               else None),
                critical=view["quota_critical"],
                critical_share=policy.quota_critical_share,
                security_pct=policy.quota_critical_security_pct),
            duty=DutyView(
                duty_type=line.duty_type if line else None,
                duty_basis=view["duty_basis"],
                ad_valorem_pct=view["ad_valorem_pct"],
                specific_amount=view["specific_amount"],
                specific_unit=line.specific_unit if line else None,
                supplementary_units=record.supplementary_units,
                supplementary_unit_required=view["needs_supplementary_unit"],
                customs_duty_eur=(round(view["customs_duty_eur"], 2)
                                  if view["customs_duty_eur"] is not None
                                  else None),
                anti_dumping_measure=view["measure"],
                anti_dumping_rate_pct=view["anti_dumping_rate_pct"],
                anti_dumping_residual=view["anti_dumping_residual"],
                anti_dumping_duty_eur=round(view["anti_dumping_duty_eur"], 2),
                safeguard_applies=view["safeguard_applies"],
                safeguard_duty_eur=round(view["safeguard_duty_eur"], 2),
                excise_code=line.excise_code if line else None,
                excise_duty_eur=(round(view["excise_duty_eur"], 2)
                                 if view["excise_duty_eur"] is not None else None),
                vat_treatment=view["vat_treatment"],
                vat_rate_pct=view["vat_rate_pct"],
                vat_eur=round(view["vat_eur"], 2) if view["vat_eur"] is not None
                else None,
                total_payable_eur=(round(view["total_payable_eur"], 2)
                                   if view["total_payable_eur"] is not None
                                   else None),
                duty_tendered_eur=record.duty_tendered_eur,
                shortfall_eur=shortfall,
                third_country_duty_eur=(round(view["third_country_duty_eur"], 2)
                                        if view["third_country_duty_eur"]
                                        is not None else None),
                preference_worth_eur=worth),
            assessable=not (set(flags) & set(BLOCKING_FLAGS)),
            severity=severity, flags=flags,
            flag_notes=[FLAGS[f] for f in flags])

    def _quota_row(self, order: str) -> QuotaBalanceRow:
        quota = self.quotas[order]
        claims = [identifier for identifier in self.order
                  if self.declarations[identifier].quota_order_claimed == order]
        applicable = [i for i in claims if self.views[i]["quota_applicable"]]
        granted = [i for i in applicable if self.views[i]["quota_granted"]]
        exhausted = [i for i in applicable if not self.views[i]["quota_granted"]]
        drawn = sum(self.declarations[i].net_mass_kg for i in granted)
        requested = sum(self.declarations[i].net_mass_kg for i in applicable)
        critical_from = None
        exhausted_on = None
        for identifier in applicable:
            view = self.views[identifier]
            if critical_from is None and view["quota_critical"]:
                critical_from = self.declarations[identifier].declaration_date
            if exhausted_on is None and not view["quota_granted"]:
                exhausted_on = self.declarations[identifier].declaration_date
        saved = 0.0
        forgone = 0.0
        for identifier in granted:
            view = self.views[identifier]
            if view["third_country_duty_eur"] is not None \
                    and view["customs_duty_eur"] is not None:
                saved += (view["third_country_duty_eur"]
                          - view["customs_duty_eur"])
        for identifier in exhausted:
            view = self.views[identifier]
            quota_duty = duty_from_rate(
                self.lines[self.declarations[identifier].commodity_code],
                view["customs_value_eur"],
                self.declarations[identifier].net_mass_kg,
                self.declarations[identifier].supplementary_units,
                quota.in_quota_ad_valorem_pct, quota.in_quota_specific_amount)
            if quota_duty is not None and view["customs_duty_eur"] is not None:
                forgone += max(0.0, view["customs_duty_eur"] - quota_duty)
        balance = self.final_balances[order]
        return QuotaBalanceRow(
            order_number=order, description=quota.description,
            commodity_codes=list(quota.commodity_codes),
            origins=list(quota.origins), volume=quota.volume, unit=quota.unit,
            period_start=quota.period_start, period_end=quota.period_end,
            in_quota_ad_valorem_pct=quota.in_quota_ad_valorem_pct,
            in_quota_specific_amount=quota.in_quota_specific_amount,
            claims=len(claims), applicable_claims=len(applicable),
            granted_claims=len(granted), exhausted_claims=len(exhausted),
            volume_requested=round(requested, 3), volume_drawn=round(drawn, 3),
            balance=round(balance, 3),
            utilisation_pct=round(drawn / quota.volume * 100.0, 3),
            critical=balance < quota.volume * quota.critical_share,
            critical_from_date=critical_from, exhausted_on_date=exhausted_on,
            duty_saved_eur=round(saved, 2), duty_forgone_eur=round(forgone, 2),
            note=quota.note)

    # -- allocation --------------------------------------------------------- #
    def allocate(self, quota: Quota, claims: list[str],
                 coefficient: bool) -> dict[str, Any]:
        """Re-run one quota first come first served, with or without the rule
        that applies on the day it runs out.

        The legal default is not pure queue order. Entries accepted on the same
        day are treated as arriving together, so when a day's claims exceed what
        is left the balance is shared out pro rata by a reduction coefficient
        rather than given to whoever happens to sort first.

        The coefficient does two things, and the second is easy to miss. It
        shares the last of the quota out instead of giving it to whoever sorts
        first -- and it uses all of it, because a pro rata share can be any size.
        Strict queue order can only allocate a claim in full, so it refuses the
        claim that does not fit and leaves whatever was under it stranded. The
        response reports both volumes for exactly that reason.
        """
        by_day: dict[date, list[str]] = defaultdict(list)
        for identifier in claims:
            by_day[self.declarations[identifier].declaration_date].append(
                identifier)
        balance = quota.volume
        allocated: dict[str, float] = {}
        applied: float | None = None
        applied_on: date | None = None
        critical_from: date | None = None
        exhausted_on: date | None = None
        for day in sorted(by_day):
            same_day = sorted(by_day[day])
            wanted = sum(self.declarations[i].net_mass_kg for i in same_day)
            if balance <= 0.0:
                for identifier in same_day:
                    allocated[identifier] = 0.0
                exhausted_on = exhausted_on or day
                continue
            if wanted <= balance:
                for identifier in same_day:
                    allocated[identifier] = (self.declarations[identifier]
                                             .net_mass_kg)
                balance -= wanted
            elif coefficient:
                share = balance / wanted
                applied = share
                applied_on = day
                for identifier in same_day:
                    allocated[identifier] = (self.declarations[identifier]
                                             .net_mass_kg * share)
                balance = 0.0
                exhausted_on = day
            else:
                for identifier in same_day:
                    volume = self.declarations[identifier].net_mass_kg
                    if volume <= balance:
                        allocated[identifier] = volume
                        balance -= volume
                    else:
                        allocated[identifier] = 0.0
                        exhausted_on = exhausted_on or day
            if critical_from is None \
                    and balance < quota.volume * quota.critical_share:
                critical_from = day
        return {"allocated": allocated, "balance": balance,
                "coefficient": applied, "coefficient_date": applied_on,
                "critical_from": critical_from, "exhausted_on": exhausted_on}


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
    logger.info("Loaded %d declarations against %d tariff lines and %d quotas",
                len(state.engine.declarations), len(state.engine.lines),
                len(state.engine.quotas))
    if settings.require_api_key and DEV_API_KEY in settings.api_keys:
        logger.warning("Default development API key is active -- set "
                       "CUSTOMS_API_KEYS.")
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
            "declarations": len(engine.declarations),
            "tariff_lines": len(engine.lines),
            "agreements": len(engine.agreements), "quotas": len(engine.quotas),
            "anti_dumping_measures": len(engine.measures),
            "importers": len(engine.importers),
            "exporters": len(engine.exporters),
            "countries": len(engine.countries),
            "period_start": engine.policy.period_start.isoformat(),
            "period_end": engine.policy.period_end.isoformat(),
            "as_of_utc": engine.as_of.isoformat(),
            "allocations_recorded": len(engine.committed),
            "uptime_seconds": int((utcnow() - state.started_at).total_seconds())}


def _unknown(values: list[str], known: set[str], code: str, label: str) -> None:
    missing = sorted(set(values) - known)
    if missing:
        raise api_error(404, code, f"Unknown {label}.",
                        {"unknown": missing, "known": sorted(known)[:40]})


@app.get("/api/v1/declarations", response_model=DeclarationPage,
         tags=["declarations"])
def declarations(
        actor: Annotated[str, Depends(require_api_key)],
        importer_id: Annotated[list[str] | None, Query()] = None,
        commodity_code: Annotated[list[str] | None, Query()] = None,
        country_of_origin: Annotated[list[str] | None, Query()] = None,
        agreement: Annotated[list[str] | None, Query()] = None,
        order_number: Annotated[list[str] | None, Query()] = None,
        flag: Annotated[list[str] | None, Query()] = None,
        severity: Annotated[list[str] | None, Query()] = None,
        declaration_date: date | None = None,
        duty_basis: Annotated[str | None,
                              Query(pattern="^(THIRD_COUNTRY|PREFERENTIAL|"
                                    "IN_QUOTA)$")] = None,
        claims_preference: bool | None = None,
        preference_granted: bool | None = None,
        preference_refused: bool | None = None,
        assessable: bool | None = None,
        min_duty_eur: Annotated[float | None, Query(ge=0)] = None,
        min_shortfall_eur: Annotated[float | None, Query(ge=0)] = None,
        sort_by: Annotated[str, Query(pattern="^(date|value|duty|shortfall|"
                                      "declaration_id)$")] = "date",
        sort_dir: Annotated[str, Query(pattern="^(asc|desc)$")] = "asc",
        page: Annotated[int, Query(ge=1)] = 1,
        page_size: Annotated[int, Query(ge=1, le=200)] = 50) -> DeclarationPage:
    """Every entry: the value, the classification, the origin, the quota, the duty."""
    engine = state.engine
    if importer_id:
        _unknown(importer_id, set(engine.importers), "IMPORTER_NOT_FOUND",
                 "importer")
    if commodity_code:
        _unknown(commodity_code, set(engine.lines), "COMMODITY_CODE_NOT_FOUND",
                 "commodity code")
    if country_of_origin:
        _unknown(country_of_origin, set(engine.countries), "COUNTRY_NOT_FOUND",
                 "country")
    if agreement:
        _unknown(agreement, set(engine.agreements), "AGREEMENT_NOT_FOUND",
                 "agreement")
    if order_number:
        _unknown(order_number, set(engine.quotas), "QUOTA_NOT_FOUND", "quota")
    if flag:
        _unknown(flag, set(FLAGS), "FLAG_NOT_FOUND", "flag")
    if severity:
        _unknown(severity, set(SEVERITY_RANK), "SEVERITY_NOT_FOUND", "severity")

    rows = list(engine.rows.values())
    if importer_id:
        wanted = set(importer_id)
        rows = [r for r in rows if r.importer_id in wanted]
    if commodity_code:
        wanted = set(commodity_code)
        rows = [r for r in rows if r.commodity_code in wanted]
    if country_of_origin:
        wanted = set(country_of_origin)
        rows = [r for r in rows if r.origin.country_of_origin in wanted]
    if agreement:
        wanted = set(agreement)
        rows = [r for r in rows if r.origin.agreement in wanted]
    if order_number:
        wanted = set(order_number)
        rows = [r for r in rows if r.quota.order_number in wanted]
    if flag:
        wanted = set(flag)
        rows = [r for r in rows if wanted & set(r.flags)]
    if severity:
        wanted = set(severity)
        rows = [r for r in rows if r.severity in wanted]
    if declaration_date:
        rows = [r for r in rows if r.declaration_date == declaration_date]
    if duty_basis:
        rows = [r for r in rows if r.duty.duty_basis == duty_basis]
    if claims_preference is not None:
        rows = [r for r in rows
                if r.origin.claims_preference == claims_preference]
    if preference_granted is not None:
        rows = [r for r in rows
                if r.origin.preference_granted == preference_granted]
    if preference_refused is not None:
        rows = [r for r in rows
                if bool(set(r.flags) & set(PREFERENCE_REFUSED_FLAGS))
                == preference_refused]
    if assessable is not None:
        rows = [r for r in rows if r.assessable == assessable]
    if min_duty_eur is not None:
        rows = [r for r in rows if r.duty.customs_duty_eur is not None
                and r.duty.customs_duty_eur >= min_duty_eur]
    if min_shortfall_eur is not None:
        rows = [r for r in rows if r.duty.shortfall_eur is not None
                and r.duty.shortfall_eur >= min_shortfall_eur]

    keys = {
        "date": lambda r: (r.declaration_date, r.declaration_id),
        "value": lambda r: (r.value.customs_value_eur, r.declaration_id),
        "duty": lambda r: (r.duty.customs_duty_eur
                           if r.duty.customs_duty_eur is not None else -1.0,
                           r.declaration_id),
        "shortfall": lambda r: (r.duty.shortfall_eur
                                if r.duty.shortfall_eur is not None else -1.0,
                                r.declaration_id),
        "declaration_id": lambda r: r.declaration_id,
    }
    rows.sort(key=keys[sort_by], reverse=sort_dir == "desc")
    page_rows, meta = paginate(rows, page, page_size)

    flag_counts: dict[str, int] = defaultdict(int)
    severity_counts: dict[str, int] = defaultdict(int)
    basis_counts: dict[str, int] = defaultdict(int)
    for row in rows:
        for name in row.flags:
            flag_counts[name] += 1
        if row.severity:
            severity_counts[row.severity] += 1
        basis_counts[row.duty.duty_basis] += 1
    summary = {
        "declarations": len(rows),
        "customs_value_eur": round(sum(r.value.customs_value_eur for r in rows),
                                   2),
        "customs_duty_eur": round(sum(r.duty.customs_duty_eur or 0.0
                                      for r in rows), 2),
        "anti_dumping_duty_eur": round(sum(r.duty.anti_dumping_duty_eur
                                           for r in rows), 2),
        "safeguard_duty_eur": round(sum(r.duty.safeguard_duty_eur for r in rows),
                                    2),
        "excise_duty_eur": round(sum(r.duty.excise_duty_eur or 0.0
                                     for r in rows), 2),
        "vat_eur": round(sum(r.duty.vat_eur or 0.0 for r in rows), 2),
        "total_payable_eur": round(sum(r.duty.total_payable_eur or 0.0
                                       for r in rows), 2),
        "shortfall_eur": round(sum(r.duty.shortfall_eur or 0.0 for r in rows), 2),
        "preference_worth_eur": round(sum(r.duty.preference_worth_eur or 0.0
                                          for r in rows), 2),
        "not_assessable": sum(1 for r in rows if not r.assessable),
        "preference_claimed": sum(1 for r in rows if r.origin.claims_preference),
        "preference_granted": sum(1 for r in rows if r.origin.preference_granted),
        "by_duty_basis": dict(sorted(basis_counts.items())),
        "by_flag": dict(sorted(flag_counts.items())),
        "by_severity": dict(sorted(severity_counts.items())),
    }
    return DeclarationPage(as_of_utc=engine.as_of,
                           standard=engine.policy.standard,
                           period_start=engine.policy.period_start,
                           period_end=engine.policy.period_end,
                           data=page_rows, pagination=meta, summary=summary)


@app.get("/api/v1/quotas/balances", response_model=QuotaBalancePage,
         tags=["quotas"])
def quota_balances(
        actor: Annotated[str, Depends(require_api_key)],
        order_number: Annotated[list[str] | None, Query()] = None,
        critical: bool | None = None,
        exhausted: bool | None = None,
        min_utilisation_pct: Annotated[float | None, Query(ge=0)] = None,
        sort_by: Annotated[str, Query(pattern="^(utilisation|volume|saved|"
                                      "claims|order)$")] = "utilisation",
        sort_dir: Annotated[str, Query(pattern="^(asc|desc)$")] = "desc",
        page: Annotated[int, Query(ge=1)] = 1,
        page_size: Annotated[int, Query(ge=1, le=200)] = 50) -> QuotaBalancePage:
    """Each quota's volume, what was drawn against it and what that was worth."""
    engine = state.engine
    if order_number:
        _unknown(order_number, set(engine.quotas), "QUOTA_NOT_FOUND", "quota")
    rows = list(engine.quota_rows)
    if order_number:
        wanted = set(order_number)
        rows = [r for r in rows if r.order_number in wanted]
    if critical is not None:
        rows = [r for r in rows if r.critical == critical]
    if exhausted is not None:
        rows = [r for r in rows if (r.exhausted_on_date is not None) == exhausted]
    if min_utilisation_pct is not None:
        rows = [r for r in rows if r.utilisation_pct >= min_utilisation_pct]
    keys = {
        "utilisation": lambda r: (r.utilisation_pct, r.order_number),
        "volume": lambda r: (r.volume, r.order_number),
        "saved": lambda r: (r.duty_saved_eur, r.order_number),
        "claims": lambda r: (r.claims, r.order_number),
        "order": lambda r: r.order_number,
    }
    rows.sort(key=keys[sort_by], reverse=sort_dir == "desc")
    page_rows, meta = paginate(rows, page, page_size)
    summary = {
        "quotas": len(rows),
        "volume": round(sum(r.volume for r in rows), 2),
        "volume_drawn": round(sum(r.volume_drawn for r in rows), 2),
        "volume_requested": round(sum(r.volume_requested for r in rows), 2),
        "critical": sum(1 for r in rows if r.critical),
        "exhausted": sum(1 for r in rows if r.exhausted_on_date is not None),
        "claims": sum(r.claims for r in rows),
        "granted_claims": sum(r.granted_claims for r in rows),
        "exhausted_claims": sum(r.exhausted_claims for r in rows),
        "duty_saved_eur": round(sum(r.duty_saved_eur for r in rows), 2),
        "duty_forgone_eur": round(sum(r.duty_forgone_eur for r in rows), 2),
    }
    return QuotaBalancePage(as_of_utc=engine.as_of,
                            standard=engine.policy.standard,
                            period_start=engine.policy.period_start,
                            period_end=engine.policy.period_end,
                            data=page_rows, pagination=meta, summary=summary)


@app.post("/api/v1/quotas/allocate", response_model=AllocationResponse,
          tags=["quotas"])
def quotas_allocate(req: AllocationRequest,
                    actor: Annotated[str, Depends(require_api_key)]
                    ) -> AllocationResponse:
    """Re-run one quota's allocation, with or without the reduction coefficient."""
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

    quota = engine.quotas.get(req.order_number)
    if quota is None:
        raise api_error(404, "QUOTA_NOT_FOUND", "Unknown quota order number.",
                        {"unknown": [req.order_number],
                         "known": sorted(engine.quotas)})

    with engine.lock:
        if req.mode == "COMMIT" and req.allocation_id in engine.committed:
            previous = engine.committed[req.allocation_id]
            raise api_error(409, "ALLOCATION_ALREADY_COMMITTED",
                            "This allocation has already been committed.",
                            {"allocation_id": req.allocation_id,
                             "decided_at": previous["decided_at"]})
        start = req.date_from or quota.period_start
        end = req.date_to or quota.period_end
        claims = [identifier for identifier in engine.order
                  if engine.declarations[identifier].quota_order_claimed
                  == req.order_number
                  and quota_covers(quota, engine.declarations[identifier])
                  and start <= engine.declarations[identifier].declaration_date
                  <= end]
        if not claims:
            raise api_error(422, "NO_CLAIMS_IN_SCOPE",
                            "No entry claimed this quota in the window given.",
                            {"order_number": req.order_number,
                             "date_from": start.isoformat(),
                             "date_to": end.isoformat()})
        if len(claims) > settings.max_allocation_claims:
            raise api_error(413, "TOO_MANY_CLAIMS",
                            f"At most {settings.max_allocation_claims} claims in "
                            "one allocation run; narrow the window.",
                            {"in_scope": len(claims)})

        result = engine.allocate(quota, claims, req.apply_reduction_coefficient)
        strict = engine.allocate(quota, claims, False)
        rows: list[AllocationRow] = []
        saved = 0.0
        payable = 0.0
        security = 0.0
        counts = {"ALLOCATED_IN_FULL": 0, "ALLOCATED_IN_PART": 0, "REFUSED": 0}
        for identifier in claims:
            record = engine.declarations[identifier]
            view = engine.views[identifier]
            line = engine.lines[record.commodity_code]
            volume = result["allocated"][identifier]
            share = volume / record.net_mass_kg if record.net_mass_kg > 0 else 0.0
            third = view["third_country_duty_eur"] or 0.0
            inside = duty_from_rate(line, view["customs_value_eur"],
                                    record.net_mass_kg, record.supplementary_units,
                                    quota.in_quota_ad_valorem_pct,
                                    quota.in_quota_specific_amount) or 0.0
            due = inside * share + third * (1.0 - share)
            outcome = ("ALLOCATED_IN_FULL" if share >= 1.0 - 1e-9
                       else ("REFUSED" if share <= 1e-9
                             else "ALLOCATED_IN_PART"))
            counts[outcome] += 1
            needed = (third - inside) * share \
                * engine.policy.quota_critical_security_pct / 100.0 \
                if result["critical_from"] is not None \
                and record.declaration_date >= result["critical_from"] else 0.0
            saved += third - due
            payable += due
            security += max(0.0, needed)
            rows.append(AllocationRow(
                declaration_id=identifier,
                declaration_date=record.declaration_date,
                importer_id=record.importer_id,
                importer_name=engine.importers[record.importer_id].name,
                requested_volume=record.net_mass_kg,
                allocated_volume=round(volume, 3),
                reduction_coefficient=(round(result["coefficient"], 6)
                                       if result["coefficient"] is not None
                                       and record.declaration_date
                                       == result["coefficient_date"] else None),
                outcome=outcome, in_quota_duty_eur=round(inside, 2),
                third_country_duty_eur=round(third, 2),
                duty_payable_eur=round(due, 2),
                duty_saved_eur=round(third - due, 2),
                security_required_eur=round(max(0.0, needed), 2)))

        wanted = sum(engine.declarations[i].net_mass_kg for i in claims)
        allocated = sum(result["allocated"].values())
        strict_allocated = sum(strict["allocated"].values())
        warnings: list[str] = []
        if not req.apply_reduction_coefficient:
            warnings.append("The reduction coefficient was switched off, so the "
                            "balance went to whoever sorted first on the day the "
                            "quota ran out rather than being shared out.")
        if result["coefficient"] is not None:
            warnings.append(f"A reduction coefficient of "
                            f"{result['coefficient']:.4f} was applied on "
                            f"{result['coefficient_date']}, the day the quota ran "
                            "out.")
        if result["exhausted_on"] is not None:
            warnings.append(f"The quota was exhausted on "
                            f"{result['exhausted_on']}; entries after that date "
                            "pay the third country rate.")
        if security > 0.0:
            warnings.append("Entries accepted while the quota was critical "
                            "require a security against the duty at stake.")
        stranded = allocated - strict_allocated
        if stranded > 1e-6:
            warnings.append(f"Strict queue order would have left "
                            f"{stranded:,.1f} {quota.unit.lower()} of the quota "
                            "unused, because it can only allocate a claim in "
                            "full and refuses the one that does not fit.")

        response = AllocationResponse(
            request_id=req.request_id, idempotent_replay=False, mode=req.mode,
            committed=req.mode == "COMMIT", allocation_id=req.allocation_id,
            allocation_name=req.allocation_name, requested_by=req.requested_by,
            decided_at=utcnow(), order_number=req.order_number,
            description=quota.description, volume=quota.volume, unit=quota.unit,
            date_from=start, date_to=end, claims_in_scope=len(claims),
            allocated_in_full=counts["ALLOCATED_IN_FULL"],
            allocated_in_part=counts["ALLOCATED_IN_PART"],
            refused=counts["REFUSED"], volume_requested=round(wanted, 3),
            volume_allocated=round(allocated, 3),
            balance=round(result["balance"], 3),
            utilisation_pct=round(allocated / quota.volume * 100.0, 3),
            reduction_coefficient_applied=result["coefficient"] is not None,
            reduction_coefficient=(round(result["coefficient"], 6)
                                   if result["coefficient"] is not None else None),
            reduction_date=result["coefficient_date"],
            critical_from_date=result["critical_from"],
            exhausted_on_date=result["exhausted_on"],
            duty_saved_eur=round(saved, 2), duty_payable_eur=round(payable, 2),
            security_required_eur=round(security, 2),
            strict_order_allocated_volume=round(strict_allocated, 3),
            strict_order_claims_allocated=sum(
                1 for volume in strict["allocated"].values() if volume > 1e-9),
            rows=rows, warnings=warnings)

        if req.mode == "COMMIT":
            engine.committed[req.allocation_id] = {
                "decided_at": response.decided_at.isoformat(),
                "requested_by": req.requested_by,
                "order_number": req.order_number,
                "claims": len(claims),
                "volume_allocated": response.volume_allocated,
            }

    state.idempotency.put(key, response)
    state.payloads[key] = fingerprint
    return response
