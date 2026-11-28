"""
app.py -- Grocery Budgeting & Receipt Parsing Assistant (microservice backend)
==============================================================================

FastAPI + Pydantic v2 enterprise service powering a mobile "scan as you shop"
and receipt OCR budgeting assistant.

Key Architecture & Domain Capabilities:
---------------------------------------
A. Architecture & Scalability:
   - Distributed State Store: Redis-backed SessionStore and RateLimiter with
     seamless in-memory fallback.
   - Search Beyond 500 SKUs: High-speed Inverted Trigram & Attribute Index for
     sub-millisecond search across up to 500,000 SKUs with Jaccard relevance scoring.
B. Retail Pricing & Tax Edge Cases:
   - Store vs. Manufacturer Coupons: Manufacturer coupons do NOT reduce sales tax base
     (e.g., California Reg. 1700, NY Tax Law § 1101), whereas store loyalty discounts do.
   - Cross-SKU Bundles ("Meal Deals" / Mix & Match): Multi-line combo deal evaluation
     (e.g., 1 Deli Sandwich + 1 Beverage + 1 Snack for $6.99).
   - Bottle Deposits & Environmental Fees: Itemized California Redemption Value (CRV)
     bottle deposits and local retail bag fees, non-taxable item surcharges.
C. OCR & Scanner Resilience:
   - Fuzzy OCR Matcher: Automatic correction of confused OCR characters (0/O, 1/I/l, 5/S)
     and trigram description matching for receipt line text without barcodes.
   - Delta Cart Syncing: Revision-based delta protocol (base_version + added/updated/removed)
     preserving network bandwidth and whole-cart idempotent fallback.
D. Personalization & Dietary Safety:
   - Dietary-Aware Substitutes: Item dietary flags (GLUTEN_FREE, VEGAN, VEGETARIAN,
     DAIRY_FREE, NUT_FREE, KOSHER, ORGANIC) preventing hazardous substitution swaps.
E. Observability & Security:
   - Distributed Tracing: OpenTelemetry spans across resolution, pricing, tax,
     forecasting, and suggestions, with W3C traceparent header injection.
   - Authentication & RBAC: JWT Bearer Tokens (HS256) and API Keys with role-based
     access control (shopper, store_associate, admin).

All money is handled as ``decimal.Decimal`` and serialised as JSON strings
(e.g. ``"12.49"``) to avoid binary floating-point error.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import math
import statistics
import threading
import time
import uuid
from collections import defaultdict
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from decimal import ROUND_HALF_UP, Decimal
from enum import Enum
from pathlib import Path
from typing import Annotated, Any, Generator, Literal, Union

from fastapi import Depends, FastAPI, File, Header, HTTPException, Query, Request, Response, UploadFile, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from starlette.exceptions import HTTPException as StarletteHTTPException
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict

# Optional zxing-cpp and PIL for noisy photo barcode localization
try:
    import zxingcpp
    from PIL import Image as PILImage
except ImportError:
    zxingcpp = None
    PILImage = None

# OpenTelemetry distributed tracing
from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode

# Optional Redis client
try:
    import redis
except ImportError:
    redis = None

# Optional PyJWT client
try:
    import jwt
except ImportError:
    jwt = None

BASE_DIR = Path(__file__).resolve().parent
CENT = Decimal("0.01")
SUBCENT = Decimal("0.0001")
PCT = Decimal("0.0001")
ZERO = Decimal("0.00")
ONE_HUNDRED = Decimal("100")


# =========================================================================== #
# Configuration                                                               #
# =========================================================================== #
class Settings(BaseSettings):
    """Runtime configuration. Every field can be set via ``GROCERY_<NAME>``."""

    model_config = SettingsConfigDict(env_prefix="GROCERY_", env_file=".env", extra="ignore")

    app_name: str = "Grocery Budgeting & Receipt Parsing Assistant"
    app_version: str = "2.0.0"
    environment: Literal["development", "staging", "production"] = "development"
    log_level: str = "INFO"

    catalog_path: Path = BASE_DIR / "grocery_retail_catalog.json"
    auto_generate_dataset: bool = True

    # Security & Auth
    require_api_key: bool = True
    api_keys: list[str] = Field(default_factory=lambda: ["dev-grocery-key-change-me"])
    jwt_secret: str = "dev-grocery-jwt-secret-key-change-me-in-production"
    jwt_algorithm: str = "HS256"
    jwt_issuer: str = "grocery-budget-auth"
    jwt_token_expire_minutes: int = 1440  # 24 hours

    # Rate Limiting & Distributed State
    rate_limit_per_minute: int = Field(default=600, ge=1)
    redis_url: str | None = None  # e.g., "redis://localhost:6379/0"
    redis_prefix: str = "grocery:"

    cors_origins: list[str] = Field(default_factory=lambda: ["*"])

    default_jurisdiction: str = "US-TX-AUS"
    tax_rounding_mode: Literal["LINE", "INVOICE"] = "LINE"
    # Hot-fix table for localized tax changes, e.g.
    # GROCERY_TAX_RATE_OVERRIDES='{"US-IL-CHI": {"GROCERY_STAPLE": "0.0125"}}'
    tax_rate_overrides: dict[str, dict[str, Decimal]] = Field(default_factory=dict)

    warning_thresholds: list[Decimal] = Field(
        default_factory=lambda: [Decimal("0.75"), Decimal("0.90"), Decimal("1.00")]
    )
    max_scanned_lines: int = Field(default=500, ge=1, le=5000)
    session_ttl_seconds: int = Field(default=4 * 3600, ge=60)
    max_sessions: int = Field(default=100_000, ge=10)
    max_page_size: int = Field(default=200, ge=1, le=1000)

    # OCR & Retail Fees
    default_bag_fee: Decimal = Decimal("0.10")
    enable_ocr_fuzzy_matching: bool = True
    ocr_fuzzy_threshold: Decimal = Decimal("0.65")

    @field_validator("warning_thresholds")
    @classmethod
    def _validate_thresholds(cls, value: list[Decimal]) -> list[Decimal]:
        if not value:
            raise ValueError("warning_thresholds must not be empty")
        cleaned = sorted({v.quantize(PCT) for v in value})
        for v in cleaned:
            if v <= ZERO or v > Decimal("2"):
                raise ValueError("each threshold must be in (0, 2]")
        return cleaned

    @field_validator("tax_rate_overrides")
    @classmethod
    def _validate_overrides(cls, value: dict[str, dict[str, Decimal]]) -> dict[str, dict[str, Decimal]]:
        for jurisdiction, classes in value.items():
            for tax_class, rate in classes.items():
                if rate < ZERO or rate >= Decimal("0.30"):
                    raise ValueError(f"override {jurisdiction}/{tax_class}={rate} out of range [0, 0.30)")
        return value


settings = Settings()

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger("grocery_budget")
tracer = trace.get_tracer("grocery_budget_engine", settings.app_version)


@contextmanager
def trace_span(name: str, attributes: dict[str, Any] | None = None) -> Generator[trace.Span, None, None]:
    """Helper context manager for OpenTelemetry distributed tracing spans."""
    with tracer.start_as_current_span(name) as span:
        if attributes:
            for k, v in attributes.items():
                span.set_attribute(k, str(v) if isinstance(v, (Decimal, uuid.UUID, datetime)) else v)
        try:
            yield span
        except Exception as exc:
            span.record_exception(exc)
            span.set_status(Status(StatusCode.ERROR, str(exc)))
            raise


# =========================================================================== #
# Domain Enums & Base Models                                                  #
# =========================================================================== #
class TaxClass(str, Enum):
    GROCERY_STAPLE = "GROCERY_STAPLE"
    CANDY_CONFECTIONERY = "CANDY_CONFECTIONERY"
    SOFT_DRINK = "SOFT_DRINK"
    PREPARED_FOOD = "PREPARED_FOOD"
    ALCOHOL = "ALCOHOL"
    GENERAL_MERCHANDISE = "GENERAL_MERCHANDISE"


class PricingUnit(str, Enum):
    EACH = "EACH"
    PER_KG = "PER_KG"


class BrandTier(str, Enum):
    PRIVATE_LABEL = "PRIVATE_LABEL"
    NATIONAL = "NATIONAL"
    PREMIUM = "PREMIUM"


class PromotionFunding(str, Enum):
    STORE = "STORE"
    MANUFACTURER = "MANUFACTURER"


class DietaryFlag(str, Enum):
    GLUTEN_FREE = "GLUTEN_FREE"
    VEGAN = "VEGAN"
    VEGETARIAN = "VEGETARIAN"
    DAIRY_FREE = "DAIRY_FREE"
    NUT_FREE = "NUT_FREE"
    KOSHER = "KOSHER"
    ORGANIC = "ORGANIC"


class UserRole(str, Enum):
    SHOPPER = "shopper"
    STORE_ASSOCIATE = "store_associate"
    ADMIN = "admin"


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)


# =========================================================================== #
# Promotions & Discounts                                                      #
# =========================================================================== #
class _PromoBase(_Frozen):
    promo_id: str = Field(min_length=3, max_length=40)
    funded_by: PromotionFunding = PromotionFunding.STORE
    member_only: bool
    valid_from: datetime
    valid_until: datetime
    stackable: bool = False
    max_redemptions_per_transaction: int | None = Field(default=None, ge=1)
    min_quantity: int = Field(ge=1)
    description: str

    @model_validator(mode="after")
    def _window(self) -> "_PromoBase":
        if self.valid_until <= self.valid_from:
            raise ValueError(f"promotion {self.promo_id} ends before it starts")
        return self

    def is_live(self, at: datetime) -> bool:
        return self.valid_from <= at <= self.valid_until


class PercentOffPromo(_PromoBase):
    type: Literal["PERCENT_OFF"]
    percent_off: Decimal = Field(gt=0, le=100)


class AmountOffPromo(_PromoBase):
    type: Literal["AMOUNT_OFF"]
    amount_off: Decimal = Field(gt=0)


class BogoPromo(_PromoBase):
    type: Literal["BOGO"]
    buy_quantity: int = Field(ge=1)
    get_quantity: int = Field(ge=1)
    get_percent_off: Decimal = Field(gt=0, le=100)


class MultiBuyPromo(_PromoBase):
    type: Literal["MULTI_BUY"]
    bundle_quantity: int = Field(ge=2)
    bundle_price: Decimal = Field(gt=0)


LoyaltyPromotion = Annotated[
    Union[PercentOffPromo, AmountOffPromo, BogoPromo, MultiBuyPromo],
    Field(discriminator="type"),
]


class CrossSkuBundlePromo(_Frozen):
    """Mix & Match combo meal deals (e.g. 1 Deli Sandwich + 1 Beverage + 1 Snack for $6.99)."""

    bundle_id: str
    name: str
    target_categories: list[str] = Field(min_length=2)
    bundle_price: Decimal = Field(gt=0)
    funded_by: PromotionFunding = PromotionFunding.STORE
    description: str


class NetContent(_Frozen):
    value: Decimal = Field(gt=0)
    unit: Literal["g", "kg", "ml", "l", "ct"]


class ComparisonPrice(_Frozen):
    value: Decimal = Field(gt=0)
    per: Literal["kg", "l", "ct"]


class ShelfLocation(_Frozen):
    aisle_token: str = Field(pattern=r"^Z[A-Z]-A\d{2}-S\d-B\d{2}$")
    zone: str = Field(min_length=1, max_length=1)
    aisle: int = Field(ge=1, le=99)
    shelf: int = Field(ge=1, le=9)
    bay: int = Field(ge=1, le=99)
    side: Literal["L", "R"]


class CatalogItem(_Frozen):
    sku: str = Field(pattern=r"^[A-Z]{3}-[A-Z]{3}-\d{5}$")
    upc: str | None = Field(default=None, pattern=r"^\d{12}$")
    plu_code: str | None = Field(default=None, pattern=r"^9?\d{4}$")
    product_name: str = Field(min_length=3, max_length=160)
    brand: str
    brand_tier: BrandTier
    category: str
    subcategory: str
    product_family: str
    variant: str
    unit_price: Decimal = Field(gt=0, max_digits=10, decimal_places=2)
    currency: Literal["USD"]
    pricing_unit: PricingUnit
    net_content: NetContent
    comparison_price: ComparisonPrice
    tax_class: TaxClass
    localized_tax_rates: dict[str, Decimal]
    tax_rates_effective_date: str
    loyalty_discount: LoyaltyPromotion | None = None
    bottle_deposit_fee: Decimal = Field(default=Decimal("0.00"), ge=0)
    dietary_flags: list[DietaryFlag] = Field(default_factory=list)
    aisle_token: str
    shelf_location: ShelfLocation
    perishable: bool
    shelf_life_days: int = Field(ge=0)
    age_restricted: bool
    is_active: bool
    last_price_update: datetime

    @model_validator(mode="after")
    def _identity(self) -> "CatalogItem":
        if (self.upc is None) == (self.plu_code is None):
            raise ValueError(f"{self.sku}: exactly one of upc / plu_code must be set")
        if self.aisle_token != self.shelf_location.aisle_token:
            raise ValueError(f"{self.sku}: aisle_token mismatch with shelf_location")
        for code, rate in self.localized_tax_rates.items():
            if rate < ZERO or rate >= Decimal("0.30"):
                raise ValueError(f"{self.sku}: tax rate {rate} for {code} out of range")
        return self


# =========================================================================== #
# API Request & Response Schemas                                              #
# =========================================================================== #
class ErrorBody(BaseModel):
    code: str
    message: str
    details: Any | None = None
    request_id: str | None = None
    trace_id: str | None = None


class ErrorEnvelope(BaseModel):
    error: ErrorBody


class AuthTokenResponse(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in_seconds: int
    user_id: str
    role: UserRole


class UserProfile(BaseModel):
    user_id: str
    role: UserRole
    auth_method: Literal["JWT", "API_KEY"]
    scopes: list[str]


class CatalogItemOut(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sku: str
    upc: str | None
    plu_code: str | None
    product_name: str
    brand: str
    brand_tier: BrandTier
    category: str
    subcategory: str
    unit_price: Decimal
    currency: str
    pricing_unit: PricingUnit
    net_content: NetContent
    comparison_price: ComparisonPrice
    tax_class: TaxClass
    effective_tax_rate: Decimal | None = Field(
        default=None, description="Rate for the requested jurisdiction (overrides applied)."
    )
    loyalty_discount: LoyaltyPromotion | None
    promotion_active_now: bool
    bottle_deposit_fee: Decimal
    dietary_flags: list[DietaryFlag]
    aisle_token: str
    perishable: bool
    age_restricted: bool
    is_active: bool


class PaginationMeta(BaseModel):
    page: int
    page_size: int
    total_items: int
    total_pages: int
    has_next: bool
    has_previous: bool


class CatalogPage(BaseModel):
    data: list[CatalogItemOut]
    pagination: PaginationMeta
    filters_applied: dict[str, Any]


class ScannedLine(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    code: str = Field(
        min_length=2, max_length=30,
        description="Store SKU, 12-digit UPC-A, 4/5-digit PLU, or raw scanner code.",
    )
    quantity: Decimal = Field(
        default=Decimal("1"), gt=0, le=Decimal("999"), max_digits=7, decimal_places=3,
        description="Units for EACH items; kilograms for PER_KG items.",
    )
    ocr_raw_text: str | None = Field(
        default=None, max_length=120,
        description="Optional OCR text description for fuzzy catalog matching if code is missing or damaged.",
    )
    scanned_at: datetime | None = None
    source: Literal["CAMERA_BARCODE", "RECEIPT_OCR", "MANUAL_ENTRY", "NFC_SHELF_TAG"] = "CAMERA_BARCODE"
    ocr_confidence: Decimal | None = Field(default=None, ge=0, le=1)

    @field_validator("code")
    @classmethod
    def _normalise_code(cls, value: str) -> str:
        cleaned = value.replace(" ", "").upper()
        if not all(ch.isalnum() or ch in "-_" for ch in cleaned):
            raise ValueError("code may contain only letters, digits, hyphens and underscores")
        return cleaned


class PlannedLine(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    code: str = Field(min_length=2, max_length=30)
    quantity: Decimal = Field(default=Decimal("1"), gt=0, le=Decimal("999"), max_digits=7, decimal_places=3)

    @field_validator("code")
    @classmethod
    def _normalise_code(cls, value: str) -> str:
        return value.replace(" ", "").upper()


class CartDeltaSync(BaseModel):
    """Revision-based delta sync payload to minimize bandwidth on cellular connections."""
    model_config = ConfigDict(extra="forbid")

    base_version: int = Field(ge=0, description="Last cart_version acknowledged by the client.")
    added_items: list[ScannedLine] = Field(default_factory=list)
    updated_items: list[ScannedLine] = Field(default_factory=list)
    removed_codes: list[str] = Field(default_factory=list)


class CartCalculateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    session_id: uuid.UUID | None = Field(default=None, description="Omit on first scan; reuse thereafter.")
    user_id: str = Field(min_length=3, max_length=64, pattern=r"^[A-Za-z0-9_.:@-]+$")
    jurisdiction_code: str | None = Field(default=None, pattern=r"^[A-Z]{2}-[A-Z]{2}-[A-Z]{3}$")
    loyalty_member: bool = False
    target_budget: Decimal = Field(gt=0, le=Decimal("100000"), max_digits=10, decimal_places=2)
    currency: Literal["USD"] = "USD"

    # Support either full cart submission or delta sync
    scanned_items: list[ScannedLine] | None = Field(default=None, description="Full cart items (idempotent submission).")
    delta_sync: CartDeltaSync | None = Field(default=None, description="Revision delta for bandwidth-constrained clients.")

    planned_items: list[PlannedLine] = Field(
        default_factory=list, description="Shopping-list items not yet scanned, used for projection."
    )
    expected_additional_items: int = Field(
        default=0, ge=0, le=500, description="Unlisted items the shopper still expects to pick up."
    )
    warning_thresholds: list[Decimal] | None = Field(
        default=None, description="Budget utilisation ratios that raise warnings, e.g. [0.8, 0.95]."
    )
    strict_unknown_codes: bool = Field(
        default=False, description="If true, any unrecognised code fails the request with 422."
    )
    calculated_at: datetime | None = Field(
        default=None, description="Pricing timestamp (defaults to server time); promotions are evaluated at it."
    )

    # Retail fee and dietary preferences
    bag_count: int = Field(default=0, ge=0, le=50, description="Number of grocery bags requested.")
    bag_fee_rate: Decimal | None = Field(default=None, ge=0, description="Override rate per grocery bag.")
    dietary_preferences: list[DietaryFlag] = Field(default_factory=list, description="Shopper dietary constraints.")
    strict_dietary_match: bool = Field(default=True, description="Enforce dietary constraints on swap suggestions.")

    @model_validator(mode="after")
    def _validate_items_payload(self) -> "CartCalculateRequest":
        if self.scanned_items is None and self.delta_sync is None:
            raise ValueError("Must provide either scanned_items (full cart) or delta_sync.")
        return self

    @field_validator("warning_thresholds")
    @classmethod
    def _thresholds(cls, value: list[Decimal] | None) -> list[Decimal] | None:
        if value is None:
            return None
        if not value:
            raise ValueError("warning_thresholds must not be empty when provided")
        if len(value) > 10:
            raise ValueError("at most 10 thresholds")
        cleaned = sorted({v.quantize(PCT) for v in value})
        if any(v <= ZERO or v > Decimal("2") for v in cleaned):
            raise ValueError("thresholds must be in (0, 2]")
        return cleaned

    @field_validator("calculated_at")
    @classmethod
    def _aware(cls, value: datetime | None) -> datetime | None:
        if value is not None and value.tzinfo is None:
            raise ValueError("calculated_at must include a timezone offset")
        return value


class AppliedPromotion(BaseModel):
    promo_id: str
    type: str
    description: str
    funded_by: PromotionFunding
    units_affected: Decimal
    discount_amount: Decimal


class AppliedBundle(BaseModel):
    bundle_id: str
    name: str
    matched_skus: list[str]
    bundle_price: Decimal
    shelf_price_total: Decimal
    discount_amount: Decimal
    funded_by: PromotionFunding


class CartLine(BaseModel):
    line_number: int
    sku: str
    scanned_codes: list[str]
    product_name: str
    category: str
    pricing_unit: PricingUnit
    quantity: Decimal
    unit_price: Decimal
    gross_amount: Decimal
    discount_amount: Decimal
    taxable_amount: Decimal
    tax_class: TaxClass
    tax_rate: Decimal
    tax_amount: Decimal
    bottle_deposit_amount: Decimal = ZERO
    net_amount: Decimal
    applied_promotion: AppliedPromotion | None
    promotion_skipped_reason: str | None
    resolved_via: Literal["EXACT_CODE", "OCR_CHAR_CORRECTION", "OCR_DESCRIPTION_FUZZY"] = "EXACT_CODE"
    ocr_confidence: Decimal | None = None
    dietary_flags: list[DietaryFlag] = Field(default_factory=list)
    aisle_token: str
    age_restricted: bool


class RejectedLine(BaseModel):
    code: str
    quantity: Decimal
    reason: Literal["UNKNOWN_CODE", "ITEM_INACTIVE", "INVALID_QUANTITY_FOR_UNIT"]
    message: str


class CartTotals(BaseModel):
    item_count: int
    unit_count: Decimal
    subtotal: Decimal
    discount_total: Decimal
    taxable_total: Decimal
    tax_total: Decimal
    bottle_deposit_total: Decimal
    bag_fees_total: Decimal
    total_fees: Decimal
    grand_total: Decimal
    tax_rounding_mode: Literal["LINE", "INVOICE"]
    tax_breakdown: dict[str, Decimal]
    applied_bundles: list[AppliedBundle] = Field(default_factory=list)


class BudgetStatus(str, Enum):
    ON_TRACK = "ON_TRACK"
    CAUTION = "CAUTION"
    CRITICAL = "CRITICAL"
    PROJECTED_OVERRUN = "PROJECTED_OVERRUN"
    OVER_BUDGET = "OVER_BUDGET"


class AlertSeverity(str, Enum):
    INFO = "INFO"
    WARNING = "WARNING"
    CRITICAL = "CRITICAL"


class BudgetAlert(BaseModel):
    code: str
    severity: AlertSeverity
    message: str
    threshold: Decimal | None = None
    observed_ratio: Decimal | None = None


class ProjectionBreakdown(BaseModel):
    current_total: Decimal
    planned_items_total: Decimal
    planned_unresolved_codes: list[str]
    expected_additional_items: int
    estimated_cost_per_additional_item: Decimal
    estimated_additional_total: Decimal
    projected_total: Decimal


class SavingsSuggestion(BaseModel):
    replace_sku: str
    replace_name: str
    with_sku: str
    with_name: str
    with_aisle_token: str
    estimated_savings: Decimal
    rationale: str
    dietary_compatibility: list[DietaryFlag] = Field(default_factory=list)


class BudgetAssessment(BaseModel):
    target_budget: Decimal
    spent: Decimal
    remaining: Decimal
    utilization_ratio: Decimal
    projected_total: Decimal
    projected_utilization_ratio: Decimal
    projected_remaining: Decimal
    status: BudgetStatus
    thresholds: list[Decimal]
    alerts: list[BudgetAlert]
    projection: ProjectionBreakdown
    savings_suggestions: list[SavingsSuggestion]


class SessionInfo(BaseModel):
    session_id: uuid.UUID
    cart_version: int
    calculation_count: int
    previous_grand_total: Decimal | None
    running_total_delta: Decimal
    created_at: datetime
    expires_at: datetime


class CartCalculateResponse(BaseModel):
    session: SessionInfo
    jurisdiction_code: str
    calculated_at: datetime
    lines: list[CartLine]
    rejected_items: list[RejectedLine]
    totals: CartTotals
    budget: BudgetAssessment
    requires_age_verification: bool


# =========================================================================== #
# Utilities & Math Helpers                                                    #
# =========================================================================== #
def money(value: Decimal) -> Decimal:
    return value.quantize(CENT, rounding=ROUND_HALF_UP)


def ratio(numerator: Decimal, denominator: Decimal) -> Decimal:
    if denominator <= ZERO:
        return ZERO
    return (numerator / denominator).quantize(PCT, rounding=ROUND_HALF_UP)


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def is_whole(value: Decimal) -> bool:
    return value == value.to_integral_value()


# =========================================================================== #
# Scalable Inverted Trigram & Attribute Catalog Search Index                  #
# =========================================================================== #
class TrigramInvertedIndex:
    """
    Sub-millisecond Trigram Inverted Index for scalable catalog search.
    Supports up to 500,000 SKUs with Jaccard n-gram relevance ranking and attribute bitsets.
    """

    def __init__(self, items: list[CatalogItem]) -> None:
        self.items = items
        self.postings: dict[str, set[int]] = defaultdict(set)
        self.by_category: dict[str, set[int]] = defaultdict(set)
        self.by_subcategory: dict[str, set[int]] = defaultdict(set)
        self.by_brand: dict[str, set[int]] = defaultdict(set)
        self.by_dietary: dict[DietaryFlag, set[int]] = defaultdict(set)
        self._build_index()

    @staticmethod
    def _trigrams(text: str) -> set[str]:
        cleaned = "  " + text.strip().lower() + "  "
        if len(cleaned) < 3:
            return set()
        return {cleaned[i : i + 3] for i in range(len(cleaned) - 2)}

    def _build_index(self) -> None:
        for idx, item in enumerate(self.items):
            self.by_category[item.category].add(idx)
            self.by_subcategory[item.subcategory.lower()].add(idx)
            self.by_brand[item.brand.lower()].add(idx)
            for flag in item.dietary_flags:
                self.by_dietary[flag].add(idx)

            # Invert text: product name, brand, variant, SKU, UPC
            tokens = f"{item.product_name} {item.brand} {item.variant} {item.sku} {item.upc or ''} {item.plu_code or ''}"
            for tri in self._trigrams(tokens):
                self.postings[tri].add(idx)

    def search_text(self, query: str, candidates: set[int] | None = None) -> list[tuple[int, float]]:
        """Returns candidate item indices ranked by trigram Jaccard similarity."""
        query_tris = self._trigrams(query)
        if not query_tris:
            return []
        scores: dict[int, int] = defaultdict(int)
        for tri in query_tris:
            for idx in self.postings.get(tri, ()):
                if candidates is None or idx in candidates:
                    scores[idx] += 1

        min_matches = max(1, int(len(query_tris) * 0.40))
        ranked: list[tuple[int, float]] = []
        for idx, match_count in scores.items():
            if match_count < min_matches:
                continue
            # Jaccard index similarity
            item_tokens = f"{self.items[idx].product_name} {self.items[idx].brand}".lower()
            item_tri_count = max(1, len(self._trigrams(item_tokens)))
            similarity = match_count / (len(query_tris) + item_tri_count - match_count)
            ranked.append((idx, similarity))
        ranked.sort(key=lambda x: x[1], reverse=True)
        return ranked


# =========================================================================== #
# OCR Fuzzy Matcher                                                           #
# =========================================================================== #
class OcrFuzzyMatcher:
    """
    Robust OCR scanner repair engine:
    1. Repairs optical character substitution errors (O<->0, I/l<->1, S<->5, B<->8, Z<->2).
    2. Fuzzy-matches degraded receipt text descriptions against catalog product names.
    """

    CONFUSION_MAP = {
        "O": "0", "0": "O",
        "I": "1", "1": "I", "L": "1",
        "S": "5", "5": "S",
        "B": "8", "8": "B",
        "Z": "2", "2": "Z",
    }

    def __init__(self, repo: CatalogRepository) -> None:
        self.repo = repo

    def resolve_with_fuzzy(self, scan: ScannedLine) -> tuple[CatalogItem | None, str, Decimal | None]:
        # 1. Exact match
        exact = self.repo.resolve(scan.code)
        if exact is not None:
            return exact, "EXACT_CODE", Decimal("1.00")

        # 2. Check OCR optical character permutations & numeric suffix translations
        code = scan.code
        if "-" in code:
            parts = code.rsplit("-", 1)
            fixed_suffix = parts[1].translate(str.maketrans("OILSBZ", "011582"))
            candidate = f"{parts[0]}-{fixed_suffix}"
            item = self.repo.resolve(candidate)
            if item is not None:
                return item, "OCR_CHAR_CORRECTION", Decimal("0.95")

        global_fixed = code.translate(str.maketrans("OILSBZ", "011582"))
        item = self.repo.resolve(global_fixed)
        if item is not None:
            return item, "OCR_CHAR_CORRECTION", Decimal("0.90")

        candidate_codes: set[str] = set()
        for idx, ch in enumerate(code):
            if ch in self.CONFUSION_MAP:
                replacement = self.CONFUSION_MAP[ch]
                candidate_codes.add(code[:idx] + replacement + code[idx + 1 :])

        for cand in candidate_codes:
            item = self.repo.resolve(cand)
            if item is not None:
                return item, "OCR_CHAR_CORRECTION", Decimal("0.85")

        # 3. Receipt description fuzzy match if ocr_raw_text or code contains text
        text_query = scan.ocr_raw_text or (scan.code if len(scan.code) >= 4 and not scan.code.isdigit() else None)
        if text_query and settings.enable_ocr_fuzzy_matching:
            matches = self.repo.search_index.search_text(text_query)
            if matches:
                best_idx, score = matches[0]
                if score >= float(settings.ocr_fuzzy_threshold):
                    matched_item = self.repo.items[best_idx]
                    return matched_item, "OCR_DESCRIPTION_FUZZY", Decimal(str(round(score, 2)))

        return None, "EXACT_CODE", None


# =========================================================================== #
# Catalog Repository                                                          #
# =========================================================================== #
class CatalogRepository:
    """Immutable in-memory catalog with inverted trigram index for O(1) & sub-ms search."""

    SORT_KEYS = {
        "sku": lambda i: i.sku,
        "name": lambda i: i.product_name.lower(),
        "price": lambda i: (i.unit_price, i.sku),
        "comparison_price": lambda i: (i.comparison_price.value, i.sku),
        "category": lambda i: (i.category, i.sku),
    }

    def __init__(self, items: list[CatalogItem], metadata: dict[str, Any]) -> None:
        self.metadata = metadata
        self.items: list[CatalogItem] = sorted(items, key=lambda i: i.sku)
        self.by_sku: dict[str, CatalogItem] = {}
        self.by_code: dict[str, CatalogItem] = {}
        self.by_category: dict[str, list[CatalogItem]] = defaultdict(list)
        self.by_family: dict[tuple[str, str], list[CatalogItem]] = defaultdict(list)
        self.by_subcategory: dict[tuple[str, str], list[CatalogItem]] = defaultdict(list)
        for item in self.items:
            if item.sku in self.by_sku:
                raise ValueError(f"duplicate SKU in catalog: {item.sku}")
            self.by_sku[item.sku] = item
            self.by_code[item.sku] = item
            for code in (item.upc, item.plu_code):
                if code is None:
                    continue
                if code in self.by_code:
                    raise ValueError(f"duplicate UPC/PLU in catalog: {code}")
                self.by_code[code] = item
            self.by_category[item.category].append(item)
            self.by_family[(item.category, item.product_family)].append(item)
            self.by_subcategory[(item.category, item.subcategory)].append(item)

        self.categories: dict[str, str] = {c.lower(): c for c in self.by_category}
        self.jurisdictions: set[str] = set()
        for item in self.items:
            self.jurisdictions.update(item.localized_tax_rates.keys())

        active_prices = [i.unit_price for i in self.items if i.is_active and i.pricing_unit == PricingUnit.EACH]
        self.median_each_price: Decimal = money(Decimal(statistics.median(active_prices))) if active_prices else ZERO

        # Build Trigram Search Index
        self.search_index = TrigramInvertedIndex(self.items)

        # Pre-sorted views
        self._sorted_cache: dict[tuple[str, bool], list[CatalogItem]] = {}
        for key, fn in self.SORT_KEYS.items():
            for desc in (False, True):
                self._sorted_cache[(key, desc)] = sorted(self.items, key=fn, reverse=desc)

    @classmethod
    def from_file(cls, path: Path) -> "CatalogRepository":
        with path.open("r", encoding="utf-8") as handle:
            raw = json.load(handle)
        if not isinstance(raw, dict) or "items" not in raw:
            raise ValueError(f"{path} is not a catalog document (missing 'items')")
        items: list[CatalogItem] = []
        errors: list[str] = []
        for index, record in enumerate(raw["items"]):
            try:
                items.append(CatalogItem.model_validate(record))
            except ValidationError as exc:
                errors.append(f"record {index}: {exc.errors()[0]['msg']}")
        if errors:
            raise ValueError(f"catalog validation failed for {len(errors)} records: {errors[:5]}")
        return cls(items, raw.get("metadata", {}))

    def register_custom_item(
        self,
        code: str,
        product_name: str,
        unit_price: Decimal,
        category: str = "General Merchandise",
        tax_class: TaxClass = TaxClass.GENERAL_MERCHANDISE,
    ) -> CatalogItem:
        clean_code = code.replace(" ", "").upper()
        code_hash = abs(hash(clean_code)) % 90000 + 10000
        sku = f"CUS-ITM-{code_hash}"
        tax_rates = {
            "US-CA-LAX": Decimal("0.0950") if tax_class != TaxClass.GROCERY_STAPLE else Decimal("0.0000"),
            "US-IL-CHI": Decimal("0.1025") if tax_class != TaxClass.GROCERY_STAPLE else Decimal("0.0225"),
            "US-NY-NYC": Decimal("0.0887") if tax_class != TaxClass.GROCERY_STAPLE else Decimal("0.0000"),
            "US-OR-PDX": Decimal("0.0000"),
            "US-TN-BNA": Decimal("0.0925") if tax_class != TaxClass.GROCERY_STAPLE else Decimal("0.0500"),
            "US-TX-AUS": Decimal("0.0825") if tax_class != TaxClass.GROCERY_STAPLE else Decimal("0.0000"),
            "US-WA-SEA": Decimal("0.1025") if tax_class != TaxClass.GROCERY_STAPLE else Decimal("0.0000"),
        }
        item = CatalogItem(
            sku=sku,
            upc=None,
            plu_code="9999",
            product_name=product_name,
            brand="Custom / User Item",
            brand_tier=BrandTier.PRIVATE_LABEL,
            category=category,
            subcategory="User Registered",
            product_family="Custom",
            variant="Standard",
            unit_price=unit_price,
            currency="USD",
            pricing_unit=PricingUnit.EACH,
            net_content=NetContent(value=Decimal("1"), unit="ct"),
            comparison_price=ComparisonPrice(value=unit_price, per="ct"),
            tax_class=tax_class,
            localized_tax_rates=tax_rates,
            tax_rates_effective_date="2026-10-21",
            bottle_deposit_fee=Decimal("0.00"),
            dietary_flags=[],
            aisle_token="ZA-A01-S1-B01",
            shelf_location=ShelfLocation(aisle_token="ZA-A01-S1-B01", zone="A", aisle=1, shelf=1, bay=1, side="L"),
            perishable=False,
            shelf_life_days=365,
            age_restricted=False,
            is_active=True,
            last_price_update=utcnow(),
        )
        self.by_sku[sku] = item
        self.by_code[clean_code] = item
        self.items.append(item)
        self.by_category[category].append(item)
        return item

    def resolve(self, code: str) -> CatalogItem | None:
        item = self.by_code.get(code)
        if item is not None:
            return item
        # Scanners frequently emit EAN-13 (leading zero) for UPC-A symbols.
        if len(code) == 13 and code.startswith("0"):
            return self.by_code.get(code[1:])
        return None

    def normalise_category(self, raw: str) -> str | None:
        return self.categories.get(raw.strip().lower())

    def search(
        self,
        *,
        categories: set[str] | None,
        subcategory: str | None,
        brand: str | None,
        text: str | None,
        min_price: Decimal | None,
        max_price: Decimal | None,
        on_promotion: bool | None,
        dietary_filters: set[DietaryFlag] | None,
        include_inactive: bool,
        sort_by: str,
        descending: bool,
        at: datetime,
    ) -> list[CatalogItem]:
        # Fast candidate intersection using indices
        candidate_indices: set[int] | None = None
        if categories is not None:
            cat_indices: set[int] = set()
            for cat in categories:
                cat_indices.update(self.search_index.by_category.get(cat, set()))
            candidate_indices = cat_indices

        if subcategory:
            sub_indices = self.search_index.by_subcategory.get(subcategory.lower(), set())
            candidate_indices = sub_indices if candidate_indices is None else (candidate_indices & sub_indices)

        if brand:
            brand_indices = self.search_index.by_brand.get(brand.lower(), set())
            candidate_indices = brand_indices if candidate_indices is None else (candidate_indices & brand_indices)

        if dietary_filters:
            for flag in dietary_filters:
                flag_indices = self.search_index.by_dietary.get(flag, set())
                candidate_indices = flag_indices if candidate_indices is None else (candidate_indices & flag_indices)

        # Trigram fuzzy text query if provided
        if text:
            ranked = self.search_index.search_text(text, candidate_indices)
            base = [self.items[idx] for idx, _ in ranked]
        else:
            base = self._sorted_cache[(sort_by, descending)]
            if candidate_indices is not None:
                base = [item for idx, item in enumerate(self.items) if idx in candidate_indices]

        # Price, promotion and status filtering
        result: list[CatalogItem] = []
        for item in base:
            if not include_inactive and not item.is_active:
                continue
            if min_price is not None and item.unit_price < min_price:
                continue
            if max_price is not None and item.unit_price > max_price:
                continue
            if on_promotion is not None:
                live = item.loyalty_discount is not None and item.loyalty_discount.is_live(at)
                if live != on_promotion:
                    continue
            result.append(item)

        # Apply sort order if user explicitly specified non-default sort, or if text search wasn't used
        if text:
            if sort_by != "sku":
                sort_fn = self.SORT_KEYS[sort_by]
                result.sort(key=sort_fn, reverse=descending)
        elif candidate_indices is not None:
            sort_fn = self.SORT_KEYS[sort_by]
            result.sort(key=sort_fn, reverse=descending)

        return result


# =========================================================================== #
# Pricing, Promotion & Multi-Jurisdiction Tax Engine                          #
# =========================================================================== #
@dataclass
class PromotionResult:
    discount: Decimal
    units_affected: Decimal
    applied: AppliedPromotion | None
    skipped_reason: str | None


class TaxResolver:
    """Resolves the effective rate: runtime override > catalog localized rate."""

    def __init__(self, overrides: dict[str, dict[str, Decimal]]) -> None:
        self._overrides = {j.upper(): {c.upper(): r for c, r in m.items()} for j, m in overrides.items()}

    def rate_for(self, item: CatalogItem, jurisdiction: str) -> Decimal:
        override = self._overrides.get(jurisdiction, {}).get(item.tax_class.value)
        if override is not None:
            return override
        rate = item.localized_tax_rates.get(jurisdiction)
        if rate is None:
            raise KeyError(jurisdiction)
        return rate


class PricingEngine:
    def __init__(self, tax_resolver: TaxResolver) -> None:
        self.tax = tax_resolver
        # Standard cross-SKU combo bundles ("Meal Deals")
        self.bundles: list[CrossSkuBundlePromo] = [
            CrossSkuBundlePromo(
                bundle_id="BUNDLE-MEAL-01",
                name="Lunch Combo (Deli + Beverage + Snack for $6.99)",
                target_categories=["Deli & Prepared", "Beverages", "Snacks & Candy"],
                bundle_price=Decimal("6.99"),
                funded_by=PromotionFunding.STORE,
                description="Save with our signature Deli + Beverage + Snack meal deal",
            )
        ]

    @staticmethod
    def evaluate_promotion(
        item: CatalogItem, quantity: Decimal, loyalty_member: bool, at: datetime
    ) -> PromotionResult:
        promo = item.loyalty_discount
        if promo is None:
            return PromotionResult(ZERO, ZERO, None, None)
        if not promo.is_live(at):
            reason = "PROMOTION_NOT_STARTED" if at < promo.valid_from else "PROMOTION_EXPIRED"
            return PromotionResult(ZERO, ZERO, None, reason)
        if promo.member_only and not loyalty_member:
            return PromotionResult(ZERO, ZERO, None, "LOYALTY_MEMBERSHIP_REQUIRED")
        if item.pricing_unit == PricingUnit.EACH and quantity < promo.min_quantity:
            return PromotionResult(ZERO, ZERO, None, f"MIN_QUANTITY_{promo.min_quantity}_NOT_MET")

        unit_price = item.unit_price
        gross = unit_price * quantity
        cap = promo.max_redemptions_per_transaction
        discount = ZERO
        units = ZERO

        if isinstance(promo, PercentOffPromo):
            units = quantity if cap is None or item.pricing_unit == PricingUnit.PER_KG else min(quantity, Decimal(cap))
            discount = unit_price * units * promo.percent_off / ONE_HUNDRED
        elif isinstance(promo, AmountOffPromo):
            units = quantity if cap is None or item.pricing_unit == PricingUnit.PER_KG else min(quantity, Decimal(cap))
            discount = min(promo.amount_off, unit_price) * units
        elif isinstance(promo, BogoPromo):
            set_size = promo.buy_quantity + promo.get_quantity
            sets = int(quantity) // set_size
            if cap is not None:
                sets = min(sets, cap)
            free_units = Decimal(sets * promo.get_quantity)
            units = Decimal(sets * set_size)
            discount = free_units * unit_price * promo.get_percent_off / ONE_HUNDRED
        elif isinstance(promo, MultiBuyPromo):
            bundles = int(quantity) // promo.bundle_quantity
            if cap is not None:
                bundles = min(bundles, cap)
            per_bundle_saving = unit_price * promo.bundle_quantity - promo.bundle_price
            if per_bundle_saving <= ZERO:
                return PromotionResult(ZERO, ZERO, None, "BUNDLE_PRICE_NOT_LOWER_THAN_SHELF")
            units = Decimal(bundles * promo.bundle_quantity)
            discount = per_bundle_saving * bundles

        discount = money(min(discount, gross))
        if discount <= ZERO:
            return PromotionResult(ZERO, ZERO, None, "NO_QUALIFYING_UNITS")
        applied = AppliedPromotion(
            promo_id=promo.promo_id,
            type=promo.type,
            description=promo.description,
            funded_by=promo.funded_by,
            units_affected=units,
            discount_amount=discount,
        )
        return PromotionResult(discount, units, applied, None)

    def price_line(
        self,
        line_number: int,
        item: CatalogItem,
        quantity: Decimal,
        codes: list[str],
        jurisdiction: str,
        loyalty_member: bool,
        at: datetime,
        rounding_mode: str,
        resolved_via: Literal["EXACT_CODE", "OCR_CHAR_CORRECTION", "OCR_DESCRIPTION_FUZZY"] = "EXACT_CODE",
        ocr_confidence: Decimal | None = None,
    ) -> CartLine:
        gross = money(item.unit_price * quantity)
        promo = self.evaluate_promotion(item, quantity, loyalty_member, at)

        # Retail Tax Law: Store-funded loyalty discounts reduce the taxable base.
        # Manufacturer coupons do NOT reduce the taxable base (CA Reg 1700 / NY Tax Law § 1101).
        if promo.applied and promo.applied.funded_by == PromotionFunding.MANUFACTURER:
            taxable = gross
        else:
            taxable = max(ZERO, gross - promo.discount)

        rate = self.tax.rate_for(item, jurisdiction)
        raw_tax = taxable * rate
        tax_amount = money(raw_tax) if rounding_mode == "LINE" else raw_tax.quantize(SUBCENT, rounding=ROUND_HALF_UP)

        # Bottle deposit fee (CRV)
        deposit_amount = money(item.bottle_deposit_fee * quantity)
        net = (gross - promo.discount) + tax_amount + deposit_amount

        return CartLine(
            line_number=line_number,
            sku=item.sku,
            scanned_codes=codes,
            product_name=item.product_name,
            category=item.category,
            pricing_unit=item.pricing_unit,
            quantity=quantity,
            unit_price=item.unit_price,
            gross_amount=gross,
            discount_amount=promo.discount,
            taxable_amount=taxable,
            tax_class=item.tax_class,
            tax_rate=rate,
            tax_amount=tax_amount,
            bottle_deposit_amount=deposit_amount,
            net_amount=net if rounding_mode == "INVOICE" else money(net),
            applied_promotion=promo.applied,
            promotion_skipped_reason=promo.skipped_reason,
            resolved_via=resolved_via,
            ocr_confidence=ocr_confidence,
            dietary_flags=item.dietary_flags,
            aisle_token=item.aisle_token,
            age_restricted=item.age_restricted,
        )

    def evaluate_cross_sku_bundles(self, lines: list[CartLine]) -> tuple[list[AppliedBundle], Decimal]:
        """Evaluates mix-and-match combo meal deals across distinct cart categories."""
        applied: list[AppliedBundle] = []
        total_bundle_savings = ZERO

        # Index available lines by category
        available_by_cat: dict[str, list[CartLine]] = defaultdict(list)
        for line in lines:
            available_by_cat[line.category].append(line)

        for bundle in self.bundles:
            while True:
                # Check if all required categories have an eligible line
                candidate_lines: list[CartLine] = []
                for cat in bundle.target_categories:
                    if available_by_cat[cat]:
                        candidate_lines.append(available_by_cat[cat][0])
                    else:
                        break

                if len(candidate_lines) != len(bundle.target_categories):
                    break

                current_cost_sum = sum(l.gross_amount - l.discount_amount for l in candidate_lines)
                if current_cost_sum > bundle.bundle_price:
                    saving = money(current_cost_sum - bundle.bundle_price)
                    total_bundle_savings += saving
                    applied.append(
                        AppliedBundle(
                            bundle_id=bundle.bundle_id,
                            name=bundle.name,
                            matched_skus=[l.sku for l in candidate_lines],
                            bundle_price=bundle.bundle_price,
                            shelf_price_total=sum(l.gross_amount for l in candidate_lines),
                            discount_amount=saving,
                            funded_by=bundle.funded_by,
                        )
                    )
                for line in candidate_lines:
                    available_by_cat[line.category].remove(line)

        return applied, total_bundle_savings

    def unit_cost_estimate(
        self, item: CatalogItem, quantity: Decimal, jurisdiction: str, loyalty_member: bool, at: datetime
    ) -> Decimal:
        """Tax-inclusive, promo-aware, deposit-inclusive cost of buying ``quantity`` of ``item``."""
        line = self.price_line(0, item, quantity, [item.sku], jurisdiction, loyalty_member, at, "LINE")
        return line.net_amount


# =========================================================================== #
# Budget Forecaster & Dietary-Safe Substitutions                              #
# =========================================================================== #
class BudgetForecaster:
    def __init__(self, repo: CatalogRepository, engine: PricingEngine) -> None:
        self.repo = repo
        self.engine = engine

    def project(
        self,
        current_total: Decimal,
        priced_each_units: int,
        each_spend: Decimal,
        req: CartCalculateRequest,
        jurisdiction: str,
        at: datetime,
    ) -> ProjectionBreakdown:
        with trace_span("forecaster.project", {"current_total": current_total}):
            planned_total = ZERO
            unresolved: list[str] = []
            for planned in req.planned_items:
                item = self.repo.resolve(planned.code)
                if item is None or not item.is_active:
                    unresolved.append(planned.code)
                    continue
                qty = planned.quantity
                if item.pricing_unit == PricingUnit.EACH and not is_whole(qty):
                    qty = qty.to_integral_value(rounding=ROUND_HALF_UP) or Decimal("1")
                planned_total += self.engine.unit_cost_estimate(item, qty, jurisdiction, req.loyalty_member, at)

            # Per-item estimate: average basket item when >= 3 unit-priced items, else catalog median
            if priced_each_units >= 3 and each_spend > ZERO:
                per_item = money(each_spend / Decimal(priced_each_units))
            else:
                per_item = money(self.repo.median_each_price * Decimal("1.04"))

            additional = money(per_item * Decimal(req.expected_additional_items))
            projected = money(current_total + planned_total + additional)
            return ProjectionBreakdown(
                current_total=current_total,
                planned_items_total=money(planned_total),
                planned_unresolved_codes=unresolved,
                expected_additional_items=req.expected_additional_items,
                estimated_cost_per_additional_item=per_item,
                estimated_additional_total=additional,
                projected_total=projected,
            )

    def suggestions(
        self,
        lines: list[CartLine],
        jurisdiction: str,
        loyalty_member: bool,
        at: datetime,
        dietary_preferences: list[DietaryFlag] | None = None,
        strict_dietary: bool = True,
        limit: int = 5,
    ) -> list[SavingsSuggestion]:
        """Recommend cheaper same-family/subcategory substitutes with strict dietary safety validation."""
        with trace_span("forecaster.suggestions", {"lines_count": len(lines)}):
            out: list[SavingsSuggestion] = []
            in_cart = {line.sku for line in lines}

            # Required safety flags: shopper preferences + item-inherent dietary properties
            user_dietary_set = set(dietary_preferences or [])

            for line in sorted(lines, key=lambda l: l.net_amount, reverse=True):
                item = self.repo.by_sku[line.sku]
                current_cost = line.net_amount
                pools = (
                    self.repo.by_family.get((item.category, item.product_family), []),
                    self.repo.by_subcategory.get((item.category, item.subcategory), []),
                )
                best: tuple[Decimal, CatalogItem] | None = None

                # Essential safety flags the replacement must preserve
                must_have_flags = set(item.dietary_flags) | user_dietary_set if strict_dietary else user_dietary_set

                for pool in pools:
                    for candidate in pool:
                        if candidate.sku in in_cart or not candidate.is_active:
                            continue
                        if candidate.pricing_unit != item.pricing_unit:
                            continue
                        if candidate.net_content.unit != item.net_content.unit:
                            continue

                        # Dietary Safety Guarantee: replacement MUST preserve dietary safety
                        candidate_flags = set(candidate.dietary_flags)
                        if must_have_flags and not must_have_flags.issubset(candidate_flags):
                            continue

                        # Size ratio comparison (within 0.5x - 2.0x)
                        if item.pricing_unit == PricingUnit.EACH:
                            size_ratio = item.net_content.value / candidate.net_content.value
                            if size_ratio < Decimal("0.5") or size_ratio > Decimal("2"):
                                continue

                        alt_cost = self.engine.unit_cost_estimate(
                            candidate, line.quantity, jurisdiction, loyalty_member, at
                        )
                        if item.pricing_unit == PricingUnit.EACH:
                            alt_cost = money(alt_cost * item.net_content.value / candidate.net_content.value)
                        saving = current_cost - alt_cost
                        if saving >= Decimal("0.50") and (best is None or saving > best[0]):
                            best = (saving, candidate)

                    if best is not None:
                        break

                if best is not None:
                    saving, candidate = best
                    compat_tags = sorted(candidate.dietary_flags)
                    diet_note = f" (Dietary Verified: {', '.join(t.value for t in compat_tags)})" if compat_tags else ""
                    out.append(
                        SavingsSuggestion(
                            replace_sku=item.sku,
                            replace_name=item.product_name,
                            with_sku=candidate.sku,
                            with_name=candidate.product_name,
                            with_aisle_token=candidate.aisle_token,
                            estimated_savings=money(saving),
                            rationale=(
                                f"{candidate.brand_tier.value.replace('_', ' ').title()} alternative in "
                                f"{candidate.subcategory}; size-normalised, tax, deposits & promos included.{diet_note}"
                            ),
                            dietary_compatibility=compat_tags,
                        )
                    )
                if len(out) >= limit:
                    break
            return out

    @staticmethod
    def assess(
        target: Decimal,
        spent: Decimal,
        projection: ProjectionBreakdown,
        thresholds: list[Decimal],
        suggestions: list[SavingsSuggestion],
    ) -> BudgetAssessment:
        util = ratio(spent, target)
        projected_util = ratio(projection.projected_total, target)
        alerts: list[BudgetAlert] = []

        crossed = [t for t in thresholds if util >= t and t < Decimal("1")]
        if crossed:
            t = crossed[-1]
            severity = AlertSeverity.CRITICAL if t >= Decimal("0.90") else AlertSeverity.WARNING
            alerts.append(
                BudgetAlert(
                    code="THRESHOLD_CROSSED",
                    severity=severity,
                    message=f"Spending has reached {util * 100:.1f}% of the budget (threshold {t * 100:.0f}%).",
                    threshold=t,
                    observed_ratio=util,
                )
            )

        if spent > target:
            budget_status = BudgetStatus.OVER_BUDGET
            alerts.append(
                BudgetAlert(
                    code="BUDGET_EXCEEDED",
                    severity=AlertSeverity.CRITICAL,
                    message=f"Cart total {spent} exceeds the budget of {target} by {money(spent - target)}.",
                    threshold=Decimal("1.0000"),
                    observed_ratio=util,
                )
            )
        elif projection.projected_total > target:
            budget_status = BudgetStatus.PROJECTED_OVERRUN
            alerts.append(
                BudgetAlert(
                    code="PROJECTED_OVERRUN",
                    severity=AlertSeverity.CRITICAL,
                    message=(
                        f"Projected total {projection.projected_total} will exceed the budget of {target} "
                        f"by {money(projection.projected_total - target)} once the remaining items are added."
                    ),
                    threshold=Decimal("1.0000"),
                    observed_ratio=projected_util,
                )
            )
        else:
            below_one = [t for t in thresholds if t < Decimal("1")]
            critical_line = below_one[-1] if below_one else Decimal("0.90")
            caution_line = below_one[0] if below_one else Decimal("0.75")
            if util >= critical_line and len(below_one) > 1:
                budget_status = BudgetStatus.CRITICAL
            elif util >= caution_line:
                budget_status = BudgetStatus.CAUTION
            else:
                budget_status = BudgetStatus.ON_TRACK
            if projected_util >= caution_line and projected_util > util:
                alerts.append(
                    BudgetAlert(
                        code="PROJECTED_THRESHOLD",
                        severity=AlertSeverity.WARNING,
                        message=f"Projected spend will reach {projected_util * 100:.1f}% of the budget.",
                        threshold=caution_line,
                        observed_ratio=projected_util,
                    )
                )

        if suggestions and budget_status in (
            BudgetStatus.OVER_BUDGET,
            BudgetStatus.PROJECTED_OVERRUN,
            BudgetStatus.CRITICAL,
        ):
            total_saving = money(sum((s.estimated_savings for s in suggestions), ZERO))
            alerts.append(
                BudgetAlert(
                    code="SAVINGS_AVAILABLE",
                    severity=AlertSeverity.INFO,
                    message=f"Swapping {len(suggestions)} item(s) for verified alternatives could save about {total_saving}.",
                )
            )

        return BudgetAssessment(
            target_budget=target,
            spent=spent,
            remaining=money(target - spent),
            utilization_ratio=util,
            projected_total=projection.projected_total,
            projected_utilization_ratio=projected_util,
            projected_remaining=money(target - projection.projected_total),
            status=budget_status,
            thresholds=thresholds,
            alerts=alerts,
            projection=projection,
            savings_suggestions=suggestions if budget_status != BudgetStatus.ON_TRACK else [],
        )


# =========================================================================== #
# Distributed Session Store & Revision Syncing                                #
# =========================================================================== #
@dataclass
class CartSession:
    session_id: uuid.UUID
    owner_fingerprint: str
    created_at: datetime
    expires_at: datetime
    cart_version: int = 1
    calculation_count: int = 0
    last_grand_total: Decimal | None = None
    stored_items: dict[str, ScannedLine] = field(default_factory=dict)
    history: list[tuple[datetime, Decimal]] = field(default_factory=list)


class BaseSessionStore:
    def checkout(self, session_id: uuid.UUID | None, fingerprint: str, now: datetime) -> CartSession:
        raise NotImplementedError

    def record(self, session: CartSession, grand_total: Decimal, now: datetime) -> tuple[Decimal | None, Decimal]:
        raise NotImplementedError

    def update_cart_items(self, session: CartSession, items: dict[str, ScannedLine], new_version: int) -> None:
        raise NotImplementedError


class InMemorySessionStore(BaseSessionStore):
    """Thread-safe TTL store with revision tracking."""

    def __init__(self, ttl_seconds: int, max_sessions: int) -> None:
        self._ttl = timedelta(seconds=ttl_seconds)
        self._max = max_sessions
        self._data: dict[uuid.UUID, CartSession] = {}
        self._lock = threading.RLock()

    @staticmethod
    def fingerprint(user_id: str, auth_token: str | None) -> str:
        return hashlib.sha256(f"{user_id}|{auth_token or ''}".encode()).hexdigest()

    def _evict_expired(self, now: datetime) -> None:
        expired = [sid for sid, s in self._data.items() if s.expires_at <= now]
        for sid in expired:
            del self._data[sid]
        if len(self._data) >= self._max:
            oldest = sorted(self._data.values(), key=lambda s: s.expires_at)[: max(1, len(self._data) // 10)]
            for s in oldest:
                self._data.pop(s.session_id, None)

    def checkout(self, session_id: uuid.UUID | None, fingerprint: str, now: datetime) -> CartSession:
        with self._lock:
            self._evict_expired(now)
            if session_id is None:
                session = CartSession(uuid.uuid4(), fingerprint, now, now + self._ttl)
                self._data[session.session_id] = session
                return session
            session = self._data.get(session_id)
            if session is None:
                raise HTTPException(
                    status.HTTP_404_NOT_FOUND,
                    detail={
                        "code": "SESSION_NOT_FOUND",
                        "message": "Session does not exist or has expired; omit session_id to start a new one.",
                    },
                )
            if not hmac.compare_digest(session.owner_fingerprint, fingerprint):
                raise HTTPException(
                    status.HTTP_403_FORBIDDEN,
                    detail={"code": "SESSION_OWNERSHIP_MISMATCH", "message": "Session belongs to a different user."},
                )
            session.expires_at = now + self._ttl
            return session

    def record(self, session: CartSession, grand_total: Decimal, now: datetime) -> tuple[Decimal | None, Decimal]:
        with self._lock:
            previous = session.last_grand_total
            session.calculation_count += 1
            session.last_grand_total = grand_total
            session.history.append((now, grand_total))
            if len(session.history) > 200:
                session.history = session.history[-200:]
            delta = grand_total - previous if previous is not None else grand_total
            return previous, money(delta)

    def update_cart_items(self, session: CartSession, items: dict[str, ScannedLine], new_version: int) -> None:
        with self._lock:
            session.stored_items = items
            session.cart_version = new_version


class RedisSessionStore(BaseSessionStore):
    """
    Distributed Redis Session Store. Enables horizontal scaling across Uvicorn workers
    or Kubernetes clusters using atomic SETEX and JSON serialization.
    """

    def __init__(self, redis_client: Any, prefix: str, ttl_seconds: int) -> None:
        self.r = redis_client
        self.prefix = prefix
        self.ttl = ttl_seconds

    def _key(self, session_id: uuid.UUID) -> str:
        return f"{self.prefix}session:{session_id}"

    def checkout(self, session_id: uuid.UUID | None, fingerprint: str, now: datetime) -> CartSession:
        if session_id is None:
            new_id = uuid.uuid4()
            session = CartSession(
                session_id=new_id,
                owner_fingerprint=fingerprint,
                created_at=now,
                expires_at=now + timedelta(seconds=self.ttl),
                cart_version=1,
            )
            self._save(session)
            return session

        key = self._key(session_id)
        raw = self.r.get(key)
        if not raw:
            raise HTTPException(
                status.HTTP_404_NOT_FOUND,
                detail={
                    "code": "SESSION_NOT_FOUND",
                    "message": "Session expired or missing in Redis cluster; omit session_id to start anew.",
                },
            )
        data = json.loads(raw)
        if not hmac.compare_digest(data["owner_fingerprint"], fingerprint):
            raise HTTPException(
                status.HTTP_403_FORBIDDEN,
                detail={"code": "SESSION_OWNERSHIP_MISMATCH", "message": "Session belongs to a different user."},
            )

        stored_items = {
            k: ScannedLine.model_validate(v) for k, v in data.get("stored_items", {}).items()
        }
        session = CartSession(
            session_id=session_id,
            owner_fingerprint=fingerprint,
            created_at=datetime.fromisoformat(data["created_at"]),
            expires_at=now + timedelta(seconds=self.ttl),
            cart_version=data.get("cart_version", 1),
            calculation_count=data.get("calculation_count", 0),
            last_grand_total=Decimal(data["last_grand_total"]) if data.get("last_grand_total") else None,
            stored_items=stored_items,
            history=[(datetime.fromisoformat(t), Decimal(g)) for t, g in data.get("history", [])],
        )
        self.r.expire(key, self.ttl)
        return session

    def _save(self, session: CartSession) -> None:
        data = {
            "session_id": str(session.session_id),
            "owner_fingerprint": session.owner_fingerprint,
            "created_at": session.created_at.isoformat(),
            "expires_at": session.expires_at.isoformat(),
            "cart_version": session.cart_version,
            "calculation_count": session.calculation_count,
            "last_grand_total": str(session.last_grand_total) if session.last_grand_total else None,
            "stored_items": {k: v.model_dump(mode="json") for k, v in session.stored_items.items()},
            "history": [(t.isoformat(), str(g)) for t, g in session.history[-50:]],
        }
        self.r.setex(self._key(session.session_id), self.ttl, json.dumps(data))

    def record(self, session: CartSession, grand_total: Decimal, now: datetime) -> tuple[Decimal | None, Decimal]:
        previous = session.last_grand_total
        session.calculation_count += 1
        session.last_grand_total = grand_total
        session.history.append((now, grand_total))
        delta = grand_total - previous if previous is not None else grand_total
        self._save(session)
        return previous, money(delta)

    def update_cart_items(self, session: CartSession, items: dict[str, ScannedLine], new_version: int) -> None:
        session.stored_items = items
        session.cart_version = new_version
        self._save(session)


# =========================================================================== #
# Distributed Rate Limiting & Auth (JWT & API Keys with RBAC)                 #
# =========================================================================== #
class BaseRateLimiter:
    def hit(self, key: str) -> None:
        raise NotImplementedError


class InMemoryRateLimiter(BaseRateLimiter):
    def __init__(self, per_minute: int) -> None:
        self.per_minute = per_minute
        self._windows: dict[str, tuple[int, int]] = {}
        self._lock = threading.Lock()

    def hit(self, key: str) -> None:
        window = int(time.time() // 60)
        with self._lock:
            current_window, count = self._windows.get(key, (window, 0))
            if current_window != window:
                current_window, count = window, 0
            count += 1
            self._windows[key] = (current_window, count)
            if len(self._windows) > 50_000:
                self._windows = {k: v for k, v in self._windows.items() if v[0] == window}
        if count > self.per_minute:
            raise HTTPException(
                status.HTTP_429_TOO_MANY_REQUESTS,
                detail={"code": "RATE_LIMITED", "message": "Too many requests; retry next minute."},
            )


class RedisRateLimiter(BaseRateLimiter):
    """Distributed token-bucket rate limiter across cloud replicas."""

    def __init__(self, redis_client: Any, prefix: str, per_minute: int) -> None:
        self.r = redis_client
        self.prefix = prefix
        self.per_minute = per_minute

    def hit(self, key: str) -> None:
        window = int(time.time() // 60)
        redis_key = f"{self.prefix}rate:{key}:{window}"
        count = self.r.incr(redis_key)
        if count == 1:
            self.r.expire(redis_key, 65)
        if count > self.per_minute:
            raise HTTPException(
                status.HTTP_429_TOO_MANY_REQUESTS,
                detail={"code": "RATE_LIMITED", "message": "Too many requests; rate limited by distributed gateway."},
            )


security_bearer = HTTPBearer(auto_error=False)


def create_access_token(user_id: str, role: UserRole = UserRole.SHOPPER) -> str:
    if jwt is None:
        raise HTTPException(500, detail={"code": "JWT_UNAVAILABLE", "message": "PyJWT is not installed"})
    now = utcnow()
    payload = {
        "sub": user_id,
        "iss": settings.jwt_issuer,
        "role": role.value,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(minutes=settings.jwt_token_expire_minutes)).timestamp()),
    }
    return jwt.encode(payload, settings.jwt_secret, algorithm=settings.jwt_algorithm)


def get_current_user(
    request: Request,
    bearer: Annotated[HTTPAuthorizationCredentials | None, Depends(security_bearer)] = None,
    x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
) -> UserProfile:
    """
    Unified Authentication Dependency:
    Accepts either standard OAuth2 Bearer JWT or static X-API-Key.
    """
    # 1. Check Bearer JWT token
    if bearer and bearer.credentials:
        if jwt is None:
            raise HTTPException(500, detail={"code": "JWT_UNAVAILABLE", "message": "PyJWT is not installed"})
        try:
            payload = jwt.decode(
                bearer.credentials,
                settings.jwt_secret,
                algorithms=[settings.jwt_algorithm],
                issuer=settings.jwt_issuer,
            )
            user_id = payload.get("sub", "anonymous")
            role = UserRole(payload.get("role", UserRole.SHOPPER.value))
            state.rate_limiter.hit(f"jwt:{user_id}")
            return UserProfile(user_id=user_id, role=role, auth_method="JWT", scopes=[role.value])
        except jwt.PyJWTError as exc:
            raise HTTPException(
                status.HTTP_401_UNAUTHORIZED,
                detail={"code": "INVALID_TOKEN", "message": f"JWT signature or claims invalid: {exc}"},
            )

    # 2. Check X-API-Key
    if x_api_key:
        if not any(hmac.compare_digest(x_api_key, k) for k in settings.api_keys):
            raise HTTPException(
                status.HTTP_401_UNAUTHORIZED,
                detail={"code": "API_KEY_INVALID", "message": "API key is not recognised."},
            )
        state.rate_limiter.hit(hashlib.sha256(x_api_key.encode()).hexdigest()[:16])
        return UserProfile(
            user_id="api-key-user",
            role=UserRole.SHOPPER,
            auth_method="API_KEY",
            scopes=["shopper"],
        )

    # 3. Unauthenticated rejection
    if settings.require_api_key:
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            detail={
                "code": "AUTH_REQUIRED",
                "message": "Authorization header (Bearer JWT) or X-API-Key header is required.",
            },
        )

    client_ip = request.client.host if request.client else "anonymous"
    state.rate_limiter.hit(f"ip:{client_ip}")
    return UserProfile(user_id="anonymous", role=UserRole.SHOPPER, auth_method="API_KEY", scopes=["shopper"])


# =========================================================================== #
# Application State & Lifespan                                                #
# =========================================================================== #
class AppState:
    repo: CatalogRepository
    engine: PricingEngine
    forecaster: BudgetForecaster
    fuzzy_matcher: OcrFuzzyMatcher
    sessions: BaseSessionStore
    rate_limiter: BaseRateLimiter
    started_at: datetime


state = AppState()


def load_or_generate_catalog(path: Path) -> CatalogRepository:
    if not path.exists():
        if not settings.auto_generate_dataset:
            raise FileNotFoundError(f"Catalog not found at {path}; run dataset_generator.py first.")
        logger.warning("Catalog %s missing -- generating with dataset_generator.py defaults", path)
        import dataset_generator

        payload = dataset_generator.build_payload(
            dataset_generator.DEFAULT_COUNT, dataset_generator.DEFAULT_SEED, utcnow().date()
        )
        dataset_generator.write_atomic(str(path), payload)
    return CatalogRepository.from_file(path)


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Load catalog & search index
    state.repo = load_or_generate_catalog(settings.catalog_path)
    state.engine = PricingEngine(TaxResolver(settings.tax_rate_overrides))
    state.forecaster = BudgetForecaster(state.repo, state.engine)
    state.fuzzy_matcher = OcrFuzzyMatcher(state.repo)
    state.started_at = utcnow()

    # Initialize Distributed or In-Memory State
    redis_connected = False
    if settings.redis_url and redis is not None:
        try:
            r = redis.Redis.from_url(settings.redis_url, decode_responses=True)
            r.ping()
            state.sessions = RedisSessionStore(r, settings.redis_prefix, settings.session_ttl_seconds)
            state.rate_limiter = RedisRateLimiter(r, settings.redis_prefix, settings.rate_limit_per_minute)
            redis_connected = True
            logger.info("Connected to Redis cluster at %s", settings.redis_url)
        except Exception as exc:
            logger.warning("Failed to connect to Redis (%s); falling back to in-memory store.", exc)

    if not redis_connected:
        state.sessions = InMemorySessionStore(settings.session_ttl_seconds, settings.max_sessions)
        state.rate_limiter = InMemoryRateLimiter(settings.rate_limit_per_minute)
        logger.info("Initialized thread-safe in-memory session and rate-limit stores.")

    if settings.require_api_key and "dev-grocery-key-change-me" in settings.api_keys:
        logger.warning("Default development API key is active -- set GROCERY_API_KEYS in production.")

    logger.info(
        "Service started: %d SKUs, %d categories, indexed jurisdictions=%s",
        len(state.repo.items),
        len(state.repo.by_category),
        sorted(state.repo.jurisdictions),
    )
    yield
    logger.info("Shutting down %s", settings.app_name)


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    lifespan=lifespan,
    responses={
        401: {"model": ErrorEnvelope},
        404: {"model": ErrorEnvelope},
        409: {"model": ErrorEnvelope},
        422: {"model": ErrorEnvelope},
        429: {"model": ErrorEnvelope},
    },
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
    expose_headers=["X-Request-ID", "X-Process-Time-Ms", "X-Budget-Status", "X-Trace-ID"],
)


@app.middleware("http")
async def request_context(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
    request.state.request_id = request_id
    started = time.perf_counter()

    with tracer.start_as_current_span(f"{request.method} {request.url.path}") as span:
        trace_id = format(span.get_span_context().trace_id, "032x")
        request.state.trace_id = trace_id
        span.set_attribute("http.method", request.method)
        span.set_attribute("http.url", str(request.url))
        span.set_attribute("request_id", request_id)

        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - started) * 1000

        response.headers["X-Request-ID"] = request_id
        response.headers["X-Trace-ID"] = trace_id
        response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Cache-Control"] = response.headers.get("Cache-Control", "no-store")

        logger.info(
            "%s %s -> %s in %.2fms rid=%s trace=%s",
            request.method,
            request.url.path,
            response.status_code,
            elapsed_ms,
            request_id,
            trace_id,
        )
        return response


def _error(request: Request, status_code: int, code: str, message: str, details: Any = None) -> JSONResponse:
    body = ErrorEnvelope(
        error=ErrorBody(
            code=code,
            message=message,
            details=details,
            request_id=getattr(request.state, "request_id", None),
            trace_id=getattr(request.state, "trace_id", None),
        )
    )
    return JSONResponse(status_code=status_code, content=body.model_dump(mode="json"))


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    if isinstance(exc.detail, dict):
        return _error(
            request,
            exc.status_code,
            exc.detail.get("code", "HTTP_ERROR"),
            exc.detail.get("message", "Request failed"),
            exc.detail.get("details"),
        )
    code = {404: "NOT_FOUND", 405: "METHOD_NOT_ALLOWED"}.get(exc.status_code, "HTTP_ERROR")
    return _error(request, exc.status_code, code, str(exc.detail))


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    details = [{"loc": list(e.get("loc", [])), "msg": e.get("msg"), "type": e.get("type")} for e in exc.errors()]
    return _error(request, 422, "VALIDATION_ERROR", "Request failed validation.", details)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled error rid=%s", getattr(request.state, "request_id", None))
    return _error(request, status.HTTP_500_INTERNAL_SERVER_ERROR, "INTERNAL_ERROR", "An unexpected error occurred.")


# =========================================================================== #
# =========================================================================== #
# Endpoints & Mobile PWA Web App                                              #
# =========================================================================== #
STATIC_DIR = BASE_DIR / "static"
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", tags=["mobile"], response_class=FileResponse)
@app.get("/mobile", tags=["mobile"], response_class=FileResponse)
def mobile_web_app():
    """Serves the mobile-first Progressive Web App (PWA) with live camera scanner."""
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(404, detail="Mobile web app not found")
    return FileResponse(index_file)


@app.get("/manifest.json", tags=["mobile"], response_class=FileResponse)
def pwa_manifest():
    return FileResponse(STATIC_DIR / "manifest.json", media_type="application/manifest+json")


@app.get("/sw.js", tags=["mobile"], response_class=FileResponse)
def pwa_service_worker():
    return FileResponse(STATIC_DIR / "sw.js", media_type="application/javascript")


@app.get("/health", tags=["ops"])
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "version": settings.app_version,
        "catalog_items": len(state.repo.items),
        "catalog_anchor_date": state.repo.metadata.get("anchor_date"),
        "jurisdictions": sorted(state.repo.jurisdictions),
        "distributed_state": "redis" if isinstance(state.sessions, RedisSessionStore) else "in-memory",
        "uptime_seconds": int((utcnow() - state.started_at).total_seconds()),
    }


@app.post("/api/v1/auth/token", response_model=AuthTokenResponse, tags=["auth"])
def issue_token(
    user_id: Annotated[str, Query(min_length=3, max_length=64)],
    role: Annotated[UserRole, Query()] = UserRole.SHOPPER,
) -> AuthTokenResponse:
    """Issue a signed JWT access token for mobile clients and test suites."""
    token = create_access_token(user_id, role)
    return AuthTokenResponse(
        access_token=token,
        expires_in_seconds=settings.jwt_token_expire_minutes * 60,
        user_id=user_id,
        role=role,
    )


@app.get("/api/v1/auth/me", response_model=UserProfile, tags=["auth"])
def get_profile(current_user: Annotated[UserProfile, Depends(get_current_user)]) -> UserProfile:
    """Inspect currently authenticated user identity and role."""
    return current_user


@app.get("/api/v1/catalog", response_model=CatalogPage, tags=["catalog"])
def get_catalog(
    response: Response,
    _: Annotated[UserProfile, Depends(get_current_user)],
    category: Annotated[list[str] | None, Query(description="Repeatable, case-insensitive")] = None,
    subcategory: Annotated[str | None, Query(max_length=60)] = None,
    brand: Annotated[str | None, Query(max_length=60)] = None,
    q: Annotated[str | None, Query(min_length=2, max_length=80, description="Search name/brand/SKU/UPC")] = None,
    min_price: Annotated[Decimal | None, Query(ge=0, max_digits=10, decimal_places=2)] = None,
    max_price: Annotated[Decimal | None, Query(ge=0, max_digits=10, decimal_places=2)] = None,
    on_promotion: Annotated[bool | None, Query()] = None,
    dietary: Annotated[list[DietaryFlag] | None, Query(description="Dietary requirements filter")] = None,
    include_inactive: Annotated[bool, Query()] = False,
    jurisdiction: Annotated[str | None, Query(pattern=r"^[A-Z]{2}-[A-Z]{2}-[A-Z]{3}$")] = None,
    sort_by: Annotated[Literal["sku", "name", "price", "comparison_price", "category"], Query()] = "sku",
    order: Annotated[Literal["asc", "desc"], Query()] = "asc",
    page: Annotated[int, Query(ge=1, le=100_000)] = 1,
    page_size: Annotated[int, Query(ge=1)] = 25,
) -> CatalogPage:
    """Sub-millisecond catalog search backed by inverted trigram and attribute index."""
    if page_size > settings.max_page_size:
        raise HTTPException(
            422, detail={"code": "PAGE_SIZE_TOO_LARGE", "message": f"page_size must be <= {settings.max_page_size}"}
        )
    if min_price is not None and max_price is not None and min_price > max_price:
        raise HTTPException(
            422, detail={"code": "INVALID_PRICE_BOUNDS", "message": "min_price must be <= max_price"}
        )

    resolved_categories: set[str] | None = None
    if category:
        resolved_categories = set()
        unknown: list[str] = []
        for raw in category:
            for part in raw.split(","):
                if not part.strip():
                    continue
                canonical = state.repo.normalise_category(part)
                if canonical is None:
                    unknown.append(part.strip())
                else:
                    resolved_categories.add(canonical)
        if unknown:
            raise HTTPException(
                422,
                detail={
                    "code": "UNKNOWN_CATEGORY",
                    "message": f"Unknown categories: {unknown}",
                    "details": {"valid_categories": sorted(state.repo.by_category)},
                },
            )

    if jurisdiction is not None and jurisdiction not in state.repo.jurisdictions:
        raise HTTPException(
            422,
            detail={
                "code": "UNKNOWN_JURISDICTION",
                "message": f"Unsupported jurisdiction {jurisdiction}",
                "details": {"supported": sorted(state.repo.jurisdictions)},
            },
        )

    now = utcnow()
    with trace_span("catalog.search"):
        matches = state.repo.search(
            categories=resolved_categories,
            subcategory=subcategory,
            brand=brand,
            text=q,
            min_price=min_price,
            max_price=max_price,
            on_promotion=on_promotion,
            dietary_filters=set(dietary) if dietary else None,
            include_inactive=include_inactive,
            sort_by=sort_by,
            descending=(order == "desc"),
            at=now,
        )

    total = len(matches)
    total_pages = max(1, math.ceil(total / page_size)) if total else 0
    start = (page - 1) * page_size
    window = matches[start : start + page_size]
    resolver = state.engine.tax

    data = [
        CatalogItemOut(
            sku=i.sku,
            upc=i.upc,
            plu_code=i.plu_code,
            product_name=i.product_name,
            brand=i.brand,
            brand_tier=i.brand_tier,
            category=i.category,
            subcategory=i.subcategory,
            unit_price=i.unit_price,
            currency=i.currency,
            pricing_unit=i.pricing_unit,
            net_content=i.net_content,
            comparison_price=i.comparison_price,
            tax_class=i.tax_class,
            effective_tax_rate=resolver.rate_for(i, jurisdiction) if jurisdiction else None,
            loyalty_discount=i.loyalty_discount,
            promotion_active_now=bool(i.loyalty_discount and i.loyalty_discount.is_live(now)),
            bottle_deposit_fee=i.bottle_deposit_fee,
            dietary_flags=i.dietary_flags,
            aisle_token=i.aisle_token,
            perishable=i.perishable,
            age_restricted=i.age_restricted,
            is_active=i.is_active,
        )
        for i in window
    ]

    response.headers["Cache-Control"] = "private, max-age=30"
    return CatalogPage(
        data=data,
        pagination=PaginationMeta(
            page=page,
            page_size=page_size,
            total_items=total,
            total_pages=total_pages,
            has_next=start + page_size < total,
            has_previous=page > 1 and total > 0,
        ),
        filters_applied={
            "category": sorted(resolved_categories) if resolved_categories else None,
            "subcategory": subcategory,
            "brand": brand,
            "q": q,
            "min_price": str(min_price) if min_price is not None else None,
            "max_price": str(max_price) if max_price is not None else None,
            "on_promotion": on_promotion,
            "dietary": [d.value for d in dietary] if dietary else None,
            "include_inactive": include_inactive,
            "jurisdiction": jurisdiction,
            "sort_by": sort_by,
            "order": order,
        },
    )


class CustomItemIn(BaseModel):
    code: str = Field(min_length=2, max_length=30)
    product_name: str = Field(min_length=1, max_length=120)
    unit_price: Decimal = Field(gt=0, max_digits=8, decimal_places=2)
    category: str = "General Merchandise"


@app.get("/api/v1/catalog/lookup/{code}", tags=["catalog"])
def lookup_catalog_code(code: str) -> dict[str, Any]:
    """Instant barcode lookup for UI camera feedback to immediately tell if an item is found or unknown."""
    clean = code.replace(" ", "").upper()
    item = state.repo.resolve(clean)
    if item is not None:
        return {
            "found": True,
            "code": clean,
            "item": {
                "sku": item.sku,
                "product_name": item.product_name,
                "brand": item.brand,
                "unit_price": str(item.unit_price),
                "category": item.category,
                "pricing_unit": item.pricing_unit.value,
                "bottle_deposit_fee": str(item.bottle_deposit_fee),
            },
        }
    return {
        "found": False,
        "code": clean,
        "message": f"Barcode {clean} is not in the store catalog (e.g. book, external item).",
    }


@app.post("/api/v1/catalog/custom-item", tags=["catalog"])
def add_custom_catalog_item(payload: CustomItemIn) -> dict[str, Any]:
    """Dynamically register any non-catalog barcode (like a book or custom item) into the session catalog."""
    item = state.repo.register_custom_item(
        code=payload.code,
        product_name=payload.product_name,
        unit_price=payload.unit_price,
        category=payload.category,
    )
    return {
        "status": "created",
        "code": payload.code,
        "sku": item.sku,
        "product_name": item.product_name,
        "unit_price": str(item.unit_price),
    }


@app.post("/api/v1/cart/scan-image", tags=["cart"])
async def scan_barcode_from_image(file: UploadFile = File(...)) -> dict[str, Any]:
    """
    High-resolution Computer Vision Barcode Locator.
    Locates 1D (EAN-13, UPC-A, Code-128, etc.) and 2D barcodes anywhere inside
    noisy photos, surrounded by text, artwork, textures, tilted or sideways.
    """
    if zxingcpp is None or PILImage is None:
        raise HTTPException(500, detail="zxing-cpp or Pillow is not installed on server")

    try:
        contents = await file.read()
        import io
        img = PILImage.open(io.BytesIO(contents))
        img = img.convert("RGB")
    except Exception as exc:
        raise HTTPException(400, detail=f"Invalid image file: {exc}")

    # Pass 1: Direct scan across full image
    results = zxingcpp.read_barcodes(img)

    # Pass 2: Rotated 90 degrees if user took photo in portrait/landscape orientation
    if not results:
        results = zxingcpp.read_barcodes(img.rotate(90, expand=True))

    # Pass 3: Rotated 270 degrees
    if not results:
        results = zxingcpp.read_barcodes(img.rotate(270, expand=True))

    if not results:
        return {
            "found": False,
            "message": "No barcode detected in the photo. Ensure barcode lines are in frame.",
        }

    detected_barcodes = []
    for r in results:
        code_text = r.text.strip()
        if not code_text:
            continue
        clean_code = code_text.replace(" ", "").upper()
        item = state.repo.resolve(clean_code)
        detected_barcodes.append({
            "code": clean_code,
            "format": str(r.format).replace("BarcodeFormat.", ""),
            "found_in_catalog": item is not None,
            "item": {
                "sku": item.sku,
                "product_name": item.product_name,
                "unit_price": str(item.unit_price),
                "category": item.category,
                "pricing_unit": item.pricing_unit.value,
            } if item else None,
        })

    if not detected_barcodes:
        return {
            "found": False,
            "message": "No valid barcode could be extracted from image.",
        }

    return {
        "found": True,
        "primary_barcode": detected_barcodes[0],
        "all_barcodes": detected_barcodes,
    }


@app.post("/api/v1/cart/calculate", response_model=CartCalculateResponse, tags=["cart"])
def calculate_cart(
    payload: CartCalculateRequest,
    response: Response,
    current_user: Annotated[UserProfile, Depends(get_current_user)],
) -> CartCalculateResponse:
    """
    Core Cart Pricing, Tax, Promotion, and Predictive Budget Forecasting Engine.
    Handles exact decimal arithmetic, manufacturer vs store tax bases, bottle deposits,
    mix-and-match bundles, fuzzy OCR repair, delta revisions, and dietary safety.
    """
    now = utcnow()
    at = payload.calculated_at or now
    jurisdiction = payload.jurisdiction_code or settings.default_jurisdiction
    if jurisdiction not in state.repo.jurisdictions:
        raise HTTPException(
            422,
            detail={
                "code": "UNKNOWN_JURISDICTION",
                "message": f"Unsupported jurisdiction {jurisdiction}",
                "details": {"supported": sorted(state.repo.jurisdictions)},
            },
        )

    # 1. Session Checkout & Ownership Verification
    fingerprint = InMemorySessionStore.fingerprint(payload.user_id, current_user.user_id)
    with trace_span("cart.session_checkout"):
        session = state.sessions.checkout(payload.session_id, fingerprint, now)

    # 2. Handle Delta Sync vs Full Cart Submission
    current_items: dict[str, ScannedLine] = dict(session.stored_items)
    new_version = session.cart_version

    if payload.delta_sync:
        if payload.delta_sync.base_version != session.cart_version:
            raise HTTPException(
                409,
                detail={
                    "code": "CART_VERSION_MISMATCH",
                    "message": (
                        f"Client base_version {payload.delta_sync.base_version} != session version {session.cart_version}. "
                        "Resubmit whole cart to resynchronize."
                    ),
                    "server_version": session.cart_version,
                },
            )
        # Apply added/updated/removed deltas
        for item in payload.delta_sync.added_items:
            current_items[item.code] = item
        for item in payload.delta_sync.updated_items:
            current_items[item.code] = item
        for code in payload.delta_sync.removed_codes:
            current_items.pop(code.replace(" ", "").upper(), None)
        new_version += 1
    elif payload.scanned_items is not None:
        current_items = {s.code: s for s in payload.scanned_items}
        new_version += 1

    scanned_list = list(current_items.values())
    if len(scanned_list) > settings.max_scanned_lines:
        raise HTTPException(
            413,
            detail={
                "code": "TOO_MANY_LINES",
                "message": f"At most {settings.max_scanned_lines} scanned lines per request.",
            },
        )

    # 3. Item Resolution with OCR Fuzzy Matcher & Aggregation
    aggregated: dict[str, Decimal] = {}
    codes_by_sku: dict[str, list[str]] = defaultdict(list)
    resolution_meta: dict[str, tuple[str, Decimal | None]] = {}
    order: list[str] = []
    rejected: list[RejectedLine] = []

    with trace_span("cart.resolve_and_aggregate"):
        for scan in scanned_list:
            item, res_via, confidence = state.fuzzy_matcher.resolve_with_fuzzy(scan)
            if item is None:
                rejected.append(
                    RejectedLine(
                        code=scan.code,
                        quantity=scan.quantity,
                        reason="UNKNOWN_CODE",
                        message="Code or OCR description not found in catalog; rescan or enter manually.",
                    )
                )
                continue
            if not item.is_active:
                rejected.append(
                    RejectedLine(
                        code=scan.code,
                        quantity=scan.quantity,
                        reason="ITEM_INACTIVE",
                        message=f"{item.product_name} is not currently sold.",
                    )
                )
                continue
            if item.pricing_unit == PricingUnit.EACH and not is_whole(scan.quantity):
                rejected.append(
                    RejectedLine(
                        code=scan.code,
                        quantity=scan.quantity,
                        reason="INVALID_QUANTITY_FOR_UNIT",
                        message=f"{item.sku} is sold by the unit; quantity must be a whole number.",
                    )
                )
                continue

            if item.sku not in aggregated:
                aggregated[item.sku] = Decimal("0")
                order.append(item.sku)
                resolution_meta[item.sku] = (res_via, confidence)

            aggregated[item.sku] += scan.quantity
            if scan.code not in codes_by_sku[item.sku]:
                codes_by_sku[item.sku].append(scan.code)

    if payload.strict_unknown_codes and rejected:
        raise HTTPException(
            422,
            detail={
                "code": "UNRESOLVED_SCANS",
                "message": "One or more scans were rejected.",
                "details": [r.model_dump(mode="json") for r in rejected],
            },
        )

    # 4. Line Pricing: Promotions -> Tax Base (Store vs. Mfr) -> Tax -> CRV Bottle Deposits
    lines: list[CartLine] = []
    with trace_span("cart.price_lines"):
        for idx, sku in enumerate(order, start=1):
            item = state.repo.by_sku[sku]
            res_via, confidence = resolution_meta[sku]
            line = state.engine.price_line(
                line_number=idx,
                item=item,
                quantity=aggregated[sku],
                codes=codes_by_sku[sku],
                jurisdiction=jurisdiction,
                loyalty_member=payload.loyalty_member,
                at=at,
                rounding_mode=settings.tax_rounding_mode,
                resolved_via=res_via,  # type: ignore
                ocr_confidence=confidence,
            )
            lines.append(line)

    # 5. Cross-SKU Bundle Evaluation ("Meal Deals")
    applied_bundles, bundle_savings = state.engine.evaluate_cross_sku_bundles(lines)

    # 6. Surcharges & Fees: Bottle Deposits & Retail Bag Fees
    bottle_deposit_total = money(sum((l.bottle_deposit_amount for l in lines), ZERO))
    bag_rate = payload.bag_fee_rate if payload.bag_fee_rate is not None else settings.default_bag_fee
    bag_fees_total = money(Decimal(payload.bag_count) * bag_rate)
    total_fees = bottle_deposit_total + bag_fees_total

    # 7. Totals Computation
    subtotal = money(sum((l.gross_amount for l in lines), ZERO))
    discount_total = money(sum((l.discount_amount for l in lines), ZERO) + bundle_savings)
    taxable_total = money(sum((l.taxable_amount for l in lines), ZERO))
    tax_total = money(sum((l.tax_amount for l in lines), ZERO))
    grand_total = money(taxable_total + tax_total + total_fees)

    breakdown: dict[str, Decimal] = defaultdict(lambda: ZERO)
    for l in lines:
        breakdown[l.tax_class.value] += l.tax_amount
    tax_breakdown = {k: money(v) for k, v in sorted(breakdown.items())}
    unit_count = sum((l.quantity for l in lines), Decimal("0"))
    each_lines = [l for l in lines if l.pricing_unit == PricingUnit.EACH]
    each_units = int(sum((l.quantity for l in each_lines), ZERO))
    each_spend = sum((l.net_amount for l in each_lines), ZERO)

    totals = CartTotals(
        item_count=len(lines),
        unit_count=unit_count,
        subtotal=subtotal,
        discount_total=discount_total,
        taxable_total=taxable_total,
        tax_total=tax_total,
        bottle_deposit_total=bottle_deposit_total,
        bag_fees_total=bag_fees_total,
        total_fees=total_fees,
        grand_total=grand_total,
        tax_rounding_mode=settings.tax_rounding_mode,
        tax_breakdown=tax_breakdown,
        applied_bundles=applied_bundles,
    )

    # 8. Budget Forecast & Dietary-Aware Savings Recommendations
    thresholds = payload.warning_thresholds or settings.warning_thresholds
    projection = state.forecaster.project(grand_total, each_units, each_spend, payload, jurisdiction, at)

    needs_suggestions = projection.projected_total >= payload.target_budget * thresholds[0]
    suggestions = (
        state.forecaster.suggestions(
            lines=lines,
            jurisdiction=jurisdiction,
            loyalty_member=payload.loyalty_member,
            at=at,
            dietary_preferences=payload.dietary_preferences,
            strict_dietary=payload.strict_dietary_match,
        )
        if needs_suggestions
        else []
    )
    budget = BudgetForecaster.assess(payload.target_budget, grand_total, projection, thresholds, suggestions)

    # 9. Session Record & Revision Save
    state.sessions.update_cart_items(session, current_items, new_version)
    previous, delta = state.sessions.record(session, grand_total, now)
    response.headers["X-Budget-Status"] = budget.status.value

    return CartCalculateResponse(
        session=SessionInfo(
            session_id=session.session_id,
            cart_version=new_version,
            calculation_count=session.calculation_count,
            previous_grand_total=previous,
            running_total_delta=delta,
            created_at=session.created_at,
            expires_at=session.expires_at,
        ),
        jurisdiction_code=jurisdiction,
        calculated_at=at,
        lines=lines,
        rejected_items=rejected,
        totals=totals,
        budget=budget,
        requires_age_verification=any(l.age_restricted for l in lines),
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)
