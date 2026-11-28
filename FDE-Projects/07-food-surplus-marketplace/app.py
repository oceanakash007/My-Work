"""
app.py -- Urban Food Surplus Redistribution Marketplace (claims microservice)
=============================================================================

FastAPI + Pydantic v2 service for a hyper-local B2B2C surplus marketplace.
Bakeries, restaurants, grocers, cafes and caterers list surplus food that is
close to expiry. Consumers buy it at a dynamic discount; verified non-profits
claim it for free, using cryptographically signed driver authorisations.

Core guarantees
---------------
* **No overselling under concurrency.** Each listing has its own lock, so
  stock is decremented by compare-and-set with a monotonically increasing
  ``inventory_version``.
* **Tiered access.** A listing can have a charity-exclusive window. Consumers
  are capped per claim; non-profit drivers must present a valid
  HMAC-SHA256 signature.
* **Food safety first.** Nothing can be claimed past its pickup window or
  expiry. Pickup deadlines always fall inside the safety margin.
* **No-show recovery.** Every claim schedules push reminders and a no-show
  release job that returns uncollected units to stock, provided the food is
  still safe to sell.

Endpoints
---------
GET  /api/v1/marketplace/offers   Paginated geo, category and expiry search.
POST /api/v1/marketplace/claim    Reserve units, issue a pickup lock token, schedule alerts.
GET  /health                      Liveness, dispatcher state and inventory totals.
"""

import asyncio
import base64
import hashlib
import heapq
import hmac
import itertools
import json
import logging
import math
import secrets
import threading
import time
import uuid
from collections import OrderedDict, defaultdict, deque
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from decimal import ROUND_HALF_UP, Decimal
from enum import Enum
from pathlib import Path
from typing import Annotated, Any, Literal, Union

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from starlette.exceptions import HTTPException as StarletteHTTPException

BASE_DIR = Path(__file__).resolve().parent
CENT = Decimal("0.01")
EARTH_RADIUS_KM = 6371.0088


# =========================================================================== #
# Configuration                                                               #
# =========================================================================== #
class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="FOODMKT_", env_file=".env", extra="ignore")

    app_name: str = "Urban Food Surplus Marketplace"
    app_version: str = "1.0.0"
    log_level: str = "INFO"
    data_path: Path = BASE_DIR / "food_surplus_marketplace.json"
    auto_generate_dataset: bool = True

    require_api_key: bool = True
    api_keys: list[str] = Field(default_factory=lambda: ["dev-foodmkt-key-change-me"])
    signing_secret: str = Field(default="dev-foodmkt-signing-secret-change-me", min_length=16)
    rate_limit_per_minute: int = Field(default=1200, ge=1)
    cors_origins: list[str] = Field(default_factory=lambda: ["*"])

    consumer_hold_minutes: int = Field(default=60, ge=10, le=240)
    consumer_max_distance_km: float = Field(default=25.0, gt=0, le=200)
    max_active_claims_per_consumer_listing: int = Field(default=1, ge=1, le=5)
    reminder_offsets_minutes: list[int] = Field(default_factory=lambda: [30, 10])
    dispatcher_interval_seconds: float = Field(default=5.0, ge=0.5, le=300)
    default_radius_km: float = Field(default=5.0, gt=0, le=100)
    idempotency_cache_size: int = Field(default=50_000, ge=100)

    @field_validator("reminder_offsets_minutes")
    @classmethod
    def _offsets(cls, v: list[int]) -> list[int]:
        if any(o <= 0 or o > 720 for o in v):
            raise ValueError("reminder offsets must be within 1..720 minutes")
        return sorted(set(v), reverse=True)


settings = Settings()
logging.basicConfig(level=getattr(logging, settings.log_level.upper(), logging.INFO),
                    format="%(asctime)s %(levelname)s [%(name)s] %(message)s")
logger = logging.getLogger("foodmkt")


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def money(x: Decimal) -> Decimal:
    return x.quantize(CENT, rounding=ROUND_HALF_UP)


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(min(1.0, math.sqrt(a)))


# =========================================================================== #
# Dataset models                                                              #
# =========================================================================== #
class VenueCategory(str, Enum):
    BAKERY = "BAKERY"
    RESTAURANT = "RESTAURANT"
    GROCER = "GROCER"
    CAFE = "CAFE"
    CATERER = "CATERER"


class Storage(str, Enum):
    AMBIENT = "AMBIENT"
    CHILLED = "CHILLED"
    FROZEN = "FROZEN"
    HOT_HELD = "HOT_HELD"


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Location(_M):
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    area: str


class Package(_M):
    descriptor: str
    contents: list[str]
    allergens: list[str]
    dietary_tags: list[str]
    storage: Storage
    est_weight_kg: float = Field(gt=0, le=200)
    est_meals: int = Field(ge=1)


class Freshness(_M):
    prepared_at: datetime
    listed_at: datetime
    expires_at: datetime
    pickup_window_start: datetime
    pickup_window_end: datetime
    safety_margin_minutes: int = Field(ge=0, le=240)
    countdown_minutes_at_generation: int

    @model_validator(mode="after")
    def _order(self) -> "Freshness":
        if not (self.pickup_window_start <= self.pickup_window_end < self.expires_at):
            raise ValueError("pickup window must close before expiry")
        return self


class PriceTier(_M):
    minutes_to_expiry_lte: int = Field(gt=0, le=24 * 60)
    price: Decimal = Field(ge=0)


class Pricing(_M):
    currency: Literal["INR", "GBP", "CAD", "USD", "EUR"]
    regular_price: Decimal = Field(gt=0)
    discount_price: Decimal = Field(gt=0)
    discount_pct: Decimal = Field(ge=0, le=100)
    dynamic_tiers: list[PriceTier]
    charity_price: Decimal = Field(ge=0)
    price_floor: Decimal = Field(ge=0)

    @model_validator(mode="after")
    def _prices(self) -> "Pricing":
        if self.discount_price >= self.regular_price:
            raise ValueError("discount_price must be below regular_price")
        return self


class Inventory(_M):
    total_units: int = Field(ge=0)
    reserved_units: int = Field(ge=0)
    available_units: int = Field(ge=0)
    max_units_per_consumer_claim: int = Field(ge=1)
    inventory_version: int = Field(ge=0)

    @model_validator(mode="after")
    def _balance(self) -> "Inventory":
        if self.available_units + self.reserved_units > self.total_units:
            raise ValueError("available + reserved exceeds total")
        return self


class AccessRules(_M):
    charity_exclusive_until: datetime | None
    consumer_enabled: bool
    non_profit_enabled: bool


class DriverSignature(_M):
    org_id: str
    driver_id: str
    valid_until: datetime
    signature: str = Field(pattern=r"^[0-9a-f]{64}$")


class CharityAuthorization(_M):
    scheme: Literal["HMAC-SHA256"]
    authorized_org_ids: list[str]
    driver_signatures: list[DriverSignature]


class Listing(_M):
    listing_id: str = Field(pattern=r"^LST-[A-Z]{3}-\d{5}$")
    vendor_id: str
    vendor_name: str
    venue_category: VenueCategory
    city: str
    location: Location
    package: Package
    freshness: Freshness
    pricing: Pricing
    inventory: Inventory
    access_rules: AccessRules
    charity_pickup_authorization: CharityAuthorization
    status: Literal["ACTIVE", "PAUSED", "SOLD_OUT", "EXPIRED"]


class Vendor(_M):
    vendor_id: str
    name: str
    area: str
    venue_category: VenueCategory
    city: str
    currency: str
    lat: float
    lon: float
    food_safety_certificate: str
    rating: float = Field(ge=0, le=5)
    active: bool


class CharityOrg(_M):
    org_id: str
    name: str
    city: str
    registration_number: str
    verified: bool
    driver_ids: list[str]


# =========================================================================== #
# API schemas                                                                 #
# =========================================================================== #
class ErrorBody(BaseModel):
    code: str
    message: str
    details: Any | None = None
    request_id: str | None = None


class ErrorEnvelope(BaseModel):
    error: ErrorBody


class Eligibility(BaseModel):
    allowed: bool
    reason: str | None


class Offer(BaseModel):
    listing_id: str
    vendor_id: str
    vendor_name: str
    venue_category: VenueCategory
    city: str
    area: str
    lat: float
    lon: float
    distance_km: float | None
    package_descriptor: str
    contents: list[str]
    allergens: list[str]
    dietary_tags: list[str]
    storage: Storage
    est_meals: int
    currency: str
    regular_price: Decimal
    current_price: Decimal
    effective_discount_pct: Decimal
    price_tier: str
    minutes_to_expiry: int
    expires_at: datetime
    pickup_window_start: datetime
    pickup_window_end: datetime
    pickup_open_now: bool
    urgency: Literal["CRITICAL", "HIGH", "NORMAL"]
    available_units: int
    consumer: Eligibility
    non_profit: Eligibility


class OffersPage(BaseModel):
    evaluated_at: datetime
    data: list[Offer]
    page: int
    page_size: int
    total_items: int
    total_pages: int
    filters_applied: dict[str, Any]


class ConsumerClaimant(_M):
    type: Literal["CONSUMER"]
    account_id: str = Field(pattern=r"^acct_[A-Za-z0-9]{6,32}$")
    payment_token: str | None = Field(default=None, pattern=r"^tok_[A-Za-z0-9]{8,64}$")
    lat: float | None = Field(default=None, ge=-90, le=90)
    lon: float | None = Field(default=None, ge=-180, le=180)

    @model_validator(mode="after")
    def _pair(self) -> "ConsumerClaimant":
        if (self.lat is None) != (self.lon is None):
            raise ValueError("lat and lon must be provided together")
        return self


class NonProfitClaimant(_M):
    type: Literal["NON_PROFIT"]
    org_id: str = Field(pattern=r"^NPO-[A-Z]{3}-[0-9A-F]{6}$")
    driver_id: str = Field(pattern=r"^DRV-[0-9A-F]{6}-\d{2}$")
    authorization_signature: str = Field(pattern=r"^[0-9a-f]{64}$")
    signature_valid_until: datetime

    @field_validator("signature_valid_until")
    @classmethod
    def _aware(cls, v: datetime) -> datetime:
        if v.tzinfo is None:
            raise ValueError("signature_valid_until must include a timezone offset")
        return v.astimezone(timezone.utc)


Claimant = Annotated[Union[ConsumerClaimant, NonProfitClaimant], Field(discriminator="type")]


class ClaimRequest(_M):
    claim_request_id: uuid.UUID
    listing_id: str = Field(pattern=r"^LST-[A-Z]{3}-\d{5}$")
    claimant: Claimant
    quantity: int = Field(ge=1, le=100)
    allow_partial: bool = False
    expected_pickup_at: datetime | None = None
    push_token: str | None = Field(default=None, min_length=16, max_length=256)

    @field_validator("expected_pickup_at")
    @classmethod
    def _aware(cls, v: datetime | None) -> datetime | None:
        if v is None:
            return v
        if v.tzinfo is None:
            raise ValueError("expected_pickup_at must include a timezone offset")
        return v.astimezone(timezone.utc)


class ScheduledAlert(BaseModel):
    alert_id: str
    kind: Literal["VENDOR_NEW_CLAIM", "PICKUP_REMINDER", "SPOILAGE_WARNING", "NO_SHOW_RELEASE"]
    audience: Literal["CLAIMANT", "VENDOR", "SYSTEM"]
    send_at: datetime
    channel: Literal["PUSH", "SMS", "WEBHOOK", "INTERNAL"]
    message: str


class PriceBreakdown(BaseModel):
    currency: str
    unit_regular_price: Decimal
    unit_price_charged: Decimal
    quantity: int
    subtotal_regular: Decimal
    total_due: Decimal
    savings: Decimal
    price_tier: str
    payment_status: Literal["NOT_REQUIRED", "AUTHORIZED_CAPTURE_ON_PICKUP"]


class PickupLock(BaseModel):
    lock_token: str = Field(description="Returned once; store securely. Vendor verifies by scanning qr_payload.")
    pickup_code: str
    qr_payload: str
    pickup_deadline: datetime
    pickup_window_start: datetime


class ClaimResponse(BaseModel):
    claim_id: str
    claim_request_id: uuid.UUID
    idempotent_replay: bool
    listing_id: str
    vendor_name: str
    claimant_type: Literal["CONSUMER", "NON_PROFIT"]
    status: Literal["RESERVED"]
    quantity_requested: int
    quantity_reserved: int
    partial_fill: bool
    price: PriceBreakdown
    pickup: PickupLock
    alerts_scheduled: list[ScheduledAlert]
    remaining_units: int
    inventory_version: int
    minutes_to_expiry: int
    created_at: datetime


# =========================================================================== #
# Pricing                                                                     #
# =========================================================================== #
def dynamic_price(p: Pricing, minutes_to_expiry: int) -> tuple[Decimal, str]:
    """Steeper discount as expiry approaches; never below the configured floor."""
    price, label = p.discount_price, "BASE_DISCOUNT"
    for tier in sorted(p.dynamic_tiers, key=lambda t: t.minutes_to_expiry_lte):
        if minutes_to_expiry <= tier.minutes_to_expiry_lte:
            price, label = tier.price, f"LTE_{tier.minutes_to_expiry_lte}_MIN"
            break
    return max(money(price), money(p.price_floor)), label


# =========================================================================== #
# Store, claims & scheduler                                                   #
# =========================================================================== #
@dataclass
class Claim:
    claim_id: str
    listing_id: str
    claimant_type: str
    claimant_key: str
    quantity: int
    status: str
    lock_token_hash: str
    pickup_deadline: datetime
    created_at: datetime
    alerts: list[ScheduledAlert] = field(default_factory=list)


class AlertScheduler:
    """Min-heap of future notifications; drained by the async dispatcher."""

    def __init__(self) -> None:
        self._heap: list[tuple[datetime, int, str, ScheduledAlert]] = []
        self._seq = itertools.count()
        self._lock = threading.Lock()
        self.sent: deque[dict[str, Any]] = deque(maxlen=10_000)

    def schedule(self, claim_id: str, alert: ScheduledAlert) -> None:
        with self._lock:
            heapq.heappush(self._heap, (alert.send_at, next(self._seq), claim_id, alert))

    def due(self, now: datetime) -> list[tuple[str, ScheduledAlert]]:
        out = []
        with self._lock:
            while self._heap and self._heap[0][0] <= now:
                _, _, cid, alert = heapq.heappop(self._heap)
                out.append((cid, alert))
        return out

    def pending(self) -> int:
        with self._lock:
            return len(self._heap)


class Marketplace:
    def __init__(self, listings: list[Listing], vendors: list[Vendor], charities: list[CharityOrg],
                 metadata: dict[str, Any]) -> None:
        self.metadata = metadata
        self.listings: dict[str, Listing] = {}
        self.vendors = {v.vendor_id: v for v in vendors}
        self.charities = {c.org_id: c for c in charities}
        self._locks: dict[str, threading.Lock] = {}
        self._guard = threading.Lock()
        self.claims: dict[str, Claim] = {}
        self.active_claims_by_account: dict[tuple[str, str], set[str]] = defaultdict(set)
        self.claims_lock = threading.RLock()
        self.idempotency: OrderedDict[str, ClaimResponse] = OrderedDict()
        self.scheduler = AlertScheduler()
        self.released_units = 0
        for l in listings:
            if l.listing_id in self.listings:
                raise ValueError(f"duplicate listing {l.listing_id}")
            if l.vendor_id not in self.vendors:
                raise ValueError(f"{l.listing_id}: unknown vendor {l.vendor_id}")
            self.listings[l.listing_id] = l
            self._locks[l.listing_id] = threading.Lock()

    @classmethod
    def from_file(cls, path: Path) -> "Marketplace":
        raw = json.loads(path.read_text(encoding="utf-8"))
        for k in ("listings", "vendors", "charity_orgs"):
            if k not in raw:
                raise ValueError(f"{path} missing '{k}'")
        errs: list[str] = []

        def parse(model: type[BaseModel], rows: list[dict[str, Any]], label: str) -> list[Any]:
            out = []
            for i, r in enumerate(rows):
                try:
                    out.append(model.model_validate(r))
                except ValidationError as exc:
                    errs.append(f"{label}[{i}]: {exc.errors()[0]['loc']} {exc.errors()[0]['msg']}")
            return out

        listings = parse(Listing, raw["listings"], "listings")
        vendors = parse(Vendor, raw["vendors"], "vendors")
        charities = parse(CharityOrg, raw["charity_orgs"], "charity_orgs")
        if errs:
            raise ValueError(f"{len(errs)} invalid rows; first: {errs[:3]}")
        return cls(listings, vendors, charities, raw.get("metadata", {}))

    def lock(self, listing_id: str) -> threading.Lock:
        return self._locks[listing_id]

    # ---- eligibility -------------------------------------------------------
    @staticmethod
    def minutes_to_expiry(l: Listing, now: datetime) -> int:
        return int((l.freshness.expires_at - now).total_seconds() // 60)

    def base_block(self, l: Listing, now: datetime) -> str | None:
        if l.status != "ACTIVE":
            return f"LISTING_{l.status}"
        if now >= l.freshness.expires_at:
            return "EXPIRED"
        if now > l.freshness.pickup_window_end:
            return "PICKUP_WINDOW_CLOSED"
        if l.inventory.available_units <= 0:
            return "SOLD_OUT"
        return None

    def consumer_eligibility(self, l: Listing, now: datetime) -> Eligibility:
        block = self.base_block(l, now)
        if block:
            return Eligibility(allowed=False, reason=block)
        if not l.access_rules.consumer_enabled:
            return Eligibility(allowed=False, reason="NON_PROFIT_ONLY_LISTING")
        excl = l.access_rules.charity_exclusive_until
        if excl and now < excl:
            return Eligibility(allowed=False, reason=f"CHARITY_EXCLUSIVE_UNTIL_{excl.strftime('%H:%MZ')}")
        return Eligibility(allowed=True, reason=None)

    def nonprofit_eligibility(self, l: Listing, now: datetime) -> Eligibility:
        block = self.base_block(l, now)
        if block:
            return Eligibility(allowed=False, reason=block)
        if not l.access_rules.non_profit_enabled:
            return Eligibility(allowed=False, reason="CONSUMER_ONLY_LISTING")
        return Eligibility(allowed=True, reason=None)

    def verify_driver(self, l: Listing, c: NonProfitClaimant, now: datetime) -> None:
        org = self.charities.get(c.org_id)
        if org is None or not org.verified:
            raise HTTPException(403, detail={"code": "ORG_NOT_VERIFIED",
                                             "message": "Organisation is not a verified non-profit partner."})
        if c.org_id not in l.charity_pickup_authorization.authorized_org_ids:
            raise HTTPException(403, detail={"code": "ORG_NOT_AUTHORIZED_FOR_LISTING",
                                             "message": "Organisation is not authorised for this vendor's surplus."})
        if c.driver_id not in org.driver_ids:
            raise HTTPException(403, detail={"code": "DRIVER_NOT_IN_ORG",
                                             "message": "Driver is not registered to this organisation."})
        if c.signature_valid_until <= now:
            raise HTTPException(403, detail={"code": "SIGNATURE_EXPIRED", "message": "Driver authorisation expired."})
        stamp = c.signature_valid_until.astimezone(timezone.utc).replace(microsecond=0).isoformat().replace(
            "+00:00", "Z")
        msg = f"{l.listing_id}|{c.org_id}|{c.driver_id}|{stamp}".encode()
        expected = hmac.new(settings.signing_secret.encode(), msg, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(expected, c.authorization_signature):
            raise HTTPException(403, detail={"code": "SIGNATURE_INVALID",
                                             "message": "Driver pick-up authorisation signature is invalid."})

    # ---- offers ------------------------------------------------------------
    def offer(self, l: Listing, now: datetime, distance: float | None) -> Offer:
        mins = self.minutes_to_expiry(l, now)
        price, tier = dynamic_price(l.pricing, mins)
        eff = money((Decimal(1) - price / l.pricing.regular_price) * Decimal(100))
        urgency = "CRITICAL" if mins <= 30 else "HIGH" if mins <= 60 else "NORMAL"
        return Offer(
            listing_id=l.listing_id, vendor_id=l.vendor_id, vendor_name=l.vendor_name,
            venue_category=l.venue_category, city=l.city, area=l.location.area, lat=l.location.lat,
            lon=l.location.lon, distance_km=round(distance, 3) if distance is not None else None,
            package_descriptor=l.package.descriptor, contents=l.package.contents, allergens=l.package.allergens,
            dietary_tags=l.package.dietary_tags, storage=l.package.storage, est_meals=l.package.est_meals,
            currency=l.pricing.currency, regular_price=l.pricing.regular_price, current_price=price,
            effective_discount_pct=eff, price_tier=tier, minutes_to_expiry=mins,
            expires_at=l.freshness.expires_at, pickup_window_start=l.freshness.pickup_window_start,
            pickup_window_end=l.freshness.pickup_window_end,
            pickup_open_now=l.freshness.pickup_window_start <= now <= l.freshness.pickup_window_end,
            urgency=urgency,  # type: ignore[arg-type]
            available_units=l.inventory.available_units,
            consumer=self.consumer_eligibility(l, now), non_profit=self.nonprofit_eligibility(l, now),
        )

    # ---- claims ------------------------------------------------------------
    def sign_qr(self, claim_id: str, listing_id: str, qty: int, deadline: datetime) -> str:
        body = json.dumps({"c": claim_id, "l": listing_id, "q": qty, "exp": int(deadline.timestamp())},
                          separators=(",", ":")).encode()
        b64 = base64.urlsafe_b64encode(body).rstrip(b"=").decode()
        sig = hmac.new(settings.signing_secret.encode(), b64.encode(), hashlib.sha256).hexdigest()[:32]
        return f"{b64}.{sig}"

    def plan_alerts(self, claim_id: str, l: Listing, claimant_type: str, qty: int, deadline: datetime,
                    now: datetime) -> list[ScheduledAlert]:
        def mk(kind: str, audience: str, at: datetime, channel: str, message: str) -> ScheduledAlert:
            return ScheduledAlert(alert_id=f"ALT-{uuid.uuid4().hex[:10].upper()}", kind=kind,  # type: ignore[arg-type]
                                  audience=audience, send_at=at, channel=channel,  # type: ignore[arg-type]
                                  message=message)

        alerts = [mk("VENDOR_NEW_CLAIM", "VENDOR", now, "WEBHOOK",
                     f"{qty} x {l.package.descriptor} reserved by a {claimant_type.lower().replace('_', '-')} "
                     f"claimant; pickup by {deadline.strftime('%H:%M UTC')}.")]
        for offset in settings.reminder_offsets_minutes:
            at = deadline - timedelta(minutes=offset)
            if at > now:
                alerts.append(mk("PICKUP_REMINDER", "CLAIMANT", at, "PUSH",
                                 f"Pickup closes in {offset} min at {l.vendor_name} ({l.location.area})."))
        spoil_at = l.freshness.expires_at - timedelta(minutes=l.freshness.safety_margin_minutes + 10)
        if now < spoil_at < deadline:
            alerts.append(mk("SPOILAGE_WARNING", "CLAIMANT", spoil_at, "SMS",
                             f"{l.package.descriptor} is nearing its safe-to-eat limit; collect now."))
        alerts.append(mk("NO_SHOW_RELEASE", "SYSTEM", deadline, "INTERNAL",
                         "Release uncollected units back to inventory if still within safe window."))
        return sorted(alerts, key=lambda a: a.send_at)

    def claim(self, req: ClaimRequest, now: datetime) -> ClaimResponse:
        key = str(req.claim_request_id)
        with self.claims_lock:
            cached = self.idempotency.get(key)
        if cached is not None:
            return cached.model_copy(update={"idempotent_replay": True})

        l0 = self.listings.get(req.listing_id)
        if l0 is None:
            raise HTTPException(404, detail={"code": "LISTING_NOT_FOUND", "message": "Unknown listing_id."})

        c = req.claimant
        if isinstance(c, NonProfitClaimant):
            self.verify_driver(l0, c, now)
            claimant_key = f"{c.org_id}:{c.driver_id}"
        else:
            claimant_key = c.account_id
            if req.quantity > l0.inventory.max_units_per_consumer_claim and not req.allow_partial:
                raise HTTPException(422, detail={"code": "CONSUMER_QUANTITY_LIMIT",
                                                 "message": f"Consumers may claim at most "
                                                            f"{l0.inventory.max_units_per_consumer_claim} unit(s)."})

        with self.lock(req.listing_id):
            l = self.listings[req.listing_id]  # re-read under the lock
            elig = self.nonprofit_eligibility(l, now) if isinstance(c, NonProfitClaimant) \
                else self.consumer_eligibility(l, now)
            if not elig.allowed:
                reason = elig.reason or "NOT_CLAIMABLE"
                status_code = 410 if reason in ("EXPIRED", "PICKUP_WINDOW_CLOSED") else \
                    409 if reason == "SOLD_OUT" else 403
                details: dict[str, Any] = {"reason": reason}
                if reason.startswith("CHARITY_EXCLUSIVE"):
                    details["consumer_access_opens_at"] = l.access_rules.charity_exclusive_until.isoformat()  # type: ignore[union-attr]
                raise HTTPException(status_code, detail={"code": reason if not reason.startswith("CHARITY_EXCLUSIVE")
                                                         else "CHARITY_EXCLUSIVE_WINDOW",
                                                         "message": "Listing cannot be claimed right now.",
                                                         "details": details})
            if isinstance(c, ConsumerClaimant) and c.lat is not None and c.lon is not None:
                d = haversine_km(c.lat, c.lon, l.location.lat, l.location.lon)
                if d > settings.consumer_max_distance_km:
                    raise HTTPException(422, detail={"code": "OUT_OF_SERVICE_AREA",
                                                     "message": f"Listing is {d:.1f} km away (limit "
                                                                f"{settings.consumer_max_distance_km} km)."})
            if isinstance(c, ConsumerClaimant):
                with self.claims_lock:
                    active = [cid for cid in self.active_claims_by_account[(c.account_id, l.listing_id)]
                              if self.claims[cid].status == "RESERVED"]
                if len(active) >= settings.max_active_claims_per_consumer_listing:
                    raise HTTPException(409, detail={"code": "DUPLICATE_ACTIVE_CLAIM",
                                                     "message": "You already hold an active claim on this listing.",
                                                     "details": {"claim_ids": active}})
            cap = l.inventory.max_units_per_consumer_claim if isinstance(c, ConsumerClaimant) else 10_000
            want = min(req.quantity, cap)
            avail = l.inventory.available_units
            if avail < want:
                if not req.allow_partial or avail <= 0:
                    raise HTTPException(409, detail={"code": "INSUFFICIENT_STOCK",
                                                     "message": f"Only {avail} unit(s) left.",
                                                     "details": {"available_units": avail,
                                                                 "inventory_version": l.inventory.inventory_version}})
                want = avail
            mins = self.minutes_to_expiry(l, now)
            unit_price, tier = (money(l.pricing.charity_price), "CHARITY") if isinstance(c, NonProfitClaimant) \
                else dynamic_price(l.pricing, mins)
            total_due = money(unit_price * want)
            if isinstance(c, ConsumerClaimant) and total_due > 0 and not c.payment_token:
                raise HTTPException(402, detail={"code": "PAYMENT_TOKEN_REQUIRED",
                                                 "message": "A tokenised payment method is required for paid claims."})
            if isinstance(c, ConsumerClaimant):
                deadline = min(l.freshness.pickup_window_end, now + timedelta(minutes=settings.consumer_hold_minutes))
            else:
                deadline = l.freshness.pickup_window_end
            deadline = max(deadline, min(now + timedelta(minutes=5), l.freshness.pickup_window_end))
            if req.expected_pickup_at is not None:
                if req.expected_pickup_at > deadline:
                    raise HTTPException(422, detail={"code": "PICKUP_AFTER_DEADLINE",
                                                     "message": f"Pickup must happen by {deadline.isoformat()}."})
                if req.expected_pickup_at < l.freshness.pickup_window_start - timedelta(minutes=15):
                    raise HTTPException(422, detail={"code": "PICKUP_BEFORE_WINDOW",
                                                     "message": "Requested pickup is before the vendor's window."})

            # Atomic compare-and-decrement (the per-listing lock is held).
            new_inv = l.inventory.model_copy(update={
                "available_units": avail - want,
                "reserved_units": l.inventory.reserved_units + want,
                "inventory_version": l.inventory.inventory_version + 1,
            })
            self.listings[l.listing_id] = l.model_copy(update={"inventory": new_inv})

            claim_id = f"CLM-{uuid.uuid4().hex[:12].upper()}"
            token = secrets.token_urlsafe(24)
            code = f"{secrets.randbelow(10**6):06d}"
            alerts = self.plan_alerts(claim_id, l, c.type, want, deadline, now)
            claim = Claim(claim_id=claim_id, listing_id=l.listing_id, claimant_type=c.type, claimant_key=claimant_key,
                          quantity=want, status="RESERVED", lock_token_hash=hashlib.sha256(token.encode()).hexdigest(),
                          pickup_deadline=deadline, created_at=now, alerts=alerts)
            with self.claims_lock:
                self.claims[claim_id] = claim
                if isinstance(c, ConsumerClaimant):
                    self.active_claims_by_account[(c.account_id, l.listing_id)].add(claim_id)
            for a in alerts:
                self.scheduler.schedule(claim_id, a)

            subtotal_regular = money(l.pricing.regular_price * want)
            response = ClaimResponse(
                claim_id=claim_id, claim_request_id=req.claim_request_id, idempotent_replay=False,
                listing_id=l.listing_id, vendor_name=l.vendor_name, claimant_type=c.type, status="RESERVED",
                quantity_requested=req.quantity, quantity_reserved=want, partial_fill=want < req.quantity,
                price=PriceBreakdown(currency=l.pricing.currency, unit_regular_price=l.pricing.regular_price,
                                     unit_price_charged=unit_price, quantity=want, subtotal_regular=subtotal_regular,
                                     total_due=total_due, savings=money(subtotal_regular - total_due),
                                     price_tier=tier,
                                     payment_status="NOT_REQUIRED" if total_due == 0 else "AUTHORIZED_CAPTURE_ON_PICKUP"),
                pickup=PickupLock(lock_token=token, pickup_code=code,
                                  qr_payload=self.sign_qr(claim_id, l.listing_id, want, deadline),
                                  pickup_deadline=deadline, pickup_window_start=l.freshness.pickup_window_start),
                alerts_scheduled=alerts, remaining_units=new_inv.available_units,
                inventory_version=new_inv.inventory_version, minutes_to_expiry=mins, created_at=now,
            )
        with self.claims_lock:
            self.idempotency[key] = response
            while len(self.idempotency) > settings.idempotency_cache_size:
                self.idempotency.popitem(last=False)
        logger.info("CLAIM %s listing=%s type=%s qty=%d remaining=%d v%d", claim_id, l.listing_id, c.type, want,
                    new_inv.available_units, new_inv.inventory_version)
        return response

    def release_no_show(self, claim_id: str, now: datetime) -> int:
        """Return uncollected units to stock if the food is still within its safe pickup window."""
        with self.claims_lock:
            claim = self.claims.get(claim_id)
            if claim is None or claim.status != "RESERVED":
                return 0
            claim.status = "EXPIRED_NO_SHOW"
        with self.lock(claim.listing_id):
            l = self.listings[claim.listing_id]
            back_to_sale = now < l.freshness.pickup_window_end
            inv = l.inventory.model_copy(update={
                "reserved_units": max(0, l.inventory.reserved_units - claim.quantity),
                "available_units": l.inventory.available_units + (claim.quantity if back_to_sale else 0),
                "inventory_version": l.inventory.inventory_version + 1,
            })
            self.listings[l.listing_id] = l.model_copy(update={"inventory": inv})
        returned = claim.quantity if back_to_sale else 0
        self.released_units += returned
        logger.info("NO_SHOW %s listing=%s returned=%d (spoiled=%d)", claim_id, claim.listing_id, returned,
                    claim.quantity - returned)
        return returned

    def dispatch_due(self, now: datetime) -> int:
        n = 0
        for claim_id, alert in self.scheduler.due(now):
            if alert.kind == "NO_SHOW_RELEASE":
                self.release_no_show(claim_id, now)
            else:
                with self.claims_lock:
                    status = self.claims[claim_id].status if claim_id in self.claims else "UNKNOWN"
                if status != "RESERVED" and alert.audience == "CLAIMANT":
                    continue  # do not nag after pickup/cancellation
                # Integration point: FCM/APNs/SMS/webhook gateway. Delivery is logged for audit here.
                self.scheduler.sent.append({"claim_id": claim_id, "alert_id": alert.alert_id, "kind": alert.kind,
                                            "channel": alert.channel, "sent_at": now.isoformat()})
                logger.info("ALERT %s %s -> %s for %s", alert.kind, alert.channel, alert.audience, claim_id)
            n += 1
        return n


# =========================================================================== #
# Security                                                                    #
# =========================================================================== #
class RateLimiter:
    def __init__(self, per_minute: int) -> None:
        self.per_minute = per_minute
        self._w: dict[str, tuple[int, int]] = {}
        self._lock = threading.Lock()

    def hit(self, key: str) -> None:
        window = int(time.time() // 60)
        with self._lock:
            w, c = self._w.get(key, (window, 0))
            if w != window:
                w, c = window, 0
            c += 1
            self._w[key] = (w, c)
        if c > self.per_minute:
            raise HTTPException(429, detail={"code": "RATE_LIMITED", "message": "Too many requests."})


rate_limiter = RateLimiter(settings.rate_limit_per_minute)


def require_api_key(request: Request, x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None) -> str:
    if settings.require_api_key:
        if not x_api_key:
            raise HTTPException(401, detail={"code": "API_KEY_MISSING", "message": "X-API-Key header is required."})
        if not any(hmac.compare_digest(x_api_key, k) for k in settings.api_keys):
            raise HTTPException(401, detail={"code": "API_KEY_INVALID", "message": "API key is not recognised."})
    ident = x_api_key or (request.client.host if request.client else "anon")
    actor = hashlib.sha256(ident.encode()).hexdigest()[:12]
    rate_limiter.hit(actor)
    return actor


# =========================================================================== #
# App wiring                                                                  #
# =========================================================================== #
class AppState:
    market: Marketplace
    dispatcher: asyncio.Task | None = None
    started_at: datetime


state = AppState()


def load_market(path: Path) -> Marketplace:
    if not path.exists():
        if not settings.auto_generate_dataset:
            raise FileNotFoundError(f"{path} not found; run dataset_generator.py")
        logger.warning("Marketplace data missing -- generating %s", path)
        import dataset_generator

        payload = dataset_generator.build_payload(dataset_generator.DEFAULT_COUNT, dataset_generator.DEFAULT_SEED,
                                                  utcnow().replace(microsecond=0), settings.signing_secret)
        dataset_generator.write_atomic(str(path), payload)
    return Marketplace.from_file(path)


async def dispatcher_loop() -> None:
    while True:
        try:
            await asyncio.sleep(settings.dispatcher_interval_seconds)
            await asyncio.to_thread(state.market.dispatch_due, utcnow())
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("alert dispatcher iteration failed")


@asynccontextmanager
async def lifespan(_: FastAPI):
    state.market = load_market(settings.data_path)
    state.started_at = utcnow()
    if settings.signing_secret.startswith("dev-"):
        logger.warning("Demo signing secret in use -- set FOODMKT_SIGNING_SECRET in production.")
    if settings.require_api_key and "dev-foodmkt-key-change-me" in settings.api_keys:
        logger.warning("Default development API key active -- set FOODMKT_API_KEYS in production.")
    logger.info("Loaded %d listings, %d vendors, %d charities", len(state.market.listings),
                len(state.market.vendors), len(state.market.charities))
    state.dispatcher = asyncio.create_task(dispatcher_loop())
    try:
        yield
    finally:
        if state.dispatcher:
            state.dispatcher.cancel()
            try:
                await state.dispatcher
            except asyncio.CancelledError:
                pass


app = FastAPI(title=settings.app_name, version=settings.app_version, lifespan=lifespan,
              responses={401: {"model": ErrorEnvelope}, 422: {"model": ErrorEnvelope}})
app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["GET", "POST"],
                   allow_headers=["*"], expose_headers=["X-Request-ID"])


@app.middleware("http")
async def request_context(request: Request, call_next):
    rid = request.headers.get("X-Request-ID") or uuid.uuid4().hex
    request.state.request_id = rid
    t0 = time.perf_counter()
    response = await call_next(request)
    ms = (time.perf_counter() - t0) * 1000
    response.headers["X-Request-ID"] = rid
    response.headers["X-Process-Time-Ms"] = f"{ms:.2f}"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers.setdefault("Cache-Control", "no-store")
    logger.info("%s %s -> %s %.2fms rid=%s", request.method, request.url.path, response.status_code, ms, rid)
    return response


def _error(request: Request, code_status: int, code: str, message: str, details: Any = None) -> JSONResponse:
    body = ErrorEnvelope(error=ErrorBody(code=code, message=message, details=details,
                                         request_id=getattr(request.state, "request_id", None)))
    return JSONResponse(status_code=code_status, content=body.model_dump(mode="json"))


@app.exception_handler(StarletteHTTPException)
async def http_exc(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    if isinstance(exc.detail, dict):
        return _error(request, exc.status_code, exc.detail.get("code", "HTTP_ERROR"),
                      exc.detail.get("message", ""), exc.detail.get("details"))
    code = {404: "NOT_FOUND", 405: "METHOD_NOT_ALLOWED"}.get(exc.status_code, "HTTP_ERROR")
    return _error(request, exc.status_code, code, str(exc.detail))


@app.exception_handler(RequestValidationError)
async def validation_exc(request: Request, exc: RequestValidationError) -> JSONResponse:
    details = [{"loc": list(e.get("loc", [])), "msg": e.get("msg"), "type": e.get("type")} for e in exc.errors()]
    return _error(request, 422, "VALIDATION_ERROR", "Request failed validation.", details)


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled error rid=%s", getattr(request.state, "request_id", None))
    return _error(request, 500, "INTERNAL_ERROR", "An unexpected error occurred.")


@app.get("/health", tags=["ops"])
def health() -> dict[str, Any]:
    m = state.market
    now = utcnow()
    live = [l for l in m.listings.values() if m.base_block(l, now) is None]
    with m.claims_lock:
        reserved = sum(1 for c in m.claims.values() if c.status == "RESERVED")
        total_claims = len(m.claims)
    return {"status": "ok", "version": settings.app_version, "listings": len(m.listings),
            "claimable_listings": len(live), "units_available": sum(l.inventory.available_units for l in live),
            "claims_total": total_claims, "claims_reserved": reserved, "alerts_pending": m.scheduler.pending(),
            "alerts_sent": len(m.scheduler.sent), "units_returned_from_no_shows": m.released_units,
            "dispatcher_running": bool(state.dispatcher and not state.dispatcher.done()),
            "uptime_seconds": int((now - state.started_at).total_seconds())}


@app.get("/api/v1/marketplace/offers", response_model=OffersPage, tags=["marketplace"])
def offers(
    _: Annotated[str, Depends(require_api_key)],
    lat: Annotated[float | None, Query(ge=-90, le=90)] = None,
    lon: Annotated[float | None, Query(ge=-180, le=180)] = None,
    radius_km: Annotated[float | None, Query(gt=0, le=100)] = None,
    city: Annotated[str | None, Query(min_length=3, max_length=3)] = None,
    category: Annotated[list[VenueCategory] | None, Query()] = None,
    min_minutes_to_expiry: Annotated[int | None, Query(ge=0, le=7 * 24 * 60)] = None,
    max_minutes_to_expiry: Annotated[int | None, Query(ge=1, le=7 * 24 * 60)] = None,
    pickup_open_now: Annotated[bool | None, Query()] = None,
    dietary: Annotated[list[str] | None, Query(description="All tags required, e.g. VEGETARIAN")] = None,
    exclude_allergens: Annotated[list[str] | None, Query()] = None,
    storage: Annotated[list[Storage] | None, Query()] = None,
    claimant_type: Annotated[Literal["CONSUMER", "NON_PROFIT"] | None, Query()] = None,
    include_unavailable: Annotated[bool, Query()] = False,
    sort_by: Annotated[Literal["distance", "expiry", "price", "discount"], Query()] = "expiry",
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=100)] = 20,
) -> OffersPage:
    if (lat is None) != (lon is None):
        raise HTTPException(422, detail={"code": "INCOMPLETE_LOCATION", "message": "lat and lon must be supplied together"})
    if radius_km is not None and lat is None:
        raise HTTPException(422, detail={"code": "RADIUS_WITHOUT_LOCATION", "message": "radius_km requires lat/lon"})
    if sort_by == "distance" and lat is None:
        raise HTTPException(422, detail={"code": "DISTANCE_SORT_REQUIRES_LOCATION",
                                         "message": "sort_by=distance requires lat/lon"})
    if min_minutes_to_expiry is not None and max_minutes_to_expiry is not None \
            and min_minutes_to_expiry > max_minutes_to_expiry:
        raise HTTPException(422, detail={"code": "INVALID_EXPIRY_WINDOW",
                                         "message": "min_minutes_to_expiry must be <= max_minutes_to_expiry"})
    now = utcnow()
    radius = radius_km if radius_km is not None else (settings.default_radius_km if lat is not None else None)
    cats = set(category) if category else None
    diets = {d.upper() for d in dietary} if dietary else set()
    avoid = {a.upper() for a in exclude_allergens} if exclude_allergens else set()
    storages = set(storage) if storage else None
    m = state.market
    # Cheap bounding-box prefilter before exact haversine.
    if lat is not None and radius is not None:
        dlat = radius / 111.32
        dlon = radius / (111.32 * max(0.01, math.cos(math.radians(lat))))
    rows: list[Offer] = []
    for l in m.listings.values():
        if city and l.city != city.upper():
            continue
        if cats and l.venue_category not in cats:
            continue
        if storages and l.package.storage not in storages:
            continue
        if diets and not diets.issubset(set(l.package.dietary_tags)):
            continue
        if avoid and avoid.intersection(l.package.allergens):
            continue
        dist = None
        if lat is not None and lon is not None:
            if radius is not None and (abs(l.location.lat - lat) > dlat or abs(l.location.lon - lon) > dlon):
                continue
            dist = haversine_km(lat, lon, l.location.lat, l.location.lon)
            if radius is not None and dist > radius:
                continue
        mins = m.minutes_to_expiry(l, now)
        if min_minutes_to_expiry is not None and mins < min_minutes_to_expiry:
            continue
        if max_minutes_to_expiry is not None and mins > max_minutes_to_expiry:
            continue
        o = m.offer(l, now, dist)
        if pickup_open_now is not None and o.pickup_open_now != pickup_open_now:
            continue
        if not include_unavailable:
            if claimant_type == "CONSUMER" and not o.consumer.allowed:
                continue
            if claimant_type == "NON_PROFIT" and not o.non_profit.allowed:
                continue
            if claimant_type is None and not (o.consumer.allowed or o.non_profit.allowed):
                continue
        rows.append(o)

    if sort_by == "distance":
        rows.sort(key=lambda o: (o.distance_km, o.minutes_to_expiry))
    elif sort_by == "price":
        rows.sort(key=lambda o: (o.current_price, o.minutes_to_expiry))
    elif sort_by == "discount":
        rows.sort(key=lambda o: (-o.effective_discount_pct, o.minutes_to_expiry))
    else:
        rows.sort(key=lambda o: (o.minutes_to_expiry, o.distance_km if o.distance_km is not None else 0))
    total = len(rows)
    start = (page - 1) * page_size
    return OffersPage(
        evaluated_at=now, data=rows[start:start + page_size], page=page, page_size=page_size, total_items=total,
        total_pages=math.ceil(total / page_size) if total else 0,
        filters_applied={"lat": lat, "lon": lon, "radius_km": radius, "city": city,
                         "category": sorted(c.value for c in cats) if cats else None,
                         "min_minutes_to_expiry": min_minutes_to_expiry,
                         "max_minutes_to_expiry": max_minutes_to_expiry, "pickup_open_now": pickup_open_now,
                         "dietary": sorted(diets) or None, "exclude_allergens": sorted(avoid) or None,
                         "storage": sorted(s.value for s in storages) if storages else None,
                         "claimant_type": claimant_type, "include_unavailable": include_unavailable,
                         "sort_by": sort_by},
    )


@app.post("/api/v1/marketplace/claim", response_model=ClaimResponse, tags=["marketplace"])
def claim(req: ClaimRequest, _: Annotated[str, Depends(require_api_key)]) -> ClaimResponse:
    return state.market.claim(req, utcnow())


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000)
