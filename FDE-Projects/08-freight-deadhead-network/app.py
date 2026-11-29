"""
app.py -- Deadhead-Reduction Freight Network (matching + proof-of-delivery)
===========================================================================

FastAPI + Pydantic v2 microservice for a peer-to-peer freight network of
independent owner-operators.

1. **Corridor matching** (``GET /api/v1/freight/match-loads``). A driver
   heading from A to B (often home, which would otherwise be an empty
   "deadhead" run) gets posted loads whose pickup and drop-off both lie inside
   a corridor around the A→B great-circle path, in the right order. Loads must
   fit the vehicle's payload, volume and equipment, and must be reachable
   inside their time windows. The service ranks loads by revenue per detour
   kilometre and deadhead reduction, and proposes a greedy multi-stop plan
   that respects on-board capacity at every stop.
2. **Proof of delivery** (``POST /api/v1/freight/proof-of-delivery``). It
   verifies the carrier and driver, the HMAC-derived validation token, a GPS
   fix inside the drop-off geofence, photo evidence (rejecting hashes reused
   across shipments) and the consignee signature. It then completes the
   delivery loop and computes settlement: linehaul, fuel surcharge,
   accessorials, detention, late penalty, platform and quick-pay fees, and the
   payment date.

GET /health reports liveness and network totals.
"""

import hashlib
import hmac
import json
import logging
import math
import threading
import time
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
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
EARTH_R_KM = 6371.0088
CENT = Decimal("0.01")
ZERO = Decimal("0.00")


# =========================================================================== #
# Configuration                                                               #
# =========================================================================== #
class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="FREIGHT_", env_file=".env", extra="ignore")

    app_name: str = "Deadhead-Reduction Freight Network"
    app_version: str = "1.0.0"
    log_level: str = "INFO"
    ledger_path: Path = BASE_DIR / "freight_logistics_ledger.json"
    auto_generate_dataset: bool = True

    require_api_key: bool = True
    api_keys: list[str] = Field(default_factory=lambda: ["dev-freight-key-change-me"])
    pod_secret: str = Field(default="dev-freight-pod-secret-change-me", min_length=16)
    rate_limit_per_minute: int = Field(default=1200, ge=1)
    cors_origins: list[str] = Field(default_factory=lambda: ["*"])

    circuity_factor: float = Field(default=1.18, ge=1.0, le=2.0)
    avg_speed_kmh: float = Field(default=72.0, gt=10, le=120)
    pickup_dwell_minutes: int = Field(default=60, ge=0, le=600)
    default_corridor_km: float = Field(default=30.0, gt=0, le=300)
    max_multi_stop_loads: int = Field(default=3, ge=1, le=6)
    gps_max_accuracy_m: float = Field(default=150.0, gt=0)
    future_skew_seconds: int = Field(default=180, ge=0)
    photo_min_bytes: int = Field(default=20_000, ge=1)
    photo_max_bytes: int = Field(default=25_000_000, ge=1)
    photo_time_slack_minutes: int = Field(default=20, ge=0)
    platform_fee_pct: Decimal = Field(default=Decimal("8.00"), ge=0, le=50)
    quickpay_fee_pct: Decimal = Field(default=Decimal("2.00"), ge=0, le=10)
    standard_payment_terms_days: int = Field(default=30, ge=0, le=120)
    detention_max_hours: int = Field(default=8, ge=0, le=48)
    idempotency_cache_size: int = Field(default=50_000, ge=100)


settings = Settings()
logging.basicConfig(level=getattr(logging, settings.log_level.upper(), logging.INFO),
                    format="%(asctime)s %(levelname)s [%(name)s] %(message)s")
logger = logging.getLogger("freight")


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def money(x: Decimal) -> Decimal:
    return x.quantize(CENT, rounding=ROUND_HALF_UP)


# =========================================================================== #
# Geodesy                                                                     #
# =========================================================================== #
def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    h = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 2 * EARTH_R_KM * math.asin(min(1.0, math.sqrt(h)))


def bearing_rad(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    return math.atan2(math.sin(dl) * math.cos(p2), math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl))


def cross_along_km(o: tuple[float, float], d: tuple[float, float], p: tuple[float, float]) -> tuple[float, float]:
    """Signed cross-track and along-track distance of P relative to the great circle O→D."""
    d13 = haversine_km(o[0], o[1], p[0], p[1]) / EARTH_R_KM
    if d13 == 0:
        return 0.0, 0.0
    t13 = bearing_rad(o[0], o[1], p[0], p[1])
    t12 = bearing_rad(o[0], o[1], d[0], d[1])
    xt = math.asin(max(-1.0, min(1.0, math.sin(d13) * math.sin(t13 - t12))))
    cos_ratio = math.cos(d13) / max(1e-12, math.cos(xt))
    at = math.acos(max(-1.0, min(1.0, cos_ratio)))
    if math.cos(t13 - t12) < 0:
        at = -at
    return xt * EARTH_R_KM, at * EARTH_R_KM


def road_km(a: tuple[float, float], b: tuple[float, float]) -> float:
    return haversine_km(a[0], a[1], b[0], b[1]) * settings.circuity_factor


# =========================================================================== #
# Dataset models                                                              #
# =========================================================================== #
class VehicleType(str, Enum):
    CARGO_VAN = "CARGO_VAN"
    BOX_TRUCK_16FT = "BOX_TRUCK_16FT"
    BOX_TRUCK_26FT = "BOX_TRUCK_26FT"
    REEFER_26FT = "REEFER_26FT"
    FLATBED_48FT = "FLATBED_48FT"
    DRY_VAN_53FT = "DRY_VAN_53FT"


# Which equipment classes a vehicle can legitimately serve (enclosed vans can take smaller van
# loads; reefers can run dry freight; flatbeds only flatbed freight).
EQUIPMENT_COMPAT: dict[VehicleType, set[VehicleType]] = {
    VehicleType.CARGO_VAN: {VehicleType.CARGO_VAN},
    VehicleType.BOX_TRUCK_16FT: {VehicleType.CARGO_VAN, VehicleType.BOX_TRUCK_16FT},
    VehicleType.BOX_TRUCK_26FT: {VehicleType.CARGO_VAN, VehicleType.BOX_TRUCK_16FT, VehicleType.BOX_TRUCK_26FT},
    VehicleType.REEFER_26FT: {VehicleType.REEFER_26FT, VehicleType.BOX_TRUCK_16FT, VehicleType.BOX_TRUCK_26FT,
                              VehicleType.CARGO_VAN},
    VehicleType.FLATBED_48FT: {VehicleType.FLATBED_48FT},
    VehicleType.DRY_VAN_53FT: {VehicleType.DRY_VAN_53FT, VehicleType.BOX_TRUCK_26FT, VehicleType.BOX_TRUCK_16FT,
                               VehicleType.CARGO_VAN},
}


class ShipmentStatus(str, Enum):
    POSTED = "POSTED"
    ASSIGNED = "ASSIGNED"
    IN_TRANSIT = "IN_TRANSIT"
    DELIVERED = "DELIVERED"
    SETTLED = "SETTLED"
    CANCELLED = "CANCELLED"


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Load(_M):
    load_class: Literal["LTL", "PARTIAL", "FTL"]
    nmfc_class: str
    commodity: str
    weight_kg: int = Field(gt=0, le=40_000)
    volume_m3: float = Field(gt=0, le=150)
    pallet_count: int = Field(ge=1, le=60)
    hazmat: bool
    temperature_controlled: bool
    temp_range_c: list[int] | None
    declared_value_usd: int = Field(ge=0)


class EquipmentRequired(_M):
    vehicle_type: VehicleType
    max_freight_volume_m3: float = Field(gt=0)
    max_freight_weight_kg: int = Field(gt=0)
    hazmat_endorsement: bool


class Stop(_M):
    facility_id: str
    city: str
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    geofence_radius_m: float = Field(gt=0, le=5000)
    window_start: datetime
    window_end: datetime

    @model_validator(mode="after")
    def _window(self) -> "Stop":
        if self.window_end <= self.window_start:
            raise ValueError("window_end must be after window_start")
        return self


class VehicleCapacity(_M):
    vehicle_type: VehicleType
    max_payload_kg: int
    max_volume_m3: float
    utilisation_weight_pct: float
    utilisation_volume_pct: float


class Ping(_M):
    lat: float
    lon: float
    speed_kmh: float
    heading_deg: int
    at: datetime


class Telemetry(_M):
    carrier_id: str
    driver_id_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    vehicle_id: str
    last_ping: Ping
    eld_status: Literal["OFF_DUTY", "ON_DUTY", "DRIVING", "SLEEPER"]
    hos_drive_minutes_remaining: int = Field(ge=0, le=840)
    telematics_provider: str


class Milestone(_M):
    type: Literal["POSTED", "ASSIGNED", "ARRIVED_PICKUP", "DEPARTED_PICKUP", "ARRIVED_DROPOFF", "DELIVERED",
                  "SETTLED"]
    at: datetime


class Payout(_M):
    currency: Literal["USD"]
    rate_per_km: Decimal = Field(gt=0)
    demand_multiplier: Decimal = Field(gt=0)
    linehaul_amount: Decimal = Field(gt=0)
    fuel_surcharge_pct: Decimal = Field(ge=0, le=60)
    detention_free_minutes: int = Field(ge=0)
    detention_rate_per_hour: Decimal = Field(ge=0)
    late_penalty_pct_per_hour: Decimal = Field(ge=0, le=100)
    late_penalty_cap_pct: Decimal = Field(ge=0, le=100)
    accessorials_authorized: list[str]
    accessorial_rates: dict[str, Decimal]


class ProofOfDeliveryPolicy(_M):
    photo_required: bool
    min_photos: int = Field(ge=0, le=20)
    signature_required: bool
    challenge_nonce: str | None
    validation_token_sha256: str | None
    issued_token_demo_only: str | None


class Shipment(_M):
    shipment_id: str = Field(pattern=r"^SHP-\d{8}$")
    status: ShipmentStatus
    load: Load
    equipment_required: EquipmentRequired
    pickup: Stop
    dropoff: Stop
    loaded_distance_km: float = Field(gt=0)
    vehicle_capacity: VehicleCapacity | None
    carrier_telemetry: Telemetry | None
    milestones: list[Milestone]
    payout: Payout
    proof_of_delivery: ProofOfDeliveryPolicy
    settlement: dict[str, Any] | None = None


class Vehicle(_M):
    vehicle_id: str
    vehicle_type: VehicleType
    max_payload_kg: int
    max_volume_m3: float
    max_pallets: int
    temperature_controlled: bool
    liftgate: bool


class Carrier(_M):
    carrier_id: str
    legal_name: str
    usdot_number: str
    mc_number: str
    driver_id_hash: str
    home_base: dict[str, Any]
    vehicle: Vehicle
    endorsements: list[str]
    insurance_cargo_limit_usd: int
    quickpay_enrolled: bool
    safety_rating: Literal["SATISFACTORY", "CONDITIONAL", "UNSATISFACTORY", "UNRATED"]
    active: bool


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


class LoadMatch(BaseModel):
    shipment_id: str
    commodity: str
    load_class: str
    equipment_required: VehicleType
    weight_kg: int
    volume_m3: float
    pallet_count: int
    hazmat: bool
    temperature_controlled: bool
    pickup_city: str
    pickup_lat: float
    pickup_lon: float
    dropoff_city: str
    dropoff_lat: float
    dropoff_lon: float
    pickup_window_start: datetime
    pickup_window_end: datetime
    dropoff_window_end: datetime
    pickup_offset_km: float
    dropoff_offset_km: float
    corridor_position_pickup: float
    corridor_position_dropoff: float
    deadhead_km: float
    loaded_km: float
    detour_km: float
    eta_pickup: datetime
    eta_dropoff: datetime
    wait_minutes_at_pickup: int
    estimated_payout: Decimal
    revenue_per_detour_km: Decimal
    revenue_per_total_km: Decimal
    empty_km_before: float
    empty_km_after: float
    deadhead_reduction_pct: float
    weight_utilisation_pct: float
    volume_utilisation_pct: float
    score: float


class PlanStop(BaseModel):
    sequence: int
    shipment_id: str
    action: Literal["PICKUP", "DROPOFF"]
    city: str
    lat: float
    lon: float
    eta: datetime
    window_start: datetime
    window_end: datetime
    on_board_weight_kg: int
    on_board_volume_m3: float


class MultiStopPlan(BaseModel):
    shipment_ids: list[str]
    stops: list[PlanStop]
    total_route_km: float
    baseline_km: float
    detour_km: float
    total_payout: Decimal
    revenue_per_total_km: Decimal
    peak_weight_utilisation_pct: float
    peak_volume_utilisation_pct: float
    arrives_destination_at: datetime


class MatchResponse(BaseModel):
    evaluated_at: datetime
    corridor: dict[str, Any]
    vehicle: dict[str, Any]
    data: list[LoadMatch]
    multi_stop_plan: MultiStopPlan | None
    page: int
    page_size: int
    total_items: int
    total_pages: int
    rejected_summary: dict[str, int]


class GpsFix(_M):
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    accuracy_m: float = Field(gt=0, le=5000)


class PhotoEvidence(_M):
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    captured_at: datetime
    content_type: Literal["image/jpeg", "image/heic", "image/png", "image/webp"]
    size_bytes: int = Field(gt=0)
    kind: Literal["FREIGHT_AT_DOCK", "BOL_SIGNED", "SEAL", "DAMAGE", "OTHER"] = "FREIGHT_AT_DOCK"

    @field_validator("captured_at")
    @classmethod
    def _aware(cls, v: datetime) -> datetime:
        if v.tzinfo is None:
            raise ValueError("captured_at must include a timezone offset")
        return v.astimezone(timezone.utc)


class SignatureCapture(_M):
    signer_name: str = Field(min_length=2, max_length=80)
    signer_role: Literal["CONSIGNEE", "RECEIVING_CLERK", "SECURITY", "OTHER"] = "RECEIVING_CLERK"
    signature_vector: str = Field(min_length=64, max_length=200_000,
                                  description="Base64 or SVG path data of the signature strokes")
    signed_at: datetime

    @field_validator("signed_at")
    @classmethod
    def _aware(cls, v: datetime) -> datetime:
        if v.tzinfo is None:
            raise ValueError("signed_at must include a timezone offset")
        return v.astimezone(timezone.utc)


class DeliveryException(_M):
    code: Literal["SHORTAGE", "OVERAGE", "DAMAGE", "REFUSED", "TEMP_EXCURSION", "SEAL_BROKEN"]
    pieces_affected: int = Field(ge=0, le=1000)
    note: str | None = Field(default=None, max_length=500)


class AccessorialClaim(_M):
    code: Literal["LIFTGATE", "INSIDE_DELIVERY", "LUMPER", "RESIDENTIAL", "APPOINTMENT"]
    quantity: int = Field(default=1, ge=1, le=10)


class ProofOfDeliveryRequest(_M):
    pod_id: uuid.UUID
    shipment_id: str = Field(pattern=r"^SHP-\d{8}$")
    carrier_id: str = Field(pattern=r"^CAR-[0-9A-F]{8}$")
    driver_id_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    validation_token: str = Field(min_length=20, max_length=128)
    arrived_at: datetime
    delivered_at: datetime
    gps: GpsFix
    photos: list[PhotoEvidence] = Field(default_factory=list, max_length=20)
    signature: SignatureCapture | None = None
    pieces_delivered: int = Field(ge=0, le=1000)
    exceptions: list[DeliveryException] = Field(default_factory=list, max_length=10)
    accessorial_claims: list[AccessorialClaim] = Field(default_factory=list, max_length=10)

    @field_validator("arrived_at", "delivered_at")
    @classmethod
    def _aware(cls, v: datetime) -> datetime:
        if v.tzinfo is None:
            raise ValueError("timestamps must include a timezone offset")
        return v.astimezone(timezone.utc)

    @model_validator(mode="after")
    def _order(self) -> "ProofOfDeliveryRequest":
        if self.delivered_at < self.arrived_at:
            raise ValueError("delivered_at must not precede arrived_at")
        shas = [p.sha256 for p in self.photos]
        if len(shas) != len(set(shas)):
            raise ValueError("duplicate photo hashes in the same submission")
        return self


class SettlementLine(BaseModel):
    code: str
    description: str
    amount: Decimal


class Settlement(BaseModel):
    settlement_id: str
    currency: str
    lines: list[SettlementLine]
    gross_amount: Decimal
    platform_fee: Decimal
    quickpay_fee: Decimal
    net_payout: Decimal
    status: Literal["SCHEDULED", "ON_HOLD_CLAIMS_REVIEW"]
    hold_reasons: list[str]
    payment_method: Literal["QUICKPAY", "STANDARD_TERMS"]
    scheduled_payment_date: str


class VerificationReport(BaseModel):
    token_valid: bool
    carrier_match: bool
    driver_match: bool
    geofence_distance_m: float
    geofence_radius_m: float
    inside_geofence: bool
    gps_accuracy_m: float
    photos_verified: int
    signature_verified: bool
    on_time: bool
    minutes_late: int
    dwell_minutes: int


class ProofOfDeliveryResponse(BaseModel):
    pod_id: uuid.UUID
    idempotent_replay: bool
    shipment_id: str
    previous_status: ShipmentStatus
    status: ShipmentStatus
    verification: VerificationReport
    exceptions: list[DeliveryException]
    settlement: Settlement
    pod_receipt_hash: str
    processed_at: datetime


# =========================================================================== #
# Network store                                                               #
# =========================================================================== #
class Network:
    def __init__(self, shipments: list[Shipment], carriers: list[Carrier], metadata: dict[str, Any]) -> None:
        self.metadata = metadata
        self.shipments: dict[str, Shipment] = {}
        self.carriers = {c.carrier_id: c for c in carriers}
        self._locks: dict[str, threading.Lock] = {}
        self.photo_registry: dict[str, str] = {}  # sha256 -> shipment_id (fraud: reused evidence)
        self.registry_lock = threading.Lock()
        self.idempotency: OrderedDict[str, ProofOfDeliveryResponse] = OrderedDict()
        self.idem_lock = threading.Lock()
        for s in shipments:
            if s.shipment_id in self.shipments:
                raise ValueError(f"duplicate shipment {s.shipment_id}")
            if s.carrier_telemetry and s.carrier_telemetry.carrier_id not in self.carriers:
                raise ValueError(f"{s.shipment_id}: unknown carrier {s.carrier_telemetry.carrier_id}")
            self.shipments[s.shipment_id] = s
            self._locks[s.shipment_id] = threading.Lock()

    @classmethod
    def from_file(cls, path: Path) -> "Network":
        raw = json.loads(path.read_text(encoding="utf-8"))
        for k in ("shipments", "carriers"):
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

        shipments = parse(Shipment, raw["shipments"], "shipments")
        carriers = parse(Carrier, raw["carriers"], "carriers")
        if errs:
            raise ValueError(f"{len(errs)} invalid rows; first: {errs[:3]}")
        return cls(shipments, carriers, raw.get("metadata", {}))

    def lock(self, shipment_id: str) -> threading.Lock:
        return self._locks[shipment_id]


# =========================================================================== #
# Matching engine                                                             #
# =========================================================================== #
class MatchingEngine:
    def __init__(self, net: Network) -> None:
        self.net = net

    @staticmethod
    def estimated_payout(s: Shipment) -> Decimal:
        p = s.payout
        return money(p.linehaul_amount * (Decimal(1) + p.fuel_surcharge_pct / Decimal(100)))

    def candidates(self, origin: tuple[float, float], dest: tuple[float, float], width: float,
                   vtype: VehicleType, payload: int, volume: float, hazmat_ok: bool, depart: datetime,
                   max_detour: float | None, hos_minutes: int | None) -> tuple[list[tuple[LoadMatch, Shipment]], dict[str, int]]:
        baseline = road_km(origin, dest)
        route_len = haversine_km(origin[0], origin[1], dest[0], dest[1])
        allowed_equipment = EQUIPMENT_COMPAT[vtype]
        rejected = {"NOT_POSTED": 0, "EQUIPMENT": 0, "CAPACITY": 0, "HAZMAT": 0, "OFF_CORRIDOR": 0,
                    "WRONG_DIRECTION": 0, "PICKUP_WINDOW": 0, "DROPOFF_WINDOW": 0, "DETOUR": 0, "HOURS_OF_SERVICE": 0}
        out: list[tuple[LoadMatch, Shipment]] = []
        speed = settings.avg_speed_kmh
        for s in self.net.shipments.values():
            if s.status != ShipmentStatus.POSTED:
                rejected["NOT_POSTED"] += 1
                continue
            if s.equipment_required.vehicle_type not in allowed_equipment:
                rejected["EQUIPMENT"] += 1
                continue
            if s.load.weight_kg > payload or s.load.volume_m3 > volume:
                rejected["CAPACITY"] += 1
                continue
            if s.load.hazmat and not hazmat_ok:
                rejected["HAZMAT"] += 1
                continue
            p = (s.pickup.lat, s.pickup.lon)
            d = (s.dropoff.lat, s.dropoff.lon)
            xt_p, at_p = cross_along_km(origin, dest, p)
            xt_d, at_d = cross_along_km(origin, dest, d)
            if abs(xt_p) > width or abs(xt_d) > width or at_p < -width or at_d > route_len + width:
                rejected["OFF_CORRIDOR"] += 1
                continue
            if at_p >= at_d:
                rejected["WRONG_DIRECTION"] += 1
                continue
            deadhead = road_km(origin, p)
            tail = road_km(d, dest)
            loaded = s.loaded_distance_km
            trip = deadhead + loaded + tail
            detour = trip - baseline
            if max_detour is not None and detour > max_detour:
                rejected["DETOUR"] += 1
                continue
            eta_p = depart + timedelta(hours=deadhead / speed)
            if eta_p > s.pickup.window_end:
                rejected["PICKUP_WINDOW"] += 1
                continue
            start_load = max(eta_p, s.pickup.window_start)
            wait = int((start_load - eta_p).total_seconds() // 60)
            eta_d = start_load + timedelta(minutes=settings.pickup_dwell_minutes) + timedelta(hours=loaded / speed)
            if eta_d > s.dropoff.window_end:
                rejected["DROPOFF_WINDOW"] += 1
                continue
            drive_minutes = (deadhead + loaded) / speed * 60
            if hos_minutes is not None and drive_minutes > hos_minutes:
                rejected["HOURS_OF_SERVICE"] += 1
                continue
            payout = self.estimated_payout(s)
            rpdk = money(payout / Decimal(str(max(detour, 1.0))))
            rptk = money(payout / Decimal(str(max(trip, 1.0))))
            empty_after = deadhead + tail
            reduction = max(0.0, 1 - empty_after / baseline) if baseline > 0 else 0.0
            w_util = s.load.weight_kg / payload
            v_util = s.load.volume_m3 / volume
            # Composite score: earnings per added km (normalised to ~3 USD/km), empty-km reduction, fill.
            score = 0.5 * min(1.0, float(rpdk) / 3.0) + 0.3 * reduction + 0.2 * max(w_util, v_util)
            out.append((LoadMatch(
                shipment_id=s.shipment_id, commodity=s.load.commodity, load_class=s.load.load_class,
                equipment_required=s.equipment_required.vehicle_type, weight_kg=s.load.weight_kg,
                volume_m3=s.load.volume_m3, pallet_count=s.load.pallet_count, hazmat=s.load.hazmat,
                temperature_controlled=s.load.temperature_controlled, pickup_city=s.pickup.city,
                pickup_lat=s.pickup.lat, pickup_lon=s.pickup.lon, dropoff_city=s.dropoff.city,
                dropoff_lat=s.dropoff.lat, dropoff_lon=s.dropoff.lon, pickup_window_start=s.pickup.window_start,
                pickup_window_end=s.pickup.window_end, dropoff_window_end=s.dropoff.window_end,
                pickup_offset_km=round(abs(xt_p), 2), dropoff_offset_km=round(abs(xt_d), 2),
                corridor_position_pickup=round(at_p / route_len, 4) if route_len else 0.0,
                corridor_position_dropoff=round(at_d / route_len, 4) if route_len else 0.0,
                deadhead_km=round(deadhead, 1), loaded_km=round(loaded, 1), detour_km=round(detour, 1),
                eta_pickup=eta_p, eta_dropoff=eta_d, wait_minutes_at_pickup=wait, estimated_payout=payout,
                revenue_per_detour_km=rpdk, revenue_per_total_km=rptk, empty_km_before=round(baseline, 1),
                empty_km_after=round(empty_after, 1), deadhead_reduction_pct=round(100 * reduction, 1),
                weight_utilisation_pct=round(100 * w_util, 1), volume_utilisation_pct=round(100 * v_util, 1),
                score=round(score, 4)), s))
        return out, rejected

    def multi_stop(self, origin: tuple[float, float], dest: tuple[float, float], ranked: list[tuple[LoadMatch, Shipment]],
                   payload: int, volume: float, depart: datetime) -> MultiStopPlan | None:
        """Greedy bundle: add the next-best load if every stop stays on time and on-board capacity holds."""
        if not ranked:
            return None
        baseline = road_km(origin, dest)
        chosen: list[tuple[LoadMatch, Shipment]] = []
        best_plan: MultiStopPlan | None = None
        for cand in ranked:
            if len(chosen) >= settings.max_multi_stop_loads:
                break
            trial = chosen + [cand]
            plan = self._simulate(origin, dest, trial, payload, volume, depart, baseline)
            if plan is not None:
                chosen = trial
                best_plan = plan
        return best_plan

    def _simulate(self, origin: tuple[float, float], dest: tuple[float, float],
                  loads: list[tuple[LoadMatch, Shipment]], payload: int, volume: float, depart: datetime,
                  baseline: float) -> MultiStopPlan | None:
        events: list[tuple[float, int, str, Shipment]] = []
        for m, s in loads:
            events.append((m.corridor_position_pickup, 0, "PICKUP", s))
            events.append((m.corridor_position_dropoff, 1, "DROPOFF", s))
        events.sort(key=lambda e: (e[0], e[1]))
        pos = origin
        t = depart
        km = 0.0
        w = 0
        v = 0.0
        peak_w = 0
        peak_v = 0.0
        stops: list[PlanStop] = []
        picked: set[str] = set()
        for seq, (_, _, action, s) in enumerate(events, start=1):
            stop = s.pickup if action == "PICKUP" else s.dropoff
            target = (stop.lat, stop.lon)
            leg = road_km(pos, target)
            km += leg
            t = t + timedelta(hours=leg / settings.avg_speed_kmh)
            if t > stop.window_end:
                return None
            t = max(t, stop.window_start)
            if action == "PICKUP":
                w += s.load.weight_kg
                v += s.load.volume_m3
                picked.add(s.shipment_id)
                if w > payload or v > volume:
                    return None
            else:
                if s.shipment_id not in picked:
                    return None
                w -= s.load.weight_kg
                v -= s.load.volume_m3
            peak_w = max(peak_w, w)
            peak_v = max(peak_v, v)
            stops.append(PlanStop(sequence=seq, shipment_id=s.shipment_id, action=action,  # type: ignore[arg-type]
                                  city=stop.city, lat=stop.lat, lon=stop.lon, eta=t, window_start=stop.window_start,
                                  window_end=stop.window_end, on_board_weight_kg=w, on_board_volume_m3=round(v, 2)))
            t = t + timedelta(minutes=settings.pickup_dwell_minutes)
            pos = target
        km += road_km(pos, dest)
        t = t + timedelta(hours=road_km(pos, dest) / settings.avg_speed_kmh)
        total_payout = money(sum((self.estimated_payout(s) for _, s in loads), ZERO))
        return MultiStopPlan(
            shipment_ids=[s.shipment_id for _, s in loads], stops=stops, total_route_km=round(km, 1),
            baseline_km=round(baseline, 1), detour_km=round(km - baseline, 1), total_payout=total_payout,
            revenue_per_total_km=money(total_payout / Decimal(str(max(km, 1.0)))),
            peak_weight_utilisation_pct=round(100 * peak_w / payload, 1),
            peak_volume_utilisation_pct=round(100 * peak_v / volume, 1), arrives_destination_at=t)


# =========================================================================== #
# Proof-of-delivery & settlement                                              #
# =========================================================================== #
def reject(code_status: int, code: str, message: str, details: Any = None) -> HTTPException:
    return HTTPException(code_status, detail={"code": code, "message": message, "details": details})


def add_business_days(d: datetime, days: int) -> datetime:
    out = d
    added = 0
    while added < days:
        out += timedelta(days=1)
        if out.weekday() < 5:
            added += 1
    return out


class DeliveryEngine:
    def __init__(self, net: Network) -> None:
        self.net = net

    def settle(self, s: Shipment, carrier: Carrier, req: ProofOfDeliveryRequest, minutes_late: int,
               dwell_minutes: int, exceptions: list[DeliveryException], now: datetime) -> Settlement:
        p = s.payout
        lines: list[SettlementLine] = []
        linehaul = money(p.linehaul_amount)
        lines.append(SettlementLine(code="LINEHAUL", description=f"{s.loaded_distance_km:.1f} km loaded @ rate card",
                                    amount=linehaul))
        fuel = money(linehaul * p.fuel_surcharge_pct / Decimal(100))
        lines.append(SettlementLine(code="FUEL_SURCHARGE", description=f"{p.fuel_surcharge_pct}% of linehaul",
                                    amount=fuel))
        billable_min = max(0, dwell_minutes - p.detention_free_minutes)
        if billable_min > 0 and p.detention_rate_per_hour > 0:
            quarter_hours = math.ceil(billable_min / 15)  # billed in started 15-minute increments
            hours = min(Decimal(settings.detention_max_hours), Decimal(quarter_hours) / Decimal(4))
            lines.append(SettlementLine(code="DETENTION",
                                        description=f"{dwell_minutes} min on site; {p.detention_free_minutes} free; "
                                                    f"{hours} h billable", amount=money(hours * p.detention_rate_per_hour)))
        for claim in req.accessorial_claims:
            if claim.code not in p.accessorials_authorized:
                lines.append(SettlementLine(code=f"ACCESSORIAL_{claim.code}",
                                            description="Not authorised on this tender; submitted for review",
                                            amount=ZERO))
                continue
            rate = p.accessorial_rates.get(claim.code, ZERO)
            lines.append(SettlementLine(code=f"ACCESSORIAL_{claim.code}", description=f"{claim.quantity} x {rate}",
                                        amount=money(rate * claim.quantity)))
        if minutes_late > 0:
            started_hours = math.ceil(minutes_late / 60)
            pct = min(p.late_penalty_cap_pct, p.late_penalty_pct_per_hour * started_hours)
            lines.append(SettlementLine(code="LATE_PENALTY",
                                        description=f"{minutes_late} min after window; {pct}% of linehaul",
                                        amount=-money(linehaul * pct / Decimal(100))))
        gross = money(sum((l.amount for l in lines), ZERO))
        platform_fee = money(gross * settings.platform_fee_pct / Decimal(100))
        quickpay = carrier.quickpay_enrolled
        qp_fee = money(gross * settings.quickpay_fee_pct / Decimal(100)) if quickpay else ZERO
        net = money(gross - platform_fee - qp_fee)
        hold = [f"{e.code} ({e.pieces_affected} pcs)" for e in exceptions
                if e.code in ("DAMAGE", "SHORTAGE", "REFUSED", "TEMP_EXCURSION", "SEAL_BROKEN")]
        status = "ON_HOLD_CLAIMS_REVIEW" if hold else "SCHEDULED"
        pay_date = add_business_days(now, 1) if quickpay else now + timedelta(days=settings.standard_payment_terms_days)
        return Settlement(
            settlement_id=f"STL-{uuid.uuid4().hex[:12].upper()}", currency=p.currency, lines=lines,
            gross_amount=gross, platform_fee=platform_fee, quickpay_fee=qp_fee, net_payout=net,
            status=status,  # type: ignore[arg-type]
            hold_reasons=hold, payment_method="QUICKPAY" if quickpay else "STANDARD_TERMS",
            scheduled_payment_date=pay_date.date().isoformat())

    def process(self, req: ProofOfDeliveryRequest, now: datetime) -> ProofOfDeliveryResponse:
        key = str(req.pod_id)
        with self.net.idem_lock:
            cached = self.net.idempotency.get(key)
        if cached is not None:
            return cached.model_copy(update={"idempotent_replay": True})
        if req.shipment_id not in self.net.shipments:
            raise reject(404, "SHIPMENT_NOT_FOUND", "Unknown shipment_id.")

        with self.net.lock(req.shipment_id):
            s = self.net.shipments[req.shipment_id]
            prev = s.status
            if s.status in (ShipmentStatus.DELIVERED, ShipmentStatus.SETTLED):
                raise reject(409, "ALREADY_DELIVERED", "Proof of delivery was already accepted for this shipment.")
            if s.status not in (ShipmentStatus.IN_TRANSIT, ShipmentStatus.ASSIGNED):
                raise reject(409, "INVALID_STATE", f"Shipment is {s.status.value}; delivery cannot be recorded.")
            tel = s.carrier_telemetry
            if tel is None:
                raise reject(409, "NO_CARRIER_ASSIGNED", "Shipment has no assigned carrier.")
            carrier = self.net.carriers[tel.carrier_id]
            carrier_match = hmac.compare_digest(req.carrier_id, tel.carrier_id)
            driver_match = hmac.compare_digest(req.driver_id_hash, tel.driver_id_hash)
            if not carrier_match:
                raise reject(403, "CARRIER_MISMATCH", "Submitting carrier is not assigned to this shipment.")
            if not driver_match:
                raise reject(403, "DRIVER_MISMATCH", "Driver identity does not match the dispatched driver.")
            expected = s.proof_of_delivery.validation_token_sha256
            token_ok = expected is not None and hmac.compare_digest(
                hashlib.sha256(req.validation_token.encode()).hexdigest(), expected)
            if not token_ok:
                raise reject(403, "VALIDATION_TOKEN_INVALID", "Proof-of-delivery validation token is invalid.")

            if req.delivered_at > now + timedelta(seconds=settings.future_skew_seconds):
                raise reject(422, "DELIVERY_IN_FUTURE", "delivered_at is in the future; check device clock.")
            departed = next((m.at for m in s.milestones if m.type == "DEPARTED_PICKUP"), None)
            floor_time = departed or next((m.at for m in s.milestones if m.type == "ASSIGNED"), s.pickup.window_start)
            if req.arrived_at < floor_time:
                raise reject(422, "ARRIVAL_BEFORE_PICKUP", "arrived_at precedes pickup departure.",
                             {"pickup_departed_at": floor_time.isoformat()})

            if req.gps.accuracy_m > settings.gps_max_accuracy_m:
                raise reject(422, "GPS_ACCURACY_INSUFFICIENT",
                             f"GPS accuracy {req.gps.accuracy_m} m exceeds {settings.gps_max_accuracy_m} m.")
            dist_m = haversine_km(req.gps.lat, req.gps.lon, s.dropoff.lat, s.dropoff.lon) * 1000
            allowance = min(req.gps.accuracy_m, 100.0)
            inside = dist_m <= s.dropoff.geofence_radius_m + allowance
            if not inside:
                raise reject(422, "OUTSIDE_DROPOFF_GEOFENCE",
                             f"Delivery GPS is {dist_m:,.0f} m from the consignee facility "
                             f"(radius {s.dropoff.geofence_radius_m:.0f} m).",
                             {"distance_m": round(dist_m, 1), "facility_id": s.dropoff.facility_id})

            pod = s.proof_of_delivery
            min_photos = pod.min_photos + (1 if req.exceptions else 0)
            if pod.photo_required and len(req.photos) < min_photos:
                raise reject(422, "PHOTO_EVIDENCE_REQUIRED", f"At least {min_photos} photo(s) required.")
            slack = timedelta(minutes=settings.photo_time_slack_minutes)
            for ph in req.photos:
                if not (settings.photo_min_bytes <= ph.size_bytes <= settings.photo_max_bytes):
                    raise reject(422, "PHOTO_SIZE_IMPLAUSIBLE", f"Photo {ph.sha256[:12]} size {ph.size_bytes} bytes "
                                                                "is outside accepted bounds.")
                if not (req.arrived_at - slack <= ph.captured_at <= req.delivered_at + slack):
                    raise reject(422, "PHOTO_TIMESTAMP_MISMATCH",
                                 f"Photo {ph.sha256[:12]} was not captured during the delivery visit.")
            with self.net.registry_lock:
                reused = {ph.sha256: self.net.photo_registry[ph.sha256] for ph in req.photos
                          if ph.sha256 in self.net.photo_registry
                          and self.net.photo_registry[ph.sha256] != s.shipment_id}
            if reused:
                raise reject(409, "PHOTO_REUSED", "Photo evidence was already used on another shipment.",
                             {"reused": reused})
            if any(e.code == "DAMAGE" for e in req.exceptions) and not any(p.kind == "DAMAGE" for p in req.photos):
                raise reject(422, "DAMAGE_PHOTO_REQUIRED", "DAMAGE exceptions require at least one DAMAGE photo.")

            sig_ok = False
            if pod.signature_required:
                if req.signature is None:
                    raise reject(422, "SIGNATURE_REQUIRED", "Consignee signature is required.")
                if not (req.arrived_at - slack <= req.signature.signed_at <= req.delivered_at + slack):
                    raise reject(422, "SIGNATURE_TIMESTAMP_MISMATCH", "Signature was not captured during the visit.")
                sig_ok = True
            elif req.signature is not None:
                sig_ok = True

            exceptions = list(req.exceptions)
            expected_pieces = s.load.pallet_count
            if req.pieces_delivered < expected_pieces and not any(e.code in ("SHORTAGE", "REFUSED") for e in exceptions):
                exceptions.append(DeliveryException(code="SHORTAGE", pieces_affected=expected_pieces - req.pieces_delivered,
                                                    note="Auto-detected: pieces delivered below bill of lading count"))
            elif req.pieces_delivered > expected_pieces and not any(e.code == "OVERAGE" for e in exceptions):
                exceptions.append(DeliveryException(code="OVERAGE", pieces_affected=req.pieces_delivered - expected_pieces,
                                                    note="Auto-detected: pieces delivered above bill of lading count"))

            minutes_late = max(0, int((req.delivered_at - s.dropoff.window_end).total_seconds() // 60))
            dwell = int((req.delivered_at - req.arrived_at).total_seconds() // 60)
            settlement = self.settle(s, carrier, req, minutes_late, dwell, exceptions, now)

            milestones = list(s.milestones)
            if not any(m.type == "ARRIVED_PICKUP" for m in milestones):
                logger.warning("%s delivered without pickup milestones; recording as-is", s.shipment_id)
            milestones.append(Milestone(type="ARRIVED_DROPOFF", at=req.arrived_at))
            milestones.append(Milestone(type="DELIVERED", at=req.delivered_at))
            new_tel = tel.model_copy(update={"last_ping": Ping(lat=req.gps.lat, lon=req.gps.lon, speed_kmh=0.0,
                                                               heading_deg=tel.last_ping.heading_deg,
                                                               at=req.delivered_at),
                                             "eld_status": "ON_DUTY"})
            receipt_body = json.dumps({"pod_id": key, "shipment": s.shipment_id, "carrier": req.carrier_id,
                                       "delivered_at": req.delivered_at.isoformat(),
                                       "photos": sorted(p.sha256 for p in req.photos),
                                       "signer": req.signature.signer_name if req.signature else None,
                                       "gps": [round(req.gps.lat, 6), round(req.gps.lon, 6)],
                                       "net": str(settlement.net_payout)}, sort_keys=True)
            receipt_hash = hmac.new(settings.pod_secret.encode(), receipt_body.encode(), hashlib.sha256).hexdigest()
            self.net.shipments[s.shipment_id] = s.model_copy(update={
                "status": ShipmentStatus.DELIVERED, "milestones": milestones, "carrier_telemetry": new_tel,
                "settlement": settlement.model_dump(mode="json")})
            with self.net.registry_lock:
                for ph in req.photos:
                    self.net.photo_registry[ph.sha256] = s.shipment_id

            response = ProofOfDeliveryResponse(
                pod_id=req.pod_id, idempotent_replay=False, shipment_id=s.shipment_id, previous_status=prev,
                status=ShipmentStatus.DELIVERED,
                verification=VerificationReport(
                    token_valid=token_ok, carrier_match=carrier_match, driver_match=driver_match,
                    geofence_distance_m=round(dist_m, 1), geofence_radius_m=s.dropoff.geofence_radius_m,
                    inside_geofence=inside, gps_accuracy_m=req.gps.accuracy_m, photos_verified=len(req.photos),
                    signature_verified=sig_ok, on_time=minutes_late == 0, minutes_late=minutes_late,
                    dwell_minutes=dwell),
                exceptions=exceptions, settlement=settlement, pod_receipt_hash=receipt_hash, processed_at=now)
        with self.net.idem_lock:
            self.net.idempotency[key] = response
            while len(self.net.idempotency) > settings.idempotency_cache_size:
                self.net.idempotency.popitem(last=False)
        logger.info("POD %s accepted: late=%d dwell=%d net=%s status=%s", s.shipment_id, minutes_late, dwell,
                    settlement.net_payout, settlement.status)
        return response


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
    net: Network
    matcher: MatchingEngine
    delivery: DeliveryEngine
    started_at: datetime


state = AppState()


def load_network(path: Path) -> Network:
    if not path.exists():
        if not settings.auto_generate_dataset:
            raise FileNotFoundError(f"{path} not found; run dataset_generator.py")
        logger.warning("Freight ledger missing -- generating %s", path)
        import dataset_generator

        payload = dataset_generator.build_payload(dataset_generator.DEFAULT_COUNT, dataset_generator.DEFAULT_SEED,
                                                  utcnow().replace(microsecond=0), settings.pod_secret)
        dataset_generator.write_atomic(str(path), payload)
    return Network.from_file(path)


@asynccontextmanager
async def lifespan(_: FastAPI):
    state.net = load_network(settings.ledger_path)
    state.matcher = MatchingEngine(state.net)
    state.delivery = DeliveryEngine(state.net)
    state.started_at = utcnow()
    if settings.pod_secret.startswith("dev-"):
        logger.warning("Demo POD secret in use -- set FREIGHT_POD_SECRET in production.")
    if settings.require_api_key and "dev-freight-key-change-me" in settings.api_keys:
        logger.warning("Default development API key active -- set FREIGHT_API_KEYS in production.")
    logger.info("Loaded %d shipments and %d carriers", len(state.net.shipments), len(state.net.carriers))
    yield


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
    by_status: dict[str, int] = {}
    for s in state.net.shipments.values():
        by_status[s.status.value] = by_status.get(s.status.value, 0) + 1
    return {"status": "ok", "version": settings.app_version, "shipments": len(state.net.shipments),
            "carriers": len(state.net.carriers), "by_status": by_status,
            "photo_hashes_registered": len(state.net.photo_registry),
            "uptime_seconds": int((utcnow() - state.started_at).total_seconds())}


@app.get("/api/v1/freight/match-loads", response_model=MatchResponse, tags=["freight"])
def match_loads(
    _: Annotated[str, Depends(require_api_key)],
    origin_lat: Annotated[float, Query(ge=-90, le=90)],
    origin_lon: Annotated[float, Query(ge=-180, le=180)],
    dest_lat: Annotated[float, Query(ge=-90, le=90)],
    dest_lon: Annotated[float, Query(ge=-180, le=180)],
    carrier_id: Annotated[str | None, Query(pattern=r"^CAR-[0-9A-F]{8}$")] = None,
    vehicle_type: Annotated[VehicleType | None, Query()] = None,
    available_payload_kg: Annotated[int | None, Query(gt=0, le=40_000)] = None,
    available_volume_m3: Annotated[float | None, Query(gt=0, le=150)] = None,
    hazmat_endorsed: Annotated[bool, Query()] = False,
    corridor_width_km: Annotated[float | None, Query(gt=0, le=300)] = None,
    max_detour_km: Annotated[float | None, Query(ge=0, le=2000)] = None,
    departure_at: Annotated[datetime | None, Query()] = None,
    hos_drive_minutes_remaining: Annotated[int | None, Query(ge=0, le=840)] = None,
    sort_by: Annotated[Literal["score", "payout", "revenue_per_detour_km", "deadhead_km", "pickup_time"], Query()] = "score",
    include_multi_stop: Annotated[bool, Query()] = True,
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=100)] = 20,
) -> MatchResponse:
    now = utcnow()
    if departure_at is not None and departure_at.tzinfo is None:
        raise HTTPException(422, detail={"code": "NAIVE_DATETIME", "message": "departure_at must include an offset"})
    depart = (departure_at or now).astimezone(timezone.utc)
    origin = (origin_lat, origin_lon)
    dest = (dest_lat, dest_lon)
    if haversine_km(origin_lat, origin_lon, dest_lat, dest_lon) < 1.0:
        raise HTTPException(422, detail={"code": "DEGENERATE_CORRIDOR", "message": "Origin and destination coincide."})

    hazmat_ok = hazmat_endorsed
    if carrier_id is not None:
        carrier = state.net.carriers.get(carrier_id)
        if carrier is None:
            raise HTTPException(404, detail={"code": "CARRIER_NOT_FOUND", "message": "Unknown carrier_id."})
        if not carrier.active or carrier.safety_rating == "UNSATISFACTORY":
            raise HTTPException(403, detail={"code": "CARRIER_NOT_ELIGIBLE",
                                             "message": "Carrier is inactive or has an unsatisfactory safety rating."})
        vtype = vehicle_type or carrier.vehicle.vehicle_type
        payload = available_payload_kg or carrier.vehicle.max_payload_kg
        volume = available_volume_m3 or carrier.vehicle.max_volume_m3
        hazmat_ok = "HAZMAT" in carrier.endorsements
        if payload > carrier.vehicle.max_payload_kg or volume > carrier.vehicle.max_volume_m3:
            raise HTTPException(422, detail={"code": "CAPACITY_EXCEEDS_VEHICLE",
                                             "message": "Declared available capacity exceeds the registered vehicle."})
    else:
        if vehicle_type is None or available_payload_kg is None or available_volume_m3 is None:
            raise HTTPException(422, detail={"code": "VEHICLE_PROFILE_REQUIRED",
                                             "message": "Provide carrier_id, or vehicle_type + available_payload_kg + "
                                                        "available_volume_m3."})
        vtype, payload, volume = vehicle_type, available_payload_kg, available_volume_m3

    width = corridor_width_km or settings.default_corridor_km
    rows, rejected = state.matcher.candidates(origin, dest, width, vtype, payload, volume, hazmat_ok, depart,
                                              max_detour_km, hos_drive_minutes_remaining)
    keyfuncs = {
        "score": lambda r: (-r[0].score, r[0].deadhead_km),
        "payout": lambda r: (-r[0].estimated_payout, r[0].deadhead_km),
        "revenue_per_detour_km": lambda r: (-r[0].revenue_per_detour_km, r[0].deadhead_km),
        "deadhead_km": lambda r: (r[0].deadhead_km, -r[0].score),
        "pickup_time": lambda r: (r[0].eta_pickup, -r[0].score),
    }
    rows.sort(key=keyfuncs[sort_by])
    plan = state.matcher.multi_stop(origin, dest, sorted(rows, key=keyfuncs["score"]), payload, volume, depart) \
        if include_multi_stop else None
    total = len(rows)
    start = (page - 1) * page_size
    return MatchResponse(
        evaluated_at=now,
        corridor={"origin": {"lat": origin_lat, "lon": origin_lon}, "destination": {"lat": dest_lat, "lon": dest_lon},
                  "width_km": width, "baseline_road_km": round(road_km(origin, dest), 1),
                  "departure_at": depart.isoformat(), "max_detour_km": max_detour_km},
        vehicle={"carrier_id": carrier_id, "vehicle_type": vtype.value, "available_payload_kg": payload,
                 "available_volume_m3": volume, "hazmat_endorsed": hazmat_ok,
                 "compatible_equipment": sorted(v.value for v in EQUIPMENT_COMPAT[vtype])},
        data=[m for m, _ in rows[start:start + page_size]], multi_stop_plan=plan, page=page, page_size=page_size,
        total_items=total, total_pages=math.ceil(total / page_size) if total else 0, rejected_summary=rejected)


@app.post("/api/v1/freight/proof-of-delivery", response_model=ProofOfDeliveryResponse, tags=["freight"])
def proof_of_delivery(req: ProofOfDeliveryRequest,
                      _: Annotated[str, Depends(require_api_key)]) -> ProofOfDeliveryResponse:
    return state.delivery.process(req, utcnow())


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000)
