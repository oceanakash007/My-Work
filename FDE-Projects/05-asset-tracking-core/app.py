"""
app.py -- Physical Asset Tracking Core (mobile-first custody microservice)
==========================================================================

FastAPI + Pydantic v2 service behind a mobile scanning app. Field workers scan
an asset's QR/Data Matrix label to check it out, check it in, transfer it or
audit it. The service:

* decodes and validates the label (UUIDv4 plus CRC-16/CCITT checksum);
* validates GPS fixes: bounds, null island, accuracy, and impossible-travel speed;
* verifies the worker's identity hash, active state, role and certification
  for the asset class;
* runs the custody state machine (STORAGE / IN_TRANSIT / IN_USE) with geofence
  checks against job sites and depots;
* enforces anomaly policy: overdue returns, ghost checkouts, stale transit,
  maintenance holds, unauthorised removal, and per-worker limits;
* resolves offline-sync conflicts deterministically using physical scan time
  and custody versions.

Endpoints
---------
GET  /api/v1/assets/search        Paginated lookup by ID, class, status, site or proximity.
POST /api/v1/assets/custody-log   Process a check-out, check-in, transfer or audit scan.
GET  /health                      Liveness and readiness.
"""

import hashlib
import hmac
import json
import logging
import math
import threading
import time
import uuid
from collections import OrderedDict, defaultdict, deque
from contextlib import asynccontextmanager
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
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
EARTH_RADIUS_M = 6_371_008.8
UUID_RE = r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$"
HASH_RE = r"^[0-9a-f]{64}$"


# =========================================================================== #
# Configuration                                                               #
# =========================================================================== #
class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="ASSET_", env_file=".env", extra="ignore")

    app_name: str = "Physical Asset Tracking Core"
    app_version: str = "1.0.0"
    log_level: str = "INFO"
    ledger_path: Path = BASE_DIR / "enterprise_asset_ledger.json"
    auto_generate_dataset: bool = True

    require_api_key: bool = True
    api_keys: list[str] = Field(default_factory=lambda: ["dev-asset-key-change-me"])
    rate_limit_per_minute: int = Field(default=1200, ge=1)
    cors_origins: list[str] = Field(default_factory=lambda: ["*"])

    gps_warn_accuracy_m: float = Field(default=75.0, gt=0)
    gps_reject_accuracy_m: float = Field(default=500.0, gt=0)
    max_plausible_speed_kmh: float = Field(default=900.0, gt=0)
    strict_checkin_geofence: bool = True
    geofence_accuracy_allowance: bool = True
    block_checkout_when_worker_overdue: bool = True
    stale_in_transit_hours: int = Field(default=72, ge=1)
    max_offline_age_hours: int = Field(default=168, ge=1)
    future_skew_seconds: int = Field(default=120, ge=0)
    default_checkout_days: int = Field(default=14, ge=1, le=365)
    max_checkout_days: int = Field(default=180, ge=1)
    history_per_asset: int = Field(default=500, ge=10)
    idempotency_cache_size: int = Field(default=100_000, ge=100)
    grid_cell_deg: float = Field(default=0.25, gt=0.01, le=5)


settings = Settings()
logging.basicConfig(level=getattr(logging, settings.log_level.upper(), logging.INFO),
                    format="%(asctime)s %(levelname)s [%(name)s] %(message)s")
logger = logging.getLogger("assets")


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


# =========================================================================== #
# Label & geo utilities                                                       #
# =========================================================================== #
def crc16_ccitt(data: bytes) -> int:
    crc = 0xFFFF
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) if crc & 0x8000 else (crc << 1)
            crc &= 0xFFFF
    return crc


def decode_label(raw: str) -> str:
    """Accept a bare UUID or a ``urn:asset:<uuid>#<CRC16>`` payload; return the canonical UUID."""
    value = raw.strip()
    if value.lower().startswith("urn:asset:"):
        body = value[len("urn:asset:"):]
        if "#" not in body:
            raise ValueError("QR payload missing checksum")
        tid, crc = body.split("#", 1)
        tid = tid.lower()
        if f"{crc16_ccitt(tid.encode()):04X}" != crc.upper():
            raise ValueError("QR payload checksum mismatch (damaged label or misread)")
        value = tid
    try:
        parsed = uuid.UUID(value)
    except ValueError as exc:
        raise ValueError("tracking identifier is not a valid UUID") from exc
    if parsed.version != 4:
        raise ValueError("tracking identifier must be a UUIDv4")
    return str(parsed)


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_M * math.asin(min(1.0, math.sqrt(a)))


# =========================================================================== #
# Dataset models                                                              #
# =========================================================================== #
class AssetClass(str, Enum):
    SURVEYING_GEAR = "SURVEYING_GEAR"
    CINEMA_CAMERAS = "CINEMA_CAMERAS"
    HIGH_END_WORKSTATIONS = "HIGH_END_WORKSTATIONS"
    DRONES_UAS = "DRONES_UAS"
    TEST_MEASUREMENT = "TEST_MEASUREMENT"


CLASS_CERT: dict[AssetClass, str | None] = {
    AssetClass.SURVEYING_GEAR: "CERT_SURVEY",
    AssetClass.CINEMA_CAMERAS: "CERT_CAMERA",
    AssetClass.HIGH_END_WORKSTATIONS: None,
    AssetClass.DRONES_UAS: "CERT_UAS_PILOT",
    AssetClass.TEST_MEASUREMENT: None,
}


class AssetStatus(str, Enum):
    IN_USE = "IN_USE"
    IN_TRANSIT = "IN_TRANSIT"
    STORAGE = "STORAGE"


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class GeoPoint(_M):
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)


class Worker(_M):
    worker_hash: str = Field(pattern=HASH_RE)
    employee_ref: str
    region: str
    role: Literal["FIELD_TECH", "CREW_LEAD", "STOREKEEPER", "SUPERVISOR"]
    certifications: list[str]
    active: bool
    max_concurrent_assets: int = Field(ge=1, le=100)


class JobSite(_M):
    site_id: str
    name: str
    region: str
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    geofence_radius_m: float = Field(gt=0, le=50_000)
    active: bool


class Depot(_M):
    depot_id: str
    name: str
    region: str
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    geofence_radius_m: float = Field(gt=0, le=10_000)


class Barcode(_M):
    symbology: Literal["QR", "DATA_MATRIX", "CODE128"]
    payload: str
    label_printed_at: datetime


class Custody(_M):
    custodian_worker_hash: str | None = Field(default=None, pattern=HASH_RE)
    custody_since: datetime | None
    expected_return_at: datetime | None
    custody_version: int = Field(ge=0)


class KnownLocation(_M):
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    accuracy_m: float = Field(ge=0, le=10_000)
    captured_at: datetime
    source: str


class LastScan(_M):
    scan_type: Literal["CHECK_OUT", "CHECK_IN", "TRANSFER", "AUDIT_SCAN"]
    worker_hash: str = Field(pattern=HASH_RE)
    scanned_at: datetime
    device_id: str


class Maintenance(_M):
    last_maintenance_check_date: date
    interval_days: int = Field(ge=1, le=3650)
    requires_calibration: bool
    condition: Literal["OK", "MINOR_WEAR", "NEEDS_SERVICE", "DAMAGED"]


class Asset(_M):
    tracking_id: str = Field(pattern=UUID_RE)
    barcode: Barcode
    asset_model_label: str
    asset_class: AssetClass
    serial_number: str
    home_region: str
    home_depot_id: str
    replacement_value: Decimal = Field(gt=0)
    currency: Literal["USD"]
    status: AssetStatus
    custody: Custody
    active_job_site_id: str | None
    last_known_location: KnownLocation
    last_scan: LastScan
    maintenance: Maintenance

    @model_validator(mode="after")
    def _custody_consistency(self) -> "Asset":
        if self.status == AssetStatus.STORAGE and self.custody.custodian_worker_hash is not None:
            raise ValueError(f"{self.tracking_id}: STORAGE asset cannot have a custodian")
        if self.status != AssetStatus.STORAGE and self.custody.custodian_worker_hash is None:
            raise ValueError(f"{self.tracking_id}: {self.status.value} asset requires a custodian")
        return self

    @property
    def maintenance_due_date(self) -> date:
        return self.maintenance.last_maintenance_check_date + timedelta(days=self.maintenance.interval_days)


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


class AnomalyCode(str, Enum):
    OVERDUE_RETURN = "OVERDUE_RETURN"
    STALE_IN_TRANSIT = "STALE_IN_TRANSIT"
    MAINTENANCE_OVERDUE = "MAINTENANCE_OVERDUE"
    LOCATION_MISMATCH = "LOCATION_MISMATCH"
    UNAUTHORIZED_REMOVAL = "UNAUTHORIZED_REMOVAL"
    GPS_LOW_ACCURACY = "GPS_LOW_ACCURACY"
    GPS_IMPOSSIBLE_TRAVEL = "GPS_IMPOSSIBLE_TRAVEL"
    OUTSIDE_GEOFENCE = "OUTSIDE_GEOFENCE"
    CUSTODY_VERSION_DRIFT = "CUSTODY_VERSION_DRIFT"
    OFFLINE_EVENT_SUPERSEDED = "OFFLINE_EVENT_SUPERSEDED"
    RETURNED_BY_NON_CUSTODIAN = "RETURNED_BY_NON_CUSTODIAN"
    CONDITION_REPORTED = "CONDITION_REPORTED"
    MAINTENANCE_OVERRIDE_USED = "MAINTENANCE_OVERRIDE_USED"


class Anomaly(BaseModel):
    code: AnomalyCode
    severity: Literal["INFO", "WARNING", "CRITICAL"]
    message: str


class AssetView(BaseModel):
    tracking_id: str
    qr_payload: str
    asset_model_label: str
    asset_class: AssetClass
    serial_number: str
    status: AssetStatus
    custodian_worker_hash: str | None
    custody_since: datetime | None
    expected_return_at: datetime | None
    custody_version: int
    active_job_site_id: str | None
    home_depot_id: str
    last_known_location: KnownLocation
    last_scan: LastScan
    maintenance_due_date: date
    maintenance_condition: str
    replacement_value: Decimal
    distance_km: float | None = None
    flags: list[AnomalyCode]


class SearchPage(BaseModel):
    data: list[AssetView]
    page: int
    page_size: int
    total_items: int
    total_pages: int
    has_next: bool
    filters_applied: dict[str, Any]
    query_strategy: Literal["ID_LOOKUP", "SPATIAL_GRID", "FULL_SCAN"]


class ScanAction(str, Enum):
    CHECK_OUT = "CHECK_OUT"
    CHECK_IN = "CHECK_IN"
    TRANSFER = "TRANSFER"
    AUDIT_SCAN = "AUDIT_SCAN"


class GpsFix(_M):
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    accuracy_m: float = Field(gt=0, le=10_000)
    altitude_m: float | None = Field(default=None, ge=-500, le=9000)

    @model_validator(mode="after")
    def _null_island(self) -> "GpsFix":
        if abs(self.lat) < 1e-6 and abs(self.lon) < 1e-6:
            raise ValueError("GPS fix at (0,0) 'null island' indicates no satellite lock")
        return self


class DeviceInfo(_M):
    device_id: str = Field(min_length=3, max_length=64)
    app_version: str = Field(min_length=1, max_length=32)
    platform: Literal["ANDROID", "IOS", "RUGGED_HANDHELD"]


class CustodyEvent(_M):
    event_id: uuid.UUID
    label: str = Field(min_length=36, max_length=80, description="UUID or urn:asset:<uuid>#<crc16>")
    action: ScanAction
    worker_hash: str = Field(pattern=HASH_RE)
    scanned_at: datetime
    gps: GpsFix
    device: DeviceInfo
    destination_job_site_id: str | None = Field(default=None, max_length=40)
    expected_return_at: datetime | None = None
    to_worker_hash: str | None = Field(default=None, pattern=HASH_RE)
    condition_report: Literal["OK", "MINOR_WEAR", "NEEDS_SERVICE", "DAMAGED"] | None = None
    client_custody_version: int | None = Field(default=None, ge=0)
    offline_captured: bool = False
    maintenance_override_reason: str | None = Field(default=None, min_length=10, max_length=280)
    notes: str | None = Field(default=None, max_length=500)

    @field_validator("scanned_at", "expected_return_at")
    @classmethod
    def _aware(cls, v: datetime | None) -> datetime | None:
        if v is None:
            return v
        if v.tzinfo is None:
            raise ValueError("timestamps must include a timezone offset")
        return v.astimezone(timezone.utc)

    @field_validator("label")
    @classmethod
    def _label(cls, v: str) -> str:
        return decode_label(v)

    @model_validator(mode="after")
    def _action_fields(self) -> "CustodyEvent":
        if self.action == ScanAction.CHECK_OUT and not self.destination_job_site_id:
            raise ValueError("CHECK_OUT requires destination_job_site_id")
        if self.action == ScanAction.TRANSFER and not self.to_worker_hash:
            raise ValueError("TRANSFER requires to_worker_hash")
        if self.action == ScanAction.TRANSFER and self.to_worker_hash == self.worker_hash:
            raise ValueError("TRANSFER target must differ from the scanning worker")
        if self.expected_return_at is not None and self.expected_return_at <= self.scanned_at:
            raise ValueError("expected_return_at must be after scanned_at")
        return self


class LocationAssessment(BaseModel):
    reference: Literal["JOB_SITE", "DEPOT", "NONE"]
    reference_id: str | None
    distance_m: float | None
    geofence_radius_m: float | None
    inside_geofence: bool | None
    nearest_depot_id: str
    nearest_depot_distance_m: float
    gps_accuracy_ok: bool
    implied_speed_kmh: float | None


class CustodyResult(BaseModel):
    event_id: uuid.UUID
    idempotent_replay: bool
    tracking_id: str
    action: ScanAction
    result: Literal["APPLIED", "STALE_EVENT_RECORDED"]
    previous_status: AssetStatus
    new_status: AssetStatus
    previous_custodian_hash: str | None
    custodian_hash: str | None
    custody_version: int
    location: LocationAssessment
    anomalies: list[Anomaly]
    asset: AssetView
    processed_at: datetime


# =========================================================================== #
# Ledger                                                                      #
# =========================================================================== #
class GridIndex:
    """Fixed-degree grid for proximity search: O(cells + candidates) instead of O(N)."""

    def __init__(self, cell_deg: float) -> None:
        self.cell = cell_deg
        self._cells: dict[tuple[int, int], set[str]] = defaultdict(set)
        self._where: dict[str, tuple[int, int]] = {}

    def _key(self, lat: float, lon: float) -> tuple[int, int]:
        return int(math.floor(lat / self.cell)), int(math.floor(lon / self.cell))

    def upsert(self, tid: str, lat: float, lon: float) -> None:
        key = self._key(lat, lon)
        old = self._where.get(tid)
        if old == key:
            return
        if old is not None:
            self._cells[old].discard(tid)
        self._cells[key].add(tid)
        self._where[tid] = key

    def candidates(self, lat: float, lon: float, radius_km: float) -> set[str]:
        dlat = radius_km / 111.32
        coslat = max(0.01, math.cos(math.radians(lat)))
        dlon = min(180.0, radius_km / (111.32 * coslat))
        lat_lo, lon_lo = self._key(max(-90.0, lat - dlat), lon - dlon)
        lat_hi, lon_hi = self._key(min(90.0, lat + dlat), lon + dlon)
        out: set[str] = set()
        n_lon_cells = int(round(360 / self.cell))
        for i in range(lat_lo, lat_hi + 1):
            for j in range(lon_lo, lon_hi + 1):
                jj = ((j + n_lon_cells // 2) % n_lon_cells) - n_lon_cells // 2  # antimeridian wrap
                out |= self._cells.get((i, jj), set())
        return out


class Ledger:
    def __init__(self, assets: list[Asset], workers: list[Worker], sites: list[JobSite], depots: list[Depot],
                 metadata: dict[str, Any]) -> None:
        self.metadata = metadata
        self.assets: dict[str, Asset] = {}
        self.workers = {w.worker_hash: w for w in workers}
        self.sites = {s.site_id: s for s in sites}
        self.depots = {d.depot_id: d for d in depots}
        self.grid = GridIndex(settings.grid_cell_deg)
        self.by_custodian: dict[str, set[str]] = defaultdict(set)
        self.history: dict[str, deque[dict[str, Any]]] = defaultdict(lambda: deque(maxlen=settings.history_per_asset))
        self._locks: dict[str, threading.Lock] = {}
        self._locks_guard = threading.Lock()
        self.index_lock = threading.RLock()
        self.idempotency: OrderedDict[str, CustodyResult] = OrderedDict()
        self.idem_lock = threading.Lock()
        for a in assets:
            if a.tracking_id in self.assets:
                raise ValueError(f"duplicate tracking id {a.tracking_id}")
            if a.active_job_site_id and a.active_job_site_id not in self.sites:
                raise ValueError(f"{a.tracking_id}: unknown job site {a.active_job_site_id}")
            if a.home_depot_id not in self.depots:
                raise ValueError(f"{a.tracking_id}: unknown depot {a.home_depot_id}")
            self.assets[a.tracking_id] = a
            self.grid.upsert(a.tracking_id, a.last_known_location.lat, a.last_known_location.lon)
            if a.custody.custodian_worker_hash:
                self.by_custodian[a.custody.custodian_worker_hash].add(a.tracking_id)

    @classmethod
    def from_file(cls, path: Path) -> "Ledger":
        raw = json.loads(path.read_text(encoding="utf-8"))
        for key in ("assets", "workers", "job_sites", "depots"):
            if key not in raw:
                raise ValueError(f"{path} missing '{key}'")
        errs: list[str] = []

        def parse(model: type[BaseModel], rows: list[dict[str, Any]], label: str) -> list[Any]:
            out = []
            for i, r in enumerate(rows):
                try:
                    out.append(model.model_validate(r))
                except ValidationError as exc:
                    errs.append(f"{label}[{i}]: {exc.errors()[0]['loc']} {exc.errors()[0]['msg']}")
            return out

        assets = parse(Asset, raw["assets"], "assets")
        workers = parse(Worker, raw["workers"], "workers")
        sites = parse(JobSite, raw["job_sites"], "job_sites")
        depots = parse(Depot, raw["depots"], "depots")
        if errs:
            raise ValueError(f"{len(errs)} invalid ledger rows; first: {errs[:3]}")
        return cls(assets, workers, sites, depots, raw.get("metadata", {}))

    def lock_for(self, tid: str) -> threading.Lock:
        with self._locks_guard:
            lock = self._locks.get(tid)
            if lock is None:
                lock = threading.Lock()
                self._locks[tid] = lock
            return lock

    def nearest_depot(self, lat: float, lon: float) -> tuple[Depot, float]:
        best = min(self.depots.values(), key=lambda d: haversine_m(lat, lon, d.lat, d.lon))
        return best, haversine_m(lat, lon, best.lat, best.lon)

    def flags_for(self, a: Asset, now: datetime) -> list[AnomalyCode]:
        flags: list[AnomalyCode] = []
        if a.status != AssetStatus.STORAGE and a.custody.expected_return_at and a.custody.expected_return_at < now:
            flags.append(AnomalyCode.OVERDUE_RETURN)
        if a.status == AssetStatus.IN_TRANSIT and \
                now - a.last_known_location.captured_at > timedelta(hours=settings.stale_in_transit_hours):
            flags.append(AnomalyCode.STALE_IN_TRANSIT)
        if a.maintenance_due_date < now.date() or a.maintenance.condition in ("NEEDS_SERVICE", "DAMAGED"):
            flags.append(AnomalyCode.MAINTENANCE_OVERDUE)
        return flags

    def view(self, a: Asset, now: datetime, distance_km: float | None = None) -> AssetView:
        return AssetView(
            tracking_id=a.tracking_id, qr_payload=a.barcode.payload, asset_model_label=a.asset_model_label,
            asset_class=a.asset_class, serial_number=a.serial_number, status=a.status,
            custodian_worker_hash=a.custody.custodian_worker_hash, custody_since=a.custody.custody_since,
            expected_return_at=a.custody.expected_return_at, custody_version=a.custody.custody_version,
            active_job_site_id=a.active_job_site_id, home_depot_id=a.home_depot_id,
            last_known_location=a.last_known_location, last_scan=a.last_scan,
            maintenance_due_date=a.maintenance_due_date, maintenance_condition=a.maintenance.condition,
            replacement_value=a.replacement_value,
            distance_km=round(distance_km, 3) if distance_km is not None else None,
            flags=self.flags_for(a, now),
        )

    def overdue_for_worker(self, worker_hash: str, now: datetime) -> list[str]:
        with self.index_lock:
            held = list(self.by_custodian.get(worker_hash, set()))
        out = []
        for tid in held:
            a = self.assets[tid]
            if a.custody.expected_return_at and a.custody.expected_return_at < now:
                out.append(tid)
        return out


# =========================================================================== #
# Custody engine                                                              #
# =========================================================================== #
def reject(status_code: int, code: str, message: str, details: Any = None) -> HTTPException:
    return HTTPException(status_code, detail={"code": code, "message": message, "details": details})


class CustodyEngine:
    def __init__(self, ledger: Ledger) -> None:
        self.ledger = ledger

    def _worker(self, worker_hash: str, label: str) -> Worker:
        w = self.ledger.workers.get(worker_hash)
        if w is None:
            raise reject(403, "WORKER_UNKNOWN", f"{label} identity is not registered.")
        if not w.active:
            raise reject(403, "WORKER_INACTIVE", f"{label} identity is deactivated.")
        return w

    @staticmethod
    def _certified(w: Worker, asset_class: AssetClass) -> bool:
        cert = CLASS_CERT[asset_class]
        return cert is None or cert in w.certifications or w.role in ("SUPERVISOR",)

    def _geofence(self, lat: float, lon: float, accuracy: float, ref_lat: float, ref_lon: float,
                  radius: float) -> tuple[float, bool]:
        d = haversine_m(lat, lon, ref_lat, ref_lon)
        allowance = min(accuracy, 100.0) if settings.geofence_accuracy_allowance else 0.0
        return d, d <= radius + allowance

    def process(self, ev: CustodyEvent, now: datetime) -> CustodyResult:
        key = str(ev.event_id)
        with self.ledger.idem_lock:
            cached = self.ledger.idempotency.get(key)
        if cached is not None:
            return cached.model_copy(update={"idempotent_replay": True})

        tid = ev.label
        if tid not in self.ledger.assets:
            raise reject(404, "ASSET_NOT_FOUND", "No asset is registered for this label.")
        if ev.scanned_at > now + timedelta(seconds=settings.future_skew_seconds):
            raise reject(422, "SCAN_IN_FUTURE", "scanned_at is in the future; check device clock.")
        if now - ev.scanned_at > timedelta(hours=settings.max_offline_age_hours):
            raise reject(422, "OFFLINE_EVENT_TOO_OLD",
                         f"Offline events older than {settings.max_offline_age_hours} h require manual reconciliation.")
        if ev.gps.accuracy_m > settings.gps_reject_accuracy_m:
            raise reject(422, "GPS_ACCURACY_INSUFFICIENT",
                         f"GPS accuracy {ev.gps.accuracy_m} m exceeds {settings.gps_reject_accuracy_m} m; rescan outdoors.")
        scanner = self._worker(ev.worker_hash, "Scanning worker")

        with self.ledger.lock_for(tid):
            asset = self.ledger.assets[tid]
            anomalies: list[Anomaly] = []
            prev_status = asset.status
            prev_custodian = asset.custody.custodian_worker_hash

            # --- GPS plausibility ------------------------------------------------
            last = asset.last_known_location
            dt_h = abs((ev.scanned_at - last.captured_at).total_seconds()) / 3600
            moved_m = haversine_m(ev.gps.lat, ev.gps.lon, last.lat, last.lon)
            speed = (moved_m / 1000) / dt_h if dt_h > 1e-6 else None
            if speed is not None and speed > settings.max_plausible_speed_kmh and moved_m > 5_000:
                anomalies.append(Anomaly(code=AnomalyCode.GPS_IMPOSSIBLE_TRAVEL, severity="WARNING",
                                         message=f"Implied travel speed {speed:,.0f} km/h since last fix; "
                                                 f"possible spoofed GPS or cloned label."))
            gps_ok = ev.gps.accuracy_m <= settings.gps_warn_accuracy_m
            if not gps_ok:
                anomalies.append(Anomaly(code=AnomalyCode.GPS_LOW_ACCURACY, severity="INFO",
                                         message=f"GPS accuracy {ev.gps.accuracy_m} m is above the "
                                                 f"{settings.gps_warn_accuracy_m} m advisory limit."))
            depot, depot_d = self.ledger.nearest_depot(ev.gps.lat, ev.gps.lon)

            # --- Offline conflict resolution --------------------------------------
            stale = ev.scanned_at < asset.last_scan.scanned_at
            if ev.client_custody_version is not None and ev.client_custody_version != asset.custody.custody_version \
                    and not stale:
                anomalies.append(Anomaly(code=AnomalyCode.CUSTODY_VERSION_DRIFT, severity="INFO",
                                         message=f"Client saw custody v{ev.client_custody_version}, server is "
                                                 f"v{asset.custody.custody_version}; newer physical scan wins."))
            if stale:
                anomalies.append(Anomaly(code=AnomalyCode.OFFLINE_EVENT_SUPERSEDED, severity="WARNING",
                                         message="Event predates the latest server scan; recorded to history "
                                                 "without changing current custody."))
                location = LocationAssessment(reference="NONE", reference_id=None, distance_m=None,
                                              geofence_radius_m=None, inside_geofence=None,
                                              nearest_depot_id=depot.depot_id,
                                              nearest_depot_distance_m=round(depot_d, 1), gps_accuracy_ok=gps_ok,
                                              implied_speed_kmh=round(speed, 1) if speed is not None else None)
                self._record(tid, ev, "SUPERSEDED", anomalies)
                result = self._result(ev, asset, prev_status, prev_custodian, location, anomalies,
                                      "STALE_EVENT_RECORDED", now)
                self._cache(key, result)
                return result

            # --- State machine ---------------------------------------------------
            update: dict[str, Any] = {}
            custody_update: dict[str, Any] = {}
            location: LocationAssessment
            new_status = asset.status
            new_site = asset.active_job_site_id

            if ev.action == ScanAction.CHECK_OUT:
                site = self.ledger.sites.get(ev.destination_job_site_id or "")
                if site is None:
                    raise reject(422, "JOB_SITE_UNKNOWN", "destination_job_site_id is not a known job site.")
                if not site.active:
                    raise reject(409, "JOB_SITE_INACTIVE", "Destination job site is not active.")
                if asset.status != AssetStatus.STORAGE:
                    holder = asset.custody.custodian_worker_hash
                    if holder == ev.worker_hash:
                        raise reject(409, "ALREADY_IN_YOUR_CUSTODY", "Asset is already checked out to you.")
                    raise reject(409, "UNRETURNED_ASSET",
                                 "Asset is still checked out to another custodian and was never returned. "
                                 "Use TRANSFER with the current holder or escalate to a storekeeper.",
                                 {"current_custodian_hash": holder, "status": asset.status.value,
                                  "expected_return_at": asset.custody.expected_return_at.isoformat()
                                  if asset.custody.expected_return_at else None})
                if not self._certified(scanner, asset.asset_class):
                    raise reject(403, "CERTIFICATION_REQUIRED",
                                 f"{CLASS_CERT[asset.asset_class]} is required to take custody of "
                                 f"{asset.asset_class.value}.")
                overdue = self.ledger.overdue_for_worker(ev.worker_hash, now)
                if overdue and settings.block_checkout_when_worker_overdue:
                    raise reject(409, "WORKER_HAS_OVERDUE_ASSETS",
                                 f"Worker holds {len(overdue)} overdue asset(s); return them before new checkouts.",
                                 {"overdue_tracking_ids": overdue})
                with self.ledger.index_lock:
                    held = len(self.ledger.by_custodian.get(ev.worker_hash, set()))
                if held >= scanner.max_concurrent_assets:
                    raise reject(409, "CUSTODY_LIMIT_REACHED",
                                 f"Worker already holds {held} assets (limit {scanner.max_concurrent_assets}).")
                maint_flags = self.ledger.flags_for(asset, now)
                if AnomalyCode.MAINTENANCE_OVERDUE in maint_flags:
                    hard = asset.maintenance.requires_calibration or asset.maintenance.condition in ("NEEDS_SERVICE",
                                                                                                    "DAMAGED")
                    if hard and not (scanner.role == "SUPERVISOR" and ev.maintenance_override_reason):
                        raise reject(409, "MAINTENANCE_HOLD",
                                     "Asset is past its maintenance/calibration date or flagged for service. "
                                     "A SUPERVISOR may override with maintenance_override_reason.",
                                     {"maintenance_due_date": asset.maintenance_due_date.isoformat(),
                                      "condition": asset.maintenance.condition})
                    if hard:
                        anomalies.append(Anomaly(code=AnomalyCode.MAINTENANCE_OVERRIDE_USED, severity="WARNING",
                                                 message=f"Supervisor override: {ev.maintenance_override_reason}"))
                    else:
                        anomalies.append(Anomaly(code=AnomalyCode.MAINTENANCE_OVERDUE, severity="INFO",
                                                 message="Maintenance check is due; schedule service on return."))
                d, inside = self._geofence(ev.gps.lat, ev.gps.lon, ev.gps.accuracy_m, site.lat, site.lon,
                                           site.geofence_radius_m)
                new_status = AssetStatus.IN_USE if inside else AssetStatus.IN_TRANSIT
                new_site = site.site_id
                expected = ev.expected_return_at or (ev.scanned_at + timedelta(days=settings.default_checkout_days))
                if expected - ev.scanned_at > timedelta(days=settings.max_checkout_days):
                    raise reject(422, "CHECKOUT_TOO_LONG",
                                 f"expected_return_at may be at most {settings.max_checkout_days} days out.")
                custody_update = {"custodian_worker_hash": ev.worker_hash, "custody_since": ev.scanned_at,
                                  "expected_return_at": expected}
                location = LocationAssessment(reference="JOB_SITE", reference_id=site.site_id, distance_m=round(d, 1),
                                              geofence_radius_m=site.geofence_radius_m, inside_geofence=inside,
                                              nearest_depot_id=depot.depot_id,
                                              nearest_depot_distance_m=round(depot_d, 1), gps_accuracy_ok=gps_ok,
                                              implied_speed_kmh=round(speed, 1) if speed is not None else None)

            elif ev.action == ScanAction.CHECK_IN:
                if asset.status == AssetStatus.STORAGE:
                    raise reject(409, "ALREADY_IN_STORAGE", "Asset is already checked in.")
                is_custodian = asset.custody.custodian_worker_hash == ev.worker_hash
                if not is_custodian and scanner.role not in ("STOREKEEPER", "SUPERVISOR"):
                    raise reject(403, "NOT_CUSTODIAN",
                                 "Only the current custodian, a storekeeper or a supervisor can check this asset in.")
                if not is_custodian:
                    anomalies.append(Anomaly(code=AnomalyCode.RETURNED_BY_NON_CUSTODIAN, severity="WARNING",
                                             message="Asset returned by staff other than the recorded custodian."))
                inside = depot_d <= depot.geofence_radius_m + (min(ev.gps.accuracy_m, 100.0)
                                                                if settings.geofence_accuracy_allowance else 0.0)
                if not inside:
                    if settings.strict_checkin_geofence:
                        raise reject(422, "OUTSIDE_DEPOT_GEOFENCE",
                                     f"Check-in must occur inside a depot geofence; nearest depot {depot.depot_id} "
                                     f"is {depot_d:,.0f} m away.",
                                     {"nearest_depot_id": depot.depot_id, "distance_m": round(depot_d, 1)})
                    anomalies.append(Anomaly(code=AnomalyCode.OUTSIDE_GEOFENCE, severity="WARNING",
                                             message=f"Checked in {depot_d:,.0f} m from nearest depot."))
                if asset.custody.expected_return_at and ev.scanned_at > asset.custody.expected_return_at:
                    late_h = (ev.scanned_at - asset.custody.expected_return_at).total_seconds() / 3600
                    anomalies.append(Anomaly(code=AnomalyCode.OVERDUE_RETURN, severity="INFO",
                                             message=f"Returned {late_h:,.1f} h after the expected return time."))
                new_status = AssetStatus.STORAGE
                new_site = None
                custody_update = {"custodian_worker_hash": None, "custody_since": None, "expected_return_at": None}
                location = LocationAssessment(reference="DEPOT", reference_id=depot.depot_id,
                                              distance_m=round(depot_d, 1), geofence_radius_m=depot.geofence_radius_m,
                                              inside_geofence=inside, nearest_depot_id=depot.depot_id,
                                              nearest_depot_distance_m=round(depot_d, 1), gps_accuracy_ok=gps_ok,
                                              implied_speed_kmh=round(speed, 1) if speed is not None else None)

            elif ev.action == ScanAction.TRANSFER:
                if asset.status == AssetStatus.STORAGE:
                    raise reject(409, "NOT_CHECKED_OUT", "Asset is in storage; use CHECK_OUT instead of TRANSFER.")
                if asset.custody.custodian_worker_hash != ev.worker_hash and scanner.role != "SUPERVISOR":
                    raise reject(403, "NOT_CUSTODIAN", "Only the current custodian or a supervisor may transfer.")
                target = self._worker(ev.to_worker_hash or "", "Receiving worker")
                if not self._certified(target, asset.asset_class):
                    raise reject(403, "CERTIFICATION_REQUIRED",
                                 f"Receiving worker lacks {CLASS_CERT[asset.asset_class]}.")
                overdue = self.ledger.overdue_for_worker(target.worker_hash, now)
                if overdue and settings.block_checkout_when_worker_overdue:
                    raise reject(409, "WORKER_HAS_OVERDUE_ASSETS",
                                 "Receiving worker holds overdue assets and cannot accept custody.",
                                 {"overdue_tracking_ids": overdue})
                custody_update = {"custodian_worker_hash": target.worker_hash, "custody_since": ev.scanned_at}
                if ev.expected_return_at:
                    custody_update["expected_return_at"] = ev.expected_return_at
                site = self.ledger.sites.get(asset.active_job_site_id or "")
                if site:
                    d, inside = self._geofence(ev.gps.lat, ev.gps.lon, ev.gps.accuracy_m, site.lat, site.lon,
                                               site.geofence_radius_m)
                    new_status = AssetStatus.IN_USE if inside else AssetStatus.IN_TRANSIT
                    location = LocationAssessment(reference="JOB_SITE", reference_id=site.site_id,
                                                  distance_m=round(d, 1), geofence_radius_m=site.geofence_radius_m,
                                                  inside_geofence=inside, nearest_depot_id=depot.depot_id,
                                                  nearest_depot_distance_m=round(depot_d, 1), gps_accuracy_ok=gps_ok,
                                                  implied_speed_kmh=round(speed, 1) if speed is not None else None)
                else:
                    location = LocationAssessment(reference="NONE", reference_id=None, distance_m=None,
                                                  geofence_radius_m=None, inside_geofence=None,
                                                  nearest_depot_id=depot.depot_id,
                                                  nearest_depot_distance_m=round(depot_d, 1), gps_accuracy_ok=gps_ok,
                                                  implied_speed_kmh=round(speed, 1) if speed is not None else None)

            else:  # AUDIT_SCAN
                if asset.status == AssetStatus.STORAGE:
                    home = self.ledger.depots[asset.home_depot_id]
                    d, inside = self._geofence(ev.gps.lat, ev.gps.lon, ev.gps.accuracy_m, home.lat, home.lon,
                                               home.geofence_radius_m)
                    in_any_depot = depot_d <= depot.geofence_radius_m + min(ev.gps.accuracy_m, 100.0)
                    if not inside and not in_any_depot:
                        anomalies.append(Anomaly(code=AnomalyCode.UNAUTHORIZED_REMOVAL, severity="CRITICAL",
                                                 message=f"Asset recorded as in STORAGE found {d:,.0f} m from its "
                                                         f"home depot with no checkout on record."))
                    location = LocationAssessment(reference="DEPOT", reference_id=home.depot_id,
                                                  distance_m=round(d, 1), geofence_radius_m=home.geofence_radius_m,
                                                  inside_geofence=inside or in_any_depot,
                                                  nearest_depot_id=depot.depot_id,
                                                  nearest_depot_distance_m=round(depot_d, 1), gps_accuracy_ok=gps_ok,
                                                  implied_speed_kmh=round(speed, 1) if speed is not None else None)
                elif asset.status == AssetStatus.IN_USE and asset.active_job_site_id in self.ledger.sites:
                    site = self.ledger.sites[asset.active_job_site_id]
                    d, inside = self._geofence(ev.gps.lat, ev.gps.lon, ev.gps.accuracy_m, site.lat, site.lon,
                                               site.geofence_radius_m)
                    if not inside:
                        anomalies.append(Anomaly(code=AnomalyCode.LOCATION_MISMATCH, severity="WARNING",
                                                 message=f"Asset assigned to {site.site_id} found {d:,.0f} m away."))
                    location = LocationAssessment(reference="JOB_SITE", reference_id=site.site_id,
                                                  distance_m=round(d, 1), geofence_radius_m=site.geofence_radius_m,
                                                  inside_geofence=inside, nearest_depot_id=depot.depot_id,
                                                  nearest_depot_distance_m=round(depot_d, 1), gps_accuracy_ok=gps_ok,
                                                  implied_speed_kmh=round(speed, 1) if speed is not None else None)
                else:
                    site = self.ledger.sites.get(asset.active_job_site_id or "")
                    if site is not None:
                        d, inside = self._geofence(ev.gps.lat, ev.gps.lon, ev.gps.accuracy_m, site.lat, site.lon,
                                                   site.geofence_radius_m)
                        if inside:
                            new_status = AssetStatus.IN_USE  # arrival confirmed by audit scan
                        location = LocationAssessment(reference="JOB_SITE", reference_id=site.site_id,
                                                      distance_m=round(d, 1), geofence_radius_m=site.geofence_radius_m,
                                                      inside_geofence=inside, nearest_depot_id=depot.depot_id,
                                                      nearest_depot_distance_m=round(depot_d, 1),
                                                      gps_accuracy_ok=gps_ok,
                                                      implied_speed_kmh=round(speed, 1) if speed is not None else None)
                    else:
                        location = LocationAssessment(reference="NONE", reference_id=None, distance_m=None,
                                                      geofence_radius_m=None, inside_geofence=None,
                                                      nearest_depot_id=depot.depot_id,
                                                      nearest_depot_distance_m=round(depot_d, 1),
                                                      gps_accuracy_ok=gps_ok,
                                                      implied_speed_kmh=round(speed, 1) if speed is not None else None)
                for flag in self.ledger.flags_for(asset, now):
                    if flag == AnomalyCode.OVERDUE_RETURN:
                        anomalies.append(Anomaly(code=flag, severity="WARNING",
                                                 message="Asset is past its expected return time."))
                    elif flag == AnomalyCode.STALE_IN_TRANSIT:
                        anomalies.append(Anomaly(code=flag, severity="WARNING",
                                                 message="Asset was in transit with no scans for over "
                                                         f"{settings.stale_in_transit_hours} h."))

            if ev.condition_report and ev.condition_report != "OK":
                anomalies.append(Anomaly(code=AnomalyCode.CONDITION_REPORTED,
                                         severity="WARNING" if ev.condition_report in ("NEEDS_SERVICE", "DAMAGED")
                                         else "INFO",
                                         message=f"Condition reported as {ev.condition_report}."))

            # --- Commit ----------------------------------------------------------
            changes_custody = ev.action in (ScanAction.CHECK_OUT, ScanAction.CHECK_IN, ScanAction.TRANSFER)
            new_custody = asset.custody.model_copy(update={
                **custody_update,
                "custody_version": asset.custody.custody_version + (1 if changes_custody else 0),
            })
            maint = asset.maintenance
            if ev.condition_report:
                maint = maint.model_copy(update={"condition": ev.condition_report})
            update.update({
                "status": new_status,
                "active_job_site_id": new_site,
                "custody": new_custody,
                "maintenance": maint,
                "last_known_location": KnownLocation(lat=round(ev.gps.lat, 6), lon=round(ev.gps.lon, 6),
                                                     accuracy_m=ev.gps.accuracy_m, captured_at=ev.scanned_at,
                                                     source="MOBILE_GPS"),
                "last_scan": LastScan(scan_type=ev.action.value, worker_hash=ev.worker_hash,
                                      scanned_at=ev.scanned_at, device_id=ev.device.device_id),
            })
            updated = asset.model_copy(update=update)
            self.ledger.assets[tid] = updated
            with self.ledger.index_lock:
                self.ledger.grid.upsert(tid, updated.last_known_location.lat, updated.last_known_location.lon)
                if prev_custodian:
                    self.ledger.by_custodian[prev_custodian].discard(tid)
                if updated.custody.custodian_worker_hash:
                    self.ledger.by_custodian[updated.custody.custodian_worker_hash].add(tid)
            self._record(tid, ev, "APPLIED", anomalies)
            result = self._result(ev, updated, prev_status, prev_custodian, location, anomalies, "APPLIED", now)
            self._cache(key, result)
            if any(a.severity == "CRITICAL" for a in anomalies):
                logger.warning("CRITICAL anomaly on %s: %s", tid, [a.code.value for a in anomalies])
            return result

    def _record(self, tid: str, ev: CustodyEvent, outcome: str, anomalies: list[Anomaly]) -> None:
        self.ledger.history[tid].append({
            "event_id": str(ev.event_id), "action": ev.action.value, "worker_hash": ev.worker_hash,
            "scanned_at": ev.scanned_at.isoformat(), "lat": ev.gps.lat, "lon": ev.gps.lon,
            "outcome": outcome, "offline_captured": ev.offline_captured,
            "anomalies": [a.code.value for a in anomalies],
        })

    def _result(self, ev: CustodyEvent, asset: Asset, prev_status: AssetStatus, prev_custodian: str | None,
                location: LocationAssessment, anomalies: list[Anomaly], result: str, now: datetime) -> CustodyResult:
        return CustodyResult(
            event_id=ev.event_id, idempotent_replay=False, tracking_id=asset.tracking_id, action=ev.action,
            result=result,  # type: ignore[arg-type]
            previous_status=prev_status, new_status=asset.status, previous_custodian_hash=prev_custodian,
            custodian_hash=asset.custody.custodian_worker_hash, custody_version=asset.custody.custody_version,
            location=location, anomalies=anomalies, asset=self.ledger.view(asset, now), processed_at=now,
        )

    def _cache(self, key: str, result: CustodyResult) -> None:
        with self.ledger.idem_lock:
            self.ledger.idempotency[key] = result
            while len(self.ledger.idempotency) > settings.idempotency_cache_size:
                self.ledger.idempotency.popitem(last=False)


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
    ledger: Ledger
    engine: CustodyEngine
    started_at: datetime


state = AppState()


def load_ledger(path: Path) -> Ledger:
    if not path.exists():
        if not settings.auto_generate_dataset:
            raise FileNotFoundError(f"{path} not found; run dataset_generator.py")
        logger.warning("Asset ledger missing -- generating %s", path)
        import dataset_generator

        payload = dataset_generator.build_payload(dataset_generator.DEFAULT_COUNT, dataset_generator.DEFAULT_SEED,
                                                  utcnow().replace(microsecond=0))
        dataset_generator.write_atomic(str(path), payload)
    return Ledger.from_file(path)


@asynccontextmanager
async def lifespan(_: FastAPI):
    state.ledger = load_ledger(settings.ledger_path)
    state.engine = CustodyEngine(state.ledger)
    state.started_at = utcnow()
    if settings.require_api_key and "dev-asset-key-change-me" in settings.api_keys:
        logger.warning("Default development API key active -- set ASSET_API_KEYS in production.")
    logger.info("Loaded %d assets, %d workers, %d sites, %d depots", len(state.ledger.assets),
                len(state.ledger.workers), len(state.ledger.sites), len(state.ledger.depots))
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
    now = utcnow()
    by_status: dict[str, int] = defaultdict(int)
    overdue = 0
    for a in state.ledger.assets.values():
        by_status[a.status.value] += 1
        if AnomalyCode.OVERDUE_RETURN in state.ledger.flags_for(a, now):
            overdue += 1
    return {"status": "ok", "version": settings.app_version, "assets": len(state.ledger.assets),
            "by_status": dict(by_status), "overdue_assets": overdue,
            "events_cached": len(state.ledger.idempotency),
            "uptime_seconds": int((now - state.started_at).total_seconds())}


@app.get("/api/v1/assets/search", response_model=SearchPage, tags=["assets"])
def search_assets(
    _: Annotated[str, Depends(require_api_key)],
    tracking_id: Annotated[str | None, Query(min_length=4, max_length=80,
                                             description="Full UUID, QR payload, or >=4-char prefix")] = None,
    asset_class: Annotated[list[AssetClass] | None, Query()] = None,
    status: Annotated[list[AssetStatus] | None, Query()] = None,
    model: Annotated[str | None, Query(min_length=2, max_length=80)] = None,
    job_site_id: Annotated[str | None, Query(max_length=40)] = None,
    custodian_worker_hash: Annotated[str | None, Query(pattern=HASH_RE)] = None,
    region: Annotated[str | None, Query(min_length=3, max_length=3)] = None,
    near_lat: Annotated[float | None, Query(ge=-90, le=90)] = None,
    near_lon: Annotated[float | None, Query(ge=-180, le=180)] = None,
    radius_km: Annotated[float | None, Query(gt=0, le=500)] = None,
    overdue_only: Annotated[bool, Query()] = False,
    maintenance_due_only: Annotated[bool, Query()] = False,
    sort_by: Annotated[Literal["distance", "last_seen", "tracking_id", "replacement_value"], Query()] = "last_seen",
    order: Annotated[Literal["asc", "desc"], Query()] = "desc",
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=200)] = 25,
) -> SearchPage:
    geo_args = [near_lat is not None, near_lon is not None, radius_km is not None]
    if any(geo_args) and not all(geo_args):
        raise HTTPException(422, detail={"code": "INCOMPLETE_PROXIMITY_QUERY",
                                         "message": "near_lat, near_lon and radius_km must be supplied together"})
    if sort_by == "distance" and not all(geo_args):
        raise HTTPException(422, detail={"code": "DISTANCE_SORT_REQUIRES_PROXIMITY",
                                         "message": "sort_by=distance requires near_lat/near_lon/radius_km"})
    now = utcnow()
    ledger = state.ledger
    strategy = "FULL_SCAN"
    candidate_ids: list[str] | None = None

    if tracking_id:
        raw = tracking_id.strip()
        try:
            exact = decode_label(raw)
            candidate_ids = [exact] if exact in ledger.assets else []
            strategy = "ID_LOOKUP"
        except ValueError:
            prefix = raw.lower()
            if not all(ch in "0123456789abcdef-" for ch in prefix):
                raise HTTPException(422, detail={"code": "INVALID_TRACKING_ID",
                                                 "message": "tracking_id must be a UUID, QR payload or hex prefix"})
            candidate_ids = [t for t in ledger.assets if t.startswith(prefix)]
            strategy = "ID_LOOKUP"
    if all(geo_args):
        with ledger.index_lock:
            near = ledger.grid.candidates(near_lat, near_lon, radius_km)  # type: ignore[arg-type]
        candidate_ids = [c for c in candidate_ids if c in near] if candidate_ids is not None else list(near)
        if strategy == "FULL_SCAN":
            strategy = "SPATIAL_GRID"
    if candidate_ids is None:
        candidate_ids = list(ledger.assets.keys())

    classes = set(asset_class) if asset_class else None
    statuses = set(status) if status else None
    model_l = model.lower() if model else None
    rows: list[tuple[Asset, float | None]] = []
    for tid in candidate_ids:
        a = ledger.assets[tid]
        if classes and a.asset_class not in classes:
            continue
        if statuses and a.status not in statuses:
            continue
        if model_l and model_l not in a.asset_model_label.lower():
            continue
        if job_site_id and a.active_job_site_id != job_site_id:
            continue
        if custodian_worker_hash and a.custody.custodian_worker_hash != custodian_worker_hash:
            continue
        if region and a.home_region != region.upper():
            continue
        dist_km = None
        if all(geo_args):
            dist_km = haversine_m(near_lat, near_lon, a.last_known_location.lat,  # type: ignore[arg-type]
                                  a.last_known_location.lon) / 1000
            if dist_km > radius_km:  # type: ignore[operator]
                continue
        flags = ledger.flags_for(a, now)
        if overdue_only and AnomalyCode.OVERDUE_RETURN not in flags:
            continue
        if maintenance_due_only and AnomalyCode.MAINTENANCE_OVERDUE not in flags:
            continue
        rows.append((a, dist_km))

    reverse = order == "desc"
    if sort_by == "distance":
        rows.sort(key=lambda r: (r[1], r[0].tracking_id), reverse=reverse)
    elif sort_by == "last_seen":
        rows.sort(key=lambda r: (r[0].last_known_location.captured_at, r[0].tracking_id), reverse=reverse)
    elif sort_by == "replacement_value":
        rows.sort(key=lambda r: (r[0].replacement_value, r[0].tracking_id), reverse=reverse)
    else:
        rows.sort(key=lambda r: r[0].tracking_id, reverse=reverse)

    total = len(rows)
    start = (page - 1) * page_size
    window = rows[start:start + page_size]
    return SearchPage(
        data=[ledger.view(a, now, d) for a, d in window], page=page, page_size=page_size, total_items=total,
        total_pages=math.ceil(total / page_size) if total else 0, has_next=start + page_size < total,
        filters_applied={"tracking_id": tracking_id,
                         "asset_class": sorted(c.value for c in classes) if classes else None,
                         "status": sorted(s.value for s in statuses) if statuses else None, "model": model,
                         "job_site_id": job_site_id, "custodian_worker_hash": custodian_worker_hash,
                         "region": region, "near_lat": near_lat, "near_lon": near_lon, "radius_km": radius_km,
                         "overdue_only": overdue_only, "maintenance_due_only": maintenance_due_only,
                         "sort_by": sort_by, "order": order},
        query_strategy=strategy,  # type: ignore[arg-type]
    )


@app.post("/api/v1/assets/custody-log", response_model=CustodyResult, tags=["assets"])
def custody_log(event: CustodyEvent, actor: Annotated[str, Depends(require_api_key)]) -> CustodyResult:
    result = state.engine.process(event, utcnow())
    logger.info("custody %s %s -> %s (%s) by key %s", event.action.value, result.tracking_id, result.new_status.value,
                result.result, actor)
    return result


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000)
