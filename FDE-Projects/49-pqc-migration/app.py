"""
Post-Quantum Cryptography Migration & Crypto-Agility
====================================================

A service over a cryptographic inventory: 4,000 keys, certificates and protocol
endpoints across 400 systems, 42 algorithms, 36 hardware security modules and
44 software components.

What it is for
--------------
The hard part of a post-quantum migration is not choosing ML-KEM. It is knowing
what you have, which of it a quantum adversary can already harvest, what each
replacement costs on the wire and in the module, what order any of it can be
done in, and whether that order finishes before the data stops being worth
protecting. This service answers those questions from an inventory.

What it computes
----------------
* **Quantum exposure.** Shor's algorithm takes the private key out of anything
  built on factoring or discrete logs, whatever the key size. Grover halves a
  symmetric search space. The two produce different answers and different
  remedies, so they are reported separately.
* **Harvest now, decrypt later.** Traffic recorded today is decrypted the day
  the machine exists. That is a confidentiality problem, so it applies to key
  establishment and bulk encryption and *not* to signatures -- a signature
  forged in 2040 cannot retroactively sign a 2026 binary. A signature trusted
  past the horizon is a separate problem, and gets a separate flag.
* **Mosca's inequality.** If the time the data must stay secret plus the time
  the migration takes is longer than the time until a cryptographically
  relevant quantum computer, the migration is already late. The migration time
  is the longest path through the dependency graph, not this one system's
  effort.
* **The wire cost.** A hybrid key exchange carries both shares and a lattice
  signature is fifty times an Ed25519 one. A three-certificate chain on
  ML-DSA-65 does not fit in TCP's initial congestion window, which costs a
  round trip on every fresh connection. This is the part that breaks a
  migration in production, and it is arithmetic, so it is computed.
* **The module and the library.** A key that has to live in an HSM can only
  move when that HSM has post-quantum firmware, enough throughput and enough
  slots -- post-quantum keys are bigger -- and when the software talking to it
  can speak the algorithm at all.
* **The order.** A plan that ignores the dependency graph is a list, not a
  plan. Waves respect precedence and a quarterly engineering budget, and the
  answer says which assets miss the published deadline and by how much.

Endpoints
---------
GET  /api/v1/assets/posture      Per-asset exposure, findings and target state.
POST /api/v1/migration/plan      Sequence the migration into waves (SIMULATE/COMMIT).
GET  /api/v1/inventory/cbom      Cryptographic bill of materials and readiness.
GET  /health                     Liveness and readiness.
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
from datetime import datetime, timezone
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
from collections.abc import Sequence

BASE_DIR = Path(__file__).resolve().parent

# =========================================================================== #
# Service infrastructure: settings base, errors, security, dataset IO         #
# =========================================================================== #
DEV_API_KEY = "dev-pqc-key-change-me"
CENT = Decimal("0.01")


class ServiceSettings(BaseSettings):
    """Common runtime settings. Every field can be overridden with ``PQC_<FIELD_NAME>``."""

    model_config = SettingsConfigDict(env_prefix="PQC_", env_file=".env", extra="ignore")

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
        logging.getLogger("security").warning("Default development API key is active -- set PQC_API_KEYS.")


class Settings(ServiceSettings):
    dataset_path: Path = BASE_DIR / "crypto_inventory.json"
    max_plan_assets: int = Field(default=4000, ge=1, le=50_000)
    max_waves: int = Field(default=40, ge=1, le=400)
    default_engineer_days_per_wave: float = Field(default=2000.0, gt=0)
    quarters_per_year: int = Field(default=4, ge=1, le=12)


settings = Settings()
logger = configure_logging("pqc")

FLAGS = {
    "SHOR_BROKEN": "Shor's algorithm recovers the private key; the key size does not help.",
    "GROVER_WEAKENED": "Grover's algorithm halves the search space, leaving this below the "
                       "post-quantum strength floor.",
    "HNDL_EXPOSED": "Confidentiality material whose data outlives the quantum horizon: "
                    "traffic recorded today is readable later.",
    "LONG_LIVED_SIGNATURE": "A signature that must still be trusted after the quantum "
                            "horizon, signed with an algorithm that will not be.",
    "MOSCA_BREACH": "Secrecy lifetime plus migration time is longer than the time left.",
    "ALGORITHM_DISALLOWED": "The algorithm is disallowed by the standard it was approved under.",
    "ALGORITHM_DEPRECATED": "The algorithm is deprecated and may only be used while it is "
                            "being replaced.",
    "KEY_SIZE_BELOW_MINIMUM": "Below the classical strength floor, before quantum is "
                              "considered at all.",
    "CERTIFICATE_EXPIRED": "The certificate's validity has passed.",
    "CERTIFICATE_EXPIRING_SOON": "The certificate expires inside the renewal window.",
    "CRYPTO_PERIOD_EXCEEDED": "The key has been in service longer than its crypto-period.",
    "CHAIN_WEAKER_THAN_LEAF": "An issuer above this certificate is weaker than the leaf, so "
                              "the chain is worth the weakest link and not the strongest.",
    "HANDSHAKE_EXCEEDS_INITCWND": "After migration the handshake no longer fits in the "
                                  "initial congestion window, costing a round trip.",
    "LATENCY_BUDGET_EXCEEDED": "The migrated handshake costs more than this endpoint's "
                               "latency budget allows.",
    "CONSTRAINED_DEVICE_SIGNATURE_TOO_LARGE": "No approved post-quantum signature fits this "
                                              "device's signature budget.",
    "NO_PQC_SUCCESSOR": "The standards offer nothing for this primitive at this strength.",
    "HSM_REPLACEMENT_REQUIRED": "The module's hardware cannot do post-quantum work at all.",
    "HSM_FIRMWARE_LACKS_PQC": "The module can, but the installed firmware cannot.",
    "HSM_CAPACITY_EXCEEDED": "The post-quantum load asked of this module is beyond its "
                             "throughput.",
    "HSM_SLOTS_EXHAUSTED": "Post-quantum keys need more slots than the module has left.",
    "LIBRARY_LACKS_PQC": "The software component in front of this key has no finished "
                         "post-quantum support.",
}

SEVERITY_OF_FLAG = {
    "SHOR_BROKEN": "HIGH", "GROVER_WEAKENED": "HIGH", "HNDL_EXPOSED": "CRITICAL",
    "LONG_LIVED_SIGNATURE": "HIGH", "MOSCA_BREACH": "CRITICAL",
    "ALGORITHM_DISALLOWED": "CRITICAL", "ALGORITHM_DEPRECATED": "MEDIUM",
    "KEY_SIZE_BELOW_MINIMUM": "HIGH", "CERTIFICATE_EXPIRED": "CRITICAL",
    "CERTIFICATE_EXPIRING_SOON": "MEDIUM", "CRYPTO_PERIOD_EXCEEDED": "MEDIUM",
    "CHAIN_WEAKER_THAN_LEAF": "HIGH", "HANDSHAKE_EXCEEDS_INITCWND": "MEDIUM",
    "LATENCY_BUDGET_EXCEEDED": "HIGH", "CONSTRAINED_DEVICE_SIGNATURE_TOO_LARGE": "HIGH",
    "NO_PQC_SUCCESSOR": "HIGH", "HSM_REPLACEMENT_REQUIRED": "HIGH",
    "HSM_FIRMWARE_LACKS_PQC": "MEDIUM", "HSM_CAPACITY_EXCEEDED": "MEDIUM",
    "HSM_SLOTS_EXHAUSTED": "MEDIUM", "LIBRARY_LACKS_PQC": "MEDIUM",
}
SEVERITY_RANK = {"CRITICAL": 3, "HIGH": 2, "MEDIUM": 1}

# What the priority score is made of. Published so a disputed ranking can be argued
# about in terms of the weights rather than in terms of the number.
PRIORITY_WEIGHTS = {
    "HNDL_EXPOSED": 40.0,
    "MOSCA_BREACH": 30.0,
    "LONG_LIVED_SIGNATURE": 25.0,
    "ALGORITHM_DISALLOWED": 12.0,
    "CERTIFICATE_EXPIRED": 10.0,
    "INTERNET_FACING": 15.0,
}
CRITICALITY_WEIGHT = {"TIER_1": 20.0, "TIER_2": 14.0, "TIER_3": 8.0, "TIER_4": 4.0}
CLASSIFICATION_WEIGHT = {"SECRET": 20.0, "CONFIDENTIAL": 12.0, "INTERNAL": 6.0, "PUBLIC": 2.0}

PREREQUISITE_EFFORT_DAYS = {
    "HSM_REPLACEMENT_REQUIRED": 45.0,
    "HSM_FIRMWARE_LACKS_PQC": 12.0,
    "HSM_CAPACITY_EXCEEDED": 30.0,
    "HSM_SLOTS_EXHAUSTED": 20.0,
}


# =========================================================================== #
# Dataset models                                                              #
# =========================================================================== #
class Milestone(StrictModel):
    milestone_id: str
    name: str
    deadline_year: int = Field(ge=2000, le=2200)
    note: str


class Programme(StrictModel):
    name: str
    standard: str
    as_of_utc: datetime
    crq_year_estimate: int = Field(ge=2000, le=2200)
    crq_horizon_years: int = Field(ge=0, le=100)
    crq_basis: str
    minimum_classical_strength_bits: int = Field(ge=1, le=1024)
    minimum_quantum_strength_bits: int = Field(ge=1, le=1024)
    working_days_per_year: int = Field(ge=1, le=366)
    hybrid_required_until_year: int = Field(ge=2000, le=2200)
    certificate_expiry_warning_days: int = Field(ge=0, le=3650)
    initial_congestion_window_segments: int = Field(ge=1, le=200)
    tcp_ip_overhead_bytes: int = Field(ge=0, le=4096)
    certificate_overhead_bytes: int = Field(ge=0, le=65536)
    handshake_fixed_overhead_bytes: int = Field(ge=0, le=65536)
    hsm_slots_per_pqc_key: int = Field(ge=1, le=64)
    security_category_bits: dict[str, int]
    target_security_category_by_classification: dict[str, int]
    crypto_period_days_by_asset_type: dict[str, int]
    confidentiality_kinds: list[str]
    signature_kinds: list[str]
    successor_kind: dict[str, str | None]
    milestones: list[Milestone]
    notes: str

    @field_validator("as_of_utc")
    @classmethod
    def _aware(cls, value: datetime) -> datetime:
        return require_aware(value, "as_of_utc")


class Algorithm(StrictModel):
    algorithm_id: str
    family: str
    kind: str
    standard: str
    nist_status: str
    classical_strength_bits: int = Field(ge=0, le=4096)
    quantum_strength_bits: int = Field(ge=0, le=4096)
    nist_security_category: int | None = None
    public_key_bytes: int = Field(ge=0, le=1_000_000)
    private_key_bytes: int = Field(ge=0, le=1_000_000)
    output_bytes: int = Field(ge=0, le=1_000_000)
    reference_ops_per_second: int = Field(ge=0)
    shor_broken: bool
    note: str


class Hsm(StrictModel):
    hsm_id: str
    model: str
    firmware_version: str
    fips_140_3_level: int = Field(ge=1, le=4)
    pqc_capable_hardware: bool
    pqc_firmware_installed: bool
    pqc_firmware_available: bool
    max_classical_ops_per_second: int = Field(ge=0)
    max_pqc_ops_per_second: int = Field(ge=0)
    key_slots: int = Field(ge=1)
    key_slots_used: int = Field(ge=0)
    location: str
    note: str


class Library(StrictModel):
    library_id: str
    name: str
    installed_version: str
    pqc_support: Literal["NONE", "EXPERIMENTAL", "SUPPORTED"]
    first_pqc_version: str
    upgrade_effort_days: int = Field(ge=0)
    note: str


class System(StrictModel):
    system_id: str
    name: str
    business_unit: str
    criticality: Literal["TIER_1", "TIER_2", "TIER_3", "TIER_4"]
    data_classification: Literal["PUBLIC", "INTERNAL", "CONFIDENTIAL", "SECRET"]
    data_retention_years: int = Field(ge=0, le=200)
    internet_facing: bool
    regulated_by: list[str]
    hsm_id: str | None
    library_id: str
    parallel_migration_teams: int = Field(ge=1, le=20)
    depends_on: list[str]


class Asset(StrictModel):
    asset_id: str
    system_id: str
    asset_type: str
    algorithm_id: str
    algorithm_kind: str
    hybrid_with: str | None
    subject: str
    created_utc: datetime
    last_rotated_utc: datetime
    expires_utc: datetime | None
    rotation_period_days: int = Field(gt=0)
    issuing_chain: list[str]
    protocol: str | None
    kex_algorithm_id: str | None
    path_mtu_bytes: int = Field(ge=576, le=65536)
    round_trip_ms: float = Field(ge=0)
    handshake_latency_budget_ms: float | None = Field(default=None, ge=0)
    hsm_operations_per_second_peak: int = Field(ge=0)
    remediation_effort_days: int = Field(gt=0)
    embedded_device: bool
    signature_size_budget_bytes: int | None = Field(default=None, ge=0)
    signature_trust_horizon_years: int = Field(ge=0, le=200)
    owner: str
    synthetic_scenario: str
    synthetic_expected_flags: list[str]

    @field_validator("created_utc", "last_rotated_utc", "expires_utc")
    @classmethod
    def _aware(cls, value: datetime | None) -> datetime | None:
        return require_aware(value, "timestamp")


# =========================================================================== #
# Response models                                                             #
# =========================================================================== #
class StrengthView(BaseModel):
    algorithm_id: str
    family: str
    kind: str
    standard: str
    nist_status: str
    classical_strength_bits: int
    quantum_strength_bits: int
    shor_broken: bool
    meets_classical_floor: bool
    meets_quantum_floor: bool
    note: str


class MoscaView(BaseModel):
    secrecy_years: float
    migration_years: float
    quantum_horizon_years: float
    sum_years: float
    breached: bool
    shortfall_years: float
    dependency_path_days: float
    explanation: str


class HandshakeView(BaseModel):
    protocol: str
    bytes_today: int
    bytes_after_migration: int
    growth_bytes: int
    initial_congestion_window_bytes: int
    fits_today: bool
    fits_after_migration: bool
    round_trips_today: int
    round_trips_after_migration: int
    added_latency_ms: float
    latency_budget_ms: float | None
    within_budget: bool | None
    chain_after_migration: list[str]


class TargetView(BaseModel):
    needs_migration: bool
    target_algorithm_id: str | None
    target_security_category: int
    target_strength_bits: int
    hybrid_partner_id: str | None
    public_key_growth_bytes: int | None
    output_growth_bytes: int | None
    rationale: str


class DependencyModuleView(BaseModel):
    hsm_id: str | None
    hsm_model: str | None
    pqc_capable_hardware: bool | None
    pqc_firmware_installed: bool | None
    pqc_ops_demanded: float | None
    pqc_ops_available: int | None
    slots_demanded: int | None
    slots_available: int | None
    library_id: str
    library_name: str
    library_pqc_support: str


class AssetRow(BaseModel):
    asset_id: str
    system_id: str
    system_name: str
    business_unit: str
    criticality: str
    data_classification: str
    internet_facing: bool
    asset_type: str
    subject: str
    owner: str
    algorithm: StrengthView
    issuing_chain: list[StrengthView]
    chain_quantum_strength_bits: int | None
    quantum_exposed: bool
    harvest_now_decrypt_later: bool
    mosca: MoscaView | None
    handshake: HandshakeView | None
    target: TargetView
    modules: DependencyModuleView
    remediation_effort_days: int
    age_days: int
    crypto_period_days: int
    days_to_expiry: int | None
    priority_score: float
    priority_basis: dict[str, float]
    severity: str | None
    flags: list[str]
    flag_notes: list[str]
    plan_id: str | None
    planned_wave: int | None


class PosturePage(BaseModel):
    as_of_utc: datetime
    standard: str
    quantum_horizon_year: int
    data: list[AssetRow]
    pagination: PageMeta
    summary: dict[str, Any]


class PlanRequest(StrictModel):
    request_id: uuid.UUID
    mode: Literal["SIMULATE", "COMMIT"] = "SIMULATE"
    plan_id: str = Field(pattern=r"^PLAN-[A-Z0-9-]{3,24}$")
    plan_name: str = Field(min_length=3, max_length=160)
    requested_by: str = Field(min_length=2, max_length=80)
    business_unit: list[str] | None = Field(default=None, max_length=24)
    criticality: list[Literal["TIER_1", "TIER_2", "TIER_3", "TIER_4"]] | None = None
    system_id: list[str] | None = Field(default=None, max_length=400)
    asset_id: list[str] | None = Field(default=None, max_length=4000)
    flag: list[str] | None = Field(default=None, max_length=24)
    engineer_days_per_wave: float = Field(default=2000.0, gt=0, le=1_000_000)
    first_wave_year: int | None = Field(default=None, ge=2000, le=2200)
    deadline_year: int | None = Field(default=None, ge=2000, le=2200)
    include_already_compliant: bool = False
    note: str | None = Field(default=None, max_length=500)

    @model_validator(mode="after")
    def _coherent(self) -> "PlanRequest":
        for name in ("business_unit", "criticality", "system_id", "asset_id", "flag"):
            value = getattr(self, name)
            if value is not None and len(set(value)) != len(value):
                raise ValueError(f"{name} must be distinct")
        if self.deadline_year is not None and self.first_wave_year is not None \
                and self.deadline_year < self.first_wave_year:
            raise ValueError("the deadline cannot fall before the first wave")
        return self


class WaveAsset(BaseModel):
    asset_id: str
    system_id: str
    asset_type: str
    from_algorithm_id: str
    to_algorithm_id: str | None
    effort_days: int
    priority_score: float
    flags: list[str]


class Prerequisite(BaseModel):
    kind: str
    target_id: str
    description: str
    effort_days: float
    blocks_assets: int


class Wave(BaseModel):
    wave: int
    year: int
    quarter: int
    label: str
    systems: list[str]
    asset_count: int
    engineer_days: float
    capacity_days: float
    over_capacity: bool
    prerequisites: list[Prerequisite]
    prerequisite_days: float
    assets: list[WaveAsset]
    highest_priority_asset: str | None


class Slippage(BaseModel):
    asset_id: str
    system_id: str
    wave: int
    completion_year: int
    deadline_year: int
    years_late: float
    mosca_shortfall_years: float
    reason: str


class PlanResponse(BaseModel):
    request_id: uuid.UUID
    idempotent_replay: bool
    mode: str
    committed: bool
    plan_id: str
    plan_name: str
    requested_by: str
    planned_at: datetime
    scope: dict[str, Any]
    assets_in_scope: int
    assets_planned: int
    assets_excluded: dict[str, int]
    total_effort_days: float
    prerequisite_effort_days: float
    waves: list[Wave]
    wave_count: int
    first_wave_year: int
    completion_year: int
    deadline_year: int | None
    meets_deadline: bool | None
    slippage: list[Slippage]
    residual_risk: dict[str, Any]
    critical_path: list[str]
    warnings: list[str]


class CbomComponent(BaseModel):
    algorithm_id: str
    family: str
    kind: str
    standard: str
    nist_status: str
    classical_strength_bits: int
    quantum_strength_bits: int
    asset_count: int
    system_count: int
    asset_types: list[str]
    quantum_safe: bool
    successor_algorithm_ids: list[str]
    occurrences_by_business_unit: dict[str, int]


class CbomResponse(BaseModel):
    as_of_utc: datetime
    standard: str
    bom_format: str
    scope: dict[str, Any]
    components: list[CbomComponent]
    grouped: dict[str, Any]
    quantum_readiness: dict[str, Any]
    milestones: list[dict[str, Any]]
    pagination: PageMeta


# =========================================================================== #
# Engine                                                                      #
# =========================================================================== #
class Engine:
    def __init__(self, raw: dict[str, Any]) -> None:
        self.metadata = raw.get("metadata", {})
        self.programme = Programme.model_validate(raw["programme"])
        self.algorithms = {a.algorithm_id: a for a in parse_rows(Algorithm, raw, "algorithms")}
        self.hsms = {h.hsm_id: h for h in parse_rows(Hsm, raw, "hardware_security_modules")}
        self.libraries = {lib.library_id: lib for lib in parse_rows(Library, raw, "libraries")}
        self.systems = {s.system_id: s for s in parse_rows(System, raw, "systems")}
        self.assets = {a.asset_id: a for a in parse_rows(Asset, raw, "assets")}
        self.as_of = self.programme.as_of_utc
        self.lock = threading.RLock()
        self.plans: dict[str, dict[str, Any]] = {}
        self._rows: dict[str, AssetRow] = {}

        for system in self.systems.values():
            if system.hsm_id is not None and system.hsm_id not in self.hsms:
                raise ValueError(f"{system.system_id}: unknown hsm")
            if system.library_id not in self.libraries:
                raise ValueError(f"{system.system_id}: unknown library")
            for dependency in system.depends_on:
                if dependency not in self.systems:
                    raise ValueError(f"{system.system_id}: unknown dependency")
        for asset in self.assets.values():
            if asset.system_id not in self.systems:
                raise ValueError(f"{asset.asset_id}: unknown system")
            if asset.algorithm_id not in self.algorithms:
                raise ValueError(f"{asset.asset_id}: unknown algorithm")

        self.assets_by_system: dict[str, list[Asset]] = defaultdict(list)
        for asset in self.assets.values():
            self.assets_by_system[asset.system_id].append(asset)

        # ---- the longest path through the dependency graph ------------------
        self.system_effort_days: dict[str, float] = {}
        for system_id, owned in self.assets_by_system.items():
            total = float(sum(a.remediation_effort_days for a in owned))
            self.system_effort_days[system_id] = \
                total / self.systems[system_id].parallel_migration_teams
        self.path_days: dict[str, float] = {}
        for system_id in self.systems:
            self._path_days(system_id)

        # ---- what each module is asked to carry after the migration ---------
        demand: dict[str, float] = defaultdict(float)
        keys: dict[str, int] = defaultdict(int)
        for asset in self.assets.values():
            system = self.systems[asset.system_id]
            if system.hsm_id is None:
                continue
            keys[system.hsm_id] += 1
            if self.target_for(asset)[1]:
                demand[system.hsm_id] += asset.hsm_operations_per_second_peak
        self.hsm_demand = dict(demand)
        self.hsm_keys = dict(keys)
        slots = self.programme.hsm_slots_per_pqc_key
        self.hsm_overloaded = {
            hid for hid, load in self.hsm_demand.items()
            if self.hsms[hid].pqc_capable_hardware and load > self.hsms[hid].max_pqc_ops_per_second}
        self.hsm_slots_exhausted = {
            hid for hid, count in self.hsm_keys.items()
            if self.hsms[hid].pqc_capable_hardware and count * slots > self.hsms[hid].key_slots}

    # ------------------------------------------------------------------ #
    def _path_days(self, system_id: str, seen: Sequence[str] = ()) -> float:
        if system_id in self.path_days:
            return self.path_days[system_id]
        if system_id in seen:
            raise ValueError(f"{system_id}: the dependency graph has a cycle")
        upstream = 0.0
        for dependency in self.systems[system_id].depends_on:
            upstream = max(upstream, self._path_days(dependency,
                                                     list(seen) + [system_id]))
        self.path_days[system_id] = upstream + self.system_effort_days.get(system_id, 0.0)
        return self.path_days[system_id]

    # ------------------------------------------------------------------ #
    def target_bits_for(self, system: System) -> tuple[int, int]:
        """The NIST security category this system's data calls for, and its bit level."""
        category = self.programme.target_security_category_by_classification[
            system.data_classification]
        return category, self.programme.security_category_bits[str(category)]

    def select_successor(self, kind: str, target_bits: int, size_budget: int | None = None,
                         allow_stateful: bool = False) -> str | None:
        """The smallest-on-the-wire finished post-quantum standard that is strong enough."""
        allowed = {"PQC_STANDARD"}
        if allow_stateful:
            allowed.add("PQC_STANDARD_STATEFUL")
        candidates = [a for a in self.algorithms.values()
                      if a.kind == kind and a.nist_status in allowed
                      and a.quantum_strength_bits >= target_bits]
        if size_budget is not None:
            candidates = [a for a in candidates if a.output_bytes <= size_budget]
        if not candidates:
            return None
        candidates.sort(key=lambda a: (a.output_bytes + a.public_key_bytes, a.algorithm_id))
        return candidates[0].algorithm_id

    def select_longer_key(self, kind: str, floor_bits: int) -> str | None:
        """For symmetric and hash primitives the remedy is a longer key, not a new family."""
        candidates = [a for a in self.algorithms.values()
                      if a.kind == kind and a.nist_status == "APPROVED"
                      and a.quantum_strength_bits >= floor_bits]
        if not candidates:
            return None
        candidates.sort(key=lambda a: (a.quantum_strength_bits, a.algorithm_id))
        return candidates[0].algorithm_id

    def target_for(self, asset: Asset) -> tuple[str | None, bool]:
        """The algorithm this asset should carry afterwards, and whether it has to move."""
        system = self.systems[asset.system_id]
        algorithm = self.algorithms[asset.algorithm_id]
        kind = algorithm.kind
        floor = self.programme.minimum_quantum_strength_bits
        _category, target_bits = self.target_bits_for(system)
        if kind in ("SYMMETRIC", "HASH", "MAC"):
            if algorithm.quantum_strength_bits >= floor and algorithm.nist_status == "APPROVED":
                return asset.algorithm_id, False
            return self.select_longer_key(kind, floor), True
        if algorithm.nist_status in ("PQC_STANDARD", "PQC_STANDARD_STATEFUL") \
                and algorithm.quantum_strength_bits >= target_bits:
            return asset.algorithm_id, False
        successor_kind = self.programme.successor_kind.get(kind)
        if successor_kind is None:
            return None, True
        budget = (asset.signature_size_budget_bytes
                  if asset.embedded_device and kind == "SIGNATURE" else None)
        chosen = self.select_successor(successor_kind, target_bits, size_budget=budget)
        if chosen is None and budget is not None:
            chosen = self.select_successor(successor_kind, target_bits, size_budget=budget,
                                           allow_stateful=True)
        return chosen, True

    def any_successor_exists(self, asset: Asset) -> bool:
        """Whether the standards offer anything for this primitive at this strength."""
        system = self.systems[asset.system_id]
        kind = self.algorithms[asset.algorithm_id].kind
        _category, target_bits = self.target_bits_for(system)
        if kind in ("SYMMETRIC", "HASH", "MAC"):
            return self.select_longer_key(
                kind, self.programme.minimum_quantum_strength_bits) is not None
        successor_kind = self.programme.successor_kind.get(kind)
        if successor_kind is None:
            return False
        return (self.select_successor(successor_kind, target_bits) is not None
                or self.select_successor(successor_kind, target_bits,
                                         allow_stateful=True) is not None)

    # ------------------------------------------------------------------ #
    def handshake_bytes(self, chain: list[str], kex_id: str | None,
                        hybrid_id: str | None) -> int:
        total = self.programme.handshake_fixed_overhead_bytes
        for share in (kex_id, hybrid_id):
            if share is None:
                continue
            algorithm = self.algorithms[share]
            total += algorithm.public_key_bytes + max(algorithm.output_bytes,
                                                      algorithm.public_key_bytes)
        for link in chain:
            algorithm = self.algorithms[link]
            total += (self.programme.certificate_overhead_bytes + algorithm.public_key_bytes
                      + algorithm.output_bytes)
        return total

    def migrate_signature(self, algorithm_id: str, target_bits: int) -> str:
        algorithm = self.algorithms[algorithm_id]
        if algorithm.nist_status in ("PQC_STANDARD", "PQC_STANDARD_STATEFUL") \
                and algorithm.quantum_strength_bits >= target_bits:
            return algorithm_id
        return self.select_successor("SIGNATURE", target_bits) or algorithm_id

    def handshake_view(self, asset: Asset, target_id: str | None) -> HandshakeView | None:
        if asset.protocol is None:
            return None
        system = self.systems[asset.system_id]
        _category, target_bits = self.target_bits_for(system)
        hybrid_required = self.as_of.year < self.programme.hybrid_required_until_year
        kind = self.algorithms[asset.algorithm_id].kind

        before_chain = ([asset.algorithm_id] + list(asset.issuing_chain)
                        if asset.issuing_chain else [])
        before = self.handshake_bytes(before_chain, asset.kex_algorithm_id, asset.hybrid_with)

        kex_after = asset.kex_algorithm_id
        hybrid_after = asset.hybrid_with
        if kind in ("KEM", "KEX"):
            kex_after = target_id or asset.algorithm_id
            hybrid_after = (asset.algorithm_id if hybrid_required
                            and kex_after != asset.algorithm_id else asset.hybrid_with)
        elif asset.kex_algorithm_id is not None:
            replacement = self.select_successor("KEM", target_bits)
            if replacement is not None:
                kex_after = replacement
                hybrid_after = asset.kex_algorithm_id if hybrid_required else None

        after_chain: list[str] = []
        if asset.issuing_chain:
            leaf = target_id if (kind == "SIGNATURE" and target_id) else asset.algorithm_id
            after_chain = [leaf] + [self.migrate_signature(link, target_bits)
                                    for link in asset.issuing_chain]
        after = self.handshake_bytes(after_chain, kex_after, hybrid_after)

        initcwnd = (self.programme.initial_congestion_window_segments
                    * (asset.path_mtu_bytes - self.programme.tcp_ip_overhead_bytes))
        trips_before = 1 + max(0, math.ceil(before / initcwnd) - 1) if initcwnd > 0 else 1
        trips_after = 1 + max(0, math.ceil(after / initcwnd) - 1) if initcwnd > 0 else 1
        added = (trips_after - trips_before) * asset.round_trip_ms
        within = None
        if asset.handshake_latency_budget_ms is not None:
            within = trips_after * asset.round_trip_ms <= asset.handshake_latency_budget_ms
        return HandshakeView(
            protocol=asset.protocol, bytes_today=before, bytes_after_migration=after,
            growth_bytes=after - before, initial_congestion_window_bytes=initcwnd,
            fits_today=before <= initcwnd, fits_after_migration=after <= initcwnd,
            round_trips_today=trips_before, round_trips_after_migration=trips_after,
            added_latency_ms=round(added, 4),
            latency_budget_ms=asset.handshake_latency_budget_ms, within_budget=within,
            chain_after_migration=after_chain)

    # ------------------------------------------------------------------ #
    def strength_view(self, algorithm_id: str) -> StrengthView:
        algorithm = self.algorithms[algorithm_id]
        return StrengthView(
            algorithm_id=algorithm.algorithm_id, family=algorithm.family, kind=algorithm.kind,
            standard=algorithm.standard, nist_status=algorithm.nist_status,
            classical_strength_bits=algorithm.classical_strength_bits,
            quantum_strength_bits=algorithm.quantum_strength_bits,
            shor_broken=algorithm.shor_broken,
            meets_classical_floor=(algorithm.classical_strength_bits
                                   >= self.programme.minimum_classical_strength_bits),
            meets_quantum_floor=(algorithm.quantum_strength_bits
                                 >= self.programme.minimum_quantum_strength_bits),
            note=algorithm.note)

    def mosca_view(self, asset: Asset) -> MoscaView | None:
        algorithm = self.algorithms[asset.algorithm_id]
        if algorithm.quantum_strength_bits >= self.programme.minimum_quantum_strength_bits:
            return None
        system = self.systems[asset.system_id]
        if algorithm.kind in self.programme.confidentiality_kinds:
            secrecy = float(system.data_retention_years)
            basis = "how long the data this protects must stay confidential"
        else:
            secrecy = float(asset.signature_trust_horizon_years)
            basis = "how long this signature must still be trusted"
        path = self.path_days.get(asset.system_id, 0.0)
        migration = path / self.programme.working_days_per_year
        horizon = float(self.programme.crq_horizon_years)
        total = secrecy + migration
        return MoscaView(
            secrecy_years=round(secrecy, 4), migration_years=round(migration, 4),
            quantum_horizon_years=horizon, sum_years=round(total, 4),
            breached=total > horizon, shortfall_years=round(max(0.0, total - horizon), 4),
            dependency_path_days=round(path, 2),
            explanation=(f"X is {basis} ({secrecy:.0f} years); Y is the longest path through "
                         f"the dependency graph to this system ({path:.0f} engineer-days, "
                         f"{migration:.2f} years); Z is {horizon:.0f} years. X + Y "
                         f"{'exceeds' if total > horizon else 'is within'} Z."))

    def flags_for(self, asset: Asset, target_id: str | None, needs_migration: bool,
                  handshake: HandshakeView | None, mosca: MoscaView | None) -> list[str]:
        flags: list[str] = []
        system = self.systems[asset.system_id]
        algorithm = self.algorithms[asset.algorithm_id]
        kind = algorithm.kind
        floor = self.programme.minimum_quantum_strength_bits

        if algorithm.nist_status == "DISALLOWED":
            flags.append("ALGORITHM_DISALLOWED")
        elif algorithm.nist_status == "DEPRECATED":
            flags.append("ALGORITHM_DEPRECATED")
        if algorithm.classical_strength_bits < self.programme.minimum_classical_strength_bits:
            flags.append("KEY_SIZE_BELOW_MINIMUM")
        if algorithm.shor_broken:
            flags.append("SHOR_BROKEN")
        elif algorithm.quantum_strength_bits < floor:
            flags.append("GROVER_WEAKENED")

        exposed = algorithm.quantum_strength_bits < floor
        if kind in self.programme.confidentiality_kinds and exposed \
                and system.data_retention_years >= self.programme.crq_horizon_years:
            flags.append("HNDL_EXPOSED")
        if kind in self.programme.signature_kinds and algorithm.shor_broken \
                and asset.signature_trust_horizon_years >= self.programme.crq_horizon_years:
            flags.append("LONG_LIVED_SIGNATURE")
        if mosca is not None and mosca.breached:
            flags.append("MOSCA_BREACH")

        if asset.expires_utc is not None:
            if asset.expires_utc <= self.as_of:
                flags.append("CERTIFICATE_EXPIRED")
            elif (asset.expires_utc - self.as_of).days \
                    <= self.programme.certificate_expiry_warning_days:
                flags.append("CERTIFICATE_EXPIRING_SOON")
        if (self.as_of - asset.last_rotated_utc).days > asset.rotation_period_days:
            flags.append("CRYPTO_PERIOD_EXCEEDED")

        for link in asset.issuing_chain:
            issuer = self.algorithms[link]
            if issuer.quantum_strength_bits < algorithm.quantum_strength_bits \
                    or issuer.classical_strength_bits < algorithm.classical_strength_bits:
                flags.append("CHAIN_WEAKER_THAN_LEAF")
                break

        if handshake is not None:
            if not handshake.fits_after_migration:
                flags.append("HANDSHAKE_EXCEEDS_INITCWND")
            if handshake.within_budget is False:
                flags.append("LATENCY_BUDGET_EXCEEDED")

        if asset.embedded_device and asset.signature_size_budget_bytes is not None \
                and kind == "SIGNATURE" and needs_migration:
            if target_id is None \
                    or self.algorithms[target_id].output_bytes > asset.signature_size_budget_bytes:
                flags.append("CONSTRAINED_DEVICE_SIGNATURE_TOO_LARGE")
        if needs_migration and not self.any_successor_exists(asset):
            flags.append("NO_PQC_SUCCESSOR")
        if needs_migration and system.hsm_id is not None:
            hsm = self.hsms[system.hsm_id]
            if not hsm.pqc_capable_hardware:
                flags.append("HSM_REPLACEMENT_REQUIRED")
            else:
                if not hsm.pqc_firmware_installed:
                    flags.append("HSM_FIRMWARE_LACKS_PQC")
                if system.hsm_id in self.hsm_overloaded:
                    flags.append("HSM_CAPACITY_EXCEEDED")
                if system.hsm_id in self.hsm_slots_exhausted:
                    flags.append("HSM_SLOTS_EXHAUSTED")
        if needs_migration and self.libraries[system.library_id].pqc_support != "SUPPORTED":
            flags.append("LIBRARY_LACKS_PQC")
        return sorted(set(flags))

    def priority(self, asset: Asset, flags: list[str]) -> tuple[float, dict[str, float]]:
        system = self.systems[asset.system_id]
        basis: dict[str, float] = {}
        for flag, weight in PRIORITY_WEIGHTS.items():
            if flag == "INTERNET_FACING":
                continue
            if flag in flags:
                basis[flag] = weight
        if system.internet_facing:
            basis["INTERNET_FACING"] = PRIORITY_WEIGHTS["INTERNET_FACING"]
        basis[system.criticality] = CRITICALITY_WEIGHT[system.criticality]
        basis[system.data_classification] = CLASSIFICATION_WEIGHT[system.data_classification]
        return round(sum(basis.values()), 4), basis

    # ------------------------------------------------------------------ #
    def row(self, asset: Asset) -> AssetRow:
        with self.lock:
            cached = self._rows.get(asset.asset_id)
            if cached is None:
                cached = self._build_row(asset)
                self._rows[asset.asset_id] = cached
            return cached

    def _build_row(self, asset: Asset) -> AssetRow:
        system = self.systems[asset.system_id]
        algorithm = self.algorithms[asset.algorithm_id]
        target_id, needs_migration = self.target_for(asset)
        handshake = self.handshake_view(asset, target_id)
        mosca = self.mosca_view(asset)
        flags = self.flags_for(asset, target_id, needs_migration, handshake, mosca)
        score, basis = self.priority(asset, flags)
        category, target_bits = self.target_bits_for(system)
        hybrid_partner = None
        if needs_migration and target_id is not None \
                and self.algorithms[target_id].kind == "KEM" \
                and self.as_of.year < self.programme.hybrid_required_until_year:
            hybrid_partner = (asset.algorithm_id
                              if self.algorithms[asset.algorithm_id].kind in ("KEM", "KEX")
                              else asset.kex_algorithm_id)

        chain_views = [self.strength_view(link) for link in asset.issuing_chain]
        chain_quantum = None
        if asset.issuing_chain:
            chain_quantum = min([algorithm.quantum_strength_bits]
                                + [self.algorithms[link].quantum_strength_bits
                                   for link in asset.issuing_chain])
        target = self.algorithms[target_id] if target_id is not None else None
        if not needs_migration:
            rationale = ("Already at or above the strength this classification calls for; "
                         "nothing to do but keep rotating it.")
        elif target is None:
            rationale = ("No finished standard covers this primitive at this strength. The "
                         "remedy is a protocol change, not an algorithm swap.")
        elif self.algorithms[asset.algorithm_id].kind == "KEX" and target.kind == "KEM":
            rationale = (f"Ephemeral Diffie-Hellman has no post-quantum analogue, so key "
                         f"establishment moves to {target.algorithm_id}, a key-encapsulation "
                         f"mechanism. That changes the shape of the handshake, not just the "
                         f"name of the algorithm.")
        else:
            rationale = (f"{target.algorithm_id} is the smallest finished standard of this "
                         f"kind reaching NIST category {category} "
                         f"({target_bits} bits), which is what {system.data_classification} "
                         f"data calls for.")

        severity = None
        if flags:
            severity = max((SEVERITY_OF_FLAG[f] for f in flags), key=lambda s: SEVERITY_RANK[s])
        hsm = self.hsms[system.hsm_id] if system.hsm_id is not None else None
        library = self.libraries[system.library_id]
        plan_id, wave = None, None
        for plan in self.plans.values():
            if asset.asset_id in plan["wave_of"]:
                plan_id, wave = plan["plan_id"], plan["wave_of"][asset.asset_id]
                break
        return AssetRow(
            asset_id=asset.asset_id, system_id=asset.system_id, system_name=system.name,
            business_unit=system.business_unit, criticality=system.criticality,
            data_classification=system.data_classification,
            internet_facing=system.internet_facing, asset_type=asset.asset_type,
            subject=asset.subject, owner=asset.owner,
            algorithm=self.strength_view(asset.algorithm_id), issuing_chain=chain_views,
            chain_quantum_strength_bits=chain_quantum,
            quantum_exposed=(algorithm.quantum_strength_bits
                             < self.programme.minimum_quantum_strength_bits),
            harvest_now_decrypt_later="HNDL_EXPOSED" in flags, mosca=mosca,
            handshake=handshake,
            target=TargetView(
                needs_migration=needs_migration, target_algorithm_id=target_id,
                target_security_category=category, target_strength_bits=target_bits,
                hybrid_partner_id=hybrid_partner,
                public_key_growth_bytes=(None if target is None
                                         else target.public_key_bytes
                                         - algorithm.public_key_bytes),
                output_growth_bytes=(None if target is None
                                     else target.output_bytes - algorithm.output_bytes),
                rationale=rationale),
            modules=DependencyModuleView(
                hsm_id=system.hsm_id, hsm_model=None if hsm is None else hsm.model,
                pqc_capable_hardware=None if hsm is None else hsm.pqc_capable_hardware,
                pqc_firmware_installed=None if hsm is None else hsm.pqc_firmware_installed,
                pqc_ops_demanded=(None if hsm is None
                                  else round(self.hsm_demand.get(hsm.hsm_id, 0.0), 2)),
                pqc_ops_available=None if hsm is None else hsm.max_pqc_ops_per_second,
                slots_demanded=(None if hsm is None
                                else self.hsm_keys.get(hsm.hsm_id, 0)
                                * self.programme.hsm_slots_per_pqc_key),
                slots_available=None if hsm is None else hsm.key_slots,
                library_id=library.library_id, library_name=library.name,
                library_pqc_support=library.pqc_support),
            remediation_effort_days=asset.remediation_effort_days,
            age_days=(self.as_of - asset.last_rotated_utc).days,
            crypto_period_days=asset.rotation_period_days,
            days_to_expiry=(None if asset.expires_utc is None
                            else (asset.expires_utc - self.as_of).days),
            priority_score=score, priority_basis=basis, severity=severity, flags=flags,
            flag_notes=[f"{f}: {FLAGS[f]}" for f in flags],
            plan_id=plan_id, planned_wave=wave)

    # ------------------------------------------------------------------ #
    def prerequisites_for(self, rows: list[AssetRow]) -> list[Prerequisite]:
        """Work that has to happen before the assets behind it can move at all."""
        by_target: dict[tuple[str, str], int] = defaultdict(int)
        for row in rows:
            for flag in ("HSM_REPLACEMENT_REQUIRED", "HSM_FIRMWARE_LACKS_PQC",
                         "HSM_CAPACITY_EXCEEDED", "HSM_SLOTS_EXHAUSTED"):
                if flag in row.flags and row.modules.hsm_id is not None:
                    by_target[(flag, row.modules.hsm_id)] += 1
            if "LIBRARY_LACKS_PQC" in row.flags:
                by_target[("LIBRARY_LACKS_PQC", row.modules.library_id)] += 1
        out: list[Prerequisite] = []
        for (flag, target_id), count in sorted(by_target.items()):
            if flag == "LIBRARY_LACKS_PQC":
                library = self.libraries[target_id]
                out.append(Prerequisite(
                    kind=flag, target_id=target_id,
                    description=f"Upgrade {library.name} from {library.installed_version} to "
                                f"{library.first_pqc_version} or later.",
                    effort_days=float(library.upgrade_effort_days), blocks_assets=count))
            else:
                hsm = self.hsms[target_id]
                verb = {"HSM_REPLACEMENT_REQUIRED": f"Replace {hsm.model}; its hardware has no "
                                                    "post-quantum path.",
                        "HSM_FIRMWARE_LACKS_PQC": f"Update {hsm.model} firmware from "
                                                  f"{hsm.firmware_version}.",
                        "HSM_CAPACITY_EXCEEDED": f"Add throughput to {hsm.model}: "
                                                 f"{self.hsm_demand.get(target_id, 0.0):.0f} "
                                                 f"operations per second are asked of "
                                                 f"{hsm.max_pqc_ops_per_second}.",
                        "HSM_SLOTS_EXHAUSTED": f"Add key slots to {hsm.model}: "
                                               f"{self.hsm_keys.get(target_id, 0)} keys need "
                                               f"{self.hsm_keys.get(target_id, 0) * self.programme.hsm_slots_per_pqc_key} "
                                               f"of {hsm.key_slots} slots."}[flag]
                out.append(Prerequisite(kind=flag, target_id=target_id, description=verb,
                                        effort_days=PREREQUISITE_EFFORT_DAYS[flag],
                                        blocks_assets=count))
        return out

    def critical_path(self) -> list[str]:
        """The chain of systems that sets the floor on how fast anything can finish."""
        best_id = max(self.systems, key=lambda s: (self.path_days[s], s))
        chain = [best_id]
        current = best_id
        while self.systems[current].depends_on:
            nxt = max(self.systems[current].depends_on,
                      key=lambda s: (self.path_days[s], s))
            chain.append(nxt)
            current = nxt
        chain.reverse()
        return chain


# =========================================================================== #
# App wiring                                                                  #
# =========================================================================== #
class AppState:
    engine: Engine
    started_at: datetime
    rate_limiter: RateLimiter
    idempotency: IdempotencyCache
    payloads: dict[str, str]


state = AppState()


@asynccontextmanager
async def lifespan(application: FastAPI):
    if not settings.dataset_path.exists() and settings.auto_generate_dataset:
        logger.warning("Dataset %s missing -- generating it now", settings.dataset_path)
        import subprocess

        subprocess.run(["python3", str(BASE_DIR / "dataset_generator.py"),
                        "--output", str(settings.dataset_path)], check=True, cwd=str(BASE_DIR))
    raw = load_dataset(settings.dataset_path)
    state.engine = Engine(raw)
    state.started_at = utcnow()
    state.rate_limiter = RateLimiter()
    state.idempotency = IdempotencyCache()
    state.payloads = {}
    if settings.require_api_key and DEV_API_KEY in settings.api_keys:
        logger.warning("Default development API key is active -- set PQC_API_KEYS.")
    logger.info("Loaded %d assets over %d systems", len(state.engine.assets),
                len(state.engine.systems))
    yield


app = FastAPI(
    title="Post-Quantum Cryptography Migration & Crypto-Agility",
    version=settings.app_version,
    description="Quantum exposure, harvest-now-decrypt-later risk, Mosca's inequality, "
                "handshake and module cost, and a sequenced migration plan, over a "
                "cryptographic inventory.",
    lifespan=lifespan)
install_infra(app)


@app.get("/health", tags=["ops"])
def health() -> dict[str, Any]:
    engine = state.engine
    return {"status": "ok", "version": settings.app_version,
            "assets": len(engine.assets), "systems": len(engine.systems),
            "algorithms": len(engine.algorithms), "hsms": len(engine.hsms),
            "libraries": len(engine.libraries),
            "quantum_horizon_year": engine.programme.crq_year_estimate,
            "as_of_utc": engine.as_of.isoformat(),
            "plans_recorded": len(engine.plans),
            "uptime_seconds": int((utcnow() - state.started_at).total_seconds())}


# --------------------------------------------------------------------------- #
# GET /api/v1/assets/posture                                                   #
# --------------------------------------------------------------------------- #
@app.get("/api/v1/assets/posture", response_model=PosturePage, tags=["posture"])
def assets_posture(
    _: Annotated[str, Depends(require_api_key)],
    system_id: Annotated[list[str] | None, Query(max_length=60)] = None,
    business_unit: Annotated[list[str] | None, Query(max_length=24)] = None,
    criticality: Annotated[list[str] | None, Query(max_length=8)] = None,
    data_classification: Annotated[list[str] | None, Query(max_length=8)] = None,
    asset_type: Annotated[list[str] | None, Query(max_length=16)] = None,
    algorithm_id: Annotated[list[str] | None, Query(max_length=48)] = None,
    algorithm_family: Annotated[list[str] | None, Query(max_length=24)] = None,
    flag: Annotated[list[str] | None, Query(max_length=24)] = None,
    severity: Annotated[list[Literal["CRITICAL", "HIGH", "MEDIUM"]] | None, Query()] = None,
    hsm_id: Annotated[str | None, Query(max_length=24)] = None,
    quantum_exposed: Annotated[bool | None, Query()] = None,
    harvest_now_decrypt_later: Annotated[bool | None, Query()] = None,
    needs_migration: Annotated[bool | None, Query()] = None,
    internet_facing: Annotated[bool | None, Query()] = None,
    min_priority: Annotated[float | None, Query(ge=0)] = None,
    sort_by: Annotated[Literal["priority", "effort", "mosca_shortfall", "handshake_growth",
                               "expiry", "asset_id"], Query()] = "priority",
    sort_dir: Annotated[Literal["asc", "desc"], Query()] = "desc",
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=200)] = 50,
) -> PosturePage:
    engine = state.engine
    if system_id:
        unknown = sorted(set(system_id) - set(engine.systems))
        if unknown:
            raise api_error(404, "SYSTEM_NOT_FOUND", "Unknown system.", {"unknown": unknown})
    if algorithm_id:
        unknown_alg = sorted(set(algorithm_id) - set(engine.algorithms))
        if unknown_alg:
            raise api_error(404, "ALGORITHM_NOT_FOUND", "Unknown algorithm.",
                            {"unknown": unknown_alg})
    if flag:
        unknown_flag = sorted(set(flag) - set(FLAGS))
        if unknown_flag:
            raise api_error(404, "FLAG_NOT_FOUND", "Unknown flag.",
                            {"unknown": unknown_flag, "known": sorted(FLAGS)})
    if hsm_id is not None and hsm_id not in engine.hsms:
        raise api_error(404, "HSM_NOT_FOUND", "Unknown hardware security module.",
                        {"hsm_id": hsm_id, "known": sorted(engine.hsms)})
    known_units = {s.business_unit for s in engine.systems.values()}
    if business_unit:
        unknown_unit = sorted(set(business_unit) - known_units)
        if unknown_unit:
            raise api_error(404, "BUSINESS_UNIT_NOT_FOUND", "Unknown business unit.",
                            {"unknown": unknown_unit, "known": sorted(known_units)})

    rows = [engine.row(a) for a in engine.assets.values()]
    all_rows = list(rows)
    if system_id:
        rows = [r for r in rows if r.system_id in set(system_id)]
    if business_unit:
        rows = [r for r in rows if r.business_unit in set(business_unit)]
    if criticality:
        rows = [r for r in rows if r.criticality in set(criticality)]
    if data_classification:
        rows = [r for r in rows if r.data_classification in set(data_classification)]
    if asset_type:
        rows = [r for r in rows if r.asset_type in set(asset_type)]
    if algorithm_id:
        rows = [r for r in rows if r.algorithm.algorithm_id in set(algorithm_id)]
    if algorithm_family:
        rows = [r for r in rows if r.algorithm.family in set(algorithm_family)]
    if flag:
        wanted = set(flag)
        rows = [r for r in rows if wanted & set(r.flags)]
    if severity:
        rows = [r for r in rows if r.severity in set(severity)]
    if hsm_id is not None:
        rows = [r for r in rows if r.modules.hsm_id == hsm_id]
    if quantum_exposed is not None:
        rows = [r for r in rows if r.quantum_exposed is quantum_exposed]
    if harvest_now_decrypt_later is not None:
        rows = [r for r in rows if r.harvest_now_decrypt_later is harvest_now_decrypt_later]
    if needs_migration is not None:
        rows = [r for r in rows if r.target.needs_migration is needs_migration]
    if internet_facing is not None:
        rows = [r for r in rows if r.internet_facing is internet_facing]
    if min_priority is not None:
        rows = [r for r in rows if r.priority_score >= min_priority]

    keys = {
        "priority": lambda r: (r.priority_score,),
        "effort": lambda r: (float(r.remediation_effort_days),),
        "mosca_shortfall": lambda r: (r.mosca.shortfall_years if r.mosca else -1.0,),
        "handshake_growth": lambda r: (float(r.handshake.growth_bytes) if r.handshake
                                       else -1.0,),
        "expiry": lambda r: (float(r.days_to_expiry) if r.days_to_expiry is not None
                             else 1e9,),
        "asset_id": lambda r: (0.0,),
    }
    rows.sort(key=lambda r: r.asset_id)
    if sort_by != "asset_id":
        rows.sort(key=keys[sort_by], reverse=(sort_dir == "desc"))
    elif sort_dir == "desc":
        rows.reverse()
    window, meta = paginate(rows, page, page_size)
    return PosturePage(as_of_utc=engine.as_of, standard=engine.programme.standard,
                       quantum_horizon_year=engine.programme.crq_year_estimate,
                       data=window, pagination=meta,
                       summary=posture_summary(engine, rows, all_rows))


def posture_summary(engine: Engine, rows: list[AssetRow],
                    all_rows: list[AssetRow]) -> dict[str, Any]:
    flag_counts: dict[str, int] = defaultdict(int)
    severity_counts: dict[str, int] = defaultdict(int)
    by_family: dict[str, int] = defaultdict(int)
    by_unit: dict[str, int] = defaultdict(int)
    by_status: dict[str, int] = defaultdict(int)
    effort = 0
    exposed = 0
    hndl = 0
    migrating = 0
    shortfalls: list[float] = []
    growth: list[int] = []
    for row in rows:
        for code in row.flags:
            flag_counts[code] += 1
        if row.severity is not None:
            severity_counts[row.severity] += 1
        by_family[row.algorithm.family] += 1
        by_status[row.algorithm.nist_status] += 1
        if row.target.needs_migration:
            migrating += 1
            effort += row.remediation_effort_days
            by_unit[row.business_unit] += 1
        exposed += 1 if row.quantum_exposed else 0
        hndl += 1 if row.harvest_now_decrypt_later else 0
        if row.mosca is not None and row.mosca.breached:
            shortfalls.append(row.mosca.shortfall_years)
        if row.handshake is not None:
            growth.append(row.handshake.growth_bytes)
    shortfalls.sort()
    growth.sort()
    modules = [{"hsm_id": h.hsm_id, "model": h.model,
                "pqc_capable_hardware": h.pqc_capable_hardware,
                "pqc_firmware_installed": h.pqc_firmware_installed,
                "pqc_ops_demanded": round(engine.hsm_demand.get(h.hsm_id, 0.0), 2),
                "pqc_ops_available": h.max_pqc_ops_per_second,
                "over_capacity": h.hsm_id in engine.hsm_overloaded,
                "slots_demanded": engine.hsm_keys.get(h.hsm_id, 0)
                * engine.programme.hsm_slots_per_pqc_key,
                "slots_available": h.key_slots,
                "slots_exhausted": h.hsm_id in engine.hsm_slots_exhausted}
               for h in engine.hsms.values()]
    return {
        "assets": len(rows),
        "assets_before_filters": len(all_rows),
        "flags": dict(sorted(flag_counts.items())),
        "severities": dict(sorted(severity_counts.items())),
        "quantum_exposed": exposed,
        "harvest_now_decrypt_later": hndl,
        "needs_migration": migrating,
        "already_quantum_safe": len(rows) - migrating,
        "remediation_effort_days": effort,
        "remediation_effort_years": round(
            effort / engine.programme.working_days_per_year, 3),
        "by_algorithm_family": dict(sorted(by_family.items())),
        "by_nist_status": dict(sorted(by_status.items())),
        "migrating_by_business_unit": dict(sorted(by_unit.items())),
        "mosca_breaches": len(shortfalls),
        "mosca_shortfall_years": {
            "median": round(shortfalls[len(shortfalls) // 2], 4) if shortfalls else None,
            "worst": round(shortfalls[-1], 4) if shortfalls else None},
        "handshake_growth_bytes": {
            "median": growth[len(growth) // 2] if growth else None,
            "worst": growth[-1] if growth else None,
            "endpoints_outgrowing_initcwnd": flag_counts.get("HANDSHAKE_EXCEEDS_INITCWND", 0)},
        "modules": modules,
        "quantum_horizon_year": engine.programme.crq_year_estimate,
        "minimum_quantum_strength_bits": engine.programme.minimum_quantum_strength_bits,
        "priority_weights": {**PRIORITY_WEIGHTS, "criticality": CRITICALITY_WEIGHT,
                             "classification": CLASSIFICATION_WEIGHT},
        "flag_catalogue": dict(sorted(FLAGS.items())),
        "flag_severity": dict(sorted(SEVERITY_OF_FLAG.items())),
    }


# --------------------------------------------------------------------------- #
# POST /api/v1/migration/plan                                                  #
# --------------------------------------------------------------------------- #
def in_scope(engine: Engine, req: PlanRequest) -> list[AssetRow]:
    rows = [engine.row(a) for a in engine.assets.values()]
    if req.asset_id:
        wanted = set(req.asset_id)
        rows = [r for r in rows if r.asset_id in wanted]
    if req.system_id:
        wanted_systems = set(req.system_id)
        rows = [r for r in rows if r.system_id in wanted_systems]
    if req.business_unit:
        units = set(req.business_unit)
        rows = [r for r in rows if r.business_unit in units]
    if req.criticality:
        tiers = set(req.criticality)
        rows = [r for r in rows if r.criticality in tiers]
    if req.flag:
        flags = set(req.flag)
        rows = [r for r in rows if flags & set(r.flags)]
    return rows


def build_waves(engine: Engine, rows: list[AssetRow], capacity: float,
                first_year: int) -> tuple[list[Wave], dict[str, int], list[str]]:
    """Order the work so nothing moves before what it stands on, inside a quarterly budget."""
    warnings: list[str] = []
    by_system: dict[str, list[AssetRow]] = defaultdict(list)
    for row in rows:
        by_system[row.system_id].append(row)
    scope = set(by_system)

    level: dict[str, int] = {}

    def depth(system_id: str) -> int:
        if system_id in level:
            return level[system_id]
        upstream = [d for d in engine.systems[system_id].depends_on if d in scope]
        level[system_id] = 0 if not upstream else 1 + max(depth(d) for d in upstream)
        return level[system_id]

    for system_id in scope:
        depth(system_id)

    effort: dict[str, float] = {
        system_id: sum(r.remediation_effort_days for r in owned)
        / engine.systems[system_id].parallel_migration_teams
        for system_id, owned in by_system.items()}
    priority: dict[str, float] = {system_id: max(r.priority_score for r in owned)
                                  for system_id, owned in by_system.items()}
    order = sorted(scope, key=lambda s: (level[s], -priority[s], s))

    used: list[float] = []
    placed: dict[str, int] = {}
    for system_id in order:
        earliest = 0
        for dependency in engine.systems[system_id].depends_on:
            if dependency in placed:
                earliest = max(earliest, placed[dependency] + 1)
        need = effort[system_id]
        slot = None
        for index in range(earliest, len(used)):
            if used[index] + need <= capacity:
                slot = index
                break
        if slot is None:
            while len(used) <= earliest:
                used.append(0.0)
            slot = max(earliest, len(used) - 1)
            if used[slot] > 0 and used[slot] + need > capacity:
                used.append(0.0)
                slot = len(used) - 1
        used[slot] += need
        placed[system_id] = slot
    if len(used) > settings.max_waves:
        warnings.append(f"The plan needs {len(used)} waves; only the first "
                        f"{settings.max_waves} are returned.")

    waves: list[Wave] = []
    wave_of: dict[str, int] = {}
    for index in range(min(len(used), settings.max_waves)):
        members = sorted([s for s, w in placed.items() if w == index])
        assets: list[WaveAsset] = []
        for system_id in members:
            for row in sorted(by_system[system_id],
                              key=lambda r: (-r.priority_score, r.asset_id)):
                assets.append(WaveAsset(
                    asset_id=row.asset_id, system_id=row.system_id,
                    asset_type=row.asset_type,
                    from_algorithm_id=row.algorithm.algorithm_id,
                    to_algorithm_id=row.target.target_algorithm_id,
                    effort_days=row.remediation_effort_days,
                    priority_score=row.priority_score, flags=row.flags))
                wave_of[row.asset_id] = index + 1
        prerequisites = engine.prerequisites_for(
            [r for s in members for r in by_system[s]]) if index == 0 else []
        year = first_year + (index // settings.quarters_per_year)
        quarter = (index % settings.quarters_per_year) + 1
        waves.append(Wave(
            wave=index + 1, year=year, quarter=quarter, label=f"{year} Q{quarter}",
            systems=members, asset_count=len(assets), engineer_days=round(used[index], 2),
            capacity_days=capacity, over_capacity=used[index] > capacity,
            prerequisites=prerequisites,
            prerequisite_days=round(sum(p.effort_days for p in prerequisites), 2),
            assets=assets,
            highest_priority_asset=assets[0].asset_id if assets else None))
    return waves, wave_of, warnings


@app.post("/api/v1/migration/plan", response_model=PlanResponse, tags=["planning"])
def migration_plan(req: PlanRequest,
                   actor: Annotated[str, Depends(require_api_key)]) -> PlanResponse:
    engine = state.engine
    key = str(req.request_id)
    state.rate_limiter.hit(actor)
    fingerprint = hashlib.sha256(
        req.model_dump_json(exclude={"request_id"}).encode()).hexdigest()
    cached = state.idempotency.get(key)
    if cached is not None:
        if state.payloads.get(key) != fingerprint:
            raise api_error(409, "IDEMPOTENCY_KEY_REUSED",
                            "This request_id was used with a different payload.",
                            {"request_id": key})
        return cached.model_copy(update={"idempotent_replay": True})

    if req.asset_id:
        unknown = sorted(set(req.asset_id) - set(engine.assets))
        if unknown:
            raise api_error(404, "ASSET_NOT_FOUND", "Unknown asset.", {"unknown": unknown})
    if req.system_id:
        unknown_system = sorted(set(req.system_id) - set(engine.systems))
        if unknown_system:
            raise api_error(404, "SYSTEM_NOT_FOUND", "Unknown system.",
                            {"unknown": unknown_system})
    if req.flag:
        unknown_flag = sorted(set(req.flag) - set(FLAGS))
        if unknown_flag:
            raise api_error(404, "FLAG_NOT_FOUND", "Unknown flag.",
                            {"unknown": unknown_flag, "known": sorted(FLAGS)})

    with engine.lock:
        if req.mode == "COMMIT" and req.plan_id in engine.plans:
            previous = engine.plans[req.plan_id]
            raise api_error(409, "PLAN_ALREADY_COMMITTED",
                            "This plan has already been committed.",
                            {"plan_id": req.plan_id, "planned_at": previous["planned_at"]})

        scoped = in_scope(engine, req)
        if not scoped:
            raise api_error(422, "NO_ASSETS_IN_SCOPE",
                            "No asset matches this scope; there is nothing to plan.",
                            {"business_unit": req.business_unit, "criticality": req.criticality,
                             "system_id": req.system_id, "flag": req.flag})
        excluded = {"already_quantum_safe": 0, "no_successor": 0}
        planned: list[AssetRow] = []
        for row in scoped:
            if not row.target.needs_migration and not req.include_already_compliant:
                excluded["already_quantum_safe"] += 1
                continue
            if row.target.target_algorithm_id is None and not req.include_already_compliant:
                excluded["no_successor"] += 1
                continue
            planned.append(row)
        if len(planned) > settings.max_plan_assets:
            raise api_error(413, "TOO_MANY_ASSETS",
                            f"At most {settings.max_plan_assets} assets in one plan.",
                            {"planned": len(planned)})
        if not planned:
            raise api_error(422, "NOTHING_TO_MIGRATE",
                            "Every asset in scope is already quantum-safe or has no "
                            "standardised successor; set include_already_compliant to plan "
                            "them anyway.",
                            {"assets_in_scope": len(scoped), "excluded": excluded})

        first_year = req.first_wave_year or engine.as_of.year
        waves, wave_of, warnings = build_waves(
            engine, planned, req.engineer_days_per_wave, first_year)
        prerequisites = engine.prerequisites_for(planned)
        prerequisite_days = sum(p.effort_days for p in prerequisites)

        slippage: list[Slippage] = []
        if req.deadline_year is not None:
            for wave in waves:
                if wave.year <= req.deadline_year:
                    continue
                for entry in wave.assets:
                    row = engine.row(engine.assets[entry.asset_id])
                    slippage.append(Slippage(
                        asset_id=entry.asset_id, system_id=entry.system_id, wave=wave.wave,
                        completion_year=wave.year, deadline_year=req.deadline_year,
                        years_late=float(wave.year - req.deadline_year),
                        mosca_shortfall_years=(row.mosca.shortfall_years
                                               if row.mosca is not None else 0.0),
                        reason=f"Wave {wave.wave} lands in {wave.label}, after the "
                               f"{req.deadline_year} deadline."))
        slippage.sort(key=lambda s: (-s.years_late, -s.mosca_shortfall_years, s.asset_id))

        completion_year = waves[-1].year if waves else first_year
        uncovered_hndl = [r.asset_id for r in scoped
                          if r.harvest_now_decrypt_later and r.asset_id not in wave_of]
        residual = {
            "harvest_now_decrypt_later_unplanned": len(uncovered_hndl),
            "harvest_now_decrypt_later_examples": sorted(uncovered_hndl)[:10],
            "assets_with_no_successor": excluded["no_successor"],
            "mosca_breaches_planned": sum(
                1 for r in planned if r.mosca is not None and r.mosca.breached),
            "worst_mosca_shortfall_years": round(max(
                [r.mosca.shortfall_years for r in planned if r.mosca is not None] or [0.0]), 4),
        }
        if prerequisite_days > 0:
            warnings.append(f"{len(prerequisites)} module or library prerequisites, worth "
                            f"{prerequisite_days:.0f} engineer-days, have to be discharged "
                            "before the assets behind them can move.")
        if excluded["no_successor"]:
            warnings.append(f"{excluded['no_successor']} assets have no standardised "
                            "successor and are left out; they need a protocol change, not an "
                            "algorithm swap.")
        for wave in waves:
            if wave.over_capacity:
                warnings.append(f"Wave {wave.wave} is over the budget on a single system that "
                                "cannot be split further.")

        response = PlanResponse(
            request_id=req.request_id, idempotent_replay=False, mode=req.mode,
            committed=req.mode == "COMMIT", plan_id=req.plan_id, plan_name=req.plan_name,
            requested_by=req.requested_by, planned_at=utcnow(),
            scope={"business_unit": req.business_unit, "criticality": req.criticality,
                   "system_id": req.system_id, "asset_id": req.asset_id, "flag": req.flag,
                   "include_already_compliant": req.include_already_compliant},
            assets_in_scope=len(scoped), assets_planned=len(wave_of),
            assets_excluded=excluded,
            total_effort_days=float(sum(r.remediation_effort_days for r in planned)),
            prerequisite_effort_days=round(prerequisite_days, 2),
            waves=waves, wave_count=len(waves), first_wave_year=first_year,
            completion_year=completion_year, deadline_year=req.deadline_year,
            meets_deadline=None if req.deadline_year is None else not slippage,
            slippage=slippage[:200], residual_risk=residual,
            critical_path=engine.critical_path(), warnings=warnings)
        if req.mode == "COMMIT":
            engine.plans[req.plan_id] = {
                "plan_id": req.plan_id, "plan_name": req.plan_name,
                "planned_at": response.planned_at.isoformat(), "wave_of": wave_of,
                "requested_by": req.requested_by, "request_id": key, "actor": actor}
            engine._rows.clear()

    state.idempotency.put(key, response)
    state.payloads[key] = fingerprint
    logger.info("plan %s id=%s mode=%s assets=%d waves=%d actor=%s", key, req.plan_id,
                req.mode, len(wave_of), len(waves), actor)
    return response


# --------------------------------------------------------------------------- #
# GET /api/v1/inventory/cbom                                                   #
# --------------------------------------------------------------------------- #
@app.get("/api/v1/inventory/cbom", response_model=CbomResponse, tags=["inventory"])
def inventory_cbom(
    _: Annotated[str, Depends(require_api_key)],
    business_unit: Annotated[list[str] | None, Query(max_length=24)] = None,
    system_id: Annotated[list[str] | None, Query(max_length=60)] = None,
    kind: Annotated[list[str] | None, Query(max_length=12)] = None,
    nist_status: Annotated[list[str] | None, Query(max_length=8)] = None,
    quantum_safe_only: Annotated[bool | None, Query()] = None,
    group_by: Annotated[Literal["algorithm", "system", "business_unit", "asset_type",
                                "standard"], Query()] = "algorithm",
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=200)] = 50,
) -> CbomResponse:
    engine = state.engine
    if system_id:
        unknown = sorted(set(system_id) - set(engine.systems))
        if unknown:
            raise api_error(404, "SYSTEM_NOT_FOUND", "Unknown system.", {"unknown": unknown})
    known_units = {s.business_unit for s in engine.systems.values()}
    if business_unit:
        unknown_unit = sorted(set(business_unit) - known_units)
        if unknown_unit:
            raise api_error(404, "BUSINESS_UNIT_NOT_FOUND", "Unknown business unit.",
                            {"unknown": unknown_unit, "known": sorted(known_units)})

    rows = [engine.row(a) for a in engine.assets.values()]
    if system_id:
        rows = [r for r in rows if r.system_id in set(system_id)]
    if business_unit:
        rows = [r for r in rows if r.business_unit in set(business_unit)]
    if kind:
        rows = [r for r in rows if r.algorithm.kind in set(kind)]
    if nist_status:
        rows = [r for r in rows if r.algorithm.nist_status in set(nist_status)]
    floor = engine.programme.minimum_quantum_strength_bits
    if quantum_safe_only is not None:
        rows = [r for r in rows
                if (r.algorithm.quantum_strength_bits >= floor) is quantum_safe_only]

    by_algorithm: dict[str, list[AssetRow]] = defaultdict(list)
    for row in rows:
        by_algorithm[row.algorithm.algorithm_id].append(row)
    components: list[CbomComponent] = []
    for algorithm_id, owned in by_algorithm.items():
        algorithm = engine.algorithms[algorithm_id]
        successors = sorted({r.target.target_algorithm_id for r in owned
                             if r.target.target_algorithm_id is not None
                             and r.target.target_algorithm_id != algorithm_id})
        units: dict[str, int] = defaultdict(int)
        for row in owned:
            units[row.business_unit] += 1
        components.append(CbomComponent(
            algorithm_id=algorithm_id, family=algorithm.family, kind=algorithm.kind,
            standard=algorithm.standard, nist_status=algorithm.nist_status,
            classical_strength_bits=algorithm.classical_strength_bits,
            quantum_strength_bits=algorithm.quantum_strength_bits,
            asset_count=len(owned), system_count=len({r.system_id for r in owned}),
            asset_types=sorted({r.asset_type for r in owned}),
            quantum_safe=algorithm.quantum_strength_bits >= floor,
            successor_algorithm_ids=successors,
            occurrences_by_business_unit=dict(sorted(units.items()))))
    components.sort(key=lambda c: (-c.asset_count, c.algorithm_id))

    grouped: dict[str, int] = defaultdict(int)
    for row in rows:
        bucket = {"algorithm": row.algorithm.algorithm_id, "system": row.system_id,
                  "business_unit": row.business_unit, "asset_type": row.asset_type,
                  "standard": row.algorithm.standard}[group_by]
        grouped[bucket] += 1

    safe = sum(1 for r in rows if r.algorithm.quantum_strength_bits >= floor)
    needs = sum(1 for r in rows if r.target.needs_migration)
    no_successor = sum(1 for r in rows if "NO_PQC_SUCCESSOR" in r.flags)
    effort_days = sum(r.remediation_effort_days for r in rows if r.target.needs_migration)
    years_available = max(0, engine.programme.crq_year_estimate - engine.as_of.year)
    milestones = []
    for milestone in engine.programme.milestones:
        years_left = milestone.deadline_year - engine.as_of.year
        affordable = years_left * engine.programme.working_days_per_year
        milestones.append({
            "milestone_id": milestone.milestone_id, "name": milestone.name,
            "deadline_year": milestone.deadline_year, "years_remaining": years_left,
            "engineer_days_outstanding": effort_days,
            "engineer_years_outstanding": round(
                effort_days / engine.programme.working_days_per_year, 3),
            "reachable_with_one_team": effort_days <= affordable,
            "note": milestone.note})
    window, meta = paginate(components, page, page_size)
    return CbomResponse(
        as_of_utc=engine.as_of, standard=engine.programme.standard,
        bom_format="CycloneDX-style cryptographic bill of materials",
        scope={"business_unit": business_unit, "system_id": system_id, "kind": kind,
               "nist_status": nist_status, "quantum_safe_only": quantum_safe_only,
               "assets": len(rows), "group_by": group_by},
        components=window, grouped=dict(sorted(grouped.items())),
        quantum_readiness={
            "assets": len(rows), "quantum_safe_today": safe,
            "quantum_exposed_today": len(rows) - safe,
            "needs_migration": needs, "no_standardised_successor": no_successor,
            "readiness_pct": round(safe / len(rows) * 100.0, 3) if rows else None,
            "remediation_effort_days": effort_days,
            "remediation_effort_years": round(
                effort_days / engine.programme.working_days_per_year, 3),
            "years_until_quantum_horizon": years_available,
            "distinct_algorithms_in_use": len(by_algorithm),
            "distinct_families_in_use": len({c.family for c in components})},
        milestones=milestones, pagination=meta)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000)
