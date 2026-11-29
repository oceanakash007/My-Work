"""
app.py -- Emergency Department Triage & Bed Flow
===============================================

FastAPI + Pydantic v2 decision support for the front door of an emergency
department: it scores acuity, screens for time-critical pathways, places the
patient, and forecasts the wait and the downstream admission.

* **Acuity.** The Emergency Severity Index, version 4 (ESI v4, Gilboy et al.,
  AHRQ) is implemented as its four decision points. **A** -- does the patient
  need an immediate life-saving intervention (unresponsive on the AVPU scale,
  SpO2 below 90 %, apnoea or extreme tachypnoea, age-adjusted hypotension with
  shock physiology, or a documented life-saving trigger such as major
  haemorrhage, status epilepticus or severe respiratory distress)? **B** --
  is this a patient who should not wait (high-risk presentation, new confusion
  or lethargy, a febrile infant under three months, or severe pain in a
  visceral/vascular/traumatic presentation)? **C** -- how many resources will
  the workup consume (none = 5, one = 4, two or more continue)? **D** -- are
  the vital signs in the ESI danger zone for the patient's age band, which
  upgrades an ESI 3 to ESI 2?

* **Time-critical pathways.** Sepsis is screened with SIRS (Bone 1992) and
  qSOFA (Sepsis-3, JAMA 2016) against the Surviving Sepsis Campaign 2021
  Hour-1 bundle; stroke uses the last-known-well window (4.5 h for IV
  thrombolysis, 24 h for the extended thrombectomy window of DAWN/DEFUSE-3)
  with the AHA/ASA Target: Stroke door-to-CT and door-to-needle goals;
  suspected ACS triggers the ACC/AHA 10-minute ECG and 90-minute
  door-to-balloon targets; trauma activation follows the physiologic,
  anatomic and mechanism steps of the ACS Committee on Trauma field triage
  guideline. Anaphylaxis, status epilepticus, airway failure, behavioural
  safety and the AAP febrile-infant pathway complete the set.

* **Deterioration.** Every re-measured vital-sign set is rescored with NEWS2
  (Royal College of Physicians, 2017) for patients aged 16 and over, and with
  a paediatric danger-zone deviation count below that age, because NEWS2 is
  not validated in children. A rise of two or more points, or a high-band
  score that is still climbing, raises an escalation alert.

* **Flow.** Placement honours zone rules, isolation capability (AIIR rooms are
  reserved for airborne precautions), and the nurse-to-patient ratios for the
  shift in hospital-local time. Waits come from a queueing estimate over the
  staffed beds the patient is eligible for; the probability of leaving without
  being seen uses a ramped exponential hazard fitted to the department's own
  window; admission probability and boarding time are hierarchically smoothed
  empirical rates. Crowding is reported as a NEDOCS-style score
  (Weiss et al., Acad Emerg Med 2004).

Clinical note: this is a decision-support prototype on synthetic data. It is
not a medical device and it never replaces a triage nurse's judgement.

Endpoints
---------
GET  /api/v1/ed/census   Live department state, flow metrics and crowding.
POST /api/v1/ed/triage   ESI assignment, pathway screen and bed placement.
GET  /health             Liveness and readiness.
"""

from zoneinfo import ZoneInfo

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

# =========================================================================== #
# Service infrastructure: settings base, errors, security, dataset IO         #
# =========================================================================== #
DEV_API_KEY = "dev-edflow-key-change-me"
CENT = Decimal("0.01")


class ServiceSettings(BaseSettings):
    """Common runtime settings. Every field can be overridden with ``EDFLOW_<FIELD_NAME>``."""

    model_config = SettingsConfigDict(env_prefix="EDFLOW_", env_file=".env", extra="ignore")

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
        logging.getLogger("security").warning("Default development API key is active -- set EDFLOW_API_KEYS.")


class Settings(ServiceSettings):
    app_name: str = "Emergency Department Triage & Bed Flow"
    dataset_path: Path = BASE_DIR / "ed_census.json"
    # ESI v4 tunables.
    severe_pain_esi2_threshold: int = Field(default=8, ge=4, le=10)
    febrile_infant_temp_c: float = Field(default=38.0, ge=37.5, le=39.0)
    # NEWS2 escalation.
    news2_escalation_delta: int = Field(default=2, ge=1, le=6)
    news2_high_band: int = Field(default=7, ge=5, le=12)
    # Flow model.
    bed_turnaround_minutes: float = Field(default=25.0, ge=0, le=180)
    lwbs_horizon_minutes: int = Field(default=60, ge=5, le=480)
    admission_rate_smoothing: float = Field(default=15.0, gt=0, le=200)
    max_predicted_wait_minutes: int = Field(default=1440, ge=60, le=10080)
    # Crowding: NEDOCS needs the inpatient bed count, which is a hospital-level figure.
    hospital_inpatient_beds: int = Field(default=240, ge=1, le=5000)
    # Stroke windows, in minutes from last known well.
    stroke_thrombolysis_window_minutes: int = Field(default=270, ge=60, le=720)
    stroke_thrombectomy_window_minutes: int = Field(default=1440, ge=360, le=2880)
    max_vital_sets_per_request: int = Field(default=24, ge=1, le=200)


settings = Settings()
logger = configure_logging("edflow")

ACTIVE_STATUSES = ("WAITING", "IN_BED", "BOARDING")
# CTAS re-evaluation standard: level 1 continuous, then 15/30/60/120 minutes.
REASSESSMENT_MINUTES = {1: 0, 2: 15, 3: 30, 4: 60, 5: 120}
# Manchester Triage System target time to first provider contact.
PROVIDER_TARGET_MINUTES = {1: 0, 2: 10, 3: 60, 4: 120, 5: 240}
# ESI v4 "life-saving intervention" triage triggers.
LIFE_SAVING_FLAGS = {"MAJOR_HEMORRHAGE", "ACTIVE_SEIZURE", "SEVERE_RESPIRATORY_DISTRESS",
                     "EMERGENT_MEDICATION_REQUIRED"}
# ESI v4 decision point B "high-risk situation" triage triggers.
HIGH_RISK_FLAGS = {"CHEST_PAIN_SUSPECTED_ACS", "STROKE_SYMPTOMS", "SUICIDAL_OR_HOMICIDAL", "ECTOPIC_RISK",
                   "HIGH_RISK_MECHANISM", "IMMUNOCOMPROMISED_FEVER", "SUDDEN_SEVERE_HEADACHE"}
# Severe pain upgrades to ESI 2 only where it signals a visceral, vascular or traumatic process.
# Headache severity is handled by the SUDDEN_SEVERE_HEADACHE flag, not by the raw pain score.
SEVERE_PAIN_CATEGORIES = {"ABDOMINAL_PAIN", "CHEST_PAIN", "GENITOURINARY", "OB_GYN", "TRAUMA_MAJOR",
                          "SHORTNESS_OF_BREATH"}
INFECTION_CATEGORIES = {"FEVER_INFECTION", "SHORTNESS_OF_BREATH", "GENITOURINARY", "SKIN_WOUND", "ABDOMINAL_PAIN"}
ANGINAL_EQUIVALENT_CATEGORIES = {"GENERAL_WEAKNESS", "SHORTNESS_OF_BREATH", "ABDOMINAL_PAIN"}
NEDOCS_BANDS = ((20.0, "NOT_BUSY"), (60.0, "BUSY"), (100.0, "EXTREMELY_BUSY"), (140.0, "OVERCROWDED"),
                (180.0, "SEVERELY_OVERCROWDED"), (200.0, "DANGEROUSLY_OVERCROWDED"))


# =========================================================================== #
# Vocabularies                                                                #
# =========================================================================== #
class Zone(str, Enum):
    RESUS = "RESUS"
    ACUTE = "ACUTE"
    FAST_TRACK = "FAST_TRACK"
    PEDS = "PEDS"
    BEHAVIORAL = "BEHAVIORAL"
    HALLWAY = "HALLWAY"


class BedStatus(str, Enum):
    AVAILABLE = "AVAILABLE"
    OCCUPIED = "OCCUPIED"
    CLEANING = "CLEANING"
    BLOCKED = "BLOCKED"


class VisitStatus(str, Enum):
    WAITING = "WAITING"
    IN_BED = "IN_BED"
    BOARDING = "BOARDING"
    DISCHARGED = "DISCHARGED"
    LWBS = "LWBS"


class Isolation(str, Enum):
    NONE = "NONE"
    CONTACT = "CONTACT"
    DROPLET = "DROPLET"
    AIRBORNE = "AIRBORNE"


class ArrivalMode(str, Enum):
    WALK_IN = "WALK_IN"
    EMS = "EMS"
    POLICE = "POLICE"
    TRANSFER = "TRANSFER"


class AgeBand(str, Enum):
    NEONATE = "NEONATE"
    INFANT = "INFANT"
    TODDLER = "TODDLER"
    CHILD = "CHILD"
    ADOLESCENT = "ADOLESCENT"
    ADULT = "ADULT"
    OLDER_ADULT = "OLDER_ADULT"


class Pathway(str, Enum):
    SEPSIS = "SEPSIS"
    SEPTIC_SHOCK = "SEPTIC_SHOCK"
    STROKE = "STROKE"
    STEMI_ACS = "STEMI_ACS"
    TRAUMA_TEAM = "TRAUMA_TEAM"
    ANAPHYLAXIS = "ANAPHYLAXIS"
    STATUS_EPILEPTICUS = "STATUS_EPILEPTICUS"
    AIRWAY_RESPIRATORY_FAILURE = "AIRWAY_RESPIRATORY_FAILURE"
    BEHAVIORAL_SAFETY = "BEHAVIORAL_SAFETY"
    FEBRILE_INFANT = "FEBRILE_INFANT"


class PlacementKind(str, Enum):
    RESUSCITATION_BAY = "RESUSCITATION_BAY"
    ACUTE_BED = "ACUTE_BED"
    PEDIATRIC_BED = "PEDIATRIC_BED"
    BEHAVIORAL_SAFE_ROOM = "BEHAVIORAL_SAFE_ROOM"
    FAST_TRACK_VERTICAL = "FAST_TRACK_VERTICAL"
    HALLWAY_SPACE = "HALLWAY_SPACE"
    WAITING_ROOM = "WAITING_ROOM"
    SURGE_IMMEDIATE = "SURGE_IMMEDIATE"


ZONE_PLACEMENT = {Zone.RESUS: PlacementKind.RESUSCITATION_BAY, Zone.ACUTE: PlacementKind.ACUTE_BED,
                  Zone.PEDS: PlacementKind.PEDIATRIC_BED, Zone.BEHAVIORAL: PlacementKind.BEHAVIORAL_SAFE_ROOM,
                  Zone.FAST_TRACK: PlacementKind.FAST_TRACK_VERTICAL, Zone.HALLWAY: PlacementKind.HALLWAY_SPACE}

ShiftName = Literal["DAY", "EVENING", "NIGHT"]
Avpu = Literal["A", "V", "P", "U"]
ProcedureClass = Literal["NONE", "SIMPLE", "COMPLEX"]
ImagingModality = Literal["XRAY", "CT", "ULTRASOUND", "MRI"]
ComplaintCategory = Literal["ABDOMINAL_PAIN", "ALLERGIC_REACTION", "CHEST_PAIN", "ENT_EYE", "FEVER_INFECTION",
                            "GENERAL_WEAKNESS", "GENITOURINARY", "MINOR_OTHER", "MUSCULOSKELETAL", "NEURO",
                            "OB_GYN", "OVERDOSE_TOXIC", "PSYCHIATRIC", "SHORTNESS_OF_BREATH", "SKIN_WOUND",
                            "TRAUMA_MAJOR"]
TriageFlag = Literal["ACTIVE_SEIZURE", "CHEST_PAIN_SUSPECTED_ACS", "ECTOPIC_RISK", "EMERGENT_MEDICATION_REQUIRED",
                     "HIGH_RISK_MECHANISM", "IMMUNOCOMPROMISED_FEVER", "MAJOR_HEMORRHAGE",
                     "SEVERE_RESPIRATORY_DISTRESS", "STROKE_SYMPTOMS", "SUDDEN_SEVERE_HEADACHE",
                     "SUICIDAL_OR_HOMICIDAL"]
Disposition = Literal["HOME", "ADMITTED", "TRANSFERRED", "LEFT_AMA"]


# =========================================================================== #
# Dataset models                                                              #
# =========================================================================== #
class Facility(StrictModel):
    facility_id: str
    name: str
    timezone: str


class ShiftRow(StrictModel):
    shift: ShiftName
    start_local: str = Field(pattern=r"^\d{2}:\d{2}$")
    end_local: str = Field(pattern=r"^\d{2}:\d{2}$")


class StaffingRow(StrictModel):
    zone: Zone
    shift: ShiftName
    nurses: int = Field(ge=0, le=60)
    max_patients_per_nurse: int = Field(ge=1, le=10)


class ProviderRow(StrictModel):
    shift: ShiftName
    providers: int = Field(ge=0, le=60)


class Bed(StrictModel):
    bed_id: str = Field(pattern=r"^[A-Z]\d{1,3}$")
    zone: Zone
    label: str
    isolation_capable: list[Literal["CONTACT", "DROPLET", "AIRBORNE"]]
    status: BedStatus
    occupant_visit_id: str | None = None


class VitalSet(StrictModel):
    taken_at: datetime
    hr: int = Field(ge=20, le=300)
    rr: int = Field(ge=0, le=90)
    spo2: int = Field(ge=50, le=100)
    sbp: int = Field(ge=30, le=300)
    temp_c: float = Field(ge=25.0, le=45.0)
    avpu: Avpu
    new_confusion: bool = False
    on_supplemental_o2: bool = False

    @field_validator("taken_at")
    @classmethod
    def _aware(cls, value: datetime) -> datetime:
        return require_aware(value, "taken_at")


class ExpectedResources(StrictModel):
    """The triage nurse's prediction of the workup, as counted by ESI v4."""

    labs: bool = False
    ecg: bool = False
    imaging: list[ImagingModality] = Field(default_factory=list, max_length=4)
    iv_fluids: bool = False
    iv_im_neb_meds: bool = False
    specialty_consult: bool = False
    procedure: ProcedureClass = "NONE"

    def rows(self) -> int:
        """ESI v4 resource count: one point per line item, two for a complex procedure."""
        n = sum(1 for flag in (self.labs, self.iv_fluids, self.iv_im_neb_meds, self.specialty_consult) if flag)
        # The handbook groups "ECG, X-rays" on one line and "CT / MRI / ultrasound / angiography" on the next.
        n += 1 if (self.ecg or "XRAY" in self.imaging) else 0
        n += 1 if any(m in self.imaging for m in ("CT", "ULTRASOUND", "MRI")) else 0
        return n + {"NONE": 0, "SIMPLE": 1, "COMPLEX": 2}[self.procedure]


class Visit(StrictModel):
    visit_id: str = Field(pattern=r"^EDV-\d{6}$")
    patient_token: str = Field(pattern=r"^PT-[0-9A-F]{10}$")
    arrival_at: datetime
    arrival_mode: ArrivalMode
    age_years: int = Field(ge=0, le=120)
    age_months: int | None = Field(default=None, ge=0, le=1440)
    sex: Literal["F", "M", "X"]
    pregnant: bool = False
    chief_complaint_category: ComplaintCategory
    chief_complaint: str = Field(max_length=300)
    triage_at: datetime | None = None
    triage_flags: list[TriageFlag] = Field(default_factory=list, max_length=11)
    pain_score: int | None = Field(default=None, ge=0, le=10)
    expected_resources: ExpectedResources
    isolation: Isolation = Isolation.NONE
    vitals: list[VitalSet] = Field(min_length=1, max_length=64)
    status: VisitStatus
    bed_id: str | None = None
    roomed_at: datetime | None = None
    provider_seen_at: datetime | None = None
    admit_decision_at: datetime | None = None
    departed_at: datetime | None = None
    departure_disposition: Disposition | None = None
    # Ground-truth labels. Declared so the dataset validates; never read by the engine.
    synthetic_true_esi: int | None = None
    synthetic_deteriorates: bool | None = None
    synthetic_deterioration_onset_at: datetime | None = None
    synthetic_scenario: str | None = None

    @field_validator("arrival_at", "triage_at", "roomed_at", "provider_seen_at", "admit_decision_at", "departed_at",
                     "synthetic_deterioration_onset_at")
    @classmethod
    def _aware(cls, value: datetime | None) -> datetime | None:
        return require_aware(value, "visit timestamp")


# =========================================================================== #
# Clinical feature bundle (shared by dataset rows and triage requests)        #
# =========================================================================== #
class Clinical(BaseModel):
    age_years: int
    age_months: int | None
    pregnant: bool
    chief_complaint_category: str
    triage_flags: list[str]
    pain_score: int | None
    expected_resources: ExpectedResources
    isolation: Isolation
    arrival_mode: ArrivalMode

    @property
    def months(self) -> int:
        return self.age_months if self.age_months is not None else self.age_years * 12

    @property
    def is_child(self) -> bool:
        return self.age_years < 18

    @property
    def is_behavioral(self) -> bool:
        return self.chief_complaint_category == "PSYCHIATRIC" or "SUICIDAL_OR_HOMICIDAL" in self.triage_flags


def clinical_of(visit: Visit) -> Clinical:
    return Clinical(age_years=visit.age_years, age_months=visit.age_months, pregnant=visit.pregnant,
                    chief_complaint_category=visit.chief_complaint_category, triage_flags=list(visit.triage_flags),
                    pain_score=visit.pain_score, expected_resources=visit.expected_resources,
                    isolation=visit.isolation, arrival_mode=visit.arrival_mode)


def age_band_of(age_years: int, age_months: int | None) -> AgeBand:
    months = age_months if age_months is not None else age_years * 12
    if months < 1:
        return AgeBand.NEONATE
    if months < 12:
        return AgeBand.INFANT
    if age_years < 3:
        return AgeBand.TODDLER
    if age_years < 12:
        return AgeBand.CHILD
    if age_years < 18:
        return AgeBand.ADOLESCENT
    if age_years < 65:
        return AgeBand.ADULT
    return AgeBand.OLDER_ADULT


def coarse_age_band(age_years: int) -> Literal["PEDIATRIC", "ADULT", "ELDER"]:
    if age_years < 18:
        return "PEDIATRIC"
    return "ADULT" if age_years < 65 else "ELDER"


# =========================================================================== #
# Age-specific physiology                                                     #
# =========================================================================== #
class DangerZone(BaseModel):
    """ESI v4 paediatric fever/vital-sign danger zone, plus the PALS hypotension floor."""

    age_band: AgeBand
    max_hr: int
    max_rr: int
    min_spo2: int
    min_sbp: int
    exceeded: list[str]


def danger_zone_limits(age_years: int, age_months: int | None) -> tuple[int, int, int]:
    """ESI v4 handbook danger-zone upper limits for heart rate and respiratory rate, and the SpO2 floor."""
    months = age_months if age_months is not None else age_years * 12
    if months < 3:
        return 180, 50, 92
    if age_years < 3:
        return 160, 40, 92
    if age_years <= 8:
        return 140, 30, 92
    return 100, 20, 92


def hypotension_floor(age_years: int, age_months: int | None) -> int:
    """PALS systolic hypotension thresholds: 60 / 70 / 70 + 2*age / 90 mmHg."""
    months = age_months if age_months is not None else age_years * 12
    if months < 1:
        return 60
    if age_years < 1:
        return 70
    if age_years <= 10:
        return 70 + 2 * age_years
    return 90


def evaluate_danger_zone(clinical: Clinical, vitals: VitalSet) -> DangerZone:
    max_hr, max_rr, min_spo2 = danger_zone_limits(clinical.age_years, clinical.age_months)
    exceeded: list[str] = []
    if vitals.hr > max_hr:
        exceeded.append("HR")
    if vitals.rr > max_rr:
        exceeded.append("RR")
    if vitals.spo2 < min_spo2:
        exceeded.append("SPO2")
    return DangerZone(age_band=age_band_of(clinical.age_years, clinical.age_months), max_hr=max_hr, max_rr=max_rr,
                      min_spo2=min_spo2, min_sbp=hypotension_floor(clinical.age_years, clinical.age_months),
                      exceeded=exceeded)


# =========================================================================== #
# ESI v4 engine                                                               #
# =========================================================================== #
class EsiAssessment(BaseModel):
    level: int
    decision_point: Literal["A", "B", "C", "D"]
    rationale: list[str]
    resource_count: int
    life_saving_criteria: list[str]
    high_risk_criteria: list[str]
    danger_zone: DangerZone
    overridden: bool = False
    computed_level: int | None = None


def life_saving_criteria(clinical: Clinical, vitals: VitalSet, zone: DangerZone) -> list[str]:
    """ESI v4 decision point A: immediate life-saving intervention required."""
    found: list[str] = []
    if vitals.avpu in ("P", "U"):
        found.append("UNRESPONSIVE_AVPU_" + vitals.avpu)
    if vitals.spo2 < 90:
        found.append("SPO2_BELOW_90")
    # Scaled off the age-band ceiling: 0.4x is bradypnoea/apnoea, 1.6x is agonal tachypnoea (32/min in an adult).
    if vitals.rr < 0.4 * zone.max_rr:
        found.append("BRADYPNEA")
    elif vitals.rr >= 1.6 * zone.max_rr:
        found.append("SEVERE_TACHYPNEA")
    if vitals.sbp < zone.min_sbp and (vitals.hr > zone.max_hr or vitals.avpu != "A" or vitals.spo2 < zone.min_spo2):
        found.append("SHOCK_PHYSIOLOGY")
    for flag in sorted(set(clinical.triage_flags) & LIFE_SAVING_FLAGS):
        found.append("FLAG_" + flag)
    return found


def high_risk_criteria(clinical: Clinical, vitals: VitalSet) -> list[str]:
    """ESI v4 decision point B: the patient who should not wait."""
    found: list[str] = []
    for flag in sorted(set(clinical.triage_flags) & HIGH_RISK_FLAGS):
        found.append("HIGH_RISK_" + flag)
    if vitals.avpu == "V":
        found.append("NEW_LETHARGY_AVPU_V")
    if vitals.new_confusion:
        found.append("NEW_CONFUSION")
    if clinical.months < 3 and vitals.temp_c >= settings.febrile_infant_temp_c:
        found.append("FEBRILE_INFANT_UNDER_3_MONTHS")
    if (clinical.pain_score is not None and clinical.pain_score >= settings.severe_pain_esi2_threshold
            and clinical.chief_complaint_category in SEVERE_PAIN_CATEGORIES):
        found.append("SEVERE_PAIN_" + str(clinical.pain_score))
    return found


def assess_esi(clinical: Clinical, vitals: VitalSet) -> EsiAssessment:
    """Walk ESI v4 decision points A -> B -> C -> D in order and stop at the first that fires."""
    zone = evaluate_danger_zone(clinical, vitals)
    resources = clinical.expected_resources.rows()
    saving = life_saving_criteria(clinical, vitals, zone)
    risky = high_risk_criteria(clinical, vitals)
    if saving:
        return EsiAssessment(level=1, decision_point="A", rationale=saving, resource_count=resources,
                             life_saving_criteria=saving, high_risk_criteria=risky, danger_zone=zone)
    if risky:
        return EsiAssessment(level=2, decision_point="B", rationale=risky, resource_count=resources,
                             life_saving_criteria=[], high_risk_criteria=risky, danger_zone=zone)
    if resources == 0:
        return EsiAssessment(level=5, decision_point="C", rationale=["NO_RESOURCES_PREDICTED"],
                             resource_count=0, life_saving_criteria=[], high_risk_criteria=[], danger_zone=zone)
    if resources == 1:
        return EsiAssessment(level=4, decision_point="C", rationale=["ONE_RESOURCE_PREDICTED"],
                             resource_count=1, life_saving_criteria=[], high_risk_criteria=[], danger_zone=zone)
    if zone.exceeded:
        return EsiAssessment(level=2, decision_point="D",
                             rationale=["DANGER_ZONE_" + part for part in zone.exceeded],
                             resource_count=resources, life_saving_criteria=[], high_risk_criteria=[],
                             danger_zone=zone)
    return EsiAssessment(level=3, decision_point="D", rationale=["TWO_OR_MORE_RESOURCES_STABLE_VITALS"],
                         resource_count=resources, life_saving_criteria=[], high_risk_criteria=[], danger_zone=zone)


# =========================================================================== #
# NEWS2 / paediatric early warning                                            #
# =========================================================================== #
class EarlyWarning(BaseModel):
    scale: Literal["NEWS2", "PEDIATRIC_DANGER_ZONE"]
    score: int
    max_single_parameter: int
    band: Literal["LOW", "LOW_MEDIUM", "MEDIUM", "HIGH"]
    components: dict[str, int]
    monitoring_interval_minutes: int


def _band(value: float, cuts: list[tuple[float, int]]) -> int:
    for ceiling, points in cuts:
        if value <= ceiling:
            return points
    return cuts[-1][1]


def news2(vitals: VitalSet) -> EarlyWarning:
    """National Early Warning Score 2 (RCP 2017), SpO2 Scale 1. Validated for ages 16 and over."""
    parts = {
        "respiratory_rate": _band(vitals.rr, [(8, 3), (11, 1), (20, 0), (24, 2), (999, 3)]),
        "spo2": 3 if vitals.spo2 <= 91 else 2 if vitals.spo2 <= 93 else 1 if vitals.spo2 <= 95 else 0,
        "air_or_oxygen": 2 if vitals.on_supplemental_o2 else 0,
        "systolic_bp": _band(vitals.sbp, [(90, 3), (100, 2), (110, 1), (219, 0), (999, 3)]),
        "pulse": _band(vitals.hr, [(40, 3), (50, 1), (90, 0), (110, 1), (130, 2), (999, 3)]),
        "consciousness": 0 if (vitals.avpu == "A" and not vitals.new_confusion) else 3,
        "temperature": _band(vitals.temp_c, [(35.0, 3), (36.0, 1), (38.0, 0), (39.0, 1), (99.0, 2)]),
    }
    total = sum(parts.values())
    worst = max(parts.values())
    if total >= settings.news2_high_band:
        band, interval = "HIGH", 15
    elif total >= 5:
        band, interval = "MEDIUM", 60
    elif worst >= 3:
        band, interval = "LOW_MEDIUM", 60
    elif total >= 1:
        band, interval = "LOW", 360
    else:
        band, interval = "LOW", 720
    return EarlyWarning(scale="NEWS2", score=total, max_single_parameter=worst, band=band, components=parts,
                        monitoring_interval_minutes=interval)


def pediatric_warning(clinical: Clinical, vitals: VitalSet) -> EarlyWarning:
    """NEWS2 is not validated below 16, so children are scored on danger-zone deviations instead."""
    zone = evaluate_danger_zone(clinical, vitals)
    parts = {
        "heart_rate": 2 if vitals.hr > zone.max_hr else 0,
        "respiratory_rate": 2 if vitals.rr > zone.max_rr else 0,
        "spo2": 2 if vitals.spo2 < zone.min_spo2 else 0,
        "systolic_bp": 2 if vitals.sbp < zone.min_sbp else 0,
        "consciousness": 2 if (vitals.avpu != "A" or vitals.new_confusion) else 0,
        "air_or_oxygen": 2 if vitals.on_supplemental_o2 else 0,
    }
    total = sum(parts.values())
    worst = max(parts.values())
    if total >= 6:
        band, interval = "HIGH", 15
    elif total >= 4:
        band, interval = "MEDIUM", 30
    elif total >= 2:
        band, interval = "LOW_MEDIUM", 60
    else:
        band, interval = "LOW", 240
    return EarlyWarning(scale="PEDIATRIC_DANGER_ZONE", score=total, max_single_parameter=worst, band=band,
                        components=parts, monitoring_interval_minutes=interval)


def early_warning(clinical: Clinical, vitals: VitalSet) -> EarlyWarning:
    return news2(vitals) if clinical.age_years >= 16 else pediatric_warning(clinical, vitals)


# =========================================================================== #
# Time-critical pathways                                                      #
# =========================================================================== #
class SepsisScreen(BaseModel):
    infection_suspected: bool
    sirs_criteria: list[str]
    sirs_count: int
    qsofa_criteria: list[str]
    qsofa_score: int
    hypotensive: bool
    verdict: Literal["NEGATIVE", "SIRS_POSITIVE", "SEPSIS_ALERT", "SEPTIC_SHOCK"]


class PathwayAlert(BaseModel):
    pathway: Pathway
    severity: Literal["ACTIVATE", "SCREEN_POSITIVE", "ADVISORY"]
    criteria_met: list[str]
    time_target_minutes: int
    actions: list[str]


def sepsis_screen(clinical: Clinical, vitals: VitalSet) -> SepsisScreen:
    """SIRS (Bone 1992) with age-adjusted paediatric cut-offs, plus qSOFA (Sepsis-3, 2016)."""
    max_hr, max_rr, _ = danger_zone_limits(clinical.age_years, clinical.age_months)
    adult = clinical.age_years >= 12
    sirs: list[str] = []
    if vitals.temp_c >= 38.0:
        sirs.append("TEMP_OVER_38")
    elif vitals.temp_c < 36.0:
        sirs.append("TEMP_UNDER_36")
    if vitals.hr > (90 if adult else max_hr):
        sirs.append("TACHYCARDIA")
    if vitals.rr > (20 if adult else max_rr):
        sirs.append("TACHYPNEA")
    qsofa: list[str] = []
    if vitals.rr >= 22:
        qsofa.append("RR_AT_LEAST_22")
    if vitals.sbp <= 100:
        qsofa.append("SBP_AT_MOST_100")
    if vitals.avpu != "A" or vitals.new_confusion:
        qsofa.append("ALTERED_MENTATION")
    suspected = ("IMMUNOCOMPROMISED_FEVER" in clinical.triage_flags
                 or clinical.chief_complaint_category == "FEVER_INFECTION"
                 or (clinical.chief_complaint_category in INFECTION_CATEGORIES
                     and (vitals.temp_c >= 38.0 or vitals.temp_c < 36.0)))
    hypotensive = vitals.sbp < hypotension_floor(clinical.age_years, clinical.age_months)
    verdict: Literal["NEGATIVE", "SIRS_POSITIVE", "SEPSIS_ALERT", "SEPTIC_SHOCK"] = "NEGATIVE"
    if suspected and (len(sirs) >= 2 or len(qsofa) >= 2):
        verdict = "SEPTIC_SHOCK" if (hypotensive and len(qsofa) >= 2) else "SEPSIS_ALERT"
    elif len(sirs) >= 2:
        verdict = "SIRS_POSITIVE"
    return SepsisScreen(infection_suspected=suspected, sirs_criteria=sirs, sirs_count=len(sirs),
                        qsofa_criteria=qsofa, qsofa_score=len(qsofa), hypotensive=hypotensive, verdict=verdict)


def screen_pathways(clinical: Clinical, vitals: VitalSet, esi: EsiAssessment, sepsis: SepsisScreen,
                    minutes_since_last_known_well: float | None, ecg_stemi: bool,
                    nihss_total: int | None) -> list[PathwayAlert]:
    """Screen the time-critical pathways the department has standing orders for."""
    alerts: list[PathwayAlert] = []
    flags = set(clinical.triage_flags)
    zone = esi.danger_zone

    if sepsis.verdict in ("SEPSIS_ALERT", "SEPTIC_SHOCK"):
        criteria = [f"SIRS_{sepsis.sirs_count}_OF_3", f"QSOFA_{sepsis.qsofa_score}_OF_3"] + sepsis.sirs_criteria
        actions = ["Lactate and blood cultures before antibiotics", "Broad-spectrum antibiotics within 60 minutes",
                   "Crystalloid 30 mL/kg if hypotensive or lactate >= 4 mmol/L", "Repeat lactate within 2 hours"]
        if sepsis.verdict == "SEPTIC_SHOCK":
            actions.append("Vasopressors to keep MAP >= 65 mmHg")
            alerts.append(PathwayAlert(pathway=Pathway.SEPTIC_SHOCK, severity="ACTIVATE", criteria_met=criteria,
                                       time_target_minutes=0, actions=actions))
        else:
            alerts.append(PathwayAlert(pathway=Pathway.SEPSIS, severity="SCREEN_POSITIVE", criteria_met=criteria,
                                       time_target_minutes=60, actions=actions))

    if "STROKE_SYMPTOMS" in flags:
        criteria = ["TRIAGE_FLAG_STROKE_SYMPTOMS"]
        if minutes_since_last_known_well is None:
            criteria.append("LAST_KNOWN_WELL_UNKNOWN")
            window = "UNKNOWN_ONSET"
        elif minutes_since_last_known_well <= settings.stroke_thrombolysis_window_minutes:
            criteria.append(f"WITHIN_THROMBOLYSIS_WINDOW_{int(minutes_since_last_known_well)}_MIN")
            window = "IV_THROMBOLYSIS"
        elif minutes_since_last_known_well <= settings.stroke_thrombectomy_window_minutes:
            criteria.append(f"WITHIN_EXTENDED_THROMBECTOMY_WINDOW_{int(minutes_since_last_known_well)}_MIN")
            window = "THROMBECTOMY_EXTENDED"
        else:
            criteria.append(f"OUTSIDE_REPERFUSION_WINDOWS_{int(minutes_since_last_known_well)}_MIN")
            window = "OUTSIDE_WINDOW"
        if nihss_total is not None:
            criteria.append(f"NIHSS_{nihss_total}")
        actions = [f"Code stroke activation, window {window}", "Non-contrast head CT within 25 minutes of arrival",
                   "Point-of-care glucose, weight, anticoagulant history", "Stroke team at the bedside now"]
        if window == "IV_THROMBOLYSIS":
            actions.append("Door-to-needle target 60 minutes (AHA/ASA Target: Stroke)")
        if window == "THROMBECTOMY_EXTENDED":
            actions.append("CT angiography for large-vessel occlusion; notify neurointervention")
        alerts.append(PathwayAlert(pathway=Pathway.STROKE, severity="ACTIVATE", criteria_met=criteria,
                                   time_target_minutes=25, actions=actions))

    acs_criteria: list[str] = []
    if "CHEST_PAIN_SUSPECTED_ACS" in flags:
        acs_criteria.append("TRIAGE_FLAG_CHEST_PAIN_SUSPECTED_ACS")
    elif clinical.chief_complaint_category == "CHEST_PAIN":
        acs_criteria.append("CHEST_PAIN_PRESENTATION")
    elif (clinical.age_years >= 50 and clinical.expected_resources.ecg
            and clinical.chief_complaint_category in ANGINAL_EQUIVALENT_CATEGORIES):
        acs_criteria.append("ANGINAL_EQUIVALENT_AGE_50_PLUS")
    if ecg_stemi:
        acs_criteria.append("PREHOSPITAL_ECG_STEMI_CRITERIA")
    if acs_criteria:
        actions = ["12-lead ECG within 10 minutes of arrival (ACC/AHA)", "Aspirin unless contraindicated",
                   "High-sensitivity troponin and continuous cardiac monitoring"]
        if ecg_stemi:
            actions.append("Activate the cath lab: door-to-balloon target 90 minutes")
        alerts.append(PathwayAlert(pathway=Pathway.STEMI_ACS, severity="ACTIVATE" if ecg_stemi else "SCREEN_POSITIVE",
                                   criteria_met=acs_criteria, time_target_minutes=0 if ecg_stemi else 10,
                                   actions=actions))

    trauma_context = (clinical.chief_complaint_category == "TRAUMA_MAJOR" or "MAJOR_HEMORRHAGE" in flags
                      or "HIGH_RISK_MECHANISM" in flags)
    if trauma_context:
        physiologic: list[str] = []
        if vitals.sbp < zone.min_sbp or (clinical.age_years >= 65 and vitals.sbp < 110):
            physiologic.append("HYPOTENSION_FIELD_TRIAGE_STEP_1")
        if vitals.rr < 10 or vitals.rr > 29:
            physiologic.append("RESPIRATORY_RATE_OUT_OF_RANGE")
        if vitals.avpu != "A" or vitals.new_confusion:
            physiologic.append("ALTERED_CONSCIOUSNESS_GCS_PROXY")
        if vitals.spo2 < 90:
            physiologic.append("VENTILATORY_SUPPORT_NEEDED")
        anatomic = sorted(flags & {"MAJOR_HEMORRHAGE", "HIGH_RISK_MECHANISM"})
        criteria = physiologic + ["ANATOMIC_OR_MECHANISM_" + a for a in anatomic]
        if not criteria:
            criteria = ["MAJOR_TRAUMA_PRESENTATION"]
        level_one = bool(physiologic) or "MAJOR_HEMORRHAGE" in flags
        alerts.append(PathwayAlert(
            pathway=Pathway.TRAUMA_TEAM, severity="ACTIVATE" if level_one else "SCREEN_POSITIVE",
            criteria_met=criteria, time_target_minutes=0 if level_one else 15,
            actions=(["Full trauma team activation (level 1)", "Massive transfusion protocol on standby",
                      "FAST and portable chest/pelvis imaging in the bay"] if level_one else
                     ["Limited trauma activation (level 2)", "Surgical evaluation within 15 minutes",
                      "Imaging per mechanism"])))

    if clinical.chief_complaint_category == "ALLERGIC_REACTION" and (
            "SEVERE_RESPIRATORY_DISTRESS" in flags or sepsis.hypotensive or vitals.spo2 < zone.min_spo2):
        alerts.append(PathwayAlert(
            pathway=Pathway.ANAPHYLAXIS, severity="ACTIVATE",
            criteria_met=["SKIN_OR_EXPOSURE_PLUS_AIRWAY_OR_CIRCULATORY_COMPROMISE"], time_target_minutes=0,
            actions=["Intramuscular adrenaline 0.01 mg/kg to the anterolateral thigh now",
                     "Supine position, high-flow oxygen, large-bore IV crystalloid",
                     "Observe at least 4 hours for a biphasic reaction"]))

    if "ACTIVE_SEIZURE" in flags:
        alerts.append(PathwayAlert(
            pathway=Pathway.STATUS_EPILEPTICUS, severity="ACTIVATE", criteria_met=["TRIAGE_FLAG_ACTIVE_SEIZURE"],
            time_target_minutes=5,
            actions=["Benzodiazepine within 5 minutes of seizure onset (NCS/AES)",
                     "Point-of-care glucose, airway positioning, oxygen",
                     "Second-line antiseizure medication if still seizing at 20 minutes"]))

    airway = [c for c in esi.life_saving_criteria
              if c in ("SPO2_BELOW_90", "BRADYPNEA", "SEVERE_TACHYPNEA", "UNRESPONSIVE_AVPU_P",
                       "UNRESPONSIVE_AVPU_U")]
    if airway:
        alerts.append(PathwayAlert(
            pathway=Pathway.AIRWAY_RESPIRATORY_FAILURE, severity="ACTIVATE", criteria_met=airway,
            time_target_minutes=0,
            actions=["Resuscitation bay, airway trolley and suction at the bedside",
                     "Oxygen titrated to target saturation; prepare for assisted ventilation",
                     "Respiratory therapy and the attending physician now"]))

    if clinical.is_behavioral:
        criteria = ["TRIAGE_FLAG_SUICIDAL_OR_HOMICIDAL"] if "SUICIDAL_OR_HOMICIDAL" in flags \
            else ["PSYCHIATRIC_PRESENTATION"]
        if clinical.arrival_mode == ArrivalMode.POLICE:
            criteria.append("POLICE_CUSTODY_ARRIVAL")
        alerts.append(PathwayAlert(
            pathway=Pathway.BEHAVIORAL_SAFETY, severity="ACTIVATE" if "SUICIDAL_OR_HOMICIDAL" in flags else "ADVISORY",
            criteria_met=criteria, time_target_minutes=0 if "SUICIDAL_OR_HOMICIDAL" in flags else 30,
            actions=["Ligature-resistant room, belongings search, patient in a gown",
                     "Continuous 1:1 observation until a risk assessment is complete",
                     "Medical clearance labs and behavioural health consult"]))

    if clinical.months < 3 and vitals.temp_c >= settings.febrile_infant_temp_c:
        alerts.append(PathwayAlert(
            pathway=Pathway.FEBRILE_INFANT, severity="ACTIVATE",
            criteria_met=[f"AGE_{clinical.months}_MONTHS", f"TEMP_{vitals.temp_c}_C"], time_target_minutes=30,
            actions=["Full evaluation per AAP 2021 febrile-infant guideline",
                     "Blood and urine cultures; lumbar puncture per age and inflammatory markers",
                     "Parenteral antibiotics without waiting for culture results"]))
    return alerts


# =========================================================================== #
# Flow model fitted to the department's own window                            #
# =========================================================================== #
def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    xs = sorted(values)
    if len(xs) == 1:
        return xs[0]
    pos = q * (len(xs) - 1)
    low = int(math.floor(pos))
    high = min(low + 1, len(xs) - 1)
    return xs[low] + (xs[high] - xs[low]) * (pos - low)


def minutes_between(start: datetime | None, end: datetime | None) -> float | None:
    if start is None or end is None:
        return None
    return (end - start).total_seconds() / 60.0


class FlowModel(BaseModel):
    """Empirical flow parameters estimated from the loaded window (no ground-truth labels used)."""

    median_los_by_esi: dict[int, float]
    median_wait_by_esi: dict[int, float]
    lwbs_hazard_by_esi: dict[int, float]
    admission_rate_global: float
    admission_rate_by_esi: dict[int, float]
    admission_rate_by_cell: dict[str, float]
    boarding_minutes: dict[str, dict[str, float]]
    door_to_provider_median_by_esi: dict[int, float]


def _ramp_exposure(wait_minutes: float) -> float:
    """Integral of the (1 + w/90) hazard ramp from 0 to the observed waiting time."""
    return wait_minutes + wait_minutes * wait_minutes / 180.0


def fit_flow_model(visits: list[Visit], assessments: dict[str, "VisitAssessment"], as_of: datetime) -> FlowModel:
    los: dict[int, list[float]] = defaultdict(list)
    wait: dict[int, list[float]] = defaultdict(list)
    d2p: dict[int, list[float]] = defaultdict(list)
    exposure: dict[int, float] = defaultdict(float)
    events: dict[int, int] = defaultdict(int)
    admits: dict[str, list[int]] = defaultdict(list)
    boarding: dict[str, list[float]] = defaultdict(list)
    for visit in visits:
        level = assessments[visit.visit_id].triage_esi.level
        stay = minutes_between(visit.roomed_at, visit.departed_at)
        if stay is not None and stay > 0:
            los[level].append(stay)
        bed_wait = minutes_between(visit.arrival_at, visit.roomed_at)
        if bed_wait is not None and bed_wait >= 0:
            wait[level].append(bed_wait)
        seen = minutes_between(visit.arrival_at, visit.provider_seen_at)
        if seen is not None and seen >= 0:
            d2p[level].append(seen)
        queue_start = visit.triage_at or visit.arrival_at
        queue_end = visit.roomed_at or visit.departed_at or as_of
        queued = max(0.0, (queue_end - queue_start).total_seconds() / 60.0)
        exposure[level] += _ramp_exposure(queued)
        if visit.status == VisitStatus.LWBS:
            events[level] += 1
        if visit.status != VisitStatus.LWBS and visit.roomed_at is not None:
            admitted = int(visit.admit_decision_at is not None
                           or visit.departure_disposition in ("ADMITTED", "TRANSFERRED"))
            band = coarse_age_band(visit.age_years)
            ems = "EMS" if visit.arrival_mode in (ArrivalMode.EMS, ArrivalMode.TRANSFER) else "SELF"
            admits["ALL"].append(admitted)
            admits[f"E{level}"].append(admitted)
            admits[f"E{level}|{band}"].append(admitted)
            admits[f"E{level}|{band}|{ems}"].append(admitted)
        if visit.admit_decision_at is not None:
            boarded = minutes_between(visit.admit_decision_at, visit.departed_at or as_of)
            if boarded is not None and boarded >= 0:
                key = "BEHAVIORAL" if visit.chief_complaint_category == "PSYCHIATRIC" else "MEDICAL"
                boarding[key].append(boarded)
                boarding["ALL"].append(boarded)
    pooled_exposure = sum(exposure.values()) or 1.0
    pooled_events = sum(events.values())
    pooled_rate = max(1e-6, pooled_events / pooled_exposure)
    hazard: dict[int, float] = {}
    for level in (1, 2, 3, 4, 5):
        # Gamma-prior shrinkage toward the pooled hazard so an unobserved level is not estimated at zero.
        hazard[level] = (events[level] + 1.0) / (exposure[level] + 1.0 / pooled_rate)
    # The walk-out hazard is monotone non-decreasing in the ESI level: a resuscitation patient is
    # roomed at once and never waits long enough to leave. High-acuity levels carry almost no waiting
    # exposure, so the prior dominates there; one backward isotonic pass restores the ordering.
    for level in (4, 3, 2, 1):
        hazard[level] = min(hazard[level], hazard[level + 1])
    global_rate = statistics.fmean(admits["ALL"]) if admits["ALL"] else 0.25
    by_esi: dict[int, float] = {}
    m = settings.admission_rate_smoothing
    for level in (1, 2, 3, 4, 5):
        rows = admits[f"E{level}"]
        by_esi[level] = (sum(rows) + m * global_rate) / (len(rows) + m)
    cells: dict[str, float] = {}
    for key, rows in admits.items():
        if "|" not in key:
            continue
        parts = key.split("|")
        level = int(parts[0][1:])
        parent = by_esi[level] if len(parts) == 2 else cells.get(f"E{level}|{parts[1]}", by_esi[level])
        cells[key] = (sum(rows) + m * parent) / (len(rows) + m)
    board_stats: dict[str, dict[str, float]] = {}
    for key, rows in boarding.items():
        board_stats[key] = {"n": float(len(rows)), "median": percentile(rows, 0.5) or 0.0,
                            "p90": percentile(rows, 0.9) or 0.0}
    return FlowModel(
        median_los_by_esi={k: percentile(v, 0.5) or 0.0 for k, v in los.items()},
        median_wait_by_esi={k: percentile(v, 0.5) or 0.0 for k, v in wait.items()},
        lwbs_hazard_by_esi=hazard, admission_rate_global=global_rate, admission_rate_by_esi=by_esi,
        admission_rate_by_cell=cells, boarding_minutes=board_stats,
        door_to_provider_median_by_esi={k: percentile(v, 0.5) or 0.0 for k, v in d2p.items()})


def admission_probability(model: FlowModel, level: int, age_years: int, mode: ArrivalMode) -> tuple[float, str]:
    band = coarse_age_band(age_years)
    ems = "EMS" if mode in (ArrivalMode.EMS, ArrivalMode.TRANSFER) else "SELF"
    for key, basis in ((f"E{level}|{band}|{ems}", f"esi+age_band+arrival_mode ({band}/{ems})"),
                       (f"E{level}|{band}", f"esi+age_band ({band})")):
        if key in model.admission_rate_by_cell:
            return round(min(1.0, max(0.0, model.admission_rate_by_cell[key])), 4), basis
    return round(model.admission_rate_by_esi.get(level, model.admission_rate_global), 4), "esi only"


def lwbs_risk(model: FlowModel, level: int, waited_minutes: float, horizon_minutes: float) -> float:
    """Ramped exponential hazard h(w) = lambda_esi * (1 + w/90) integrated over the horizon."""
    lam = model.lwbs_hazard_by_esi.get(level, 0.0)
    w0 = max(0.0, waited_minutes)
    h = max(0.0, horizon_minutes)
    integral = lam * (h + (2 * w0 * h + h * h) / 180.0)
    return round(min(1.0, 1.0 - math.exp(-integral)), 4)


# =========================================================================== #
# Per-visit cached assessment                                                 #
# =========================================================================== #
class VisitAssessment(BaseModel):
    triage_esi: EsiAssessment
    current_esi: EsiAssessment
    triage_warning: EarlyWarning
    current_warning: EarlyWarning
    sepsis: SepsisScreen
    pathways: list[Pathway]
    pathway_detail: list[PathwayAlert]
    escalation: bool
    escalation_reasons: list[str]


def assess_visit(visit: Visit) -> VisitAssessment:
    clinical = clinical_of(visit)
    first = visit.vitals[0]
    latest = visit.vitals[-1]
    triage = assess_esi(clinical, first)
    current = assess_esi(clinical, latest)
    warn_first = early_warning(clinical, first)
    warn_last = early_warning(clinical, latest)
    sepsis = sepsis_screen(clinical, latest)
    detail = screen_pathways(clinical, latest, current, sepsis, None, False, None)
    reasons: list[str] = []
    if len(visit.vitals) > 1:
        delta = warn_last.score - warn_first.score
        if delta >= settings.news2_escalation_delta:
            reasons.append(f"{warn_last.scale}_RISE_{delta}")
        if warn_last.score >= settings.news2_high_band and warn_last.score > warn_first.score:
            reasons.append(f"{warn_last.scale}_HIGH_BAND_{warn_last.score}")
        if current.level < triage.level:
            reasons.append(f"ESI_RETRIAGE_{triage.level}_TO_{current.level}")
    return VisitAssessment(triage_esi=triage, current_esi=current, triage_warning=warn_first,
                           current_warning=warn_last, sepsis=sepsis,
                           pathways=[a.pathway for a in detail], pathway_detail=detail,
                           escalation=bool(reasons), escalation_reasons=reasons)


# =========================================================================== #
# Department engine                                                           #
# =========================================================================== #
class ZoneCapacity(BaseModel):
    zone: Zone
    nurses_on_shift: int
    max_patients_per_nurse: int
    staffed_capacity: int
    current_load: int
    total_beds: int
    available_beds: int
    cleaning_beds: int
    blocked_beds: int
    available_isolation: dict[str, int]
    open_to_admissions: bool


class Department:
    def __init__(self, facility: Facility, shifts: list[ShiftRow], staffing: list[StaffingRow],
                 providers: list[ProviderRow], beds: list[Bed], visits: list[Visit],
                 metadata: dict[str, Any]) -> None:
        self.metadata = metadata
        self.facility = facility
        self.shifts = shifts
        self.tz = ZoneInfo(facility.timezone)
        self.staffing = {(row.zone, row.shift): row for row in staffing}
        self.providers = {row.shift: row.providers for row in providers}
        self.lock = threading.RLock()
        anchor = metadata.get("anchor_utc")
        self.as_of = datetime.fromisoformat(str(anchor).replace("Z", "+00:00")) if anchor else utcnow()
        self.window_hours = int(metadata.get("window_hours", 48))
        self.beds: dict[str, Bed] = {}
        for bed in beds:
            if bed.bed_id in self.beds:
                raise ValueError(f"duplicate bed {bed.bed_id}")
            self.beds[bed.bed_id] = bed
        self.visits: dict[str, Visit] = {}
        for visit in visits:
            if visit.visit_id in self.visits:
                raise ValueError(f"duplicate visit {visit.visit_id}")
            if visit.bed_id is not None and visit.bed_id not in self.beds:
                raise ValueError(f"{visit.visit_id}: unknown bed {visit.bed_id}")
            self.visits[visit.visit_id] = visit
        self.assessments: dict[str, VisitAssessment] = {v.visit_id: assess_visit(v) for v in self.visits.values()}
        self.flow = fit_flow_model(list(self.visits.values()), self.assessments, self.as_of)
        self._next_id = 900001

    # -- time helpers ------------------------------------------------------- #
    def shift_at(self, moment: datetime) -> ShiftName:
        local = moment.astimezone(self.tz)
        minute = local.hour * 60 + local.minute
        for row in self.shifts:
            start = int(row.start_local[:2]) * 60 + int(row.start_local[3:])
            end = int(row.end_local[:2]) * 60 + int(row.end_local[3:])
            if start < end:
                if start <= minute < end:
                    return row.shift
            elif minute >= start or minute < end:
                return row.shift
        return self.shifts[0].shift

    def local_hour(self, moment: datetime) -> int:
        return moment.astimezone(self.tz).hour

    def new_visit_id(self) -> str:
        while f"EDV-{self._next_id}" in self.visits:
            self._next_id += 1
        return f"EDV-{self._next_id}"

    # -- capacity ----------------------------------------------------------- #
    def zone_capacity(self, shift: ShiftName) -> dict[Zone, ZoneCapacity]:
        load: dict[Zone, int] = {zone: 0 for zone in Zone}
        for visit in self.visits.values():
            if visit.status in (VisitStatus.IN_BED, VisitStatus.BOARDING) and visit.bed_id in self.beds:
                bed = self.beds[visit.bed_id]
                level = self.assessments[visit.visit_id].triage_esi.level
                # A resuscitation-level patient nursed outside RESUS consumes two ratio slots (1:2 acuity).
                load[bed.zone] += 2 if (level == 1 and bed.zone != Zone.RESUS) else 1
        out: dict[Zone, ZoneCapacity] = {}
        for zone in Zone:
            row = self.staffing.get((zone, shift))
            nurses = row.nurses if row else 0
            ratio = row.max_patients_per_nurse if row else 1
            beds = [b for b in self.beds.values() if b.zone == zone]
            free = [b for b in beds if b.status == BedStatus.AVAILABLE]
            iso_counts = {kind: sum(1 for b in free if kind in b.isolation_capable)
                          for kind in ("CONTACT", "DROPLET", "AIRBORNE")}
            iso_counts["NONE"] = len(free)
            out[zone] = ZoneCapacity(
                zone=zone, nurses_on_shift=nurses, max_patients_per_nurse=ratio, staffed_capacity=nurses * ratio,
                current_load=load[zone], total_beds=len(beds), available_beds=len(free),
                cleaning_beds=sum(1 for b in beds if b.status == BedStatus.CLEANING),
                blocked_beds=sum(1 for b in beds if b.status == BedStatus.BLOCKED), available_isolation=iso_counts,
                open_to_admissions=nurses > 0 and len(free) > 0 and load[zone] < nurses * ratio)
        return out


def zone_preferences(level: int, clinical: Clinical) -> list[Zone]:
    """Zone order the department staffs to: acuity first, then paediatric and behavioural segregation."""
    if level == 1:
        return [Zone.RESUS, Zone.PEDS if clinical.is_child else Zone.ACUTE]
    if clinical.is_child:
        order = [Zone.PEDS]
        if level == 2:
            order.append(Zone.RESUS)
        if level >= 4:
            order.append(Zone.FAST_TRACK)
        return order
    if clinical.is_behavioral:
        return [Zone.BEHAVIORAL, Zone.ACUTE, Zone.HALLWAY]
    if level == 2:
        return [Zone.ACUTE, Zone.RESUS]
    if level == 3:
        return [Zone.ACUTE, Zone.HALLWAY]
    return [Zone.FAST_TRACK, Zone.ACUTE, Zone.HALLWAY]


def hallway_eligible(level: int, clinical: Clinical) -> bool:
    """Hallway care is only acceptable for stable adults with no isolation requirement."""
    return level >= 3 and not clinical.is_child and clinical.isolation == Isolation.NONE


# =========================================================================== #
# Output models                                                               #
# =========================================================================== #
class VisitView(BaseModel):
    visit_id: str
    patient_token: str
    status: VisitStatus
    arrival_at: datetime
    arrival_mode: ArrivalMode
    age_years: int
    age_months: int | None
    age_band: AgeBand
    sex: str
    pregnant: bool
    chief_complaint_category: str
    chief_complaint: str
    isolation: Isolation
    triage_at: datetime | None
    triage_flags: list[str]
    pain_score: int | None
    triage_esi: int
    triage_decision_point: str
    triage_rationale: list[str]
    current_esi: int
    resource_count: int
    danger_zone_exceeded: list[str]
    zone: Zone | None
    bed_id: str | None
    roomed_at: datetime | None
    provider_seen_at: datetime | None
    admit_decision_at: datetime | None
    departed_at: datetime | None
    departure_disposition: str | None
    door_to_triage_minutes: float | None
    wait_for_bed_minutes: float | None
    door_to_provider_minutes: float | None
    ed_los_minutes: float | None
    boarding: bool
    boarding_minutes: float | None
    predicted_boarding_minutes: float | None
    admission_probability: float
    predicted_wait_minutes: int | None
    lwbs_risk: float | None
    target_provider_minutes: int
    provider_target_breached: bool
    reassessment_interval_minutes: int
    minutes_since_last_vitals: float
    reassessment_overdue: bool
    early_warning_scale: str
    early_warning_score: int
    early_warning_band: str
    early_warning_delta: int
    escalation_alert: bool
    escalation_reasons: list[str]
    sepsis_verdict: str
    qsofa_score: int
    sirs_count: int
    pathways: list[Pathway]


class CensusPage(BaseModel):
    as_of: datetime
    facility: Facility
    shift: ShiftName
    data: list[VisitView]
    pagination: PageMeta
    summary: dict[str, Any]


class TriageVitals(StrictModel):
    taken_at: datetime | None = None
    hr: int = Field(ge=20, le=300)
    rr: int = Field(ge=0, le=90)
    spo2: int = Field(ge=50, le=100)
    sbp: int = Field(ge=30, le=300)
    temp_c: float = Field(ge=25.0, le=45.0)
    avpu: Avpu = "A"
    new_confusion: bool = False
    on_supplemental_o2: bool = False

    @field_validator("taken_at")
    @classmethod
    def _aware(cls, value: datetime | None) -> datetime | None:
        return require_aware(value, "taken_at")


class TriageRequest(StrictModel):
    request_id: uuid.UUID
    mode: Literal["DRY_RUN", "COMMIT"] = "DRY_RUN"
    visit_id: str | None = Field(default=None, pattern=r"^EDV-\d{6}$")
    patient_token: str | None = Field(default=None, pattern=r"^PT-[0-9A-F]{10}$")
    arrival_at: datetime | None = None
    arrival_mode: ArrivalMode = ArrivalMode.WALK_IN
    age_years: int = Field(ge=0, le=120)
    age_months: int | None = Field(default=None, ge=0, le=1440)
    sex: Literal["F", "M", "X"] = "X"
    pregnant: bool = False
    chief_complaint_category: ComplaintCategory
    chief_complaint: str = Field(min_length=3, max_length=300)
    triage_flags: list[TriageFlag] = Field(default_factory=list, max_length=11)
    pain_score: int | None = Field(default=None, ge=0, le=10)
    expected_resources: ExpectedResources
    isolation: Isolation = Isolation.NONE
    vitals: list[TriageVitals] = Field(min_length=1, max_length=24)
    last_known_well_at: datetime | None = None
    nihss_total: int | None = Field(default=None, ge=0, le=42)
    prehospital_ecg_stemi: bool = False
    override_esi: int | None = Field(default=None, ge=1, le=5)
    override_reason: str | None = Field(default=None, min_length=5, max_length=300)

    @field_validator("arrival_at", "last_known_well_at")
    @classmethod
    def _aware(cls, value: datetime | None) -> datetime | None:
        return require_aware(value, "timestamp")

    @model_validator(mode="after")
    def _consistent(self) -> "TriageRequest":
        if self.age_months is not None and not (self.age_years * 12 <= self.age_months <= self.age_years * 12 + 11):
            raise ValueError("age_months must fall inside age_years (age_years*12 .. age_years*12+11)")
        if self.pregnant and self.sex == "M":
            raise ValueError("pregnant cannot be set for sex=M")
        if self.pregnant and self.age_years < 8:
            raise ValueError("pregnant cannot be set below age 8")
        if self.arrival_at is not None and self.last_known_well_at is not None \
                and self.last_known_well_at > self.arrival_at:
            raise ValueError("last_known_well_at cannot be after arrival_at")
        if len(self.vitals) > settings.max_vital_sets_per_request:
            raise ValueError(f"at most {settings.max_vital_sets_per_request} vital-sign sets per request")
        if self.override_esi is not None and not self.override_reason:
            raise ValueError("override_reason is required with override_esi")
        if self.override_reason is not None and self.override_esi is None:
            raise ValueError("override_reason requires override_esi")
        if len(set(self.triage_flags)) != len(self.triage_flags):
            raise ValueError("triage_flags must be unique")
        return self


class ZoneVerdict(BaseModel):
    zone: Zone
    eligible: bool
    reason: str
    nurses_on_shift: int
    staffed_capacity: int
    current_load: int
    available_beds: int
    isolation_capable_available: int


class PlacementPlan(BaseModel):
    recommendation: PlacementKind
    zone: Zone | None
    bed_id: str | None
    bed_label: str | None
    isolation_required: Isolation
    isolation_supported: bool
    zones_considered: list[ZoneVerdict]
    rationale: list[str]
    providers_on_shift: int


class WaitForecast(BaseModel):
    predicted_wait_minutes: int
    queue_ahead: int
    eligible_staffed_beds: int
    eligible_occupied_beds: int
    mean_interdeparture_minutes: float | None
    historical_median_wait_minutes: float | None
    target_provider_minutes: int
    reassessment_interval_minutes: int
    lwbs_risk_horizon_minutes: int
    lwbs_risk: float


class BoardingForecast(BaseModel):
    admission_probability: float
    admission_basis: str
    predicted_boarding_minutes_median: float | None
    predicted_boarding_minutes_p90: float | None
    boarding_cohort: str
    expected_ed_los_minutes: float
    current_boarders: int


class Crowding(BaseModel):
    nedocs_score: float
    nedocs_level: str
    total_ed_patients: int
    treatment_spaces: int
    occupancy_pct: float
    boarders: int
    longest_boarding_hours: float
    last_bed_placement_wait_hours: float
    ventilated_proxy: int
    hospital_inpatient_beds: int


class TriageResponse(BaseModel):
    request_id: uuid.UUID
    idempotent_replay: bool
    mode: Literal["DRY_RUN", "COMMIT"]
    committed: bool
    as_of: datetime
    shift: ShiftName
    visit_id: str
    esi: EsiAssessment
    early_warning: EarlyWarning
    early_warning_delta: int
    sepsis_screen: SepsisScreen
    pathways: list[PathwayAlert]
    placement: PlacementPlan
    wait: WaitForecast
    boarding: BoardingForecast
    crowding: Crowding
    advisories: list[str]
    warnings: list[str]


# =========================================================================== #
# App wiring                                                                  #
# =========================================================================== #
class AppState:
    department: Department
    idempotency: IdempotencyCache
    started_at: datetime


state = AppState()


@asynccontextmanager
async def lifespan(_: FastAPI):
    raw = load_dataset(settings.dataset_path)
    facility = Facility.model_validate(raw["facility"])
    state.department = Department(facility, parse_rows(ShiftRow, raw, "shifts"),
                                  parse_rows(StaffingRow, raw, "staffing"),
                                  parse_rows(ProviderRow, raw, "providers"), parse_rows(Bed, raw, "beds"),
                                  parse_rows(Visit, raw, "visits"), raw.get("metadata", {}))
    state.idempotency = IdempotencyCache()
    state.started_at = utcnow()
    logger.info("Loaded %d visits and %d treatment spaces for %s", len(state.department.visits),
                len(state.department.beds), facility.facility_id)
    yield


app = FastAPI(title=settings.app_name, version=settings.app_version, lifespan=lifespan,
              responses={401: {"model": ErrorEnvelope}, 422: {"model": ErrorEnvelope}, 429: {"model": ErrorEnvelope}})
install_infra(app)


@app.get("/health", tags=["ops"])
def health() -> dict[str, Any]:
    dept = state.department
    return {"status": "ok", "version": settings.app_version, "visits": len(dept.visits), "beds": len(dept.beds),
            "facility_id": dept.facility.facility_id, "as_of": dept.as_of.isoformat(),
            "data_age_seconds": int((utcnow() - dept.as_of).total_seconds()),
            "shift": dept.shift_at(dept.as_of),
            "uptime_seconds": int((utcnow() - state.started_at).total_seconds())}


# =========================================================================== #
# Shared derivations                                                          #
# =========================================================================== #
def eligible_zones(level: int, clinical: Clinical) -> list[Zone]:
    return [z for z in zone_preferences(level, clinical)
            if z != Zone.HALLWAY or hallway_eligible(level, clinical)]


def queue_ahead_of(dept: Department, level: int, arrival_at: datetime, exclude: str | None) -> int:
    count = 0
    for visit in dept.visits.values():
        if visit.status != VisitStatus.WAITING or visit.visit_id == exclude:
            continue
        other = dept.assessments[visit.visit_id].triage_esi.level
        if other < level or (other == level and visit.arrival_at <= arrival_at):
            count += 1
    return count


def forecast_wait(dept: Department, level: int, clinical: Clinical, arrival_at: datetime, now: datetime,
                  capacity: dict[Zone, ZoneCapacity], bed_assigned: bool, exclude: str | None) -> WaitForecast:
    """Queueing estimate over the staffed beds this patient is eligible for."""
    zones = eligible_zones(level, clinical)
    staffed = [z for z in zones if capacity[z].nurses_on_shift > 0]
    eligible_beds = sum(capacity[z].total_beds for z in staffed)
    occupied = sum(capacity[z].current_load for z in staffed)
    waited = max(0.0, (now - (arrival_at)).total_seconds() / 60.0)
    queue = 0 if bed_assigned else queue_ahead_of(dept, level, arrival_at, exclude)
    median_los = dept.flow.median_los_by_esi.get(level) or percentile(
        list(dept.flow.median_los_by_esi.values()), 0.5) or 180.0
    interdeparture: float | None = None
    if bed_assigned:
        predicted = 0.0
    elif occupied > 0:
        interdeparture = median_los / occupied
        predicted = (queue + 1) * interdeparture + settings.bed_turnaround_minutes
    else:
        historical = dept.flow.median_wait_by_esi.get(level, 30.0)
        predicted = max(historical, (queue + 1) * 15.0)
    predicted = min(float(settings.max_predicted_wait_minutes), max(0.0, predicted))
    return WaitForecast(
        predicted_wait_minutes=int(round(predicted)), queue_ahead=queue, eligible_staffed_beds=eligible_beds,
        eligible_occupied_beds=occupied,
        mean_interdeparture_minutes=round(interdeparture, 1) if interdeparture is not None else None,
        historical_median_wait_minutes=round(dept.flow.median_wait_by_esi.get(level, 0.0), 1),
        target_provider_minutes=PROVIDER_TARGET_MINUTES[level],
        reassessment_interval_minutes=REASSESSMENT_MINUTES[level],
        lwbs_risk_horizon_minutes=settings.lwbs_horizon_minutes,
        lwbs_risk=0.0 if bed_assigned else lwbs_risk(dept.flow, level, waited,
                                                     min(float(settings.lwbs_horizon_minutes), predicted)))


def forecast_boarding(dept: Department, level: int, clinical: Clinical, behavioral: bool,
                      wait_minutes: int) -> BoardingForecast:
    probability, basis = admission_probability(dept.flow, level, clinical.age_years, clinical.arrival_mode)
    cohort = "BEHAVIORAL" if behavioral else "MEDICAL"
    stats = dept.flow.boarding_minutes.get(cohort) or dept.flow.boarding_minutes.get("ALL")
    median = stats["median"] if stats else None
    p90 = stats["p90"] if stats else None
    treat = dept.flow.median_los_by_esi.get(level, 180.0)
    los = wait_minutes + treat + probability * (median or 0.0)
    boarders = sum(1 for v in dept.visits.values() if v.status == VisitStatus.BOARDING)
    return BoardingForecast(admission_probability=probability, admission_basis=basis,
                            predicted_boarding_minutes_median=round(median, 1) if median is not None else None,
                            predicted_boarding_minutes_p90=round(p90, 1) if p90 is not None else None,
                            boarding_cohort=cohort, expected_ed_los_minutes=round(los, 1), current_boarders=boarders)


def crowding_index(dept: Department, now: datetime) -> Crowding:
    """NEDOCS (Weiss et al. 2004). 'Respirators' is approximated by ESI 1 patients on supplemental oxygen."""
    waiting = in_bed = boarders = vented = 0
    longest_board = 0.0
    last_placement = 0.0
    last_roomed: datetime | None = None
    for visit in dept.visits.values():
        if visit.status == VisitStatus.WAITING:
            waiting += 1
        elif visit.status in (VisitStatus.IN_BED, VisitStatus.BOARDING):
            in_bed += 1
            if visit.status == VisitStatus.BOARDING:
                boarders += 1
                board = minutes_between(visit.admit_decision_at, now) or 0.0
                longest_board = max(longest_board, board / 60.0)
            if (dept.assessments[visit.visit_id].current_esi.level == 1
                    and visit.vitals[-1].on_supplemental_o2):
                vented += 1
        if visit.roomed_at is not None and (last_roomed is None or visit.roomed_at > last_roomed):
            last_roomed = visit.roomed_at
            last_placement = max(0.0, (minutes_between(visit.arrival_at, visit.roomed_at) or 0.0) / 60.0)
    total = waiting + in_bed
    spaces = max(1, len(dept.beds))
    score = (-20.0 + 85.8 * (total / spaces) + 600.0 * (boarders / settings.hospital_inpatient_beds)
             + 13.4 * vented + 0.93 * longest_board + 5.64 * last_placement)
    score = round(min(200.0, max(0.0, score)), 1)
    level = NEDOCS_BANDS[-1][1]
    for ceiling, name in NEDOCS_BANDS:
        if score <= ceiling:
            level = name
            break
    return Crowding(nedocs_score=score, nedocs_level=level, total_ed_patients=total, treatment_spaces=spaces,
                    occupancy_pct=round(100.0 * in_bed / spaces, 1), boarders=boarders,
                    longest_boarding_hours=round(longest_board, 2),
                    last_bed_placement_wait_hours=round(last_placement, 2), ventilated_proxy=vented,
                    hospital_inpatient_beds=settings.hospital_inpatient_beds)


def plan_placement(dept: Department, level: int, clinical: Clinical, capacity: dict[Zone, ZoneCapacity],
                   shift: ShiftName) -> tuple[PlacementPlan, Bed | None]:
    """Walk the zone preference order, honouring staffing ratios and isolation capability."""
    verdicts: list[ZoneVerdict] = []
    rationale: list[str] = []
    chosen: Bed | None = None
    chosen_zone: Zone | None = None
    iso = clinical.isolation
    weight = 2 if level == 1 else 1
    for zone in zone_preferences(level, clinical):
        cap = capacity[zone]
        free = [b for b in dept.beds.values() if b.zone == zone and b.status == BedStatus.AVAILABLE]
        capable = [b for b in free if iso == Isolation.NONE or iso.value in b.isolation_capable]
        reason = "ELIGIBLE"
        eligible = True
        if zone == Zone.HALLWAY and not hallway_eligible(level, clinical):
            eligible, reason = False, "HALLWAY_NOT_PERMITTED_FOR_THIS_PATIENT"
        elif cap.nurses_on_shift == 0:
            eligible, reason = False, f"ZONE_UNSTAFFED_ON_{shift}_SHIFT"
        elif level != 1 and cap.current_load + weight > cap.staffed_capacity:
            eligible, reason = False, "NURSE_RATIO_FULL"
        elif not free:
            eligible, reason = False, "NO_BED_AVAILABLE"
        elif not capable:
            eligible, reason = False, f"NO_{iso.value}_CAPABLE_BED_AVAILABLE"
        verdicts.append(ZoneVerdict(zone=zone, eligible=eligible, reason=reason, nurses_on_shift=cap.nurses_on_shift,
                                    staffed_capacity=cap.staffed_capacity, current_load=cap.current_load,
                                    available_beds=len(free), isolation_capable_available=len(capable)))
        if eligible and chosen is None:
            # Keep the scarcest isolation rooms (AIIR) for the patients who actually need them.
            chosen = min(capable, key=lambda b: (len(b.isolation_capable), b.bed_id))
            chosen_zone = zone
            rationale.append(f"PLACED_IN_{zone.value}_RATIO_{cap.current_load + weight}_OF_{cap.staffed_capacity}")
    if chosen is not None and chosen_zone is not None:
        if level == 1 and chosen_zone != Zone.RESUS:
            rationale.append("RESUS_FULL_NURSED_AT_1_TO_2_IN_" + chosen_zone.value)
        if iso != Isolation.NONE:
            rationale.append(f"ISOLATION_{iso.value}_SUPPORTED_BY_{chosen.bed_id}")
        plan = PlacementPlan(recommendation=ZONE_PLACEMENT[chosen_zone], zone=chosen_zone, bed_id=chosen.bed_id,
                             bed_label=chosen.label, isolation_required=iso, isolation_supported=True,
                             zones_considered=verdicts, rationale=rationale,
                             providers_on_shift=dept.providers.get(shift, 0))
        return plan, chosen
    if level == 1:
        rationale.append("NO_TREATMENT_SPACE_FOR_AN_ESI_1_PATIENT_INITIATE_SURGE_PROTOCOL")
        kind = PlacementKind.SURGE_IMMEDIATE
    else:
        rationale.append(f"NO_ELIGIBLE_SPACE_WAIT_WITH_REASSESSMENT_EVERY_{REASSESSMENT_MINUTES[level]}_MIN")
        kind = PlacementKind.WAITING_ROOM
    plan = PlacementPlan(recommendation=kind, zone=None, bed_id=None, bed_label=None, isolation_required=iso,
                         isolation_supported=iso == Isolation.NONE, zones_considered=verdicts, rationale=rationale,
                         providers_on_shift=dept.providers.get(shift, 0))
    return plan, None


def build_view(dept: Department, visit: Visit, now: datetime, capacity: dict[Zone, ZoneCapacity]) -> VisitView:
    assessment = dept.assessments[visit.visit_id]
    clinical = clinical_of(visit)
    level = assessment.triage_esi.level
    bed = dept.beds.get(visit.bed_id) if visit.bed_id else None
    reference = visit.departed_at or now
    waiting = visit.status == VisitStatus.WAITING
    wait_minutes: int | None = None
    risk: float | None = None
    if waiting:
        forecast = forecast_wait(dept, level, clinical, visit.arrival_at, now, capacity, False, visit.visit_id)
        wait_minutes = forecast.predicted_wait_minutes
        risk = forecast.lwbs_risk
    last_vitals = visit.vitals[-1].taken_at
    since_vitals = max(0.0, (reference - last_vitals).total_seconds() / 60.0)
    interval = REASSESSMENT_MINUTES[level]
    door_to_provider = minutes_between(visit.arrival_at, visit.provider_seen_at)
    probability, _ = admission_probability(dept.flow, level, visit.age_years, visit.arrival_mode)
    cohort = "BEHAVIORAL" if visit.chief_complaint_category == "PSYCHIATRIC" else "MEDICAL"
    board_stats = dept.flow.boarding_minutes.get(cohort) or dept.flow.boarding_minutes.get("ALL")
    elapsed = minutes_between(visit.arrival_at, reference) or 0.0
    breached = (door_to_provider is not None and door_to_provider > PROVIDER_TARGET_MINUTES[level]) or \
               (door_to_provider is None and visit.status in (VisitStatus.WAITING,)
                and elapsed > PROVIDER_TARGET_MINUTES[level])
    return VisitView(
        visit_id=visit.visit_id, patient_token=visit.patient_token, status=visit.status, arrival_at=visit.arrival_at,
        arrival_mode=visit.arrival_mode, age_years=visit.age_years, age_months=visit.age_months,
        age_band=age_band_of(visit.age_years, visit.age_months), sex=visit.sex, pregnant=visit.pregnant,
        chief_complaint_category=visit.chief_complaint_category, chief_complaint=visit.chief_complaint,
        isolation=visit.isolation, triage_at=visit.triage_at, triage_flags=list(visit.triage_flags),
        pain_score=visit.pain_score, triage_esi=level,
        triage_decision_point=assessment.triage_esi.decision_point,
        triage_rationale=assessment.triage_esi.rationale, current_esi=assessment.current_esi.level,
        resource_count=assessment.triage_esi.resource_count,
        danger_zone_exceeded=assessment.current_esi.danger_zone.exceeded,
        zone=bed.zone if bed else None, bed_id=visit.bed_id, roomed_at=visit.roomed_at,
        provider_seen_at=visit.provider_seen_at, admit_decision_at=visit.admit_decision_at,
        departed_at=visit.departed_at, departure_disposition=visit.departure_disposition,
        door_to_triage_minutes=_round(minutes_between(visit.arrival_at, visit.triage_at)),
        wait_for_bed_minutes=_round(minutes_between(visit.arrival_at, visit.roomed_at)),
        door_to_provider_minutes=_round(door_to_provider),
        ed_los_minutes=_round(minutes_between(visit.arrival_at, visit.departed_at)),
        boarding=visit.status == VisitStatus.BOARDING,
        boarding_minutes=_round(minutes_between(visit.admit_decision_at, reference)),
        predicted_boarding_minutes=_round(board_stats["median"] if board_stats else None),
        admission_probability=probability, predicted_wait_minutes=wait_minutes, lwbs_risk=risk,
        target_provider_minutes=PROVIDER_TARGET_MINUTES[level], provider_target_breached=bool(breached),
        reassessment_interval_minutes=interval, minutes_since_last_vitals=round(since_vitals, 1),
        reassessment_overdue=visit.status in (VisitStatus.WAITING, VisitStatus.IN_BED, VisitStatus.BOARDING)
        and since_vitals > max(interval, 15),
        early_warning_scale=assessment.current_warning.scale, early_warning_score=assessment.current_warning.score,
        early_warning_band=assessment.current_warning.band,
        early_warning_delta=assessment.current_warning.score - assessment.triage_warning.score,
        escalation_alert=assessment.escalation, escalation_reasons=assessment.escalation_reasons,
        sepsis_verdict=assessment.sepsis.verdict, qsofa_score=assessment.sepsis.qsofa_score,
        sirs_count=assessment.sepsis.sirs_count, pathways=assessment.pathways)


def _round(value: float | None) -> float | None:
    return None if value is None else round(value, 1)


# =========================================================================== #
# GET /api/v1/ed/census                                                       #
# =========================================================================== #
@app.get("/api/v1/ed/census", response_model=CensusPage, tags=["ed"])
def ed_census(
    _: Annotated[str, Depends(require_api_key)],
    status: Annotated[list[VisitStatus] | None, Query(description="Defaults to the active statuses.")] = None,
    include_departed: Annotated[bool, Query(description="Include DISCHARGED and LWBS encounters.")] = False,
    zone: Annotated[list[Zone] | None, Query()] = None,
    triage_esi: Annotated[list[Annotated[int, Field(ge=1, le=5)]] | None,
                          Query(description="ESI levels to include.")] = None,
    age_band: Annotated[list[AgeBand] | None, Query()] = None,
    isolation: Annotated[list[Isolation] | None, Query()] = None,
    chief_complaint_category: Annotated[list[str] | None, Query(max_length=40)] = None,
    arrival_mode: Annotated[list[ArrivalMode] | None, Query()] = None,
    pathway: Annotated[list[Pathway] | None, Query()] = None,
    boarding_only: Annotated[bool, Query()] = False,
    escalation_only: Annotated[bool, Query()] = False,
    reassessment_overdue: Annotated[bool | None, Query()] = None,
    min_wait_minutes: Annotated[float | None, Query(ge=0, le=10080)] = None,
    min_lwbs_risk: Annotated[float | None, Query(ge=0, le=1)] = None,
    sort_by: Annotated[Literal["acuity", "wait", "lwbs_risk", "arrival", "boarding", "early_warning"],
                       Query()] = "acuity",
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=200)] = 50,
) -> CensusPage:
    dept = state.department
    now = dept.as_of
    wanted = set(status) if status else (set(VisitStatus) if include_departed
                                        else {VisitStatus[s] for s in ACTIVE_STATUSES})
    zones = set(zone) if zone else None
    levels = set(triage_esi) if triage_esi else None
    bands = set(age_band) if age_band else None
    isolations = set(isolation) if isolation else None
    cats = {c.upper() for c in chief_complaint_category} if chief_complaint_category else None
    modes = set(arrival_mode) if arrival_mode else None
    pathways = set(pathway) if pathway else None
    with dept.lock:
        shift = dept.shift_at(now)
        capacity = dept.zone_capacity(shift)
        rows: list[VisitView] = []
        for visit in dept.visits.values():
            if visit.status not in wanted:
                continue
            view = build_view(dept, visit, now, capacity)
            if zones and view.zone not in zones:
                continue
            if levels and view.triage_esi not in levels:
                continue
            if bands and view.age_band not in bands:
                continue
            if isolations and view.isolation not in isolations:
                continue
            if cats and view.chief_complaint_category not in cats:
                continue
            if modes and view.arrival_mode not in modes:
                continue
            if pathways and not pathways & set(view.pathways):
                continue
            if boarding_only and not view.boarding:
                continue
            if escalation_only and not view.escalation_alert:
                continue
            if reassessment_overdue is not None and view.reassessment_overdue != reassessment_overdue:
                continue
            if min_wait_minutes is not None:
                waited = view.wait_for_bed_minutes
                if waited is None:
                    waited = minutes_between(view.arrival_at, view.departed_at or now) or 0.0
                if waited < min_wait_minutes:
                    continue
            if min_lwbs_risk is not None and (view.lwbs_risk or 0.0) < min_lwbs_risk:
                continue
            rows.append(view)
        summary = census_summary(dept, rows, now, shift, capacity)
    keys = {
        "acuity": lambda v: (v.triage_esi, v.arrival_at),
        "wait": lambda v: (-(v.wait_for_bed_minutes
                             if v.wait_for_bed_minutes is not None
                             else (minutes_between(v.arrival_at, now) or 0.0)), v.triage_esi),
        "lwbs_risk": lambda v: (-(v.lwbs_risk or 0.0), v.triage_esi),
        "arrival": lambda v: (v.arrival_at, v.visit_id),
        "boarding": lambda v: (-(v.boarding_minutes or 0.0), v.triage_esi),
        "early_warning": lambda v: (-v.early_warning_score, -v.early_warning_delta),
    }
    rows.sort(key=keys[sort_by])
    window, meta = paginate(rows, page, page_size)
    return CensusPage(as_of=now, facility=dept.facility, shift=shift, data=window, pagination=meta, summary=summary)


def census_summary(dept: Department, rows: list[VisitView], now: datetime, shift: ShiftName,
                   capacity: dict[Zone, ZoneCapacity]) -> dict[str, Any]:
    all_visits = list(dept.visits.values())
    active = [v for v in all_visits if v.status in (VisitStatus.WAITING, VisitStatus.IN_BED, VisitStatus.BOARDING)]
    waiting = [v for v in active if v.status == VisitStatus.WAITING]
    by_zone: dict[str, int] = {z.value: 0 for z in Zone}
    for visit in active:
        if visit.bed_id and visit.bed_id in dept.beds:
            by_zone[dept.beds[visit.bed_id].zone.value] += 1
    bed_status: dict[str, int] = {s.value: 0 for s in BedStatus}
    for bed in dept.beds.values():
        bed_status[bed.status.value] += 1
    hours: dict[int, int] = {h: 0 for h in range(24)}
    lwbs_by_hour: dict[int, int] = {h: 0 for h in range(24)}
    for visit in all_visits:
        hour = dept.local_hour(visit.arrival_at)
        hours[hour] += 1
        if visit.status == VisitStatus.LWBS:
            lwbs_by_hour[hour] += 1
    days = max(1.0, dept.window_hours / 24.0)
    lwbs_rows = [r for r in rows if r.lwbs_risk is not None]
    risk_bands = {"HIGH": sum(1 for r in lwbs_rows if r.lwbs_risk and r.lwbs_risk >= 0.10),
                  "MODERATE": sum(1 for r in lwbs_rows if r.lwbs_risk and 0.03 <= r.lwbs_risk < 0.10),
                  "LOW": sum(1 for r in lwbs_rows if r.lwbs_risk is not None and r.lwbs_risk < 0.03)}
    boarders = [v for v in active if v.status == VisitStatus.BOARDING]
    board_minutes = [minutes_between(v.admit_decision_at, now) or 0.0 for v in boarders]
    seen = [minutes_between(v.arrival_at, v.provider_seen_at) for v in all_visits if v.provider_seen_at]
    los_discharged = [minutes_between(v.arrival_at, v.departed_at) for v in all_visits
                      if v.departed_at and v.departure_disposition in ("HOME", "LEFT_AMA")]
    los_admitted = [minutes_between(v.arrival_at, v.departed_at) for v in all_visits
                    if v.departed_at and v.departure_disposition in ("ADMITTED", "TRANSFERRED")]
    peak_hour = max(hours, key=lambda h: hours[h])
    return {
        "rows_returned": len(rows),
        "census": {"total_active": len(active), "waiting": len(waiting),
                   "in_bed": sum(1 for v in active if v.status == VisitStatus.IN_BED), "boarding": len(boarders),
                   "departed_in_window": sum(1 for v in all_visits if v.status == VisitStatus.DISCHARGED),
                   "lwbs_in_window": sum(1 for v in all_visits if v.status == VisitStatus.LWBS)},
        "census_by_zone": by_zone,
        "census_by_triage_esi": {str(level): sum(1 for v in active
                                                 if dept.assessments[v.visit_id].triage_esi.level == level)
                                 for level in (1, 2, 3, 4, 5)},
        "triage_esi_distribution_window": {str(level): sum(1 for v in all_visits
                                                           if dept.assessments[v.visit_id].triage_esi.level == level)
                                           for level in (1, 2, 3, 4, 5)},
        "occupancy": {"treatment_spaces": len(dept.beds), "bed_status": bed_status,
                      "occupancy_pct": round(100.0 * bed_status["OCCUPIED"] / max(1, len(dept.beds)), 1),
                      "available_pct": round(100.0 * bed_status["AVAILABLE"] / max(1, len(dept.beds)), 1)},
        "bed_availability": {z.value: {"available": capacity[z].available_beds,
                                       "staffed_capacity": capacity[z].staffed_capacity,
                                       "current_load": capacity[z].current_load,
                                       "nurses_on_shift": capacity[z].nurses_on_shift,
                                       "open_to_admissions": capacity[z].open_to_admissions,
                                       "available_isolation": capacity[z].available_isolation}
                             for z in Zone},
        "left_without_being_seen": {
            "observed_in_window": sum(1 for v in all_visits if v.status == VisitStatus.LWBS),
            "observed_rate_pct": round(100.0 * sum(1 for v in all_visits if v.status == VisitStatus.LWBS)
                                       / max(1, len(all_visits)), 2),
            "waiting_now": len(waiting), "risk_bands_in_result": risk_bands,
            "expected_departures_next_hour": round(sum(r.lwbs_risk or 0.0 for r in lwbs_rows), 2),
            "hazard_per_1000_waiting_minutes_by_esi": {str(k): round(1000.0 * v, 3)
                                                       for k, v in sorted(dept.flow.lwbs_hazard_by_esi.items())}},
        "arrival_hour_analytics": {
            "timezone": dept.facility.timezone, "window_hours": dept.window_hours,
            "arrivals_by_local_hour": {str(h): hours[h] for h in range(24)},
            "lwbs_by_local_hour": {str(h): lwbs_by_hour[h] for h in range(24)},
            "mean_arrivals_per_hour": round(len(all_visits) / max(1, dept.window_hours), 2),
            "peak_local_hour": peak_hour, "peak_hour_arrivals_per_day": round(hours[peak_hour] / days, 2),
            "current_local_hour": dept.local_hour(now), "current_shift": shift,
            "providers_on_shift": dept.providers.get(shift, 0)},
        "flow_metrics": {
            "median_door_to_provider_minutes": _round(percentile([s for s in seen if s is not None], 0.5)),
            "p90_door_to_provider_minutes": _round(percentile([s for s in seen if s is not None], 0.9)),
            "median_los_discharged_minutes": _round(percentile([s for s in los_discharged if s is not None], 0.5)),
            "median_los_admitted_minutes": _round(percentile([s for s in los_admitted if s is not None], 0.5)),
            "median_boarding_minutes_now": _round(percentile(board_minutes, 0.5)),
            "longest_boarding_minutes_now": _round(max(board_minutes) if board_minutes else None),
            "boarding_over_4_hours": sum(1 for m in board_minutes if m > 240)},
        "escalation": {"alerts_in_result": sum(1 for r in rows if r.escalation_alert),
                       "alerts_active_department": sum(1 for v in active
                                                       if dept.assessments[v.visit_id].escalation),
                       "sepsis_alerts_active": sum(1 for v in active if dept.assessments[v.visit_id].sepsis.verdict
                                                   in ("SEPSIS_ALERT", "SEPTIC_SHOCK"))},
        "crowding": crowding_index(dept, now).model_dump(),
    }


# =========================================================================== #
# POST /api/v1/ed/triage                                                      #
# =========================================================================== #
def _payload_fingerprint(req: TriageRequest) -> str:
    body = req.model_dump(mode="json", exclude={"request_id"})
    return hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()


@app.post("/api/v1/ed/triage", response_model=TriageResponse, tags=["ed"])
def ed_triage(req: TriageRequest, actor: Annotated[str, Depends(require_api_key)]) -> TriageResponse:
    key = str(req.request_id)
    fingerprint = _payload_fingerprint(req)
    cached = state.idempotency.get(key)
    if cached is not None:
        if cached["fingerprint"] != fingerprint:
            raise api_error(409, "IDEMPOTENCY_KEY_REUSED",
                            "This request_id was already used with a different payload.",
                            {"request_id": key})
        response: TriageResponse = cached["response"]
        return response.model_copy(update={"idempotent_replay": True})

    dept = state.department
    with dept.lock:
        existing: Visit | None = None
        if req.visit_id is not None:
            existing = dept.visits.get(req.visit_id)
            if existing is None:
                raise api_error(404, "VISIT_NOT_FOUND", "Unknown visit_id.", {"visit_id": req.visit_id})
            if req.mode == "COMMIT" and existing.status != VisitStatus.WAITING:
                raise api_error(409, "VISIT_NOT_WAITING",
                                "Only a WAITING encounter can be placed; this one has already moved on.",
                                {"visit_id": req.visit_id, "status": existing.status.value,
                                 "bed_id": existing.bed_id})
        arrival = req.arrival_at or (existing.arrival_at if existing else dept.as_of)
        if arrival > utcnow() + timedelta(minutes=15):
            raise api_error(422, "ARRIVAL_IN_FUTURE", "arrival_at cannot be in the future.",
                            {"arrival_at": arrival.isoformat()})
        now = max(dept.as_of, arrival)
        shift = dept.shift_at(now)
        capacity = dept.zone_capacity(shift)

        clinical = Clinical(age_years=req.age_years, age_months=req.age_months, pregnant=req.pregnant,
                            chief_complaint_category=req.chief_complaint_category,
                            triage_flags=list(req.triage_flags), pain_score=req.pain_score,
                            expected_resources=req.expected_resources, isolation=req.isolation,
                            arrival_mode=req.arrival_mode)
        sets = [VitalSet(taken_at=v.taken_at or now, hr=v.hr, rr=v.rr, spo2=v.spo2, sbp=v.sbp, temp_c=v.temp_c,
                         avpu=v.avpu, new_confusion=v.new_confusion, on_supplemental_o2=v.on_supplemental_o2)
                for v in req.vitals]
        sets.sort(key=lambda v: v.taken_at)
        first, latest = sets[0], sets[-1]
        esi = assess_esi(clinical, latest)
        warn_first = early_warning(clinical, first)
        warn_last = early_warning(clinical, latest)
        warnings: list[str] = []
        advisories: list[str] = []

        if req.override_esi is not None:
            if req.override_esi > esi.level:
                raise api_error(422, "ESI_DOWNGRADE_NOT_ALLOWED",
                                "A nurse override may only raise acuity (a lower ESI number).",
                                {"computed_level": esi.level, "override_esi": req.override_esi})
            if req.override_esi < esi.level:
                esi = esi.model_copy(update={
                    "level": req.override_esi, "overridden": True, "computed_level": esi.level,
                    "rationale": esi.rationale + [f"NURSE_OVERRIDE_TO_{req.override_esi}"]})
                warnings.append("ESI level set by nurse override; the computed level is in computed_level.")

        lkw = minutes_between(req.last_known_well_at, arrival) if req.last_known_well_at else None
        sepsis = sepsis_screen(clinical, latest)
        pathways = screen_pathways(clinical, latest, esi, sepsis, lkw, req.prehospital_ecg_stemi, req.nihss_total)

        # Soft signals that do not change the ESI level but belong in front of the nurse.
        if clinical.age_years >= 65 and clinical.chief_complaint_category in ("ABDOMINAL_PAIN", "GENERAL_WEAKNESS") \
                and esi.level >= 3:
            advisories.append("ATYPICAL_PRESENTATION_REVIEW: older adult with abdominal pain or weakness; "
                              "occult vascular, ischaemic and surgical disease are under-triaged in this group.")
        if clinical.pregnant and clinical.chief_complaint_category in ("ABDOMINAL_PAIN", "OB_GYN", "TRAUMA_MAJOR"):
            advisories.append("PREGNANCY: obstetric review and a pregnancy test before imaging.")
        if warn_last.band in ("MEDIUM", "HIGH"):
            advisories.append(f"{warn_last.scale}_{warn_last.band}: monitor at least every "
                              f"{warn_last.monitoring_interval_minutes} minutes.")
        if len(sets) > 1 and warn_last.score - warn_first.score >= settings.news2_escalation_delta:
            advisories.append(f"EARLY_WARNING_RISE_{warn_last.score - warn_first.score}: re-triage and tell the "
                              "treating physician.")
        if req.last_known_well_at is None and "STROKE_SYMPTOMS" in req.triage_flags:
            warnings.append("last_known_well_at was not supplied; the reperfusion window cannot be assessed.")
        if req.nihss_total is None and "STROKE_SYMPTOMS" in req.triage_flags:
            warnings.append("No NIHSS supplied; stroke severity and large-vessel-occlusion screening are not scored.")

        plan, bed = plan_placement(dept, esi.level, clinical, capacity, shift)
        wait = forecast_wait(dept, esi.level, clinical, arrival, now, capacity, bed is not None,
                             existing.visit_id if existing else None)
        boarding = forecast_boarding(dept, esi.level, clinical, clinical.is_behavioral, wait.predicted_wait_minutes)
        if plan.recommendation == PlacementKind.SURGE_IMMEDIATE:
            warnings.append("No treatment space is open for an ESI 1 patient: start the surge or diversion protocol.")
        if plan.recommendation == PlacementKind.WAITING_ROOM and esi.level <= 2:
            warnings.append("ESI 2 patient held in the waiting room; this breaches the 10-minute provider target.")
        if req.isolation != Isolation.NONE and bed is None:
            warnings.append(f"{req.isolation.value} precautions required and no capable room is free; "
                            "mask the patient and keep them separated while waiting.")

        committed = False
        visit_id = existing.visit_id if existing else dept.new_visit_id()
        if req.mode == "COMMIT":
            token = req.patient_token or (existing.patient_token if existing else
                                          "PT-" + hashlib.sha256(key.encode()).hexdigest()[:10].upper())
            if bed is not None:
                live = dept.beds[bed.bed_id]
                if live.status != BedStatus.AVAILABLE or live.occupant_visit_id is not None:
                    raise api_error(409, "BED_ALREADY_OCCUPIED", "The selected bed was taken during this request.",
                                    {"bed_id": bed.bed_id, "status": live.status.value})
            record = Visit(
                visit_id=visit_id, patient_token=token, arrival_at=arrival, arrival_mode=req.arrival_mode,
                age_years=req.age_years, age_months=req.age_months, sex=req.sex, pregnant=req.pregnant,
                chief_complaint_category=req.chief_complaint_category, chief_complaint=req.chief_complaint,
                triage_at=(existing.triage_at if existing else None) or now,
                triage_flags=list(req.triage_flags), pain_score=req.pain_score,
                expected_resources=req.expected_resources, isolation=req.isolation, vitals=sets,
                status=VisitStatus.IN_BED if bed is not None else VisitStatus.WAITING,
                bed_id=bed.bed_id if bed is not None else None, roomed_at=now if bed is not None else None)
            dept.visits[visit_id] = record
            dept.assessments[visit_id] = assess_visit(record)
            if req.override_esi is not None and req.override_esi < dept.assessments[visit_id].triage_esi.level:
                base = dept.assessments[visit_id]
                dept.assessments[visit_id] = base.model_copy(update={
                    "triage_esi": base.triage_esi.model_copy(update={
                        "level": req.override_esi, "overridden": True,
                        "computed_level": base.triage_esi.level})})
            if bed is not None:
                dept.beds[bed.bed_id] = dept.beds[bed.bed_id].model_copy(
                    update={"status": BedStatus.OCCUPIED, "occupant_visit_id": visit_id})
            committed = True
        crowding = crowding_index(dept, now)

    response = TriageResponse(
        request_id=req.request_id, idempotent_replay=False, mode=req.mode, committed=committed, as_of=now,
        shift=shift, visit_id=visit_id, esi=esi, early_warning=warn_last,
        early_warning_delta=warn_last.score - warn_first.score, sepsis_screen=sepsis, pathways=pathways,
        placement=plan, wait=wait, boarding=boarding, crowding=crowding, advisories=advisories, warnings=warnings)
    state.idempotency.put(key, {"fingerprint": fingerprint, "response": response})
    logger.info("triage %s visit=%s esi=%d dp=%s pathways=%s placement=%s bed=%s wait=%dmin mode=%s actor=%s",
                req.request_id, visit_id, esi.level, esi.decision_point,
                ",".join(p.pathway.value for p in pathways) or "-", plan.recommendation.value, plan.bed_id,
                wait.predicted_wait_minutes, req.mode, actor)
    return response


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000)
