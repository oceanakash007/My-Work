"""
app.py -- Visual Pill Recognition & Medication Adherence Verification Gateway
=============================================================================

FastAPI + Pydantic v2 gateway between edge devices and caregivers. The edge
devices are smart pillboxes with a camera, or a phone app; they run pill
detection on-device and send only structured recognition metadata (shape,
colours, dimensions, imprint OCR), never images. The caregivers are people who
must be alerted when a dose is wrong or missed.

Clinical-safety disclaimer
--------------------------
This is reference software operating on synthetic data. It is not a cleared
medical device and must not be used for clinical decision-making without the
regulatory process that applies (FDA SaMD / EU MDR), clinical validation, and
a hazard analysis (ISO 14971).

Endpoints
---------
GET  /api/v1/schedules/due        Dose instances due for verification in a time window.
POST /api/v1/verify/adherence     Verify an edge recognition payload and log adherence;
                                  raise caregiver alerts on mismatch or missed dose.
GET  /health                      Liveness and readiness.

Background
----------
A sweeper runs every ``MEDADH_SWEEP_INTERVAL_SECONDS``. It turns dose
instances whose window expired without a check-in into ``MISSED_DOSE`` alerts
and routes them by the escalation policy. The same sweep also runs inline,
for the affected patient, on every verification call.
"""

import asyncio
import hashlib
import hmac
import json
import logging
import math
import threading
import time
import uuid
from collections import defaultdict
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from enum import Enum
from pathlib import Path
from typing import Annotated, Any, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from starlette.exceptions import HTTPException as StarletteHTTPException

BASE_DIR = Path(__file__).resolve().parent


# =========================================================================== #
# Configuration                                                               #
# =========================================================================== #
class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MEDADH_", env_file=".env", extra="ignore")

    app_name: str = "Medication Adherence Verification Gateway"
    app_version: str = "1.0.0"
    log_level: str = "INFO"
    schedules_path: Path = BASE_DIR / "patient_medication_schedules.json"
    auto_generate_dataset: bool = True

    require_api_key: bool = True
    api_keys: list[str] = Field(default_factory=lambda: ["dev-medadh-key-change-me"])
    rate_limit_per_minute: int = Field(default=600, ge=1)
    cors_origins: list[str] = Field(default_factory=list)

    min_detection_confidence: float = Field(default=0.60, ge=0, le=1)
    match_score_threshold: float = Field(default=0.80, ge=0, le=1)
    color_delta_e_tolerance: float = Field(default=18.0, gt=0, le=100)
    size_tolerance_ratio: float = Field(default=0.10, ge=0, le=0.5)
    size_tolerance_floor_mm: float = Field(default=0.8, ge=0, le=5)
    max_low_confidence_retries: int = Field(default=3, ge=1, le=10)
    future_capture_tolerance_seconds: int = Field(default=120, ge=0)

    sweep_interval_seconds: int = Field(default=60, ge=5)
    missed_lookback_minutes: int = Field(default=120, ge=1, le=7 * 24 * 60)
    max_due_window_hours: int = Field(default=168, ge=1)
    ack_deadline_minutes_p1: int = 10
    ack_deadline_minutes_p2: int = 30
    ack_deadline_minutes_p3: int = 120
    idempotency_cache_size: int = Field(default=20_000, ge=100)


settings = Settings()
logging.basicConfig(level=getattr(logging, settings.log_level.upper(), logging.INFO),
                    format="%(asctime)s %(levelname)s [%(name)s] %(message)s")
logger = logging.getLogger("medadh")


def phi_hash(value: str) -> str:
    """Pseudonymise identifiers before they reach logs (HIPAA minimum necessary)."""
    return hashlib.sha256(f"medadh-log|{value}".encode()).hexdigest()[:12]


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


# =========================================================================== #
# Cron engine (5-field, Vixie semantics)                                      #
# =========================================================================== #
class CronExpression:
    """minute hour day-of-month month day-of-week.

    Supports ``*``, ``n``, ``a-b``, ``*/s``, ``a-b/s`` and comma lists. Day of
    week accepts 0-7 (0 and 7 both mean Sunday). As in Vixie cron, when both
    day-of-month and day-of-week are restricted, a date matches if *either*
    field matches.
    """

    BOUNDS = ((0, 59), (0, 23), (1, 31), (1, 12), (0, 7))

    def __init__(self, expr: str) -> None:
        parts = expr.split()
        if len(parts) != 5:
            raise ValueError(f"cron '{expr}' must have 5 fields")
        self.expr = expr
        self.minutes = self._parse(parts[0], *self.BOUNDS[0])
        self.hours = self._parse(parts[1], *self.BOUNDS[1])
        self.dom = self._parse(parts[2], *self.BOUNDS[2])
        self.months = self._parse(parts[3], *self.BOUNDS[3])
        dow = self._parse(parts[4], *self.BOUNDS[4])
        self.dow = {0 if d == 7 else d for d in dow}
        self.dom_restricted = parts[2] != "*"
        self.dow_restricted = parts[4] != "*"
        self.sorted_times = sorted((h, m) for h in self.hours for m in self.minutes)

    @staticmethod
    def _parse(field_expr: str, lo: int, hi: int) -> set[int]:
        values: set[int] = set()
        for chunk in field_expr.split(","):
            if not chunk:
                raise ValueError(f"empty cron list element in '{field_expr}'")
            step = 1
            if "/" in chunk:
                base, step_s = chunk.split("/", 1)
                if not step_s.isdigit() or int(step_s) <= 0:
                    raise ValueError(f"invalid cron step '{chunk}'")
                step = int(step_s)
            else:
                base = chunk
            if base == "*":
                start, end = lo, hi
            elif "-" in base:
                a, b = base.split("-", 1)
                if not (a.isdigit() and b.isdigit()):
                    raise ValueError(f"invalid cron range '{chunk}'")
                start, end = int(a), int(b)
            else:
                if not base.isdigit():
                    raise ValueError(f"invalid cron value '{chunk}'")
                start = end = int(base)
                if "/" in chunk:
                    end = hi
            if start < lo or end > hi or start > end:
                raise ValueError(f"cron value '{chunk}' outside {lo}-{hi}")
            values.update(range(start, end + 1, step))
        return values

    def day_matches(self, d: date) -> bool:
        if d.month not in self.months:
            return False
        dom_ok = d.day in self.dom
        dow_ok = ((d.weekday() + 1) % 7) in self.dow  # Python Mon=0 -> cron Sun=0
        if self.dom_restricted and self.dow_restricted:
            return dom_ok or dow_ok
        if self.dom_restricted:
            return dom_ok
        if self.dow_restricted:
            return dow_ok
        return True

    def occurrences(self, start_utc: datetime, end_utc: datetime, tz: ZoneInfo) -> list[datetime]:
        """All fire times in [start_utc, end_utc], evaluated in local wall time, returned in UTC."""
        if end_utc < start_utc:
            return []
        local_start = start_utc.astimezone(tz)
        local_end = end_utc.astimezone(tz)
        out: list[datetime] = []
        day = local_start.date() - timedelta(days=1)
        last = local_end.date() + timedelta(days=1)
        while day <= last:
            if self.day_matches(day):
                for h, m in self.sorted_times:
                    local_dt = datetime(day.year, day.month, day.day, h, m, tzinfo=tz)
                    utc_dt = local_dt.astimezone(timezone.utc)
                    # Spring-forward gap: wall time does not exist; ZoneInfo maps it forward.
                    if start_utc <= utc_dt <= end_utc:
                        out.append(utc_dt)
            day += timedelta(days=1)
        return sorted(set(out))


# =========================================================================== #
# Dataset models                                                              #
# =========================================================================== #
class PillShape(str, Enum):
    ROUND = "ROUND"
    OVAL = "OVAL"
    OBLONG = "OBLONG"
    CAPSULE_SHAPED = "CAPSULE_SHAPED"
    CAPSULE = "CAPSULE"
    DIAMOND = "DIAMOND"
    TRIANGLE = "TRIANGLE"
    PENTAGON = "PENTAGON"
    HEXAGON = "HEXAGON"


HEX_PATTERN = r"^#[0-9A-Fa-f]{6}$"


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class PatientProfile(_Model):
    age_band: str
    timezone: str
    consent_telemetry: bool
    consent_caregiver_sharing: bool

    @field_validator("timezone")
    @classmethod
    def _tz(cls, v: str) -> str:
        try:
            ZoneInfo(v)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError(f"unknown timezone {v}") from exc
        return v


class Medication(_Model):
    generic_name: str
    brand_name: str
    therapeutic_class: str
    ndc_synthetic: str = Field(pattern=r"^\d{5}-\d{4}-\d{2}$")
    strength: float = Field(gt=0)
    strength_unit: Literal["mg", "mcg", "IU", "g", "mL"]
    dosage_form: Literal["TABLET", "CAPSULE"]
    high_alert: bool
    time_critical: bool
    administration_instructions: str


class PillColor(_Model):
    name: str
    hex: str = Field(pattern=HEX_PATTERN)
    region: Literal["WHOLE", "CAP", "BODY"]


class PillAppearance(_Model):
    shape: PillShape
    colors: list[PillColor] = Field(min_length=1, max_length=3)
    length_mm: float = Field(gt=0, le=40)
    width_mm: float = Field(gt=0, le=40)
    thickness_mm: float = Field(gt=0, le=20)
    imprint: str
    scored: bool
    coating: str
    appearance_is_synthetic: bool


class Dosage(_Model):
    quantity_per_dose: float = Field(gt=0, le=20)
    dose_amount: float = Field(gt=0)
    dose_unit: str
    max_doses_per_day: int = Field(ge=1, le=24)


class Frequency(_Model):
    cron: str
    code: str
    description: str
    timezone: str

    @field_validator("cron")
    @classmethod
    def _cron(cls, v: str) -> str:
        CronExpression(v)
        return v


class VerificationWindow(_Model):
    grace_before_minutes: int = Field(ge=0, le=720)
    grace_after_minutes: int = Field(ge=1, le=1440)


class Pillbox(_Model):
    device_id: str = Field(pattern=r"^PBX-\d{6}$")
    compartment_index: int = Field(ge=1, le=64)
    compartment_capacity: int = Field(ge=1)
    pills_remaining: float = Field(ge=0)
    refill_threshold: int = Field(ge=0)


class Caregiver(_Model):
    caregiver_id: str
    priority_order: int = Field(ge=1, le=9)
    relationship: str
    channel: Literal["SMS", "PUSH", "VOICE_CALL", "EMAIL"]
    routing_token: str = Field(pattern=r"^rt_[a-z_]+_[0-9a-f]{24}$")
    fallback_channel: Literal["SMS", "PUSH", "VOICE_CALL", "EMAIL"]
    fallback_routing_token: str
    timezone: str


class EscalationPolicy(_Model):
    level_1_notify: Literal["PRIMARY"]
    level_2_after_minutes: int = Field(ge=1)
    level_2_notify: Literal["SECONDARY"]
    level_3_after_minutes: int = Field(ge=1)
    level_3_notify: Literal["CARE_TEAM"]

    @model_validator(mode="after")
    def _order(self) -> "EscalationPolicy":
        if self.level_3_after_minutes <= self.level_2_after_minutes:
            raise ValueError("level 3 must escalate after level 2")
        return self


class CaregiverRouting(_Model):
    primary: Caregiver
    secondary: Caregiver
    care_team_routing_token: str
    escalation_policy: EscalationPolicy


class MedicationSchedule(_Model):
    schedule_id: str = Field(pattern=r"^SCH-\d{5}$")
    patient_id: str = Field(pattern=r"^PT-[0-9A-F]{10}$")
    patient_profile: PatientProfile
    medication: Medication
    pill_appearance: PillAppearance
    dosage: Dosage
    frequency: Frequency
    verification_window: VerificationWindow
    pillbox: Pillbox
    caregiver_routing: CaregiverRouting
    prescriber_id: str
    start_date: date
    end_date: date | None
    active: bool
    created_at: datetime

    @model_validator(mode="after")
    def _consistency(self) -> "MedicationSchedule":
        q = self.dosage.quantity_per_dose
        if q != int(q) and not (self.pill_appearance.scored and self.medication.dosage_form == "TABLET"):
            raise ValueError(f"{self.schedule_id}: fractional dose requires a scored tablet")
        if self.end_date is not None and self.end_date < self.start_date:
            raise ValueError(f"{self.schedule_id}: end_date before start_date")
        return self

    def is_active_on(self, d: date) -> bool:
        return self.active and self.start_date <= d and (self.end_date is None or d <= self.end_date)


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


class DoseStatus(str, Enum):
    UPCOMING = "UPCOMING"
    DUE_NOW = "DUE_NOW"
    OVERDUE_IN_GRACE = "OVERDUE_IN_GRACE"
    MISSED = "MISSED"
    TAKEN = "TAKEN"
    TAKEN_LATE = "TAKEN_LATE"


class AlertType(str, Enum):
    WRONG_MEDICATION = "WRONG_MEDICATION"
    WRONG_DOSE_COUNT = "WRONG_DOSE_COUNT"
    WRONG_COMPARTMENT = "WRONG_COMPARTMENT"
    MISSED_DOSE = "MISSED_DOSE"
    DUPLICATE_DOSE_ATTEMPT = "DUPLICATE_DOSE_ATTEMPT"
    OFF_SCHEDULE_DOSE_ATTEMPT = "OFF_SCHEDULE_DOSE_ATTEMPT"
    REPEATED_LOW_CONFIDENCE = "REPEATED_LOW_CONFIDENCE"
    LATE_DOSE_TAKEN = "LATE_DOSE_TAKEN"
    REFILL_REQUIRED = "REFILL_REQUIRED"


class Priority(str, Enum):
    P1_CRITICAL = "P1_CRITICAL"
    P2_HIGH = "P2_HIGH"
    P3_ROUTINE = "P3_ROUTINE"


class EscalationStep(BaseModel):
    level: int
    notify_role: Literal["PRIMARY", "SECONDARY", "CARE_TEAM"]
    caregiver_id: str | None
    channel: str
    routing_token: str
    fallback_channel: str | None
    fallback_routing_token: str | None
    notify_at: datetime


class CaregiverAlert(BaseModel):
    alert_id: str
    dedup_key: str
    alert_type: AlertType
    priority: Priority
    patient_id: str
    schedule_id: str
    dose_instance_id: str | None
    created_at: datetime
    ack_deadline: datetime
    escalation: list[EscalationStep]
    message_template_id: str
    message_params: dict[str, str]
    phi_minimized: bool = True


class ExpectedAppearance(BaseModel):
    shape: PillShape
    colors_hex: list[str]
    length_mm: float
    width_mm: float
    imprint: str
    scored: bool


class DoseInstance(BaseModel):
    dose_instance_id: str
    schedule_id: str
    patient_id: str
    generic_name: str
    brand_name: str
    strength: float
    strength_unit: str
    dosage_form: str
    quantity_per_dose: float
    administration_instructions: str
    expected_appearance: ExpectedAppearance
    scheduled_for_utc: datetime
    scheduled_for_local: str
    window_opens_at: datetime
    window_closes_at: datetime
    minutes_from_now: float
    status: DoseStatus
    high_alert: bool
    time_critical: bool
    pillbox_device_id: str
    compartment_index: int
    refill_warning: bool
    open_alert_ids: list[str]


class DuePage(BaseModel):
    window_start: datetime
    window_end: datetime
    evaluated_at: datetime
    data: list[DoseInstance]
    summary: dict[str, int]
    page: int
    page_size: int
    total_items: int
    total_pages: int


class PillDetection(_Model):
    shape: PillShape
    colors_hex: list[str] = Field(min_length=1, max_length=3)
    length_mm: float = Field(gt=0, le=40)
    width_mm: float = Field(gt=0, le=40)
    thickness_mm: float | None = Field(default=None, gt=0, le=20)
    imprint_text: str | None = Field(default=None, max_length=24)
    confidence: float = Field(ge=0, le=1)

    @field_validator("colors_hex")
    @classmethod
    def _hex(cls, v: list[str]) -> list[str]:
        out = []
        for h in v:
            h = h.strip()
            if not h.startswith("#"):
                h = "#" + h
            if len(h) != 7 or any(c not in "0123456789abcdefABCDEF" for c in h[1:]):
                raise ValueError(f"invalid hex colour '{h}'")
            out.append(h.upper())
        return out


class EdgeModel(_Model):
    name: str = Field(min_length=1, max_length=64)
    version: str = Field(min_length=1, max_length=32)


class AdherenceVerificationRequest(_Model):
    verification_id: uuid.UUID
    schedule_id: str = Field(pattern=r"^SCH-\d{5}$")
    patient_id: str = Field(pattern=r"^PT-[0-9A-F]{10}$")
    pillbox_device_id: str = Field(pattern=r"^PBX-\d{6}$")
    compartment_index: int = Field(ge=1, le=64)
    scheduled_for: datetime | None = None
    captured_at: datetime
    model: EdgeModel
    image_sha256: str = Field(pattern=r"^[0-9a-f]{64}$",
                              description="Hash of the frame retained on-device; the image never leaves the edge.")
    detections: list[PillDetection] = Field(default_factory=list, max_length=20)
    ingestion_confirmed: bool = False

    @field_validator("captured_at", "scheduled_for")
    @classmethod
    def _aware(cls, v: datetime | None) -> datetime | None:
        if v is None:
            return None
        if v.tzinfo is None:
            raise ValueError("timestamps must include a timezone offset")
        return v.astimezone(timezone.utc)


class VerificationOutcome(str, Enum):
    VERIFIED_TAKEN = "VERIFIED_TAKEN"
    VERIFIED_TAKEN_LATE = "VERIFIED_TAKEN_LATE"
    WRONG_MEDICATION = "WRONG_MEDICATION"
    WRONG_DOSE_COUNT = "WRONG_DOSE_COUNT"
    WRONG_COMPARTMENT = "WRONG_COMPARTMENT"
    DUPLICATE_DOSE_ATTEMPT = "DUPLICATE_DOSE_ATTEMPT"
    EARLY_ATTEMPT = "EARLY_ATTEMPT"
    NO_DOSE_DUE = "NO_DOSE_DUE"
    NO_PILLS_DETECTED = "NO_PILLS_DETECTED"
    LOW_CONFIDENCE_RETAKE = "LOW_CONFIDENCE_RETAKE"


class DetectionAssessment(BaseModel):
    index: int
    classification: Literal["MATCH", "FOREIGN", "UNCERTAIN"]
    score: float
    shape_score: float
    color_delta_e: float
    color_ok: bool
    size_ok: bool
    imprint_ok: bool | None
    confidence: float


class MatchSummary(BaseModel):
    expected_count: int
    detected_count: int
    matched_count: int
    foreign_count: int
    uncertain_count: int
    detections: list[DetectionAssessment]


class TimingAssessment(BaseModel):
    scheduled_for: datetime | None
    captured_at: datetime
    offset_minutes: float | None
    window_state: Literal["EARLY", "ON_TIME", "LATE_WITHIN_GRACE", "OUTSIDE_WINDOW", "NOT_APPLICABLE"]
    window_opens_at: datetime | None
    window_closes_at: datetime | None


class InventoryStatus(BaseModel):
    pills_remaining: float
    refill_threshold: int
    refill_needed: bool
    estimated_days_left: float | None


class AdherenceVerificationResponse(BaseModel):
    verification_id: uuid.UUID
    idempotent_replay: bool
    schedule_id: str
    dose_instance_id: str | None
    outcome: VerificationOutcome
    adherence_status: Literal["TAKEN", "TAKEN_LATE", "NOT_TAKEN", "PENDING_RETRY", "REJECTED"]
    instruction_to_patient: str
    timing: TimingAssessment
    match: MatchSummary
    alerts_raised: list[CaregiverAlert]
    missed_dose_alerts: list[CaregiverAlert]
    inventory: InventoryStatus
    audit_hash: str


# =========================================================================== #
# Colour science & matching                                                   #
# =========================================================================== #
def hex_to_lab(hex_code: str) -> tuple[float, float, float]:
    """sRGB (D65) -> CIE L*a*b*."""
    h = hex_code.lstrip("#")
    rgb = [int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]

    def linear(c: float) -> float:
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = (linear(c) for c in rgb)
    x = (r * 0.4124564 + g * 0.3575761 + b * 0.1804375) / 0.95047
    y = (r * 0.2126729 + g * 0.7151522 + b * 0.0721750) / 1.00000
    z = (r * 0.0193339 + g * 0.1191920 + b * 0.9503041) / 1.08883

    def f(t: float) -> float:
        return t ** (1 / 3) if t > 216 / 24389 else (24389 / 27 * t + 16) / 116

    fx, fy, fz = f(x), f(y), f(z)
    return 116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)


def delta_e76(h1: str, h2: str) -> float:
    l1, a1, b1 = hex_to_lab(h1)
    l2, a2, b2 = hex_to_lab(h2)
    return math.sqrt((l1 - l2) ** 2 + (a1 - a2) ** 2 + (b1 - b2) ** 2)


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


SHAPE_COMPAT: dict[frozenset[str], float] = {
    frozenset({"OBLONG", "CAPSULE_SHAPED"}): 0.8,
    frozenset({"OVAL", "OBLONG"}): 0.6,
    frozenset({"OVAL", "CAPSULE_SHAPED"}): 0.6,
    frozenset({"CAPSULE", "CAPSULE_SHAPED"}): 0.5,
    frozenset({"PENTAGON", "HEXAGON"}): 0.5,
    frozenset({"ROUND", "HEXAGON"}): 0.4,
}


class AppearanceMatcher:
    def shape_score(self, expected: PillShape, detected: PillShape) -> float:
        if expected == detected:
            return 1.0
        return SHAPE_COMPAT.get(frozenset({expected.value, detected.value}), 0.0)

    def size_ok(self, expected: float, observed: float) -> bool:
        tol = max(settings.size_tolerance_floor_mm, expected * settings.size_tolerance_ratio)
        return abs(expected - observed) <= tol

    def assess(self, idx: int, det: PillDetection, exp: PillAppearance) -> DetectionAssessment:
        shape_s = self.shape_score(exp.shape, det.shape)
        worst = 0.0
        for c in exp.colors:
            worst = max(worst, min(delta_e76(c.hex, d) for d in det.colors_hex))
        color_ok = worst <= settings.color_delta_e_tolerance
        color_s = max(0.0, 1.0 - worst / (settings.color_delta_e_tolerance * 2))
        size_ok = self.size_ok(exp.length_mm, det.length_mm) and self.size_ok(exp.width_mm, det.width_mm)
        if det.thickness_mm is not None:
            size_ok = size_ok and abs(exp.thickness_mm - det.thickness_mm) <= max(0.6, exp.thickness_mm * 0.15)
        imprint_ok: bool | None = None
        imprint_distance = None
        if det.imprint_text:
            norm_d = "".join(ch for ch in det.imprint_text.upper() if ch.isalnum())
            norm_e = "".join(ch for ch in exp.imprint.upper() if ch.isalnum())
            imprint_distance = levenshtein(norm_d, norm_e)
            imprint_ok = imprint_distance <= 1
        weights = {"shape": 0.30, "color": 0.35, "size": 0.25, "imprint": 0.10}
        parts = {"shape": shape_s, "color": color_s, "size": 1.0 if size_ok else 0.0}
        if imprint_ok is not None:
            parts["imprint"] = 1.0 if imprint_ok else 0.0
        total_w = sum(weights[k] for k in parts)
        score = sum(weights[k] * v for k, v in parts.items()) / total_w

        if det.confidence < settings.min_detection_confidence:
            classification = "UNCERTAIN"
        elif imprint_distance is not None and imprint_distance >= 3 and det.confidence >= 0.85:
            classification = "FOREIGN"  # a confidently read, different imprint is a different drug
        elif score >= settings.match_score_threshold and color_ok and shape_s >= 0.5:
            classification = "MATCH"
        else:
            classification = "FOREIGN"
        return DetectionAssessment(index=idx, classification=classification, score=round(score, 4),
                                   shape_score=shape_s, color_delta_e=round(worst, 2), color_ok=color_ok,
                                   size_ok=size_ok, imprint_ok=imprint_ok, confidence=det.confidence)


# =========================================================================== #
# Stores                                                                      #
# =========================================================================== #
class ScheduleRepository:
    def __init__(self, schedules: list[MedicationSchedule], metadata: dict[str, Any]) -> None:
        self.metadata = metadata
        self.by_id: dict[str, MedicationSchedule] = {}
        self.by_patient: dict[str, list[MedicationSchedule]] = defaultdict(list)
        self.by_device_slot: dict[tuple[str, int], MedicationSchedule] = {}
        self.cron: dict[str, CronExpression] = {}
        self.tz: dict[str, ZoneInfo] = {}
        self.inventory: dict[str, float] = {}
        self._lock = threading.RLock()
        for s in schedules:
            if s.schedule_id in self.by_id:
                raise ValueError(f"duplicate schedule {s.schedule_id}")
            slot = (s.pillbox.device_id, s.pillbox.compartment_index)
            if slot in self.by_device_slot:
                raise ValueError(f"compartment collision {slot}")
            self.by_id[s.schedule_id] = s
            self.by_patient[s.patient_id].append(s)
            self.by_device_slot[slot] = s
            self.cron[s.schedule_id] = CronExpression(s.frequency.cron)
            self.tz[s.schedule_id] = ZoneInfo(s.frequency.timezone)
            self.inventory[s.schedule_id] = s.pillbox.pills_remaining

    @classmethod
    def from_file(cls, path: Path) -> "ScheduleRepository":
        raw = json.loads(path.read_text(encoding="utf-8"))
        if "schedules" not in raw:
            raise ValueError(f"{path} missing 'schedules'")
        items, errors = [], []
        for i, rec in enumerate(raw["schedules"]):
            try:
                items.append(MedicationSchedule.model_validate(rec))
            except ValidationError as exc:
                errors.append(f"record {i}: {exc.errors()[0]['loc']} {exc.errors()[0]['msg']}")
        if errors:
            raise ValueError(f"{len(errors)} invalid schedules; first: {errors[:3]}")
        return cls(items, raw.get("metadata", {}))

    def occurrences(self, s: MedicationSchedule, start: datetime, end: datetime) -> list[datetime]:
        occ = self.cron[s.schedule_id].occurrences(start, end, self.tz[s.schedule_id])
        tz = self.tz[s.schedule_id]
        return [o for o in occ if s.is_active_on(o.astimezone(tz).date())]

    def decrement(self, schedule_id: str, qty: float) -> float:
        with self._lock:
            self.inventory[schedule_id] = max(0.0, self.inventory[schedule_id] - qty)
            return self.inventory[schedule_id]


def dose_instance_id(schedule_id: str, scheduled_utc: datetime) -> str:
    stamp = scheduled_utc.astimezone(timezone.utc).strftime("%Y%m%dT%H%MZ")
    return f"DI-{hashlib.sha256(f'{schedule_id}|{stamp}'.encode()).hexdigest()[:16]}"


@dataclass
class AdherenceRecord:
    dose_instance_id: str
    schedule_id: str
    scheduled_for: datetime
    status: Literal["TAKEN", "TAKEN_LATE", "MISSED"]
    recorded_at: datetime
    verification_id: str | None


@dataclass
class AuditEntry:
    seq: int
    at: datetime
    actor: str
    action: str
    subject: str
    detail: dict[str, Any]
    prev_hash: str
    hash: str


class AuditLog:
    """Append-only, hash-chained audit trail (HIPAA §164.312(b) audit controls)."""

    def __init__(self) -> None:
        self._entries: list[AuditEntry] = []
        self._lock = threading.Lock()

    def append(self, actor: str, action: str, subject: str, detail: dict[str, Any]) -> str:
        with self._lock:
            prev = self._entries[-1].hash if self._entries else "0" * 64
            seq = len(self._entries) + 1
            at = utcnow()
            body = json.dumps({"seq": seq, "at": at.isoformat(), "actor": actor, "action": action,
                               "subject": subject, "detail": detail, "prev": prev}, sort_keys=True, default=str)
            digest = hashlib.sha256(body.encode()).hexdigest()
            self._entries.append(AuditEntry(seq, at, actor, action, subject, detail, prev, digest))
            return digest

    def verify_chain(self) -> bool:
        with self._lock:
            prev = "0" * 64
            for e in self._entries:
                body = json.dumps({"seq": e.seq, "at": e.at.isoformat(), "actor": e.actor, "action": e.action,
                                   "subject": e.subject, "detail": e.detail, "prev": prev},
                                  sort_keys=True, default=str)
                if e.prev_hash != prev or hashlib.sha256(body.encode()).hexdigest() != e.hash:
                    return False
                prev = e.hash
            return True

    def __len__(self) -> int:
        return len(self._entries)


@dataclass
class LedgerState:
    records: dict[str, AdherenceRecord] = field(default_factory=dict)
    alerts: dict[str, CaregiverAlert] = field(default_factory=dict)  # dedup_key -> alert
    alerts_by_dose: dict[str, list[str]] = field(default_factory=lambda: defaultdict(list))
    low_conf_retries: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    idempotency: dict[str, AdherenceVerificationResponse] = field(default_factory=dict)
    idempotency_order: list[str] = field(default_factory=list)


# =========================================================================== #
# Alert engine                                                                #
# =========================================================================== #
class AlertEngine:
    def __init__(self, ledger: LedgerState, lock: threading.RLock) -> None:
        self.ledger = ledger
        self.lock = lock

    @staticmethod
    def ack_deadline(priority: Priority, now: datetime) -> datetime:
        minutes = {Priority.P1_CRITICAL: settings.ack_deadline_minutes_p1,
                   Priority.P2_HIGH: settings.ack_deadline_minutes_p2,
                   Priority.P3_ROUTINE: settings.ack_deadline_minutes_p3}[priority]
        return now + timedelta(minutes=minutes)

    @staticmethod
    def escalation_plan(s: MedicationSchedule, priority: Priority, now: datetime) -> list[EscalationStep]:
        r = s.caregiver_routing
        pol = r.escalation_policy
        compress = 0.5 if priority == Priority.P1_CRITICAL else 1.0
        steps = [
            EscalationStep(level=1, notify_role="PRIMARY", caregiver_id=r.primary.caregiver_id,
                           channel=r.primary.channel, routing_token=r.primary.routing_token,
                           fallback_channel=r.primary.fallback_channel,
                           fallback_routing_token=r.primary.fallback_routing_token, notify_at=now),
            EscalationStep(level=2, notify_role="SECONDARY", caregiver_id=r.secondary.caregiver_id,
                           channel=r.secondary.channel, routing_token=r.secondary.routing_token,
                           fallback_channel=r.secondary.fallback_channel,
                           fallback_routing_token=r.secondary.fallback_routing_token,
                           notify_at=now + timedelta(minutes=math.ceil(pol.level_2_after_minutes * compress))),
            EscalationStep(level=3, notify_role="CARE_TEAM", caregiver_id=None, channel="CARE_TEAM_QUEUE",
                           routing_token=r.care_team_routing_token, fallback_channel=None,
                           fallback_routing_token=None,
                           notify_at=now + timedelta(minutes=math.ceil(pol.level_3_after_minutes * compress))),
        ]
        if priority == Priority.P1_CRITICAL:
            # Critical alerts fan out to primary AND secondary immediately.
            steps[1] = steps[1].model_copy(update={"notify_at": now})
        return steps

    def raise_alert(self, s: MedicationSchedule, alert_type: AlertType, priority: Priority,
                    dose_id: str | None, now: datetime, params: dict[str, str]) -> tuple[CaregiverAlert, bool]:
        dedup = f"{alert_type.value}|{s.schedule_id}|{dose_id or now.strftime('%Y%m%d%H%M')}"
        with self.lock:
            existing = self.ledger.alerts.get(dedup)
            if existing is not None:
                return existing, False
            local = now.astimezone(ZoneInfo(s.frequency.timezone))
            base_params = {
                "medication": f"{s.medication.generic_name} {s.medication.strength:g} {s.medication.strength_unit}",
                "brand": s.medication.brand_name,
                "event_local_time": local.strftime("%Y-%m-%d %H:%M %Z"),
                "high_alert_medication": str(s.medication.high_alert).lower(),
                "time_critical_medication": str(s.medication.time_critical).lower(),
            }
            base_params.update(params)
            alert = CaregiverAlert(
                alert_id=f"ALR-{uuid.uuid4().hex[:12].upper()}",
                dedup_key=hashlib.sha256(dedup.encode()).hexdigest()[:20],
                alert_type=alert_type,
                priority=priority,
                patient_id=s.patient_id,
                schedule_id=s.schedule_id,
                dose_instance_id=dose_id,
                created_at=now,
                ack_deadline=self.ack_deadline(priority, now),
                escalation=self.escalation_plan(s, priority, now),
                message_template_id=f"tmpl_{alert_type.value.lower()}_v1",
                message_params=base_params,
            )
            self.ledger.alerts[dedup] = alert
            if dose_id:
                self.ledger.alerts_by_dose[dose_id].append(alert.alert_id)
            logger.warning("ALERT %s %s patient=%s schedule=%s", alert.priority.value, alert_type.value,
                           phi_hash(s.patient_id), s.schedule_id)
            return alert, True


# =========================================================================== #
# Adherence service                                                           #
# =========================================================================== #
def is_sparse_schedule(s: MedicationSchedule) -> bool:
    """Weekly / day-of-month schedules need a wider search span to find the nearest dose."""
    fields = s.frequency.cron.split()
    return fields[4] != "*" or fields[2] != "*"


class AdherenceService:
    def __init__(self, repo: ScheduleRepository) -> None:
        self.repo = repo
        self.lock = threading.RLock()
        self.ledger = LedgerState()
        self.alerts = AlertEngine(self.ledger, self.lock)
        self.audit = AuditLog()
        self.matcher = AppearanceMatcher()
        self.started_at = utcnow()

    # ---- window helpers ----------------------------------------------------
    @staticmethod
    def window(s: MedicationSchedule, scheduled: datetime) -> tuple[datetime, datetime]:
        w = s.verification_window
        return scheduled - timedelta(minutes=w.grace_before_minutes), scheduled + timedelta(minutes=w.grace_after_minutes)

    def status_for(self, s: MedicationSchedule, scheduled: datetime, now: datetime) -> DoseStatus:
        rec = self.ledger.records.get(dose_instance_id(s.schedule_id, scheduled))
        if rec is not None and rec.status in ("TAKEN", "TAKEN_LATE"):
            return DoseStatus(rec.status)
        opens, closes = self.window(s, scheduled)
        if now < opens:
            return DoseStatus.UPCOMING
        if now <= scheduled:
            return DoseStatus.DUE_NOW
        if now <= closes:
            return DoseStatus.OVERDUE_IN_GRACE
        return DoseStatus.MISSED

    # ---- missed-dose sweep -------------------------------------------------
    def sweep(self, now: datetime, patient_id: str | None = None) -> list[CaregiverAlert]:
        """Flag every dose whose window closed without a check-in."""
        floor = max(now - timedelta(minutes=settings.missed_lookback_minutes),
                    self.started_at - timedelta(minutes=settings.missed_lookback_minutes))
        schedules = self.repo.by_patient.get(patient_id, []) if patient_id else list(self.repo.by_id.values())
        new_alerts: list[CaregiverAlert] = []
        for s in schedules:
            max_grace = timedelta(minutes=s.verification_window.grace_after_minutes)
            for occ in self.repo.occurrences(s, floor - max_grace, now):
                _, closes = self.window(s, occ)
                if closes > now or closes < floor:
                    continue
                did = dose_instance_id(s.schedule_id, occ)
                with self.lock:
                    if did in self.ledger.records:
                        continue
                    self.ledger.records[did] = AdherenceRecord(did, s.schedule_id, occ, "MISSED", now, None)
                priority = Priority.P1_CRITICAL if (s.medication.high_alert or s.medication.time_critical) \
                    else Priority.P2_HIGH
                local = occ.astimezone(self.repo.tz[s.schedule_id])
                alert, created = self.alerts.raise_alert(
                    s, AlertType.MISSED_DOSE, priority, did, now,
                    {"scheduled_local_time": local.strftime("%H:%M"),
                     "window_closed_utc": closes.isoformat(),
                     "instructions": s.medication.administration_instructions})
                if created:
                    self.audit.append("system:sweeper", "DOSE_MISSED", phi_hash(s.patient_id),
                                      {"dose_instance_id": did, "alert_id": alert.alert_id})
                    new_alerts.append(alert)
        return new_alerts

    # ---- due query ---------------------------------------------------------
    def due(self, start: datetime, end: datetime, now: datetime, patient_id: str | None,
            device_id: str | None) -> list[DoseInstance]:
        if patient_id:
            schedules = self.repo.by_patient.get(patient_id, [])
        else:
            schedules = list(self.repo.by_id.values())
        out: list[DoseInstance] = []
        for s in schedules:
            if device_id and s.pillbox.device_id != device_id:
                continue
            for occ in self.repo.occurrences(s, start, end):
                did = dose_instance_id(s.schedule_id, occ)
                opens, closes = self.window(s, occ)
                local = occ.astimezone(self.repo.tz[s.schedule_id])
                inv = self.repo.inventory[s.schedule_id]
                with self.lock:
                    st = self.status_for(s, occ, now)
                    alert_ids = list(self.ledger.alerts_by_dose.get(did, []))
                out.append(DoseInstance(
                    dose_instance_id=did, schedule_id=s.schedule_id, patient_id=s.patient_id,
                    generic_name=s.medication.generic_name, brand_name=s.medication.brand_name,
                    strength=s.medication.strength, strength_unit=s.medication.strength_unit,
                    dosage_form=s.medication.dosage_form, quantity_per_dose=s.dosage.quantity_per_dose,
                    administration_instructions=s.medication.administration_instructions,
                    expected_appearance=ExpectedAppearance(
                        shape=s.pill_appearance.shape, colors_hex=[c.hex for c in s.pill_appearance.colors],
                        length_mm=s.pill_appearance.length_mm, width_mm=s.pill_appearance.width_mm,
                        imprint=s.pill_appearance.imprint, scored=s.pill_appearance.scored),
                    scheduled_for_utc=occ, scheduled_for_local=local.isoformat(),
                    window_opens_at=opens, window_closes_at=closes,
                    minutes_from_now=round((occ - now).total_seconds() / 60, 1),
                    status=st, high_alert=s.medication.high_alert, time_critical=s.medication.time_critical,
                    pillbox_device_id=s.pillbox.device_id, compartment_index=s.pillbox.compartment_index,
                    refill_warning=inv <= s.pillbox.refill_threshold, open_alert_ids=alert_ids,
                ))
        out.sort(key=lambda d: (d.scheduled_for_utc, d.schedule_id))
        return out

    # ---- verification ------------------------------------------------------
    def resolve_occurrence(self, s: MedicationSchedule, req: AdherenceVerificationRequest) -> datetime | None:
        if req.scheduled_for is not None:
            candidates = self.repo.occurrences(s, req.scheduled_for - timedelta(minutes=1),
                                               req.scheduled_for + timedelta(minutes=1))
            if not candidates:
                raise HTTPException(422, detail={"code": "UNKNOWN_DOSE_TIME",
                                                 "message": "scheduled_for does not match this schedule's cron."})
            return candidates[0]
        span = timedelta(days=8) if is_sparse_schedule(s) else timedelta(hours=36)
        occ = self.repo.occurrences(s, req.captured_at - span, req.captured_at + span)
        if not occ:
            return None
        nearest = min(occ, key=lambda o: abs((o - req.captured_at).total_seconds()))
        opens, closes = self.window(s, nearest)
        # A capture far outside any window is an off-schedule attempt.
        slack = timedelta(hours=2)
        if req.captured_at < opens - slack or req.captured_at > closes + slack:
            return None
        return nearest

    def inventory_status(self, s: MedicationSchedule) -> InventoryStatus:
        remaining = self.repo.inventory[s.schedule_id]
        daily = s.dosage.quantity_per_dose * len(self.repo.cron[s.schedule_id].sorted_times)
        if s.frequency.cron.split()[4] != "*":
            daily = daily * len(self.repo.cron[s.schedule_id].dow) / 7
        return InventoryStatus(pills_remaining=remaining, refill_threshold=s.pillbox.refill_threshold,
                               refill_needed=remaining <= s.pillbox.refill_threshold,
                               estimated_days_left=round(remaining / daily, 1) if daily > 0 else None)

    def verify(self, req: AdherenceVerificationRequest, actor: str) -> AdherenceVerificationResponse:
        now = utcnow()
        key = str(req.verification_id)
        with self.lock:
            cached = self.ledger.idempotency.get(key)
        if cached is not None:
            return cached.model_copy(update={"idempotent_replay": True})

        s = self.repo.by_id.get(req.schedule_id)
        if s is None:
            raise HTTPException(404, detail={"code": "SCHEDULE_NOT_FOUND", "message": "Unknown schedule_id."})
        if s.patient_id != req.patient_id:
            raise HTTPException(403, detail={"code": "PATIENT_SCHEDULE_MISMATCH",
                                             "message": "Schedule does not belong to this patient."})
        if s.pillbox.device_id != req.pillbox_device_id:
            raise HTTPException(403, detail={"code": "DEVICE_NOT_ASSIGNED",
                                             "message": "Pillbox device is not assigned to this schedule."})
        if not s.is_active_on(req.captured_at.astimezone(self.repo.tz[s.schedule_id]).date()):
            raise HTTPException(409, detail={"code": "SCHEDULE_INACTIVE",
                                             "message": "Schedule is not active on the capture date."})
        if req.captured_at > now + timedelta(seconds=settings.future_capture_tolerance_seconds):
            raise HTTPException(422, detail={"code": "CAPTURE_IN_FUTURE",
                                             "message": "captured_at is in the future; check device clock."})

        # The whole decision ladder runs under the service lock so two concurrent
        # verifications of the same dose cannot both be recorded as TAKEN.
        with self.lock:
            cached = self.ledger.idempotency.get(key)
            if cached is not None:
                return cached.model_copy(update={"idempotent_replay": True})
            missed_alerts = self.sweep(now, s.patient_id)

            expected_count = math.ceil(s.dosage.quantity_per_dose)
            assessments = [self.matcher.assess(i, d, s.pill_appearance) for i, d in enumerate(req.detections)]
            matched = sum(a.classification == "MATCH" for a in assessments)
            foreign = sum(a.classification == "FOREIGN" for a in assessments)
            uncertain = sum(a.classification == "UNCERTAIN" for a in assessments)
            match = MatchSummary(expected_count=expected_count, detected_count=len(assessments), matched_count=matched,
                                 foreign_count=foreign, uncertain_count=uncertain, detections=assessments)

            occ = self.resolve_occurrence(s, req)
            did = dose_instance_id(s.schedule_id, occ) if occ else None
            opens = closes = None
            window_state = "NOT_APPLICABLE"
            offset = None
            if occ is not None:
                opens, closes = self.window(s, occ)
                offset = round((req.captured_at - occ).total_seconds() / 60, 1)
                if req.captured_at < opens:
                    window_state = "EARLY"
                elif req.captured_at <= occ + timedelta(minutes=min(15, s.verification_window.grace_after_minutes)):
                    window_state = "ON_TIME"
                elif req.captured_at <= closes:
                    window_state = "LATE_WITHIN_GRACE"
                else:
                    window_state = "OUTSIDE_WINDOW"
            timing = TimingAssessment(scheduled_for=occ, captured_at=req.captured_at, offset_minutes=offset,
                                      window_state=window_state, window_opens_at=opens, window_closes_at=closes)

            alerts: list[CaregiverAlert] = []
            crit = s.medication.high_alert or s.medication.time_critical
            params = {"detected_count": str(len(assessments)), "expected_count": str(expected_count),
                      "matched_count": str(matched)}

            def alert(t: AlertType, p: Priority, extra: dict[str, str] | None = None) -> None:
                a, created = self.alerts.raise_alert(s, t, p, did, now, {**params, **(extra or {})})
                if created:
                    alerts.append(a)

            outcome: VerificationOutcome
            status: str
            instruction: str

            # Decision ladder -- order matters: patient-safety failures first.
            if req.compartment_index != s.pillbox.compartment_index:
                opened = self.repo.by_device_slot.get((req.pillbox_device_id, req.compartment_index))
                outcome, status = VerificationOutcome.WRONG_COMPARTMENT, "REJECTED"
                instruction = (f"Wrong compartment opened. Close it and open compartment "
                               f"{s.pillbox.compartment_index}.")
                danger = opened is not None and (opened.medication.high_alert or (matched == 0 and len(assessments) > 0))
                alert(AlertType.WRONG_COMPARTMENT, Priority.P1_CRITICAL if danger or crit else Priority.P2_HIGH,
                      {"opened_compartment": str(req.compartment_index),
                       "expected_compartment": str(s.pillbox.compartment_index)})
            elif occ is None:
                outcome, status = VerificationOutcome.NO_DOSE_DUE, "REJECTED"
                instruction = "No dose of this medication is due now. Please put the pills back."
                if len(assessments) > 0 and (s.medication.high_alert or s.frequency.cron.split()[4] != "*"):
                    alert(AlertType.OFF_SCHEDULE_DOSE_ATTEMPT, Priority.P1_CRITICAL,
                          {"reason": "dose attempted outside any scheduled window"})
            elif did is not None and self.ledger.records.get(did) is not None \
                    and self.ledger.records[did].status in ("TAKEN", "TAKEN_LATE"):
                outcome, status = VerificationOutcome.DUPLICATE_DOSE_ATTEMPT, "REJECTED"
                instruction = "This dose was already taken. Do not take it again."
                if len(assessments) > 0:
                    alert(AlertType.DUPLICATE_DOSE_ATTEMPT, Priority.P1_CRITICAL if crit else Priority.P2_HIGH,
                          {"previous_verification": self.ledger.records[did].verification_id or "unknown"})
            elif window_state == "EARLY":
                outcome, status = VerificationOutcome.EARLY_ATTEMPT, "REJECTED"
                instruction = f"Too early. This dose can be taken from {opens.astimezone(self.repo.tz[s.schedule_id]).strftime('%H:%M')}."
                if foreign > 0:
                    alert(AlertType.WRONG_MEDICATION, Priority.P1_CRITICAL, {"phase": "early_attempt"})
            elif not assessments:
                outcome, status = VerificationOutcome.NO_PILLS_DETECTED, "PENDING_RETRY"
                instruction = "No pills were seen. Place the pills on the tray under the camera and try again."
            elif foreign > 0:
                outcome, status = VerificationOutcome.WRONG_MEDICATION, "NOT_TAKEN"
                instruction = "STOP. One or more pills do not match your prescription. Do not take them; your caregiver has been notified."
                alert(AlertType.WRONG_MEDICATION, Priority.P1_CRITICAL, {"foreign_count": str(foreign)})
            elif matched < expected_count and uncertain > 0:
                with self.lock:
                    self.ledger.low_conf_retries[did] += 1
                    retries = self.ledger.low_conf_retries[did]
                outcome, status = VerificationOutcome.LOW_CONFIDENCE_RETAKE, "PENDING_RETRY"
                instruction = "The picture was unclear. Improve lighting, spread the pills apart and retake."
                if retries >= settings.max_low_confidence_retries:
                    alert(AlertType.REPEATED_LOW_CONFIDENCE, Priority.P2_HIGH if crit else Priority.P3_ROUTINE,
                          {"retries": str(retries)})
            elif matched != expected_count:
                outcome, status = VerificationOutcome.WRONG_DOSE_COUNT, "NOT_TAKEN"
                over = matched > expected_count
                instruction = (f"Wrong number of pills: expected {expected_count}, found {matched}. "
                               + ("Put the extra pills back." if over else "Take the remaining pills from the compartment."))
                alert(AlertType.WRONG_DOSE_COUNT,
                      Priority.P1_CRITICAL if over or crit else Priority.P2_HIGH,
                      {"direction": "OVERDOSE_RISK" if over else "UNDERDOSE_RISK"})
            else:
                late = window_state == "OUTSIDE_WINDOW"
                outcome = VerificationOutcome.VERIFIED_TAKEN_LATE if late else VerificationOutcome.VERIFIED_TAKEN
                status = "TAKEN_LATE" if late else "TAKEN"
                instruction = "Dose verified. " + s.medication.administration_instructions
                with self.lock:
                    prior = self.ledger.records.get(did)
                    self.ledger.records[did] = AdherenceRecord(did, s.schedule_id, occ, status, now, key)  # type: ignore[arg-type]
                self.repo.decrement(s.schedule_id, s.dosage.quantity_per_dose)
                if late or (prior is not None and prior.status == "MISSED"):
                    alert(AlertType.LATE_DOSE_TAKEN, Priority.P2_HIGH if crit else Priority.P3_ROUTINE,
                          {"minutes_late": f"{offset:.0f}" if offset is not None else "unknown"})
                inv = self.inventory_status(s)
                if inv.refill_needed:
                    a, created = self.alerts.raise_alert(s, AlertType.REFILL_REQUIRED, Priority.P3_ROUTINE, None,
                                                         now.replace(minute=0, second=0, microsecond=0),
                                                         {"pills_remaining": f"{inv.pills_remaining:g}"})
                    if created:
                        alerts.append(a)

            audit_hash = self.audit.append(
                actor, "ADHERENCE_VERIFICATION", phi_hash(s.patient_id),
                {"verification_id": key, "schedule_id": s.schedule_id, "dose_instance_id": did,
                 "outcome": outcome.value, "status": status, "model": f"{req.model.name}@{req.model.version}",
                 "image_sha256": req.image_sha256, "alerts": [a.alert_id for a in alerts]})

            response = AdherenceVerificationResponse(
                verification_id=req.verification_id, idempotent_replay=False, schedule_id=s.schedule_id,
                dose_instance_id=did, outcome=outcome, adherence_status=status,  # type: ignore[arg-type]
                instruction_to_patient=instruction, timing=timing, match=match, alerts_raised=alerts,
                missed_dose_alerts=missed_alerts, inventory=self.inventory_status(s), audit_hash=audit_hash,
            )
            self.ledger.idempotency[key] = response
            self.ledger.idempotency_order.append(key)
            while len(self.ledger.idempotency_order) > settings.idempotency_cache_size:
                self.ledger.idempotency.pop(self.ledger.idempotency_order.pop(0), None)
        logger.info("verification outcome=%s schedule=%s patient=%s", outcome.value, s.schedule_id,
                    phi_hash(s.patient_id))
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
    actor = "key:" + hashlib.sha256(ident.encode()).hexdigest()[:12]
    rate_limiter.hit(actor)
    return actor


# =========================================================================== #
# App wiring                                                                  #
# =========================================================================== #
class AppState:
    repo: ScheduleRepository
    service: AdherenceService
    sweeper_task: asyncio.Task | None = None


state = AppState()


def load_repo(path: Path) -> ScheduleRepository:
    if not path.exists():
        if not settings.auto_generate_dataset:
            raise FileNotFoundError(f"{path} not found; run dataset_generator.py")
        logger.warning("Schedules file missing -- generating %s", path)
        import dataset_generator

        payload = dataset_generator.build_payload(dataset_generator.DEFAULT_COUNT, dataset_generator.DEFAULT_SEED,
                                                  utcnow().date())
        dataset_generator.write_atomic(str(path), payload)
    return ScheduleRepository.from_file(path)


async def sweeper_loop() -> None:
    while True:
        try:
            await asyncio.sleep(settings.sweep_interval_seconds)
            new = await asyncio.to_thread(state.service.sweep, utcnow(), None)
            if new:
                logger.info("sweeper raised %d missed-dose alerts", len(new))
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("missed-dose sweeper iteration failed")


@asynccontextmanager
async def lifespan(_: FastAPI):
    state.repo = load_repo(settings.schedules_path)
    state.service = AdherenceService(state.repo)
    state.sweeper_task = asyncio.create_task(sweeper_loop())
    if settings.require_api_key and "dev-medadh-key-change-me" in settings.api_keys:
        logger.warning("Default development API key active -- set MEDADH_API_KEYS in production.")
    logger.info("Loaded %d schedules for %d patients", len(state.repo.by_id), len(state.repo.by_patient))
    try:
        yield
    finally:
        if state.sweeper_task:
            state.sweeper_task.cancel()
            try:
                await state.sweeper_task
            except asyncio.CancelledError:
                pass


app = FastAPI(title=settings.app_name, version=settings.app_version, lifespan=lifespan,
              responses={401: {"model": ErrorEnvelope}, 422: {"model": ErrorEnvelope}})
if settings.cors_origins:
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
    response.headers["Cache-Control"] = "no-store"          # PHI must never be cached
    response.headers["Pragma"] = "no-cache"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Strict-Transport-Security"] = "max-age=63072000; includeSubDomains"
    logger.info("%s %s -> %s %.2fms rid=%s", request.method, request.url.path, response.status_code, ms, rid)
    return response


def _error(request: Request, code_status: int, code: str, message: str, details: Any = None) -> JSONResponse:
    body = ErrorEnvelope(error=ErrorBody(code=code, message=message, details=details,
                                         request_id=getattr(request.state, "request_id", None)))
    return JSONResponse(status_code=code_status, content=body.model_dump(mode="json"),
                        headers={"Cache-Control": "no-store"})


@app.exception_handler(StarletteHTTPException)
async def http_exc(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    if isinstance(exc.detail, dict):
        return _error(request, exc.status_code, exc.detail.get("code", "HTTP_ERROR"),
                      exc.detail.get("message", ""), exc.detail.get("details"))
    code = {404: "NOT_FOUND", 405: "METHOD_NOT_ALLOWED"}.get(exc.status_code, "HTTP_ERROR")
    return _error(request, exc.status_code, code, str(exc.detail))


@app.exception_handler(RequestValidationError)
async def validation_exc(request: Request, exc: RequestValidationError) -> JSONResponse:
    # Do not echo submitted values (could contain PHI) -- only locations and messages.
    details = [{"loc": list(e.get("loc", [])), "msg": e.get("msg"), "type": e.get("type")} for e in exc.errors()]
    return _error(request, 422, "VALIDATION_ERROR", "Request failed validation.", details)


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled error rid=%s", getattr(request.state, "request_id", None))
    return _error(request, 500, "INTERNAL_ERROR", "An unexpected error occurred.")


@app.get("/health", tags=["ops"])
def health() -> dict[str, Any]:
    svc = state.service
    with svc.lock:
        open_alerts = len(svc.ledger.alerts)
        records = len(svc.ledger.records)
    return {
        "status": "ok",
        "version": settings.app_version,
        "schedules": len(state.repo.by_id),
        "patients": len(state.repo.by_patient),
        "adherence_records": records,
        "alerts_total": open_alerts,
        "audit_entries": len(svc.audit),
        "audit_chain_valid": svc.audit.verify_chain(),
        "sweeper_running": bool(state.sweeper_task and not state.sweeper_task.done()),
    }


@app.get("/api/v1/schedules/due", response_model=DuePage, tags=["schedules"])
def schedules_due(
    _: Annotated[str, Depends(require_api_key)],
    window_start: Annotated[datetime | None, Query(description="ISO-8601 with offset; default now-60min")] = None,
    window_end: Annotated[datetime | None, Query(description="ISO-8601 with offset; default now+120min")] = None,
    patient_id: Annotated[str | None, Query(pattern=r"^PT-[0-9A-F]{10}$")] = None,
    pillbox_device_id: Annotated[str | None, Query(pattern=r"^PBX-\d{6}$")] = None,
    status_filter: Annotated[list[DoseStatus] | None, Query(alias="status")] = None,
    high_alert_only: Annotated[bool, Query()] = False,
    time_critical_only: Annotated[bool, Query()] = False,
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=500)] = 100,
) -> DuePage:
    now = utcnow()
    for label, value in (("window_start", window_start), ("window_end", window_end)):
        if value is not None and value.tzinfo is None:
            raise HTTPException(422, detail={"code": "NAIVE_DATETIME",
                                             "message": f"{label} must include a timezone offset"})
    start = (window_start or now - timedelta(minutes=60)).astimezone(timezone.utc)
    end = (window_end or now + timedelta(minutes=120)).astimezone(timezone.utc)
    if end <= start:
        raise HTTPException(422, detail={"code": "INVALID_WINDOW", "message": "window_end must be after window_start"})
    if end - start > timedelta(hours=settings.max_due_window_hours):
        raise HTTPException(422, detail={"code": "WINDOW_TOO_LARGE",
                                         "message": f"Window may span at most {settings.max_due_window_hours} hours"})
    if patient_id and patient_id not in state.repo.by_patient:
        raise HTTPException(404, detail={"code": "PATIENT_NOT_FOUND", "message": "Unknown patient_id."})

    state.service.sweep(now, patient_id)
    rows = state.service.due(start, end, now, patient_id, pillbox_device_id)
    if status_filter:
        wanted = set(status_filter)
        rows = [r for r in rows if r.status in wanted]
    if high_alert_only:
        rows = [r for r in rows if r.high_alert]
    if time_critical_only:
        rows = [r for r in rows if r.time_critical]
    summary: dict[str, int] = {s.value: 0 for s in DoseStatus}
    for r in rows:
        summary[r.status.value] += 1
    total = len(rows)
    offset = (page - 1) * page_size
    return DuePage(window_start=start, window_end=end, evaluated_at=now, data=rows[offset:offset + page_size],
                   summary=summary, page=page, page_size=page_size, total_items=total,
                   total_pages=math.ceil(total / page_size) if total else 0)


@app.post("/api/v1/verify/adherence", response_model=AdherenceVerificationResponse, tags=["verification"])
def verify_adherence(req: AdherenceVerificationRequest,
                     actor: Annotated[str, Depends(require_api_key)]) -> AdherenceVerificationResponse:
    return state.service.verify(req, actor)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000)
