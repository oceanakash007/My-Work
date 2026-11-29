"""
app.py -- Automated Lease Document Parsing & Notification Management Gateway
============================================================================

FastAPI + Pydantic v2 engine on top of the structured output of the lease
document-parsing pipeline. It computes notice deadlines with business-day
adjustment, escalated rent, auto-renewal and holdover exposure, and risk tiers.
It runs a multi-stage (for example 90/60/30-day) escalation state machine
that produces de-duplicated, prioritised communication actions.

Endpoints
---------
GET  /api/v1/leases/risk-dashboard   Chronological risk timeline with advanced filters.
POST /api/v1/leases/process-alert    Evaluate contracts at a given time and emit actions.
GET  /health                         Liveness and readiness.
"""

import calendar
import hashlib
import hmac
import json
import logging
import math
import threading
import time
import uuid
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
from pydantic import (BaseModel, ConfigDict, EmailStr, Field, ValidationError, field_validator,
                      model_validator)
from pydantic_settings import BaseSettings, SettingsConfigDict
from starlette.exceptions import HTTPException as StarletteHTTPException

BASE_DIR = Path(__file__).resolve().parent
CENT = Decimal("0.01")
ZERO = Decimal("0.00")


# =========================================================================== #
# Configuration                                                               #
# =========================================================================== #
class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="LEASE_", env_file=".env", extra="ignore")

    app_name: str = "Lease Oversight & Notification Engine"
    app_version: str = "1.0.0"
    log_level: str = "INFO"
    inventory_path: Path = BASE_DIR / "corporate_lease_inventory.json"
    auto_generate_dataset: bool = True

    require_api_key: bool = True
    api_keys: list[str] = Field(default_factory=lambda: ["dev-lease-key-change-me"])
    rate_limit_per_minute: int = Field(default=300, ge=1)
    cors_origins: list[str] = Field(default_factory=lambda: ["*"])

    critical_threshold_days: int = Field(default=30, ge=1)
    warning_threshold_days: int = Field(default=60, ge=1)
    cpi_assumption_pct: Decimal = Field(default=Decimal("3.20"), ge=0, le=25)
    holidays: list[date] = Field(default_factory=list, description="Non-business days for notice adjustment")
    executive_escalation_emails: list[EmailStr] = Field(
        default_factory=lambda: ["cfo.office@lease-ops.example", "general.counsel@lease-ops.example"])
    review_confidence_threshold: float = Field(default=0.85, ge=0, le=1)
    max_contracts_per_run: int = Field(default=5000, ge=1)

    @model_validator(mode="after")
    def _thresholds(self) -> "Settings":
        if self.critical_threshold_days >= self.warning_threshold_days:
            raise ValueError("critical_threshold_days must be < warning_threshold_days")
        return self


settings = Settings()
logging.basicConfig(level=getattr(logging, settings.log_level.upper(), logging.INFO),
                    format="%(asctime)s %(levelname)s [%(name)s] %(message)s")
logger = logging.getLogger("lease")


# =========================================================================== #
# Dataset models                                                              #
# =========================================================================== #
class AssetCategory(str, Enum):
    REAL_ESTATE = "REAL_ESTATE"
    HEAVY_INDUSTRIAL_GEAR = "HEAVY_INDUSTRIAL_GEAR"
    IT_FLEET = "IT_FLEET"


class ContractStatus(str, Enum):
    ACTIVE = "ACTIVE"
    IN_RENEWAL_NEGOTIATION = "IN_RENEWAL_NEGOTIATION"
    NOTICE_SENT = "NOTICE_SENT"
    HOLDOVER = "HOLDOVER"
    EXPIRED = "EXPIRED"
    TERMINATED = "TERMINATED"


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Lessee(_M):
    entity_name: str
    legal_entity_identifier: str = Field(pattern=r"^[0-9A-Z]{18}\d{2}$")
    business_unit: str
    cost_center: str
    headquarters: str


class Lessor(_M):
    entity_name: str
    vendor_id: str


class Asset(_M):
    category: AssetCategory
    description: str
    location: str
    asset_tag: str


class ContractDates(_M):
    contract_execution_date: date
    commencement_date: date
    term_months: int = Field(ge=1, le=600)
    expiration_date: date

    @model_validator(mode="after")
    def _order(self) -> "ContractDates":
        if not (self.contract_execution_date <= self.commencement_date < self.expiration_date):
            raise ValueError("dates must satisfy execution <= commencement < expiration")
        return self


class Renewal(_M):
    auto_renew: bool
    renewal_term_months: int = Field(ge=1, le=240)
    max_renewals: int = Field(ge=0, le=20)
    renewals_exercised: int = Field(ge=0, le=20)

    @model_validator(mode="after")
    def _counts(self) -> "Renewal":
        if self.renewals_exercised > self.max_renewals and self.max_renewals > 0:
            raise ValueError("renewals_exercised exceeds max_renewals")
        return self


class NoticeWindow(_M):
    notice_period_days: int = Field(ge=1, le=730)
    notice_method: Literal["CERTIFIED_MAIL", "COURIER", "EMAIL_WITH_RECEIPT"]
    business_day_adjustment: Literal["PRECEDING", "NONE"]
    notice_sent_date: date | None


class Penalties(_M):
    missed_notice_penalty_months: int = Field(ge=0, le=24)
    early_termination_fee_pct: Decimal = Field(ge=0, le=100)
    holdover_rate_multiplier: Decimal = Field(ge=1, le=5)


class Financials(_M):
    currency: Literal["USD"]
    base_monthly_cost: Decimal = Field(gt=0, max_digits=14, decimal_places=2)
    escalation_type: Literal["NONE", "FIXED_PCT", "CPI_CAPPED"]
    annual_escalation_pct: Decimal = Field(ge=0, le=25)
    escalation_cap_pct: Decimal | None = Field(default=None, ge=0, le=25)
    security_deposit: Decimal = Field(ge=0)


class Contacts(_M):
    primary_poc_email: EmailStr
    secondary_poc_email: EmailStr
    legal_counsel_email: EmailStr
    finance_approver_email: EmailStr


class DocumentExtraction(_M):
    source_file: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    page_count: int = Field(ge=1)
    extraction_engine: str
    overall_confidence: float = Field(ge=0, le=1)
    low_confidence_fields: list[str]
    clauses_extracted: list[str]
    parsed_at: datetime
    human_verified: bool


class Lease(_M):
    contract_id: str = Field(pattern=r"^LSE-[A-Z]{2}-\d{4}-\d{5}$")
    lessee: Lessee
    lessor: Lessor
    asset: Asset
    dates: ContractDates
    renewal: Renewal
    notice_window: NoticeWindow
    penalties: Penalties
    financials: Financials
    alert_escalation_days: list[int] = Field(min_length=1, max_length=8)
    contacts: Contacts
    status: ContractStatus
    document: DocumentExtraction

    @field_validator("alert_escalation_days")
    @classmethod
    def _stages(cls, v: list[int]) -> list[int]:
        if any(d <= 0 or d > 730 for d in v):
            raise ValueError("escalation days must be within 1..730")
        if len(set(v)) != len(v):
            raise ValueError("escalation days must be unique")
        return sorted(v, reverse=True)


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


class RiskTier(str, Enum):
    SAFE = "SAFE"
    WATCH = "WATCH"
    WARNING = "WARNING"
    CRITICAL = "CRITICAL"
    PENALTY_ZONE = "PENALTY_ZONE"
    HOLDOVER = "HOLDOVER"
    NOTICE_SENT = "NOTICE_SENT"
    CLOSED = "CLOSED"


TIER_SEVERITY = {RiskTier.HOLDOVER: 6, RiskTier.PENALTY_ZONE: 5, RiskTier.CRITICAL: 4, RiskTier.WARNING: 3,
                 RiskTier.WATCH: 2, RiskTier.NOTICE_SENT: 1, RiskTier.SAFE: 0, RiskTier.CLOSED: -1}


class Exposure(BaseModel):
    current_monthly_cost: Decimal
    remaining_term_months: int
    remaining_term_obligation: Decimal
    auto_renewal_commitment: Decimal
    missed_notice_penalty: Decimal
    holdover_monthly_cost: Decimal
    early_termination_fee: Decimal
    exposure_at_risk: Decimal


class NextStage(BaseModel):
    stage_days: int
    triggers_on: date
    days_until_trigger: int


class LeaseRiskView(BaseModel):
    contract_id: str
    lessee: str
    lessor: str
    business_unit: str
    asset_category: AssetCategory
    asset_description: str
    location: str
    contract_status: ContractStatus
    risk_tier: RiskTier
    auto_renew: bool
    renewal_available: bool
    commencement_date: date
    expiration_date: date
    notice_deadline: date
    notice_deadline_unadjusted: date
    days_to_notice_deadline: int
    days_to_expiration: int
    next_critical_date: date
    next_critical_event: Literal["NOTICE_DEADLINE", "EXPIRATION", "NONE"]
    stages_reached: list[int]
    next_stage: NextStage | None
    exposure: Exposure
    primary_poc_email: str
    requires_document_review: bool
    review_reasons: list[str]


class DashboardSummary(BaseModel):
    by_tier: dict[str, int]
    by_category: dict[str, int]
    total_exposure_at_risk: Decimal
    total_monthly_run_rate: Decimal
    leases_requiring_review: int


class DashboardPage(BaseModel):
    as_of: date
    horizon_end: date
    data: list[LeaseRiskView]
    summary: DashboardSummary
    page: int
    page_size: int
    total_items: int
    total_pages: int
    filters_applied: dict[str, Any]


class ProcessAlertRequest(_M):
    as_of: datetime = Field(description="Evaluation instant (ISO-8601 with offset).")
    contract_ids: list[str] | None = Field(default=None, max_length=5000)
    asset_categories: list[AssetCategory] | None = None
    lessee: str | None = Field(default=None, max_length=120)
    dry_run: bool = False
    requested_by: EmailStr
    include_document_review_actions: bool = True

    @field_validator("as_of")
    @classmethod
    def _aware(cls, v: datetime) -> datetime:
        if v.tzinfo is None:
            raise ValueError("as_of must include a timezone offset")
        return v

    @field_validator("contract_ids")
    @classmethod
    def _ids(cls, v: list[str] | None) -> list[str] | None:
        if v is None:
            return None
        cleaned = [c.strip().upper() for c in v if c.strip()]
        if not cleaned:
            raise ValueError("contract_ids must not be empty when provided")
        return list(dict.fromkeys(cleaned))


class ActionType(str, Enum):
    STAGE_ALERT = "STAGE_ALERT"
    PENALTY_ZONE_BREACH = "PENALTY_ZONE_BREACH"
    HOLDOVER_ACCRUING = "HOLDOVER_ACCRUING"
    DOCUMENT_REVIEW_REQUIRED = "DOCUMENT_REVIEW_REQUIRED"


class Priority(str, Enum):
    P0_IMMEDIATE = "P0_IMMEDIATE"
    P1_URGENT = "P1_URGENT"
    P2_HIGH = "P2_HIGH"
    P3_NORMAL = "P3_NORMAL"


class Recipients(BaseModel):
    to: list[str]
    cc: list[str]


class CommunicationAction(BaseModel):
    action_id: str
    idempotency_key: str
    contract_id: str
    action_type: ActionType
    priority: Priority
    stage_days: int | None
    skipped_stages: list[int]
    channels: list[Literal["EMAIL", "CHAT_WEBHOOK", "PAGER"]]
    recipients: Recipients
    subject: str
    body: str
    respond_by: date
    exposure_at_risk: Decimal
    recommended_next_step: str
    requires_acknowledgement: bool


class PenaltyZoneEntry(BaseModel):
    contract_id: str
    lessee: str
    risk_tier: RiskTier
    days_to_notice_deadline: int
    days_to_expiration: int
    exposure_at_risk: Decimal


class ProcessAlertResponse(BaseModel):
    run_id: str
    as_of: datetime
    evaluation_date: date
    dry_run: bool
    contracts_evaluated: int
    actions_created: int
    duplicates_suppressed: int
    summary_by_priority: dict[str, int]
    actions: list[CommunicationAction]
    critical_penalty_zone: list[PenaltyZoneEntry]
    unknown_contract_ids: list[str]


# =========================================================================== #
# Domain engine                                                               #
# =========================================================================== #
def money(x: Decimal) -> Decimal:
    return x.quantize(CENT, rounding=ROUND_HALF_UP)


def add_months(d: date, months: int) -> date:
    y, m = divmod(d.month - 1 + months, 12)
    year, month = d.year + y, m + 1
    return date(year, month, min(d.day, calendar.monthrange(year, month)[1]))


def months_between(start: date, end: date) -> int:
    """Whole months from start to end (0 if end <= start)."""
    if end <= start:
        return 0
    months = (end.year - start.year) * 12 + (end.month - start.month)
    if end.day < start.day:
        months -= 1
    return max(0, months)


class LeaseCalculator:
    def __init__(self, holidays: set[date]) -> None:
        self.holidays = holidays

    def is_business_day(self, d: date) -> bool:
        return d.weekday() < 5 and d not in self.holidays

    def preceding_business_day(self, d: date) -> date:
        while not self.is_business_day(d):
            d -= timedelta(days=1)
        return d

    def next_business_day(self, d: date) -> date:
        d += timedelta(days=1)
        while not self.is_business_day(d):
            d += timedelta(days=1)
        return d

    def notice_deadline(self, lease: Lease) -> tuple[date, date]:
        raw = lease.dates.expiration_date - timedelta(days=lease.notice_window.notice_period_days)
        if lease.notice_window.business_day_adjustment == "PRECEDING":
            return self.preceding_business_day(raw), raw
        return raw, raw

    @staticmethod
    def monthly_cost(lease: Lease, as_of: date) -> Decimal:
        f = lease.financials
        base = f.base_monthly_cost
        if f.escalation_type == "NONE" or as_of <= lease.dates.commencement_date:
            return money(base)
        years = months_between(lease.dates.commencement_date, as_of) // 12
        if f.escalation_type == "FIXED_PCT":
            pct = f.annual_escalation_pct
        else:
            pct = min(settings.cpi_assumption_pct, f.escalation_cap_pct or settings.cpi_assumption_pct)
        factor = (Decimal(1) + pct / Decimal(100)) ** years
        return money(base * factor)

    def evaluate(self, lease: Lease, as_of: date) -> LeaseRiskView:
        deadline, raw_deadline = self.notice_deadline(lease)
        expiration = lease.dates.expiration_date
        d_deadline = (deadline - as_of).days
        d_exp = (expiration - as_of).days
        monthly = self.monthly_cost(lease, as_of)
        r = lease.renewal
        renewal_available = r.auto_renew and (r.max_renewals == 0 or r.renewals_exercised < r.max_renewals)
        status = lease.status

        if status in (ContractStatus.TERMINATED, ContractStatus.EXPIRED):
            tier = RiskTier.CLOSED
        elif d_exp < 0:
            tier = RiskTier.HOLDOVER
        elif status == ContractStatus.NOTICE_SENT or lease.notice_window.notice_sent_date is not None:
            tier = RiskTier.NOTICE_SENT
        elif d_deadline < 0:
            tier = RiskTier.PENALTY_ZONE
        elif d_deadline <= settings.critical_threshold_days:
            tier = RiskTier.CRITICAL
        elif d_deadline <= settings.warning_threshold_days:
            tier = RiskTier.WARNING
        elif d_deadline <= max(lease.alert_escalation_days):
            tier = RiskTier.WATCH
        else:
            tier = RiskTier.SAFE

        stages = lease.alert_escalation_days
        reached = [s for s in stages if d_deadline <= s] if tier not in (RiskTier.CLOSED, RiskTier.NOTICE_SENT) else []
        upcoming = [s for s in stages if d_deadline > s]
        next_stage = None
        if upcoming and tier not in (RiskTier.CLOSED, RiskTier.NOTICE_SENT, RiskTier.HOLDOVER):
            s = max(upcoming)
            trig = deadline - timedelta(days=s)
            next_stage = NextStage(stage_days=s, triggers_on=trig, days_until_trigger=(trig - as_of).days)

        remaining_months = months_between(as_of, expiration + timedelta(days=1)) if d_exp >= 0 else 0
        renewal_commit = money(monthly * r.renewal_term_months) if renewal_available else ZERO
        missed_penalty = money(monthly * lease.penalties.missed_notice_penalty_months)
        holdover = money(monthly * lease.penalties.holdover_rate_multiplier)
        remaining_obligation = money(monthly * remaining_months)
        etf = money(remaining_obligation * lease.penalties.early_termination_fee_pct / Decimal(100))
        if tier in (RiskTier.CLOSED, RiskTier.NOTICE_SENT):
            at_risk = ZERO
        elif tier == RiskTier.HOLDOVER:
            at_risk = money(holdover - monthly)  # premium paid per month of holdover
        elif renewal_available:
            at_risk = renewal_commit
        else:
            at_risk = money(missed_penalty + (holdover - monthly))

        if tier in (RiskTier.CLOSED,):
            nxt, evt = expiration, "NONE"
        elif d_deadline >= 0 and tier != RiskTier.NOTICE_SENT:
            nxt, evt = deadline, "NOTICE_DEADLINE"
        else:
            nxt, evt = expiration, "EXPIRATION"

        reasons: list[str] = []
        doc = lease.document
        if doc.overall_confidence < settings.review_confidence_threshold:
            reasons.append(f"overall extraction confidence {doc.overall_confidence:.3f} below threshold")
        if doc.low_confidence_fields:
            reasons.append("low-confidence fields: " + ", ".join(doc.low_confidence_fields))
        if "NOTICE" not in doc.clauses_extracted:
            reasons.append("NOTICE clause not found in parsed document")
        if lease.renewal.auto_renew and "AUTO_RENEWAL" not in doc.clauses_extracted:
            reasons.append("auto-renew flagged but AUTO_RENEWAL clause not extracted")
        needs_review = bool(reasons) and not doc.human_verified

        return LeaseRiskView(
            contract_id=lease.contract_id, lessee=lease.lessee.entity_name, lessor=lease.lessor.entity_name,
            business_unit=lease.lessee.business_unit, asset_category=lease.asset.category,
            asset_description=lease.asset.description, location=lease.asset.location,
            contract_status=status, risk_tier=tier, auto_renew=r.auto_renew, renewal_available=renewal_available,
            commencement_date=lease.dates.commencement_date, expiration_date=expiration,
            notice_deadline=deadline, notice_deadline_unadjusted=raw_deadline,
            days_to_notice_deadline=d_deadline, days_to_expiration=d_exp, next_critical_date=nxt,
            next_critical_event=evt, stages_reached=reached, next_stage=next_stage,
            exposure=Exposure(current_monthly_cost=monthly, remaining_term_months=remaining_months,
                              remaining_term_obligation=remaining_obligation,
                              auto_renewal_commitment=renewal_commit, missed_notice_penalty=missed_penalty,
                              holdover_monthly_cost=holdover, early_termination_fee=etf, exposure_at_risk=at_risk),
            primary_poc_email=lease.contacts.primary_poc_email,
            requires_document_review=needs_review, review_reasons=reasons if needs_review else [],
        )


# =========================================================================== #
# Repository & alert state                                                    #
# =========================================================================== #
class LeaseRepository:
    def __init__(self, leases: list[Lease], metadata: dict[str, Any]) -> None:
        self.metadata = metadata
        self.by_id: dict[str, Lease] = {}
        for l in leases:
            if l.contract_id in self.by_id:
                raise ValueError(f"duplicate contract {l.contract_id}")
            self.by_id[l.contract_id] = l

    @classmethod
    def from_file(cls, path: Path) -> "LeaseRepository":
        raw = json.loads(path.read_text(encoding="utf-8"))
        if "leases" not in raw:
            raise ValueError(f"{path} missing 'leases'")
        items, errs = [], []
        for i, rec in enumerate(raw["leases"]):
            try:
                items.append(Lease.model_validate(rec))
            except ValidationError as exc:
                errs.append(f"record {i}: {exc.errors()[0]['loc']} {exc.errors()[0]['msg']}")
        if errs:
            raise ValueError(f"{len(errs)} invalid leases; first: {errs[:3]}")
        return cls(items, raw.get("metadata", {}))


class AlertStateStore:
    """Tracks which stages were already dispatched per contract *renewal cycle*.

    The cycle key includes the expiration date, so once a lease renews and its
    expiration moves, the 90/60/30 ladder re-arms automatically.
    """

    def __init__(self) -> None:
        self._sent: dict[str, set[str]] = {}
        self.lock = threading.RLock()

    @staticmethod
    def cycle_key(lease: Lease) -> str:
        return f"{lease.contract_id}|{lease.dates.expiration_date.isoformat()}"

    def sent(self, lease: Lease) -> set[str]:
        return set(self._sent.get(self.cycle_key(lease), set()))

    def mark(self, lease: Lease, tokens: set[str]) -> None:
        self._sent.setdefault(self.cycle_key(lease), set()).update(tokens)

    def total(self) -> int:
        return sum(len(v) for v in self._sent.values())


class AlertEngine:
    def __init__(self, calc: LeaseCalculator, store: AlertStateStore) -> None:
        self.calc = calc
        self.store = store

    @staticmethod
    def _priority_for_stage(stage: int) -> Priority:
        if stage <= settings.critical_threshold_days:
            return Priority.P1_URGENT
        if stage <= settings.warning_threshold_days:
            return Priority.P2_HIGH
        return Priority.P3_NORMAL

    @staticmethod
    def _recipients(lease: Lease, priority: Priority) -> Recipients:
        c = lease.contacts
        to = [c.primary_poc_email]
        cc: list[str] = []
        if priority in (Priority.P2_HIGH, Priority.P1_URGENT, Priority.P0_IMMEDIATE):
            to.append(c.secondary_poc_email)
        if priority in (Priority.P1_URGENT, Priority.P0_IMMEDIATE):
            cc.append(c.legal_counsel_email)
        if priority == Priority.P0_IMMEDIATE:
            cc.append(c.finance_approver_email)
            cc.extend(str(e) for e in settings.executive_escalation_emails)
        return Recipients(to=list(dict.fromkeys(to)), cc=[x for x in dict.fromkeys(cc) if x not in to])

    @staticmethod
    def _channels(priority: Priority) -> list[Literal["EMAIL", "CHAT_WEBHOOK", "PAGER"]]:
        if priority == Priority.P0_IMMEDIATE:
            return ["EMAIL", "CHAT_WEBHOOK", "PAGER"]
        if priority == Priority.P1_URGENT:
            return ["EMAIL", "CHAT_WEBHOOK"]
        return ["EMAIL"]

    def _action(self, lease: Lease, view: LeaseRiskView, action_type: ActionType, priority: Priority,
                stage: int | None, skipped: list[int], token: str, subject: str, body: str,
                respond_by: date, next_step: str) -> CommunicationAction:
        idem = hashlib.sha256(f"{self.store.cycle_key(lease)}|{token}".encode()).hexdigest()[:24]
        return CommunicationAction(
            action_id=f"ACT-{uuid.uuid4().hex[:12].upper()}", idempotency_key=idem, contract_id=lease.contract_id,
            action_type=action_type, priority=priority, stage_days=stage, skipped_stages=skipped,
            channels=self._channels(priority), recipients=self._recipients(lease, priority), subject=subject,
            body=body, respond_by=respond_by, exposure_at_risk=view.exposure.exposure_at_risk,
            recommended_next_step=next_step,
            requires_acknowledgement=priority in (Priority.P0_IMMEDIATE, Priority.P1_URGENT),
        )

    def evaluate(self, lease: Lease, as_of: date,
                 include_review: bool) -> tuple[LeaseRiskView, list[CommunicationAction], set[str], int]:
        """Return (risk view, new actions, state tokens to mark as dispatched, duplicates suppressed)."""
        view = self.calc.evaluate(lease, as_of)
        sent = self.store.sent(lease)
        out: list[CommunicationAction] = []
        tokens: set[str] = set()
        suppressed = 0
        nw = lease.notice_window
        money_fmt = f"USD {view.exposure.exposure_at_risk:,.2f}"
        header = (f"Contract {lease.contract_id} - {lease.lessee.entity_name} / {lease.lessor.entity_name}\n"
                  f"Asset: {lease.asset.description} ({lease.asset.location})\n"
                  f"Expiration: {view.expiration_date.isoformat()} | Notice deadline: "
                  f"{view.notice_deadline.isoformat()} ({nw.notice_period_days}-day notice, {nw.notice_method})\n"
                  f"Current monthly cost: USD {view.exposure.current_monthly_cost:,.2f}\n")

        if view.risk_tier == RiskTier.HOLDOVER:
            token = f"HOLDOVER|{as_of.strftime('%Y-%m')}"
            if token in sent:
                suppressed += 1
            else:
                tokens.add(token)
                out.append(self._action(
                    lease, view, ActionType.HOLDOVER_ACCRUING, Priority.P0_IMMEDIATE, None, [], token,
                    f"[P0] HOLDOVER: {lease.contract_id} expired {abs(view.days_to_expiration)} days ago",
                    header + f"The lease expired and holdover is accruing at "
                             f"{lease.penalties.holdover_rate_multiplier}x (USD "
                             f"{view.exposure.holdover_monthly_cost:,.2f}/month). Premium at risk: {money_fmt} per month.",
                    self.calc.next_business_day(as_of),
                    "Execute renewal/extension amendment or vacate and return the asset immediately."))
        elif view.risk_tier == RiskTier.PENALTY_ZONE:
            token = "PENALTY_ZONE"
            if token in sent:
                suppressed += 1
            else:
                missed = [s for s in lease.alert_escalation_days if f"STAGE|{s}" not in sent]
                consequence = (f"the lease will auto-renew for {lease.renewal.renewal_term_months} months"
                               if view.renewal_available else
                               f"a missed-notice penalty of {lease.penalties.missed_notice_penalty_months} month(s) "
                               f"and holdover premiums apply")
                tokens.add(token)
                out.append(self._action(
                    lease, view, ActionType.PENALTY_ZONE_BREACH, Priority.P0_IMMEDIATE, None, missed, token,
                    f"[P0] PENALTY ZONE: notice deadline for {lease.contract_id} passed "
                    f"{abs(view.days_to_notice_deadline)} days ago",
                    header + f"The notice deadline has passed with no notice on record; {consequence}. "
                             f"Exposure at risk: {money_fmt}.",
                    self.calc.next_business_day(as_of),
                    "Engage lessor immediately to negotiate a short-term extension or waiver; "
                    "escalate to legal for notice-acceptance options."))
        elif view.stages_reached:
            pending = [s for s in view.stages_reached if f"STAGE|{s}" not in sent]
            if not pending:
                suppressed += 1
            else:
                current = min(pending)  # most urgent stage reached
                skipped = sorted((s for s in pending if s != current), reverse=True)
                prio = self._priority_for_stage(current)
                token = f"STAGE|{current}"
                action_word = ("decide renew vs. exit" if current > settings.warning_threshold_days else
                               "prepare notice" if current > settings.critical_threshold_days else
                               "serve notice now")
                tokens.add(token)
                out.append(self._action(
                    lease, view, ActionType.STAGE_ALERT, prio, current, skipped, token,
                    f"[{prio.value.split('_')[0]}] {current}-day notice alert: {lease.contract_id} "
                    f"({view.days_to_notice_deadline} days to deadline)",
                    header + f"{view.days_to_notice_deadline} days remain to serve notice. "
                             + (f"If no notice is served the lease auto-renews for "
                                f"{lease.renewal.renewal_term_months} months. " if view.renewal_available else "")
                             + f"Exposure at risk: {money_fmt}."
                             + (f" Catch-up: stages {skipped} were not previously dispatched." if skipped else ""),
                    view.notice_deadline,
                    f"{action_word.capitalize()}: send non-renewal/renewal notice via {nw.notice_method} "
                    f"no later than {view.notice_deadline.isoformat()}."))
                # Every pending stage is now covered by this single consolidated action.
                tokens.update(f"STAGE|{stage}" for stage in skipped)

        if include_review and view.requires_document_review and view.risk_tier in (
                RiskTier.WATCH, RiskTier.WARNING, RiskTier.CRITICAL, RiskTier.PENALTY_ZONE):
            token = "DOC_REVIEW"
            if token in sent:
                suppressed += 1
            else:
                tokens.add(token)
                out.append(self._action(
                    lease, view, ActionType.DOCUMENT_REVIEW_REQUIRED, Priority.P2_HIGH, None, [], token,
                    f"[P2] Verify parsed terms before acting: {lease.contract_id}",
                    header + "Automated extraction flagged: " + "; ".join(view.review_reasons) + ".",
                    min(view.notice_deadline, as_of + timedelta(days=5)) if view.days_to_notice_deadline > 0
                    else self.calc.next_business_day(as_of),
                    f"Open {lease.document.source_file} (sha256 {lease.document.sha256}) and confirm "
                    f"notice period, renewal term and escalation clauses."))
        return view, out, tokens, suppressed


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
    repo: LeaseRepository
    calc: LeaseCalculator
    alerts: AlertStateStore
    engine: AlertEngine
    started_at: datetime
    runs: int = 0


state = AppState()


def load_repo(path: Path) -> LeaseRepository:
    if not path.exists():
        if not settings.auto_generate_dataset:
            raise FileNotFoundError(f"{path} not found; run dataset_generator.py")
        logger.warning("Lease inventory missing -- generating %s", path)
        import dataset_generator

        payload = dataset_generator.build_payload(dataset_generator.DEFAULT_COUNT, dataset_generator.DEFAULT_SEED,
                                                  datetime.now(timezone.utc).date())
        dataset_generator.write_atomic(str(path), payload)
    return LeaseRepository.from_file(path)


@asynccontextmanager
async def lifespan(_: FastAPI):
    state.repo = load_repo(settings.inventory_path)
    state.calc = LeaseCalculator(set(settings.holidays))
    state.alerts = AlertStateStore()
    state.engine = AlertEngine(state.calc, state.alerts)
    state.started_at = datetime.now(timezone.utc)
    if settings.require_api_key and "dev-lease-key-change-me" in settings.api_keys:
        logger.warning("Default development API key active -- set LEASE_API_KEYS in production.")
    logger.info("Loaded %d leases", len(state.repo.by_id))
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
    return {"status": "ok", "version": settings.app_version, "leases": len(state.repo.by_id),
            "alert_tokens_dispatched": state.alerts.total(), "alert_runs": state.runs,
            "uptime_seconds": int((datetime.now(timezone.utc) - state.started_at).total_seconds())}


@app.get("/api/v1/leases/risk-dashboard", response_model=DashboardPage, tags=["leases"])
def risk_dashboard(
    _: Annotated[str, Depends(require_api_key)],
    as_of: Annotated[date | None, Query(description="Evaluation date (default: today UTC)")] = None,
    horizon_days: Annotated[int, Query(ge=1, le=1825)] = 180,
    risk_tier: Annotated[list[RiskTier] | None, Query()] = None,
    contract_status: Annotated[list[ContractStatus] | None, Query()] = None,
    asset_category: Annotated[list[AssetCategory] | None, Query()] = None,
    lessee: Annotated[str | None, Query(min_length=2, max_length=120)] = None,
    lessor: Annotated[str | None, Query(min_length=2, max_length=120)] = None,
    auto_renew: Annotated[bool | None, Query()] = None,
    requires_review: Annotated[bool | None, Query()] = None,
    min_exposure: Annotated[Decimal | None, Query(ge=0)] = None,
    include_closed: Annotated[bool, Query()] = False,
    sort_by: Annotated[Literal["chronological", "exposure", "severity"], Query()] = "chronological",
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=500)] = 50,
) -> DashboardPage:
    today = as_of or datetime.now(timezone.utc).date()
    horizon_end = today + timedelta(days=horizon_days)
    tiers = set(risk_tier) if risk_tier else None
    statuses = set(contract_status) if contract_status else None
    cats = set(asset_category) if asset_category else None
    lessee_l = lessee.lower() if lessee else None
    lessor_l = lessor.lower() if lessor else None
    always_show = {RiskTier.PENALTY_ZONE, RiskTier.HOLDOVER}

    rows: list[LeaseRiskView] = []
    for lease in state.repo.by_id.values():
        if statuses and lease.status not in statuses:
            continue
        if cats and lease.asset.category not in cats:
            continue
        if lessee_l and lessee_l not in lease.lessee.entity_name.lower():
            continue
        if lessor_l and lessor_l not in lease.lessor.entity_name.lower():
            continue
        if auto_renew is not None and lease.renewal.auto_renew != auto_renew:
            continue
        v = state.calc.evaluate(lease, today)
        if v.risk_tier == RiskTier.CLOSED and not include_closed:
            continue
        if tiers and v.risk_tier not in tiers:
            continue
        if v.risk_tier not in always_show and not (today <= v.next_critical_date <= horizon_end) and not tiers:
            continue
        if requires_review is not None and v.requires_document_review != requires_review:
            continue
        if min_exposure is not None and v.exposure.exposure_at_risk < min_exposure:
            continue
        rows.append(v)

    if sort_by == "chronological":
        rows.sort(key=lambda v: (v.next_critical_date, -TIER_SEVERITY[v.risk_tier], v.contract_id))
    elif sort_by == "exposure":
        rows.sort(key=lambda v: (-v.exposure.exposure_at_risk, v.next_critical_date, v.contract_id))
    else:
        rows.sort(key=lambda v: (-TIER_SEVERITY[v.risk_tier], v.days_to_notice_deadline, v.contract_id))

    by_tier = {t.value: 0 for t in RiskTier}
    by_cat = {c.value: 0 for c in AssetCategory}
    for v in rows:
        by_tier[v.risk_tier.value] += 1
        by_cat[v.asset_category.value] += 1
    summary = DashboardSummary(
        by_tier=by_tier, by_category=by_cat,
        total_exposure_at_risk=money(sum((v.exposure.exposure_at_risk for v in rows), ZERO)),
        total_monthly_run_rate=money(sum((v.exposure.current_monthly_cost for v in rows
                                          if v.risk_tier != RiskTier.CLOSED), ZERO)),
        leases_requiring_review=sum(v.requires_document_review for v in rows),
    )
    total = len(rows)
    start = (page - 1) * page_size
    return DashboardPage(
        as_of=today, horizon_end=horizon_end, data=rows[start:start + page_size], summary=summary, page=page,
        page_size=page_size, total_items=total, total_pages=math.ceil(total / page_size) if total else 0,
        filters_applied={"horizon_days": horizon_days,
                         "risk_tier": sorted(t.value for t in tiers) if tiers else None,
                         "contract_status": sorted(s.value for s in statuses) if statuses else None,
                         "asset_category": sorted(c.value for c in cats) if cats else None,
                         "lessee": lessee, "lessor": lessor, "auto_renew": auto_renew,
                         "requires_review": requires_review,
                         "min_exposure": str(min_exposure) if min_exposure is not None else None,
                         "include_closed": include_closed, "sort_by": sort_by},
    )


@app.post("/api/v1/leases/process-alert", response_model=ProcessAlertResponse, tags=["leases"])
def process_alert(req: ProcessAlertRequest, actor: Annotated[str, Depends(require_api_key)]) -> ProcessAlertResponse:
    evaluation_date = req.as_of.astimezone(timezone.utc).date()
    now = datetime.now(timezone.utc)
    if abs((req.as_of - now).days) > 3650:
        raise HTTPException(422, detail={"code": "AS_OF_OUT_OF_RANGE", "message": "as_of must be within 10 years of now"})

    unknown: list[str] = []
    if req.contract_ids:
        targets = []
        for cid in req.contract_ids:
            lease = state.repo.by_id.get(cid)
            if lease is None:
                unknown.append(cid)
            else:
                targets.append(lease)
    else:
        targets = list(state.repo.by_id.values())
    if req.asset_categories:
        cats = set(req.asset_categories)
        targets = [l for l in targets if l.asset.category in cats]
    if req.lessee:
        needle = req.lessee.lower()
        targets = [l for l in targets if needle in l.lessee.entity_name.lower()]
    if len(targets) > settings.max_contracts_per_run:
        raise HTTPException(413, detail={"code": "TOO_MANY_CONTRACTS",
                                         "message": f"At most {settings.max_contracts_per_run} contracts per run"})

    actions: list[CommunicationAction] = []
    penalty: list[PenaltyZoneEntry] = []
    suppressed = 0
    # Serialise runs so two concurrent schedulers can never double-dispatch a stage.
    with state.alerts.lock:
        for lease in sorted(targets, key=lambda l: l.contract_id):
            view, produced, tokens, sup = state.engine.evaluate(lease, evaluation_date,
                                                                req.include_document_review_actions)
            suppressed += sup
            actions.extend(produced)
            if view.risk_tier in (RiskTier.PENALTY_ZONE, RiskTier.HOLDOVER, RiskTier.CRITICAL):
                penalty.append(PenaltyZoneEntry(contract_id=lease.contract_id, lessee=lease.lessee.entity_name,
                                                risk_tier=view.risk_tier,
                                                days_to_notice_deadline=view.days_to_notice_deadline,
                                                days_to_expiration=view.days_to_expiration,
                                                exposure_at_risk=view.exposure.exposure_at_risk))
            if not req.dry_run and tokens:
                state.alerts.mark(lease, tokens)
        state.runs += 1

    prio_order = {Priority.P0_IMMEDIATE: 0, Priority.P1_URGENT: 1, Priority.P2_HIGH: 2, Priority.P3_NORMAL: 3}
    actions.sort(key=lambda a: (prio_order[a.priority], a.respond_by, a.contract_id))
    penalty.sort(key=lambda p: (-TIER_SEVERITY[p.risk_tier], p.days_to_notice_deadline))
    summary = {p.value: 0 for p in Priority}
    for a in actions:
        summary[a.priority.value] += 1
    run_id = f"RUN-{uuid.uuid4().hex[:10].upper()}"
    logger.info("alert run %s by %s as_of=%s dry_run=%s evaluated=%d actions=%d suppressed=%d", run_id, actor,
                evaluation_date, req.dry_run, len(targets), len(actions), suppressed)
    return ProcessAlertResponse(
        run_id=run_id, as_of=req.as_of, evaluation_date=evaluation_date, dry_run=req.dry_run,
        contracts_evaluated=len(targets), actions_created=len(actions), duplicates_suppressed=suppressed,
        summary_by_priority=summary, actions=actions, critical_penalty_zone=penalty, unknown_contract_ids=unknown,
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000)
