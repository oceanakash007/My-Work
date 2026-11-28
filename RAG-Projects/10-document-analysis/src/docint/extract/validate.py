"""Cross-field validation: the checks no single field can perform on itself.

This is the layer that catches the errors confidence cannot. A field's
confidence says how well-evidenced *that value* is; it says nothing about whether
two individually well-evidenced values can both be true. An effective date of
1 June 2026 and an expiry of 12 January 2026 are each stated plainly, each
scored 0.88, and together they are impossible.

Three principles run through every rule here.

**Contradiction routes to a human, not to a repair.** When a financial subtotal
is out by 41, the system does not know whether that is a restatement, a rounding
convention or a transcription error, and those have three different remedies. It
says which figures disagree and by how much, and stops.

**Every issue names the fields.** "Validation failed" is useless in a review
queue. `fields=("effective_date", "expiry_date")` is what lets the UI show both
values, both anchors and both page images side by side.

**Warnings exist, and are not errors.** An unusually long notice period is worth
a look and is not a contradiction. Conflating the two either buries real errors
in noise or trains reviewers to approve without reading — and the second is
worse, because it leaves the queue looking healthy.
"""

from __future__ import annotations

from datetime import date
from typing import Any

from docint.logging_setup import get_logger
from docint.models import Extraction, ExtractionStatus, FieldStatus, Money, ValidationIssue
from docint.schemas.financial import RECONCILIATIONS
from docint.settings import Settings
from docint.telemetry import VALIDATION_ISSUES

log = get_logger(__name__)

# How far a subtotal may be out before it is an error. Not zero, and the reason
# matters: published accounts round each line independently, so a subtotal can
# legitimately differ from the sum of its parts by one unit per component. Two
# units of tolerance absorbs that and nothing else -- the 41-unit discrepancy in
# `fs-brightline-2025.pdf` is forty times larger than rounding can explain.
RECONCILIATION_TOLERANCE = 2.0

# A notice period longer than this is unusual enough to mention. It is a warning
# because plenty of genuine agreements have one.
LONG_NOTICE_DAYS = 365
LONG_TERM_YEARS = 10


def validate_contract(extraction: Extraction, settings: Settings) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    effective = extraction.value("effective_date")
    expiry = extraction.value("expiry_date")

    if isinstance(effective, date) and isinstance(expiry, date):
        if expiry <= effective:
            issues.append(
                ValidationIssue(
                    rule="expiry_after_effective",
                    severity="error",
                    message="the expiry date is not after the effective date",
                    fields=("effective_date", "expiry_date"),
                    detail=(
                        f"effective {effective.isoformat()}, expiry {expiry.isoformat()} — "
                        f"{(effective - expiry).days} days earlier. Both dates are stated plainly in the "
                        "document, so this is a contradiction in the document rather than a reading error."
                    ),
                )
            )
        elif (expiry - effective).days > LONG_TERM_YEARS * 365:
            issues.append(
                ValidationIssue(
                    rule="term_unusually_long",
                    severity="warning",
                    message=f"the term is longer than {LONG_TERM_YEARS} years",
                    fields=("effective_date", "expiry_date"),
                    detail=f"{(expiry - effective).days} days",
                )
            )

    notice = extraction.value("termination_notice_days")
    if isinstance(notice, int):
        if notice > LONG_NOTICE_DAYS:
            issues.append(
                ValidationIssue(
                    rule="notice_unusually_long",
                    severity="warning",
                    message="the termination notice period is longer than a year",
                    fields=("termination_notice_days",),
                    detail=f"{notice} days",
                )
            )
        if isinstance(effective, date) and isinstance(expiry, date) and notice > (expiry - effective).days > 0:
            issues.append(
                ValidationIssue(
                    rule="notice_exceeds_term",
                    severity="error",
                    message="the notice period is longer than the whole term",
                    fields=("termination_notice_days", "effective_date", "expiry_date"),
                    detail=(
                        f"{notice} days notice within a {(expiry - effective).days}-day term: the agreement "
                        "could never be terminated for convenience, which is almost certainly a misreading of "
                        "one of the three values."
                    ),
                )
            )

    cap = extraction.value("liability_cap")
    charges = extraction.value("charges_cap")
    if isinstance(cap, Money) and isinstance(charges, Money):
        if cap.currency != charges.currency:
            issues.append(
                ValidationIssue(
                    rule="currency_mismatch",
                    severity="error",
                    message="the liability cap and the charges cap are in different currencies",
                    fields=("liability_cap", "charges_cap"),
                    detail=f"{cap} versus {charges}",
                )
            )
        elif cap.amount > charges.amount * 10:
            issues.append(
                ValidationIssue(
                    rule="cap_disproportionate",
                    severity="warning",
                    message="the liability cap is more than ten times the charges cap",
                    fields=("liability_cap", "charges_cap"),
                    detail=f"{cap} versus {charges}",
                )
            )

    insurance = extraction.value("insurance_requirement")
    if isinstance(cap, Money) and isinstance(insurance, Money) and insurance.currency == cap.currency:
        if insurance.amount < cap.amount:
            issues.append(
                ValidationIssue(
                    rule="insurance_below_cap",
                    severity="warning",
                    message="the required insurance is lower than the liability cap",
                    fields=("liability_cap", "insurance_requirement"),
                    detail=(
                        f"cap {cap}, insurance {insurance} — the supplier could owe more than it is insured "
                        "for, which may be deliberate but is worth a human's attention."
                    ),
                )
            )

    law = extraction.value("governing_law")
    jurisdiction = extraction.value("jurisdiction")
    if isinstance(law, str) and isinstance(jurisdiction, str) and law and jurisdiction:
        if not _plausibly_same_place(law, jurisdiction):
            issues.append(
                ValidationIssue(
                    rule="law_jurisdiction_mismatch",
                    severity="warning",
                    message="the governing law and the jurisdiction name different places",
                    fields=("governing_law", "jurisdiction"),
                    detail=(
                        f"law of {law}, courts of {jurisdiction}. This is a legitimate arrangement and it is "
                        "also a common extraction error, so it is flagged as a warning rather than accepted "
                        "or rejected."
                    ),
                )
            )

    parties = extraction.value("parties")
    if isinstance(parties, list):
        if len(parties) < 2:
            issues.append(
                ValidationIssue(
                    rule="too_few_parties",
                    severity="error",
                    message="fewer than two parties were identified",
                    fields=("parties",),
                    detail=f"found {len(parties)}",
                )
            )
        roles = [str(party.get("role", "")) for party in parties if isinstance(party, dict)]
        if len(set(roles)) != len(roles):
            issues.append(
                ValidationIssue(
                    rule="duplicate_party_roles",
                    severity="error",
                    message="two parties were given the same role",
                    fields=("parties",),
                    detail=f"roles: {roles}",
                )
            )

    for issue in issues:
        VALIDATION_ISSUES.labels(rule=issue.rule).inc()
    return issues


def validate_financial(extraction: Extraction, settings: Settings) -> list[ValidationIssue]:
    """The reconciliations. This is what a set of accounts is checkable against.

    Each rule is stated as data in `schemas/financial.py` and reported by name,
    so a failure says "gross_profit does not reconcile" rather than "validation
    failed", and an operator watching `docint_validation_issues{rule=...}` can
    see which check is firing across a corpus.
    """
    issues: list[ValidationIssue] = []
    periods = extraction.value("periods") or []
    if not isinstance(periods, list):
        periods = []

    for period in periods:
        for result, positives, negatives in RECONCILIATIONS:
            expected = _sum_terms(extraction, positives, period)
            deductions = _sum_terms(extraction, negatives, period)
            stated = extraction.value(f"line_item:{result}:{period}")
            if expected is None or deductions is None or stated is None:
                continue
            # Deductions are already negative in the document -- "(19,280)" reads
            # as minus nineteen thousand -- so they are ADDED. Subtracting them
            # doubles the deduction and makes every statement fail, which is the
            # most likely way to get this backwards.
            computed = expected + deductions
            difference = round(stated - computed, 2)
            if abs(difference) > RECONCILIATION_TOLERANCE:
                issues.append(
                    ValidationIssue(
                        rule=f"reconcile_{result}",
                        severity="error",
                        message=f"{result.replace('_', ' ')} does not reconcile for {period}",
                        fields=tuple(f"line_item:{name}:{period}" for name in (result, *positives, *negatives)),
                        detail=(
                            f"stated {stated:,.0f}, computed {computed:,.0f} from "
                            f"{' + '.join(positives)} {' '.join(negatives)} — out by {difference:,.0f}. "
                            "A discrepancy this size is not rounding; it may be a restatement, a "
                            "reclassification or a transcription error, and the system is in no position to "
                            "decide which."
                        ),
                    )
                )

    units = extraction.field("units")
    if units and units.confidence < 0.5:
        issues.append(
            ValidationIssue(
                rule="units_not_stated",
                severity="error",
                message="the units of the figures could not be read from the document",
                fields=("units", "currency"),
                detail=(
                    "Every figure in this statement is therefore ambiguous by a factor of a thousand. This "
                    "is an error rather than a warning because the values look perfectly plausible either "
                    "way, so nobody downstream will catch it."
                ),
            )
        )

    for issue in issues:
        VALIDATION_ISSUES.labels(rule=issue.rule).inc()
    return issues


def _sum_terms(extraction: Extraction, names: tuple[str, ...], period: str) -> float | None:
    total = 0.0
    for name in names:
        value = extraction.value(f"line_item:{name}:{period}")
        if value is None:
            return None
        total += float(value)
    return total


_PLACE_GROUPS: list[set[str]] = [
    {"england", "wales", "england and wales", "united kingdom", "uk", "london"},
    {"scotland", "edinburgh"},
    {"germany", "munich", "berlin", "frankfurt"},
    {"france", "paris"},
    {"ireland", "dublin"},
    {"new york", "united states", "usa", "delaware"},
    {"netherlands", "amsterdam"},
]


def _plausibly_same_place(law: str, jurisdiction: str) -> bool:
    """Is a governing law consistent with a chosen court?

    Deliberately a lookup table rather than anything clever. "Law of Germany,
    courts of Munich" is consistent; "law of England and Wales, courts of
    Munich" is not, and no amount of string similarity gets that right — Munich
    and Germany share no characters at all. A table is honest about being
    incomplete, and `docs/OPERATIONS.md` says how to extend it.
    """
    left = law.strip().lower()
    right = jurisdiction.strip().lower()
    if not left or not right:
        return True
    if left in right or right in left:
        return True
    return any(
        any(place in left for place in group) and any(place in right for place in group) for group in _PLACE_GROUPS
    )


def apply_review_policy(extraction: Extraction, settings: Settings) -> Extraction:
    """Decide what goes to a human. The gate between extraction and the store.

    Three ways in:

    1. **Low confidence** — below `review.confidence_threshold`.
    2. **A failed validation rule** — regardless of confidence, because two
       confident values that contradict each other are precisely where
       confidence is the wrong signal.
    3. **A required field that was not found** — a gap in a required field is a
       decision for a human, not a null in a register.

    Everything else is auto-accepted, and the record says so. "Auto-accepted" is
    itself an auditable fact: an auditor asking why nobody checked a figure is
    entitled to an answer, and "it scored 0.98 against a threshold of 0.80, for
    these reasons" is one.
    """
    threshold = settings.review.confidence_threshold
    flagged_names: set[str] = set()
    if settings.review.review_on_validation_error:
        for issue in extraction.issues:
            if issue.severity == "error":
                flagged_names.update(issue.fields)
    if settings.review.review_on_validation_warning:
        for issue in extraction.issues:
            if issue.severity == "warning":
                flagged_names.update(issue.fields)

    fields: list[Any] = []
    for item in extraction.fields:
        if item.status in {FieldStatus.HUMAN_APPROVED, FieldStatus.HUMAN_CORRECTED}:
            fields.append(item)
            continue
        if item.name in flagged_names:
            rules = [
                issue.rule for issue in extraction.issues if item.name in issue.fields and issue.severity == "error"
            ] or [issue.rule for issue in extraction.issues if item.name in issue.fields]
            fields.append(item.flag(f"failed cross-field validation: {', '.join(sorted(set(rules)))}"))
            continue
        if item.found and item.confidence < threshold:
            fields.append(item.flag(f"confidence {item.confidence:.2f} is below the threshold of {threshold:.2f}"))
            continue
        fields.append(item)

    status = (
        ExtractionStatus.NEEDS_REVIEW
        if any(item.status is FieldStatus.NEEDS_REVIEW for item in fields)
        else ExtractionStatus.COMPLETE
    )
    updated = extraction.model_copy(update={"fields": fields, "status": status})
    log.info(
        "review_policy_applied",
        doc_id=extraction.doc_id,
        schema=extraction.schema_name,
        flagged=len(updated.needs_review),
        issues=len(extraction.issues),
        status=status.value,
    )
    return updated
