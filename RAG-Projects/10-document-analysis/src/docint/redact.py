"""Redaction for exports and, optionally, for answers.

Applied on the way **out**, never on the way in. Redacting at ingest would
destroy the source of truth the audit trail depends on: a citation has to point
at what the document actually says, and an anchor whose quote has been altered
is not evidence of anything. So the store holds the real text and every export
path decides what leaves.

What is detected here is deliberately narrow — structured identifiers with
recognisable shapes. Names, addresses and free-text personal details are *not*
attempted, and that is stated rather than hidden: a redactor that claims to find
names will miss some, and a redaction that misses some is worse than none
because it is trusted. `docs/OPERATIONS.md` is explicit that an export leaving
the organisation needs a human check, and this module exists to make that check
short rather than to replace it.
"""

from __future__ import annotations

import re
from typing import Any

from docint.telemetry import REDACTIONS

# Ordered longest-match-first where patterns could overlap: an IBAN contains
# digit runs that a looser pattern would match first, leaving a partly-redacted
# account number, which is the worst of both outcomes.
PATTERNS: dict[str, re.Pattern[str]] = {
    "iban": re.compile(r"\b[A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]{4}){2,7}\b"),
    "email": re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]{2,}\b"),
    "national_insurance": re.compile(r"\b[A-CEGHJ-PR-TW-Z]{2}\d{6}[A-D]\b", re.I),
    "phone": re.compile(r"(?:\+\d{1,3}[ -]?)?(?:\(?0\d{3,4}\)?[ -]?)\d{3,4}[ -]?\d{3,4}\b"),
    "company_number": re.compile(r"\b(?:(?:OC|SC|NI|HRB)\d{6,8}|\d{8})\b"),
    "card": re.compile(r"\b(?:\d{4}[ -]?){3}\d{4}\b"),
}

PLACEHOLDER = "[REDACTED:{name}]"


def redact_text(text: str, settings: Any) -> tuple[str, list[str]]:
    """Returns the redacted text and the names of the patterns that fired.

    The list matters as much as the text. An export that says "3 values redacted
    (email, company_number)" tells a reviewer what to expect; one that silently
    substitutes leaves them unable to tell a redaction from a typo.
    """
    enabled = getattr(settings.redaction, "patterns", list(PATTERNS))
    applied: list[str] = []
    out = text
    for name in enabled:
        pattern = PATTERNS.get(name)
        if pattern is None:
            continue
        out, count = pattern.subn(PLACEHOLDER.format(name=name), out)
        if count:
            applied.append(name)
            REDACTIONS.labels(pattern=name).inc(count)
    return out, applied


def redact_value(value: Any, settings: Any) -> Any:
    """Redact inside a nested structure, leaving its shape intact.

    Shape-preserving because a consumer of an export still needs to know that a
    contract had two parties with registration numbers, even when the numbers
    themselves are withheld.
    """
    if isinstance(value, str):
        return redact_text(value, settings)[0]
    if isinstance(value, list):
        return [redact_value(item, settings) for item in value]
    if isinstance(value, dict):
        return {key: redact_value(item, settings) for key, item in value.items()}
    return value


def describe_patterns() -> list[dict[str, str]]:
    """What is and is not detected, for `di redaction` and the documentation."""
    return [
        {"name": name, "pattern": pattern.pattern, "kind": "structured identifier"}
        for name, pattern in PATTERNS.items()
    ]


NOT_DETECTED = (
    "personal names",
    "postal addresses",
    "dates of birth stated in prose",
    "free-text descriptions of individuals",
    "signatures and initials in images",
)
"""Stated explicitly, and exported by `di redaction`.

A redaction tool that does not publish its blind spots gets trusted for things
it cannot do. Every item here is a real category of personal data that this
module will not find, and an export containing any of them needs a human.
"""
