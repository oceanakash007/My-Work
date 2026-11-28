"""PII/PHI detection and per-tenant handling at ingest time.

Where this runs, and why it matters that it is ingest-time
----------------------------------------------------------
Scrubbing happens **before** text is chunked, embedded or indexed. Once a
national insurance number is in an embedding, it is in the index, and "delete
the PII" becomes "re-embed the corpus". Doing it at ingest means the sensitive
value never enters the vector store, the cache, or a trace.

Three actions, and why `tokenize` exists
----------------------------------------
- `redact` replaces the value with a type marker. Irreversible, and it destroys
  the document's internal consistency: two mentions of the same person become
  indistinguishable, so "what did Dana approve?" stops working.
- `tokenize` replaces it with a *stable surrogate* derived from an HMAC of the
  value under a tenant-scoped key. The same input always yields the same
  surrogate, so cross-references survive and retrieval still joins mentions —
  but the original is not recoverable from the index alone. This is the option
  most enterprise corpora actually need and the one most implementations omit.
- `allow` leaves it in place, for tenants whose policy permits it.

Detection: regex first, NER optional
------------------------------------
Regex catches structured identifiers exactly: card numbers (Luhn-checked),
national IDs, IBANs, medical record numbers, keys. It cannot catch names, which
are unstructured — so `presidio`/`spaCy` is wired in as an optional extra for
the `person` and `location` entity types. The regex layer is deliberately the
default because it is deterministic and auditable; an NER model that misses a
name is a different kind of problem from a regex that misses a pattern, and
OPERATIONS.md says how to measure each.

Honest scope
------------
This finds *patterned* and *named* PII. It does not find a sentence that
identifies someone by circumstance ("the engineer who was on call the night of
the outage"). No automated scrubber does. Treat it as a strong first pass, not
as a guarantee, and keep the human review step for restricted corpora.
"""

from __future__ import annotations

import hashlib
import hmac
import re
from dataclasses import dataclass, field

from ragplatform.logging_setup import get_logger
from ragplatform.models import PiiAction, TenantPolicy

log = get_logger(__name__)


@dataclass(frozen=True)
class PiiPattern:
    kind: str
    pattern: re.Pattern[str]
    #: Optional extra validation, e.g. a checksum. Without it, broad patterns
    #: produce enough false positives that operators switch the scrubber off,
    #: which is the worst outcome.
    validator: str = ""


PII_PATTERNS: tuple[PiiPattern, ...] = (
    PiiPattern("email", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]{2,}\b")),
    PiiPattern("ssn", re.compile(r"\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b")),
    PiiPattern("credit_card", re.compile(r"\b(?:\d[ -]?){13,19}\b"), validator="luhn"),
    PiiPattern("iban", re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b"), validator="iban"),
    PiiPattern("phone", re.compile(r"\b(?:\+?\d{1,3}[ .-]?)?\(?\d{3}\)?[ .-]\d{3}[ .-]\d{4}\b")),
    PiiPattern("mrn", re.compile(r"\bMRN[-: ]?\d{6,10}\b", re.IGNORECASE)),
    PiiPattern(
        "ip", re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b")
    ),
    PiiPattern(
        "api_key",
        re.compile(
            r"\b(sk-[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{30,}|AKIA[0-9A-Z]{16}|xox[baprs]-[A-Za-z0-9-]{10,})\b"
        ),
    ),
)


def luhn_valid(digits: str) -> bool:
    """Card checksum. Without it the card pattern flags order ids, ISBNs and
    long reference numbers, and the scrubber becomes noise people disable."""
    digits = re.sub(r"\D", "", digits)
    if not 13 <= len(digits) <= 19:
        return False
    total, parity = 0, len(digits) % 2
    for i, char in enumerate(digits):
        value = int(char)
        if i % 2 == parity:
            value *= 2
            if value > 9:
                value -= 9
        total += value
    return total % 10 == 0


def iban_valid(candidate: str) -> bool:
    """ISO 13616 mod-97 check. Same reasoning as Luhn: the shape of an IBAN is
    common enough that an unchecked pattern fires on product codes."""
    value = re.sub(r"\s", "", candidate).upper()
    if not 15 <= len(value) <= 34:
        return False
    rearranged = value[4:] + value[:4]
    try:
        numeric = "".join(str(int(c, 36)) for c in rearranged)
    except ValueError:
        return False
    return int(numeric) % 97 == 1


_VALIDATORS = {"luhn": luhn_valid, "iban": iban_valid}


@dataclass
class PiiFinding:
    kind: str
    start: int
    end: int
    value: str
    action: PiiAction


@dataclass
class ScrubResult:
    text: str
    findings: list[PiiFinding] = field(default_factory=list)
    #: kind -> count, for the audit record and the document metadata.
    counts: dict[str, int] = field(default_factory=dict)
    #: surrogate -> original, returned ONLY to the caller that performed the
    #: scrub. It is never persisted by this module; see `TokenVault`.
    token_map: dict[str, str] = field(default_factory=dict)

    @property
    def changed(self) -> bool:
        return any(f.action is not PiiAction.ALLOW for f in self.findings)


class TokenVault:
    """Derives stable surrogates for tokenised PII.

    The surrogate is `HMAC(tenant_key, kind || value)` truncated. Two properties
    follow, and both are the point:

    * **Stable** — the same value in two documents yields the same surrogate, so
      cross-document references survive scrubbing and retrieval still links them.
    * **Tenant-scoped** — the key is derived per tenant, so an identical email
      address in two tenants produces two different surrogates and the vault
      itself cannot be used to correlate individuals across customers.

    Reversal requires the tenant key AND a stored map. This class deliberately
    does not persist one: a platform that can de-tokenise by default has gained
    nothing over storing the raw value. Tenants needing reversal run their own
    vault against the `token_map` returned at ingest.
    """

    def __init__(self, master_key: bytes) -> None:
        if len(master_key) < 16:
            raise ValueError("the PII master key must be at least 16 bytes")
        self._master = master_key

    def _tenant_key(self, tenant_id: str) -> bytes:
        return hmac.new(self._master, tenant_id.encode("utf-8"), hashlib.sha256).digest()

    def surrogate(self, tenant_id: str, kind: str, value: str) -> str:
        digest = hmac.new(
            self._tenant_key(tenant_id), f"{kind}:{value}".encode(), hashlib.sha256
        ).hexdigest()
        return f"<{kind.upper()}_{digest[:12]}>"


class PiiScrubber:
    def __init__(self, vault: TokenVault, use_ner: bool = False) -> None:
        self.vault = vault
        self.use_ner = use_ner
        self._analyzer: object | None = None
        if use_ner:
            self._load_ner()

    def _load_ner(self) -> None:
        try:
            from presidio_analyzer import AnalyzerEngine  # noqa: PLC0415

            self._analyzer = AnalyzerEngine()
            log.info("pii_ner_loaded")
        except Exception as exc:
            # Degrade to regex-only rather than failing ingestion. The
            # degradation is logged and surfaced in /health so it is not silent.
            self.use_ner = False
            log.warning("pii_ner_unavailable_using_regex_only", error=str(exc))

    # ------------------------------------------------------------------ #

    def detect(self, text: str, policy: TenantPolicy) -> list[PiiFinding]:
        findings: list[PiiFinding] = []

        for spec in PII_PATTERNS:
            validator = _VALIDATORS.get(spec.validator)
            for match in spec.pattern.finditer(text):
                value = match.group(0)
                if validator and not validator(value):
                    continue
                findings.append(
                    PiiFinding(
                        kind=spec.kind,
                        start=match.start(),
                        end=match.end(),
                        value=value,
                        action=policy.action_for(spec.kind),
                    )
                )

        if self.use_ner and self._analyzer is not None:
            findings.extend(self._detect_ner(text, policy))

        # Resolve overlaps: keep the longest match at each position. An email
        # contains something that looks like a domain; a card number contains
        # something that looks like a phone number. Without this, one value is
        # replaced twice and the output is corrupt.
        findings.sort(key=lambda f: (f.start, -(f.end - f.start)))
        resolved: list[PiiFinding] = []
        cursor = -1
        for finding in findings:
            if finding.start >= cursor:
                resolved.append(finding)
                cursor = finding.end
        return resolved

    def _detect_ner(self, text: str, policy: TenantPolicy) -> list[PiiFinding]:
        assert self._analyzer is not None
        out: list[PiiFinding] = []
        try:
            results = self._analyzer.analyze(  # type: ignore[attr-defined]
                text=text, language="en", entities=["PERSON", "LOCATION", "NRP"]
            )
        except Exception as exc:
            log.warning("pii_ner_analyze_failed", error=str(exc))
            return out

        mapping = {"PERSON": "person", "LOCATION": "location", "NRP": "nationality"}
        for result in results:
            kind = mapping.get(result.entity_type, result.entity_type.lower())
            if result.score < 0.6:
                continue
            out.append(
                PiiFinding(
                    kind=kind,
                    start=result.start,
                    end=result.end,
                    value=text[result.start : result.end],
                    action=policy.action_for(kind),
                )
            )
        return out

    def scrub(self, text: str, tenant_id: str, policy: TenantPolicy) -> ScrubResult:
        findings = self.detect(text, policy)
        counts: dict[str, int] = {}
        token_map: dict[str, str] = {}

        # Rebuild right-to-left so earlier offsets stay valid.
        pieces: list[str] = []
        cursor = len(text)
        for finding in sorted(findings, key=lambda f: f.start, reverse=True):
            counts[finding.kind] = counts.get(finding.kind, 0) + 1
            pieces.append(text[finding.end : cursor])

            if finding.action is PiiAction.ALLOW:
                replacement = finding.value
            elif finding.action is PiiAction.TOKENIZE:
                replacement = self.vault.surrogate(tenant_id, finding.kind, finding.value)
                token_map[replacement] = finding.value
            else:
                replacement = f"[{finding.kind.upper()}_REDACTED]"

            pieces.append(replacement)
            cursor = finding.start
        pieces.append(text[:cursor])

        return ScrubResult(
            text="".join(reversed(pieces)),
            findings=findings,
            counts=counts,
            token_map=token_map,
        )
