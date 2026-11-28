"""Schema-driven extraction, with an anchor and a confidence on every field.

The shape of the work, per field:

1. Choose where to look — the clauses whose headings match the rule's hints, or
   the whole document if none match (with a penalty).
2. Run the rule's patterns in order, most explicit first, over each candidate
   block's text.
3. Parse the matched span into the field's type.
4. Locate the exact quoted span on the page to get a tight rectangle.
5. Score confidence from the signals observed along the way, recording each.
6. Look for contradictions — another passage giving a different value for the
   same field — and penalise heavily if found.

Step 6 is the one most extraction pipelines skip, and it is where the worst
errors live. A contract that states a notice period twice, differently, is not a
document to extract a confident answer from; it is a document to put in front of
a human. The same applies to a figure that appears in both a clause and a
schedule.

The rule-based path is the default because it is reproducible: the same bytes
produce the same values, the same anchors and the same confidences, run after
run, with no key and no spend. That is a requirement rather than a convenience —
`docs/ARCHITECTURE.md` explains why a compliance-grade pipeline needs a
deterministic mode even when it also has a model-based one, and
`extraction.provider=openai` selects the model path at one seam.
"""

from __future__ import annotations

import re
import time
import uuid
from datetime import UTC, datetime
from typing import Any

from docint.extract.confidence import Score
from docint.logging_setup import get_logger
from docint.models import (
    Anchor,
    BBox,
    BlockKind,
    Clause,
    Document,
    ExtractedField,
    Extraction,
    FieldStatus,
    Money,
    TextBlock,
    parse_date,
    parse_money,
)
from docint.parsing.clauses import clause_containing
from docint.parsing.spans import SpanIndex
from docint.schemas.contract import RULES as CONTRACT_RULES
from docint.schemas.contract import SCHEMA_NAME as CONTRACT_SCHEMA
from docint.schemas.contract import SCHEMA_VERSION as CONTRACT_VERSION
from docint.schemas.rules import FieldRule, Kind, parse_quantity, to_days, to_hours
from docint.settings import Settings
from docint.telemetry import CONFIDENCE, EXTRACT_SECONDS, EXTRACTIONS, FIELDS

log = get_logger(__name__)

# A party clause: "X Limited, a company incorporated in ... with registered
# number N ("Role")". Assembled from pieces rather than one monster pattern, so
# a document missing the registration number still yields a name and a role.
#
# The name is a run of Capitalised words ending in a legal-form suffix, NOT a
# lazy `[A-Z][\w ]+?(?:Limited|LLP|…)`. The lazy version read
# "Services Agreement dated 4 April 2024 between Harbourgate Consulting LLP" as
# one company name in `sow-harbourgate.pdf`, because every character in between
# is permitted and the suffix sits at the end. Requiring each word to start with
# a capital stops the run at the lowercase "dated", which is where the name ends.
PARTY = re.compile(
    # The lookahead after the suffix is load-bearing: without it "THIS AGREEMENT
    # is made on..." yields a party named "THIS AG", because "AG" is a legal form
    # and "AGREEMENT" begins with it. A suffix has to be a whole word.
    r"(?P<name>(?:[A-Z][\w&.'\-]*[ ,]+){0,5}"
    r"(?:Limited|Ltd|LLP|plc|PLC|GmbH|Inc\.?|LLC|SA|NV|AG|Corporation)(?=[\s,.)(“\"']|$))"
    r"(?P<middle>[^()]{0,220}?)"
    # "(the "Supplier")", "("Supplier")" and "(Supplier)" are all in use. The
    # optional "the" is not cosmetic: without it, the commonest of the three
    # spellings yields no parties at all.
    r"[(“\"']+\s*(?:the\s+)?[“\"']?"
    r"(?P<role>Supplier|Customer|Contractor|Client|Consultant|Vendor|Purchaser|Licensor|Licensee)"
    r"[)”\"']+",
)
REGISTRATION = re.compile(
    r"(?i)(?:registered (?:number|in [\w\s]+? under (?:number|HRB)?)|number|HRB|registration number)\s*"
    r"(?P<number>[A-Z]{0,3}\d{5,10})"
)
JURISDICTION_OF = re.compile(
    r"(?i)(?:incorporated in|registered in)\s+(?P<place>[A-Z][\w\s]+?)(?=\s+(?:with|under|and)\b|[,.])"
)
AUTO_RENEW = re.compile(r"(?i)renews? automatically|automatic(?:ally)? renew|shall renew")
RENEWAL_NOTICE = re.compile(
    r"(?i)notice of non-?renewal[^.]{0,80}?(?P<value>\w[\w\s-]*?\(\d+\)|\d+)\s*(?P<unit>days?|months?)"
)
CARVE_OUT = re.compile(
    r"(?i)nothing in this agreement limits liability|does not apply to liability|shall not limit liability|"
    r"save as set out in|subject to (?:section|article|clause)"
)
OBLIGATION = re.compile(r"(?i)\b(?:shall|must|will)\b")


class Extractor:
    """Extract one schema's fields from one parsed document."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.model_name = (
            settings.extraction.model if settings.extraction.provider != "rules" else "deterministic-rules"
        )

    # -- the public entry point ------------------------------------------------- #

    def extract_contract(self, document: Document, few_shot: list[dict[str, str]] | None = None) -> Extraction:
        started = time.perf_counter()
        fields: list[ExtractedField] = []
        with SpanIndex(document.path) as spans:
            fields.append(self._extract_parties(document, spans))
            for rule in CONTRACT_RULES:
                fields.append(self._extract_field(document, rule, spans, few_shot))
            fields.append(self._extract_auto_renew(document, spans))
            fields.append(self._extract_renewal_notice(document, spans))
            fields.append(self._extract_cap_carve_out(document, spans))
            fields.append(self._extract_obligations(document, spans))

        extraction = Extraction(
            extraction_id=f"ex_{uuid.uuid4().hex[:12]}",
            doc_id=document.doc_id,
            schema_name=CONTRACT_SCHEMA,
            schema_version=CONTRACT_VERSION,
            extractor_version=self.settings.extraction.extractor_version,
            prompt_version=self.settings.extraction.prompt_version,
            model_name=self.model_name,
            fields=fields,
            document_hash=document.document_hash,
            created_at=datetime.now(tz=UTC),
            seconds=round(time.perf_counter() - started, 4),
        )
        for item in fields:
            FIELDS.labels(schema=CONTRACT_SCHEMA, status=item.status.value).inc()
            if item.found:
                CONFIDENCE.observe(item.confidence)
        EXTRACT_SECONDS.observe(extraction.seconds)
        EXTRACTIONS.labels(schema=CONTRACT_SCHEMA, status=extraction.status.value).inc()
        log.info(
            "extracted",
            doc_id=document.doc_id,
            schema=CONTRACT_SCHEMA,
            found=sum(1 for item in fields if item.found),
            of=len(fields),
            mean_confidence=round(extraction.mean_confidence, 3),
        )
        return extraction

    # -- the generic rule path -------------------------------------------------- #

    def _candidates(
        self, document: Document, rule: FieldRule, hinted_only: bool = True
    ) -> tuple[list[TextBlock], bool]:
        """Blocks to search, and whether they came from a hinted clause.

        The boolean is not bookkeeping: "found in the clause where this belongs"
        and "found somewhere in the document" are different levels of evidence,
        and conflating them is how a liability figure lifted from an insurance
        clause gets stored as the liability cap.
        """
        blocks = [block for block in document.blocks if block.kind is not BlockKind.FOOTER]
        if rule.block_kinds:
            blocks = [block for block in blocks if block.kind.value in rule.block_kinds]
        if rule.page_hint:
            preferred = [block for block in blocks if block.page == rule.page_hint]
            blocks = preferred or blocks

        if not rule.clause_hints or not document.clauses or not hinted_only:
            return blocks, False

        hinted = [
            clause
            for clause in document.clauses
            if any(hint in f"{clause.heading} {clause.label}".lower() for hint in rule.clause_hints)
        ]
        if not hinted:
            return blocks, False
        inside = [block for block in blocks if _within_any(block, hinted)]
        return (inside, True) if inside else (blocks, False)

    def _extract_field(
        self,
        document: Document,
        rule: FieldRule,
        spans: SpanIndex,
        few_shot: list[dict[str, str]] | None = None,
    ) -> ExtractedField:
        # Two passes: the hinted clauses first, then the whole document. The hint
        # is a hint, not a filter, and treating it as a filter loses any field
        # stated somewhere other than where it "belongs".
        #
        # Not hypothetical. `effective_date` hints at the Term clause, but every
        # agreement in this corpus states its effective date in the *recital*
        # before Section 1 -- so a single hinted pass found the expiry date under
        # "Section 2. Term" and no effective date at all, in all three contracts.
        # The second pass finds it and pays the `outside_hinted_clause` penalty,
        # which is the honest outcome: the value is right, and the evidence for
        # it is weaker than it would have been in the expected place.
        patterns = rule.compiled()
        hits: list[tuple[int, TextBlock, re.Match[str]]] = []
        in_hinted = False
        for attempt in (True, False):
            blocks, in_hinted = self._candidates(document, rule, hinted_only=attempt)
            for pattern_index, pattern in enumerate(patterns):
                for block in blocks:
                    for match in pattern.finditer(block.text):
                        hits.append((pattern_index, block, match))
                if hits:
                    # Stop at the first pattern that matched anywhere: the
                    # patterns are ordered by explicitness, and a later, vaguer
                    # pattern matching elsewhere is not evidence against an
                    # explicit match.
                    break
            if hits:
                break

        if not hits:
            return ExtractedField(
                name=rule.name,
                value=None,
                status=FieldStatus.NEEDS_REVIEW if rule.required else FieldStatus.NOT_FOUND,
                reasons=["no passage in the document matched this field"] if rule.required else [],
                method=f"rules:{rule.name}",
            )

        parsed: list[tuple[Any, str, TextBlock, re.Match[str], str]] = []
        for _pattern_index, block, match in hits:
            raw = (match.groupdict().get("value") or match.group(0)).strip()
            unit = (match.groupdict().get("unit") or "").strip()
            value, how = self._parse(rule.kind, raw, unit)
            if value is not None:
                parsed.append((value, raw, block, match, how))
        if not parsed:
            return ExtractedField(
                name=rule.name,
                value=None,
                raw=(hits[0][2].groupdict().get("value") or hits[0][2].group(0))[:160],
                status=FieldStatus.NEEDS_REVIEW,
                reasons=[f"a passage matched but its value could not be read as {rule.kind.value}"],
                method=f"rules:{rule.name}",
            )

        value, raw, block, match, how = parsed[0]
        distinct = {_comparable(item[0]) for item in parsed}

        score = Score(base=rule.base_confidence)
        score.add("pattern_primary" if hits[0][0] == 0 else "pattern_fallback")
        if in_hinted:
            score.add("in_hinted_clause")
        elif rule.clause_hints and document.clauses:
            score.add("outside_hinted_clause")
        elif rule.clause_hints:
            score.add("no_clause_context")
        if how == "bracketed_figure":
            score.add("bracketed_figure")
        elif how == "words":
            score.add("words_only")
        if rule.page_hint and block.page == rule.page_hint:
            score.add("expected_page")
        if len(distinct) == 1:
            score.add("single_candidate")
        elif len(distinct) > 1:
            score.add("contradicted" if len(distinct) > 2 else "multiple_candidates")

        quote = _quote_for(block.text, match)
        anchor = self._anchor(document, block, quote, spans, score)
        return ExtractedField(
            name=rule.name,
            value=value,
            raw=raw[:200],
            confidence=score.value,
            anchor=anchor,
            status=FieldStatus.AUTO_ACCEPTED,
            reasons=score.reasons,
            method=f"rules:{rule.name}:{how}",
        )

    def _parse(self, kind: Kind, raw: str, unit: str) -> tuple[Any, str]:
        if kind is Kind.DATE:
            return parse_date(raw), "date"
        if kind is Kind.MONEY:
            money = parse_money(raw)
            if money is None:
                # "eight hundred and fifty thousand euros" with no figure. The
                # quantity parser can read the words; the currency comes from
                # the surrounding text.
                quantity, how = parse_quantity(raw)
                currency = _currency_in(raw)
                if quantity is not None and currency:
                    return Money(amount=float(quantity), currency=currency), how
                return None, "not_found"
            return money, "figure"
        if kind in {Kind.DURATION_DAYS, Kind.DURATION_HOURS, Kind.DURATION_MONTHS}:
            quantity, how = parse_quantity(raw)
            if quantity is None:
                return None, how
            if kind is Kind.DURATION_HOURS:
                return to_hours(quantity, unit or "hours"), how
            if kind is Kind.DURATION_MONTHS:
                return quantity, how
            return to_days(quantity, unit or "days"), how
        if kind is Kind.INTEGER:
            quantity, how = parse_quantity(raw)
            return quantity, how
        if kind is Kind.JURISDICTION:
            return _tidy_place(raw), "text"
        if kind is Kind.BOOLEAN:
            return True, "presence"
        return " ".join(raw.split())[:200], "text"

    def _anchor(
        self,
        document: Document,
        block: TextBlock,
        quote: str,
        spans: SpanIndex,
        score: Score,
    ) -> Anchor:
        """Build the anchor, preferring a span box to the paragraph box."""
        clause = clause_containing(document.clauses, block.page, block.bbox)
        bbox: BBox | None = spans.locate(block.page, quote)
        if bbox is not None:
            score.add("span_anchored")
        else:
            score.add("block_anchored_only")
            bbox = block.bbox
        return Anchor(
            doc_id=document.doc_id,
            page=block.page,
            bbox=bbox,
            quote=quote,
            clause_label=clause.label if clause else "",
            clause_id=clause.clause_id if clause else "",
            block_ids=(block.block_id,),
        )

    # -- the fields that need more than one pattern ------------------------------ #

    def _extract_parties(self, document: Document, spans: SpanIndex) -> ExtractedField:
        """Parties, with roles, registration numbers and jurisdictions.

        Its own method because a party is a record rather than a value, and
        because the recital that names the parties is one long sentence in which
        every piece has to be associated with the right side. Matching each
        party's name, role and number independently and zipping them together
        would swap them the moment a document introduces the customer first.
        """
        recitals = [
            block
            for block in document.blocks[:8]
            if block.page == 1 and block.kind is BlockKind.BODY and len(block.text) > 80
        ]
        parties: list[dict[str, str]] = []
        source: TextBlock | None = None
        for block in recitals:
            for match in PARTY.finditer(block.text):
                middle = match.group("middle") or ""
                registration = REGISTRATION.search(middle)
                place = JURISDICTION_OF.search(middle)
                parties.append(
                    {
                        "name": _tidy_party_name(match.group("name")),
                        "role": match.group("role"),
                        "registration_number": registration.group("number") if registration else "",
                        "jurisdiction_of_incorporation": _tidy_place(place.group("place")) if place else "",
                    }
                )
                source = source or block
            if parties:
                break

        if not parties or source is None:
            return ExtractedField(
                name="parties",
                value=None,
                status=FieldStatus.NEEDS_REVIEW,
                reasons=["the parties could not be identified from the recitals"],
                method="rules:parties",
            )

        score = Score(base=0.9)
        score.add("pattern_primary")
        score.add("expected_page")
        # Two parties is the overwhelming norm. One means the pattern probably
        # matched only the first; three or more means it matched something that
        # is not a party.
        if len(parties) == 2:
            score.add("single_candidate")
        else:
            score.add("multiple_candidates")
        if all(party["registration_number"] for party in parties):
            score.add("defined_term_nearby")

        quote = " ".join(source.text.split())[:240]
        anchor = self._anchor(document, source, quote, spans, score)
        return ExtractedField(
            name="parties",
            value=parties,
            raw=quote[:200],
            confidence=score.value,
            anchor=anchor,
            reasons=score.reasons,
            method="rules:parties",
        )

    def _extract_auto_renew(self, document: Document, spans: SpanIndex) -> ExtractedField:
        return self._presence_field(
            document,
            spans,
            name="auto_renews",
            pattern=AUTO_RENEW,
            hints=("term", "duration"),
            base=0.88,
        )

    def _extract_cap_carve_out(self, document: Document, spans: SpanIndex) -> ExtractedField:
        """Whether the liability cap has carve-outs.

        Extracted separately from the cap itself, because the two together are
        the answer to "what is our exposure" and the cap alone is misleading.
        Almost every agreement carves out death, personal injury and fraud; a
        register showing a GBP 1,200,000 cap with no note that some liabilities
        are uncapped invites exactly the wrong conclusion.
        """
        return self._presence_field(
            document,
            spans,
            name="liability_cap_excluded",
            pattern=CARVE_OUT,
            hints=("limitation of liability", "liability"),
            base=0.85,
        )

    def _presence_field(
        self,
        document: Document,
        spans: SpanIndex,
        *,
        name: str,
        pattern: re.Pattern[str],
        hints: tuple[str, ...],
        base: float,
    ) -> ExtractedField:
        """A boolean field: present means True, absent means False, not unknown.

        Absence is a real answer here and is recorded with a lower confidence:
        "no auto-renewal clause was found" is usually right and occasionally
        means the clause was worded in a way the pattern missed, which is
        exactly what the confidence is for.
        """
        rule = FieldRule(name=name, kind=Kind.BOOLEAN, clause_hints=hints, base_confidence=base)
        blocks, in_hinted = self._candidates(document, rule)
        for block in blocks:
            match = pattern.search(block.text)
            if not match:
                continue
            score = Score(base=base)
            score.add("pattern_primary")
            score.add("in_hinted_clause" if in_hinted else "outside_hinted_clause")
            quote = _quote_for(block.text, match)
            anchor = self._anchor(document, block, quote, spans, score)
            return ExtractedField(
                name=name,
                value=True,
                raw=quote[:200],
                confidence=score.value,
                anchor=anchor,
                reasons=score.reasons,
                method=f"rules:{name}:presence",
            )
        return ExtractedField(
            name=name,
            value=False,
            confidence=0.7,
            reasons=["no passage matched, so this is recorded as absent rather than unknown"],
            method=f"rules:{name}:absence",
        )

    def _extract_renewal_notice(self, document: Document, spans: SpanIndex) -> ExtractedField:
        rule = FieldRule(
            name="renewal_notice_days",
            kind=Kind.DURATION_DAYS,
            patterns=[RENEWAL_NOTICE.pattern],
            clause_hints=("term", "duration"),
            base_confidence=0.85,
        )
        return self._extract_field(document, rule, spans)

    def _extract_obligations(self, document: Document, spans: SpanIndex) -> ExtractedField:
        """The obligation sentences, from the clause that holds them.

        Sentence-level, and capped. The full list of every "shall" in an
        agreement is not a summary, it is the agreement — and a field whose
        value is the whole document tells a reader nothing.
        """
        obligations: list[str] = []
        source: TextBlock | None = None
        hinted = [
            clause
            for clause in document.clauses
            if any(hint in f"{clause.heading} {clause.label}".lower() for hint in ("obligation", "key obligations"))
        ]
        blocks = (
            [block for block in document.blocks if _within_any(block, hinted)]
            if hinted
            else [block for block in document.blocks if OBLIGATION.search(block.text)]
        )
        for block in blocks:
            for sentence in re.split(r"(?<=[.;])\s+", block.text):
                if OBLIGATION.search(sentence) and 40 < len(sentence) < 400:
                    obligations.append(" ".join(sentence.split()))
                    source = source or block
            if len(obligations) >= 6:
                break

        if not obligations or source is None:
            return ExtractedField(
                name="key_obligations",
                value=[],
                confidence=0.6,
                reasons=["no obligation sentences were identified"],
                method="rules:key_obligations",
            )
        score = Score(base=0.8)
        score.add("pattern_primary")
        score.add("in_hinted_clause" if hinted else "outside_hinted_clause")
        quote = obligations[0][:240]
        anchor = self._anchor(document, source, quote, spans, score)
        return ExtractedField(
            name="key_obligations",
            value=obligations[:6],
            raw=quote[:200],
            confidence=score.value,
            anchor=anchor,
            reasons=score.reasons,
            method="rules:key_obligations",
        )


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #


def _within_any(block: TextBlock, clauses: list[Clause]) -> bool:
    return any(
        clause.page == block.page and clause.bbox.top - 1.0 <= block.bbox.top <= clause.bbox.bottom + 1.0
        for clause in clauses
    )


def _quote_for(text: str, match: re.Match[str]) -> str:
    """The sentence containing the match, not the match itself.

    A quote of "GBP 1,200,000" is not checkable — the number appears three times
    in a long agreement. The sentence around it is what a reviewer needs to see
    to agree, and it is what makes the anchor re-findable after a re-render.

    The `-1` case is handled explicitly and not by arithmetic. `rfind` returning
    -1 means *no preceding sentence*, and `-1 + 2` is 1: every value in the first
    sentence of a block was quoted with its first character missing — "his
    Statement of Work expires on…", ".1 Either party may bring…". Nothing caught
    it, because verification searches for the quote as a substring of the page
    and a quote missing its first character is still a substring. A citation that
    silently misquotes the document is the failure this system is for.
    """
    start, end = match.span()
    previous = text.rfind(". ", 0, start)
    left = previous + 2 if previous != -1 else 0
    right = text.find(". ", end)
    right = len(text) if right == -1 else right + 1
    return " ".join(text[left:right].split())[:300]


def _comparable(value: Any) -> Any:
    """Normalise a value so two spellings of the same thing compare equal.

    Without this, "England and Wales" and "England and Wales " count as
    contradicting each other and every jurisdiction field is penalised for a
    trailing space.
    """
    if isinstance(value, Money):
        return (round(value.amount, 2), value.currency)
    if isinstance(value, str):
        return " ".join(value.split()).lower()
    if isinstance(value, list):
        return tuple(_comparable(item) for item in value) if value else ()
    if isinstance(value, dict):
        return tuple(sorted((key, _comparable(item)) for key, item in value.items()))
    return value


_CURRENCY_WORDS = {
    "pound": "GBP",
    "pounds": "GBP",
    "sterling": "GBP",
    "gbp": "GBP",
    "£": "GBP",
    "euro": "EUR",
    "euros": "EUR",
    "eur": "EUR",
    "€": "EUR",
    "dollar": "USD",
    "dollars": "USD",
    "usd": "USD",
    "$": "USD",
}


def _currency_in(text: str) -> str:
    lowered = text.lower()
    for token, code in _CURRENCY_WORDS.items():
        if token in lowered:
            return code
    return ""


# Words that introduce a party rather than being part of its name. They are
# capitalised in the drafting convention ("THIS AGREEMENT is made BETWEEN X
# GmbH"), so a pattern keyed on capitalisation picks them up: "BETWEEN
# Brightline Systems GmbH" is not a company.
_NAME_PREFIX = re.compile(r"(?i)^(?:between|and|this|whereas|by and between|dated|among)\s+")


def _tidy_party_name(raw: str) -> str:
    name = " ".join(raw.split()).strip(" ,")
    previous = ""
    while name != previous:
        previous = name
        name = _NAME_PREFIX.sub("", name).strip(" ,")
    return name


_PLACE_NOISE = re.compile(r"(?i)\b(and any dispute arising out of it|the parties|have exclusive jurisdiction)\b")


def _tidy_place(text: str) -> str:
    cleaned = _PLACE_NOISE.sub("", " ".join(text.split())).strip(" ,.;")
    return cleaned[:80]
