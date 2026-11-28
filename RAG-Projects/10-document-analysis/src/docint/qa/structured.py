"""Structured questions, answered by querying extracted data.

The distinction this module exists to enforce: *"list all contracts with a
termination notice shorter than thirty days"* is a **predicate over a table**,
not a retrieval problem. Answering it by embedding the question and searching
text would return the contracts that *talk about* notice periods, ranked by
similarity — which is a different set, silently, and the omissions are invisible.
In a compliance context that is not a quality issue, it is a wrong answer with a
citation attached.

So: a small set of recognised question shapes, each compiled to SQL over the
`fields` table, each returning rows that still carry their anchors. When nothing
matches a recognised shape the caller is told so and falls back to retrieval —
explicitly, with `source` on the answer saying which path ran, because a reader
needs to know whether they are looking at a complete result or a relevant one.

Deliberately not a natural-language-to-SQL translator. That is a much larger
system with a much worse failure mode: a subtly wrong `WHERE` clause produces a
confident, plausible, incomplete answer, and nobody can tell by reading it. A
fixed set of shapes can only fail by not matching, which is a failure the caller
sees.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from docint.logging_setup import get_logger
from docint.models import Answer, Citation
from docint.settings import Settings
from docint.store import Store
from docint.telemetry import ANSWERS

log = get_logger(__name__)

NUMBER = r"(?P<number>\d[\d,]*(?:\.\d+)?)"
COMPARATOR = (
    r"(?P<comparator>shorter than|less than|under|below|fewer than"
    r"|longer than|more than|over|above|greater than|exactly|equal to)"
)

# Field synonyms, so a question can use the words a lawyer uses rather than the
# column names a schema uses.
FIELD_WORDS: dict[str, tuple[str, ...]] = {
    "termination_notice_days": ("termination notice", "notice period", "notice to terminate", "notice"),
    "cure_period_days": ("cure period", "remedy period", "time to remedy"),
    "payment_terms_days": ("payment terms", "payment period", "invoice terms", "days to pay"),
    "liability_cap": ("liability cap", "cap on liability", "liability limit", "limitation of liability"),
    "charges_cap": ("charges cap", "cap on charges", "fee cap", "spend cap"),
    "insurance_requirement": ("insurance", "insurance requirement", "professional indemnity"),
    "data_breach_notice_hours": ("breach notification", "data breach notice", "breach notice"),
    "effective_date": ("effective date", "start date", "commencement date"),
    "expiry_date": ("expiry", "expiry date", "end date", "termination date"),
    "governing_law": ("governing law", "applicable law"),
    "jurisdiction": ("jurisdiction", "courts"),
    "auto_renews": ("auto renewal", "automatic renewal", "auto-renews", "renews automatically"),
    "liability_cap_excluded": ("carve out", "carve-out", "uncapped liability", "excluded liability"),
}

LESS = {"shorter than", "less than", "under", "below", "fewer than"}
MORE = {"longer than", "more than", "over", "above", "greater than"}


@dataclass
class Shape:
    """One recognised question shape and the query it compiles to."""

    name: str
    pattern: re.Pattern[str]
    description: str
    example: str


SHAPES: list[Shape] = [
    Shape(
        name="numeric_comparison",
        pattern=re.compile(rf"(?i)(?P<field>[\w\s-]+?)\s+(?:is\s+|of\s+)?{COMPARATOR}\s+{NUMBER}"),
        description="A field compared to a number.",
        example="which contracts have a termination notice shorter than 30 days",
    ),
    Shape(
        name="field_equals_text",
        # Two spellings of the same question, because both are what people type:
        # "which contracts have governing law Germany" and "which contracts are
        # governed by the laws of Germany". Without the second, the commoner
        # phrasing silently fell through to retrieval and returned the contracts
        # that *mention* German law rather than those governed by it.
        pattern=re.compile(
            r"(?i)(?:(?P<field>governing law|jurisdiction|applicable law|courts)\s+(?:is|of|in)\s+(?P<text>[\w\s]+?)"
            r"|(?P<field2>governed by|subject to)\s+the laws? of\s+(?P<text2>[\w\s]+?))(?:\?|$)"
        ),
        description="A text field matching a value.",
        example="which contracts are governed by the laws of Germany",
    ),
    Shape(
        name="boolean_field",
        pattern=re.compile(
            r"(?i)(?:which|list|show|any)[\w\s]*?(?P<field>auto[- ]?renew\w*|carve[- ]?outs?|uncapped liability)"
        ),
        description="A boolean field that is true.",
        example="which contracts auto-renew",
    ),
    Shape(
        name="list_field",
        pattern=re.compile(
            r"(?i)(?:list|show|what (?:is|are)|give me)\s+(?:the\s+)?"
            r"(?P<field>[\w\s-]{3,40}?)\s+(?:for|of|in)\s+(?:all|every|each)\b"
        ),
        description="One field across every document.",
        example="list the liability cap for every contract",
    ),
    Shape(
        name="needs_review",
        pattern=re.compile(r"(?i)(?:needs?|awaiting|pending|flagged for)\s+(?:human\s+)?review"),
        description="Everything currently in the review queue.",
        example="what is awaiting review",
    ),
]


def recognise(question: str) -> tuple[Shape, re.Match[str]] | None:
    for shape in SHAPES:
        match = shape.pattern.search(question)
        if match:
            return shape, match
    return None


def field_for(words: str) -> str:
    """Map the words in a question to a field name.

    Longest synonym first: "notice" is a synonym for `termination_notice_days`
    and also a substring of "data breach notice", so a shortest-first match
    sends "breach notice" to the wrong field — and the answer looks right.
    """
    lowered = " ".join(words.lower().split())
    best = ""
    best_length = 0
    for name, synonyms in FIELD_WORDS.items():
        for synonym in synonyms:
            if synonym in lowered and len(synonym) > best_length:
                best, best_length = name, len(synonym)
    return best


class StructuredQuery:
    """Answer a structured question from the store, with citations."""

    def __init__(self, settings: Settings, store: Store) -> None:
        self.settings = settings
        self.store = store

    def answer(self, question: str) -> Answer | None:
        """An `Answer` when the question is a recognised shape, else None.

        None rather than a guess. A caller that gets None falls back to
        retrieval and says so; a caller handed a half-understood SQL result
        cannot tell.
        """
        found = recognise(question)
        if not found:
            return None
        shape, match = found
        handler = getattr(self, f"_{shape.name}")
        answer: Answer | None = handler(question, match)
        if answer is not None:
            ANSWERS.labels(source="structured", outcome="answered" if answer.rows else "empty").inc()
        return answer

    # -- the shapes ------------------------------------------------------------- #

    def _numeric_comparison(self, question: str, match: re.Match[str]) -> Answer | None:
        name = field_for(match.group("field"))
        if not name:
            return None
        comparator = match.group("comparator").lower()
        number = float(match.group("number").replace(",", ""))
        rows = [row for row in self.store.field_rows(name) if row.get("value_number") is not None]
        if comparator in LESS:
            kept = [row for row in rows if float(row["value_number"]) < number]
            phrasing = f"below {number:,.0f}"
        elif comparator in MORE:
            kept = [row for row in rows if float(row["value_number"]) > number]
            phrasing = f"above {number:,.0f}"
        else:
            kept = [row for row in rows if abs(float(row["value_number"]) - number) < 1e-9]
            phrasing = f"equal to {number:,.0f}"

        # A cap of "1,200,000" and a cap of "850,000" are not comparable when one
        # is sterling and the other euros. The comparison is still performed --
        # refusing would make the commonest question unanswerable -- but the
        # answer says so, because a reader comparing across currencies needs to
        # know they are doing it.
        currencies = {_currency_of(row) for row in kept} - {""}
        caveat = (
            f" Note: the matching values are in {', '.join(sorted(currencies))}; amounts in different "
            "currencies are compared numerically only."
            if len(currencies) > 1
            else ""
        )
        return self._rows_to_answer(
            question,
            name,
            kept,
            f"{len(kept)} of {len(rows)} document(s) have {name.replace('_', ' ')} {phrasing}.{caveat}",
        )

    def _field_equals_text(self, question: str, match: re.Match[str]) -> Answer | None:
        groups = match.groupdict()
        # "governed by the laws of X" names no field explicitly; it means the
        # governing law.
        field_words = groups.get("field") or ("governing law" if groups.get("field2") else "")
        name = field_for(field_words)
        wanted = " ".join((groups.get("text") or groups.get("text2") or "").lower().split()).strip(" ?.")
        if not name or not wanted:
            return None
        rows = [
            row
            for row in self.store.field_rows(name)
            if row.get("value_text") and wanted in str(row["value_text"]).lower()
        ]
        return self._rows_to_answer(
            question, name, rows, f"{len(rows)} document(s) have {name.replace('_', ' ')} matching '{wanted}'."
        )

    def _boolean_field(self, question: str, match: re.Match[str]) -> Answer | None:
        name = field_for(match.group("field"))
        if not name:
            return None
        rows = [row for row in self.store.field_rows(name) if (row.get("value_number") or 0) > 0]
        return self._rows_to_answer(
            question, name, rows, f"{len(rows)} document(s) have {name.replace('_', ' ')} true."
        )

    def _list_field(self, question: str, match: re.Match[str]) -> Answer | None:
        name = field_for(match.group("field"))
        if not name:
            return None
        rows = self.store.field_rows(name)
        return self._rows_to_answer(question, name, rows, f"{name.replace('_', ' ')} across {len(rows)} document(s).")

    def _needs_review(self, question: str, match: re.Match[str]) -> Answer:
        rows = self.store.review_queue()
        lines = [
            f"{row['doc_id']}.{row['name']} = {row.get('value_text') or row.get('value_json')} "
            f"(confidence {float(row['confidence']):.2f})"
            for row in rows
        ]
        text = (
            f"{len(rows)} field(s) are awaiting human review.\n" + "\n".join(f"  - {line}" for line in lines)
            if rows
            else "Nothing is awaiting review."
        )
        return Answer(
            question=question,
            text=text,
            source="structured",
            rows=[_row_payload(row) for row in rows],
            citations=[Citation.from_anchor(anchor) for row in rows if (anchor := Store.anchor_from_row(row))],
        )

    # -- shared ------------------------------------------------------------------- #

    def _rows_to_answer(self, question: str, name: str, rows: list[dict[str, Any]], headline: str) -> Answer:
        """Render rows, each with its own citation.

        Every row keeps its anchor, so a structured result is as citable as a
        retrieved passage: the reader can open the PDF at the page and see the
        sentence the number came from. A structured answer without citations
        would be a table nobody can check.
        """
        lines = []
        citations: list[Citation] = []
        for row in sorted(rows, key=lambda item: str(item["doc_id"])):
            anchor = Store.anchor_from_row(row)
            value = row.get("value_text") or row.get("value_json")
            marker = anchor.citation if anchor else "[no anchor]"
            lines.append(f"  - {row['doc_id']}: {value} {marker}")
            if anchor:
                citations.append(Citation.from_anchor(anchor))
        text = headline + ("\n" + "\n".join(lines) if lines else "")
        return Answer(
            question=question,
            text=text,
            source="structured",
            rows=[_row_payload(row) for row in rows],
            citations=citations,
        )


def _row_payload(row: dict[str, Any]) -> dict[str, Any]:
    value_json = row.get("value_json")
    return {
        "doc_id": row.get("doc_id"),
        "field": row.get("name"),
        "value": json.loads(str(value_json)) if value_json else None,
        "confidence": row.get("confidence"),
        "status": row.get("status"),
        "page": row.get("page"),
        "clause": row.get("clause_label"),
        "quote": row.get("quote"),
    }


def _currency_of(row: dict[str, Any]) -> str:
    text = str(row.get("value_text") or "")
    for code in ("GBP", "EUR", "USD"):
        if code in text:
            return code
    return ""


def describe_shapes() -> list[dict[str, str]]:
    """The recognised shapes, for `di shapes` and for the documentation.

    Published because a user who does not know which questions get the
    structured path will not know when they are reading a complete answer and
    when they are reading a relevant one.
    """
    return [{"shape": shape.name, "description": shape.description, "example": shape.example} for shape in SHAPES]
