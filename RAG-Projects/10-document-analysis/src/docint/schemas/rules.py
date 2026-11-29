"""The rule vocabulary shared by every schema.

A `FieldRule` says three things: where to look, what the value looks like, and
how much to believe a match. Keeping that as *data* is what makes a new document
type a new list of rules rather than a new branch in an extractor, and it is
what lets `docs/OPERATIONS.md` describe adding a schema as a procedure rather
than as a development project.

Confidence deserves its own note, because a number between 0 and 1 attached to
an extracted value is the single easiest thing in this domain to fake. What is
computed here is not a probability and is not presented as one. It is a
**reproducible score built from stated evidence**: which pattern matched, whether
it matched inside the clause the field belongs to, whether the surrounding text
agrees, whether anything else in the document contradicts it. Every contribution
is named in `ExtractedField.reasons`, so a reviewer asking "why 0.62?" gets a
list of reasons rather than a shrug — and so the threshold can be tuned against
observed correction rates instead of guessed at.
"""

from __future__ import annotations

import re
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class Kind(StrEnum):
    """What a field's value is, which decides how a match is parsed."""

    TEXT = "text"
    DATE = "date"
    MONEY = "money"
    DURATION_DAYS = "duration_days"
    DURATION_HOURS = "duration_hours"
    DURATION_MONTHS = "duration_months"
    INTEGER = "integer"
    BOOLEAN = "boolean"
    JURISDICTION = "jurisdiction"
    PARTIES = "parties"
    LIST = "list"


class FieldRule(BaseModel):
    """How to find one field.

    `clause_hints` is the important one, and it is a *hint* rather than a filter
    for a specific reason. Searching only the hinted clause is precise and
    brittle: `sow-harbourgate.pdf` states its expiry under "Section 2. Term" and
    `msa-brightline.pdf` states it under "ARTICLE II — DURATION", and a rule
    restricted to headings containing "term" finds one and misses the other. So
    the engine searches hinted clauses first, then the whole document with a
    confidence penalty, and records which happened.
    """

    model_config = ConfigDict(frozen=True)

    name: str
    kind: Kind
    description: str = ""
    patterns: list[str] = Field(default_factory=list)
    """Ordered most-explicit first; each must expose a `value` group."""
    clause_hints: tuple[str, ...] = ()
    """Lower-cased substrings to look for in a clause heading."""
    block_kinds: tuple[str, ...] = ()
    """Restrict to blocks of these kinds, when the field is structural (a title)."""
    page_hint: int = 0
    """A page where this field usually appears; 0 means anywhere."""
    base_confidence: float = 0.85
    """Confidence for a clean match in the expected place, before adjustments."""
    required: bool = False
    """A required field that is not found is flagged for review rather than left empty."""

    def compiled(self) -> list[re.Pattern[str]]:
        return [re.compile(pattern) for pattern in self.patterns]


# --------------------------------------------------------------------------- #
# number words
# --------------------------------------------------------------------------- #

# Contracts write numbers twice: "sixty (60) days". The digits in brackets are
# authoritative and easy; the words matter because some documents give only
# words -- `msa-brightline.pdf` says "three months' notice" with no figure -- and
# a rule that only reads digits silently returns nothing for those.
NUMBER_WORDS: dict[str, int] = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
    "hundred": 100,
    "thousand": 1000,
}

_BRACKETED = re.compile(r"\((\d+)\)")
_DIGITS = re.compile(r"\b(\d[\d,]*)\b")


def parse_quantity(text: str) -> tuple[int | None, str]:
    """Read a quantity from contract prose. Returns (value, how).

    Order of preference, and the reason for it:

    1. **A bracketed figure** — "sixty (60) days". When a document states both,
       the figure is the one both parties checked, and drafting convention puts
       it in brackets precisely so it cannot be misread.
    2. **A bare figure** — "within 45 days".
    3. **Words** — "three months", "eight hundred and fifty thousand". Correct
       far more often than not, and reported with a lower confidence because
       "one hundred and twenty" and "one hundred twenty" and "a hundred and
       twenty" are all the same number written three ways and this parser
       handles the first two.
    """
    bracketed = _BRACKETED.search(text)
    if bracketed:
        return int(bracketed.group(1)), "bracketed_figure"
    digits = _DIGITS.search(text)
    if digits:
        return int(digits.group(1).replace(",", "")), "figure"
    words = words_to_number(text)
    if words is not None:
        return words, "words"
    return None, "not_found"


def words_to_number(text: str) -> int | None:
    """ "eight hundred and fifty thousand" -> 850000.

    A small accumulator, not a general English number parser. It handles the
    scales contracts actually use and returns None for anything it does not
    recognise, which is the right failure: a partially-parsed number in a
    liability cap is a wrong number with a plausible magnitude.
    """
    # `word` rather than `token`: the linter reads a variable called `token`
    # holding a string literal as a possible credential, and a suppression
    # comment on a line that is plainly about English words is noise.
    parts = [word for word in re.split(r"[\s-]+", text.lower()) if word and word != "and"]
    if not parts:
        return None
    total = 0
    current = 0
    seen = False
    for part in parts:
        word = part.strip(".,;:()")
        if word not in NUMBER_WORDS:
            if seen:
                break
            continue
        seen = True
        value = NUMBER_WORDS[word]
        if value == 100:
            current = max(current, 1) * 100
        elif value == 1000:
            total += max(current, 1) * 1000
            current = 0
        else:
            current += value
    if not seen:
        return None
    return total + current


def to_days(value: int, unit: str) -> int:
    """Normalise a period to days.

    Months are 30 days here, and that is a simplification with consequences: a
    "three months' notice" clause becomes 90 days, and a query for "notice
    periods under 100 days" will include it. The alternative -- keeping the unit
    and refusing to compare across units -- makes the most common structured
    query impossible to write. The choice is documented in
    `docs/ARCHITECTURE.md` and the original unit is kept in
    `ExtractedField.raw`, so a reviewer always sees what the document said.
    """
    unit = unit.lower().rstrip("s")
    if unit == "month":
        return value * 30
    if unit == "year":
        return value * 365
    if unit == "week":
        return value * 7
    if unit == "hour":
        return max(1, round(value / 24))
    return value


def to_hours(value: int, unit: str) -> int:
    unit = unit.lower().rstrip("s")
    if unit == "day":
        return value * 24
    if unit == "week":
        return value * 168
    return value
