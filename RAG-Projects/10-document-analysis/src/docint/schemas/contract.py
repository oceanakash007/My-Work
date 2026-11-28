"""The contract extraction schema, and the rules that populate it.

Two layers, deliberately separate:

* `Contract` — the **shape** of the answer. A plain pydantic model with typed
  fields, which is what a structured query runs against and what a downstream
  system consumes. It knows nothing about PDFs.
* `RULES` — **how** each field is found: which clause headings to look in, what
  the value looks like, and what makes a match more or less believable. Data,
  not code, so adding a field is an entry in a list and adding a document type
  is a new module (see `docs/OPERATIONS.md`).

The field list is not arbitrary. Every one of these is a question a lawyer or a
contract manager asks of an agreement they have not read: who are the parties,
when does it start, when does it end, how do I get out of it, how much can I
lose, whose law applies, what did we promise. A schema built from what is easy
to extract rather than from what is asked is a schema nobody queries.
"""

from __future__ import annotations

from datetime import date

from pydantic import BaseModel, ConfigDict, Field

from docint.models import Money
from docint.schemas.rules import FieldRule, Kind

# The shape of a quantity in contract prose, shared by every duration rule.
# Three alternatives, in order: "sixty (60)", a bare "45", and words alone
# ("three months' notice", which is how `msa-brightline.pdf` states its notice
# period and which a digits-only pattern silently returns nothing for).
QUANTITY = r"\w+[\w\s-]*?\(\d+\)|\d+|[a-z]+(?:[\s-][a-z]+){0,3}"

SCHEMA_NAME = "contract"
SCHEMA_VERSION = "1"


class Party(BaseModel):
    """A contracting party, with the identifiers that make it findable.

    `registration_number` matters more than it looks: two companies routinely
    share a trading name, and a structured query joining a contract set to a
    supplier master list on name alone will mis-match. The registration number
    is the join key a real integration uses.
    """

    model_config = ConfigDict(frozen=True)

    name: str
    role: str = ""
    """As the document defines it: "Supplier", "Customer", "Contractor", "Client"."""
    registration_number: str = ""
    jurisdiction_of_incorporation: str = ""


class Contract(BaseModel):
    """The structured view of an agreement.

    Every field is optional. A schema that requires a field it cannot always
    find forces the extractor to guess, and a guess in a contract register is
    worse than a gap: a gap gets investigated, a guess gets relied on.
    """

    doc_id: str
    document_type: str = ""
    """"Master Services Agreement", "Statement of Work", "Services Agreement"."""
    parties: list[Party] = Field(default_factory=list)
    effective_date: date | None = None
    expiry_date: date | None = None
    initial_term_months: int | None = None
    auto_renews: bool | None = None
    renewal_notice_days: int | None = None
    termination_notice_days: int | None = None
    """Notice required to terminate for convenience, in days."""
    cure_period_days: int | None = None
    """Days to remedy a material breach before the other side may terminate."""
    liability_cap: Money | None = None
    liability_cap_excluded: bool | None = None
    """True when the agreement carves out uncapped liabilities (it almost always does)."""
    payment_terms_days: int | None = None
    charges_cap: Money | None = None
    governing_law: str = ""
    jurisdiction: str = ""
    data_breach_notice_hours: int | None = None
    insurance_requirement: Money | None = None
    key_obligations: list[str] = Field(default_factory=list)


# The rules. Read `clause_hints` as "look here first", not "look here only":
# `extract/engine.py` searches hinted clauses first and falls back to the whole
# document with a confidence penalty, because a document that numbers its
# clauses differently is a normal event rather than a failure.
RULES: list[FieldRule] = [
    FieldRule(
        name="document_type",
        kind=Kind.TEXT,
        description="The kind of agreement, as the document titles itself.",
        patterns=[
            r"(?i)\b(master services agreement|services agreement|statement of work(?: no\.? ?\d+)?|"
            r"consultancy agreement|licence agreement|license agreement|deed of variation)\b"
        ],
        block_kinds=("title", "heading"),
        page_hint=1,
        base_confidence=0.95,
    ),
    FieldRule(
        name="effective_date",
        kind=Kind.DATE,
        description="The date the agreement takes effect.",
        patterns=[
            # Ordered by how explicit the wording is. The first pattern names
            # the defined term and is almost always right; the last is a bare
            # "made on" and is right often enough to be worth trying with a
            # lower confidence.
            r"(?i)(?:as of|dated|effective (?:as of|from)|takes effect on|effect on)\s+(?P<value>\d{1,2}\s+\w+\s+\d{4})"
            r'[^.]{0,40}?"?Effective Date"?',
            r'(?i)"Effective Date"\s*\)?\s*(?:means|is)?\s*(?P<value>\d{1,2}\s+\w+\s+\d{4})',
            r"(?i)(?:is entered into as of|entered into on|is made on|made on|takes effect on)\s+"
            r"(?P<value>\d{1,2}\s+\w+\s+\d{4})",
            r"(?i)(?:commenc\w+ on|effect on)\s+(?P<value>\d{1,2}\s+\w+\s+\d{4})",
        ],
        clause_hints=("term", "duration", "commencement"),
        page_hint=1,
        base_confidence=0.9,
    ),
    FieldRule(
        name="expiry_date",
        kind=Kind.DATE,
        description="The date the initial term ends.",
        patterns=[
            r"(?i)(?:continues until|expires on|expiry date is|until)\s+(?P<value>\d{1,2}\s+\w+\s+\d{4})",
            r"(?i)(?:ends on|terminates on)\s+(?P<value>\d{1,2}\s+\w+\s+\d{4})",
        ],
        clause_hints=("term", "duration", "ending"),
        base_confidence=0.88,
    ),
    FieldRule(
        name="termination_notice_days",
        kind=Kind.DURATION_DAYS,
        description="Notice required to terminate for convenience.",
        patterns=[
            r"(?i)terminate[^.]{0,120}?(?:not less than\s+)?(?P<value>"
            + QUANTITY
            + r")\s*(?P<unit>days?|months?)[^.]{0,40}?notice",
            r"(?i)(?:gives?|giving)[^.]{0,90}?(?P<value>"
            + QUANTITY
            + r")\s*(?P<unit>days?|months?)['\u2019]?\s*notice",
            r"(?i)notice period of\s+(?P<value>" + QUANTITY + r")\s*(?P<unit>days?|months?)",
        ],
        clause_hints=("termination", "ending this agreement", "term"),
        base_confidence=0.85,
    ),
    FieldRule(
        name="cure_period_days",
        kind=Kind.DURATION_DAYS,
        description="Days to remedy a material breach.",
        patterns=[
            r"(?i)(?:remedy|rectify|cure)[^.]{0,80}?within\s+(?P<value>" + QUANTITY + r")\s*(?P<unit>days?|months?)",
        ],
        clause_hints=("termination",),
        base_confidence=0.85,
    ),
    FieldRule(
        name="liability_cap",
        kind=Kind.MONEY,
        description="The aggregate cap on each party's liability.",
        patterns=[
            r"(?i)(?:aggregate liability|total liability|maximum aggregate liability|liability[^.]{0,60}?)"
            r"[^.]{0,160}?(?:shall not exceed|is limited to|limited to)\s*(?P<value>[^.;]{3,80})",
            r"(?i)(?:shall not exceed|is limited to)\s*(?P<value>(?:GBP|EUR|USD|£|€|\$)\s?[\d,]+)",
        ],
        clause_hints=("limitation of liability", "liability"),
        base_confidence=0.85,
    ),
    FieldRule(
        name="charges_cap",
        kind=Kind.MONEY,
        description="A cap on total charges, where one is stated.",
        patterns=[
            r"(?i)(?:total charges|aggregate fees|charges under this agreement|fees payable)"
            r"[^.]{0,120}?(?:shall not exceed|not exceed)\s*(?P<value>[^.;]{3,60})",
        ],
        clause_hints=("charges", "fees", "payment"),
        base_confidence=0.82,
    ),
    FieldRule(
        name="payment_terms_days",
        kind=Kind.DURATION_DAYS,
        description="Days to pay an invoice.",
        patterns=[
            r"(?i)(?:invoices? (?:are|is) payable|payable|settle each invoice|pay each invoice)"
            r"[^.]{0,60}?within\s+(?P<value>" + QUANTITY + r")\s*(?P<unit>days?|months?)",
        ],
        clause_hints=("charges", "payment", "fees"),
        base_confidence=0.85,
    ),
    FieldRule(
        name="governing_law",
        kind=Kind.JURISDICTION,
        description="The law that governs the agreement.",
        patterns=[
            # Stops at a full stop, never at " and ": the jurisdiction really is
            # named "England and Wales", and a pattern that breaks on the
            # conjunction stores "England" -- a place with no legal system of its
            # own, and a value that would quietly mis-file every English contract
            # in the register.
            r"(?i)governed by(?: and construed in accordance with)?\s+the laws of\s+(?P<value>[A-Z][\w\s]+?)(?=[,.;])",
            r"(?i)(?:is|are) governed by\s+the laws of\s+(?P<value>[A-Z][\w\s]+?)(?=[,.;])",
        ],
        clause_hints=("governing law", "applicable law", "law and jurisdiction"),
        base_confidence=0.9,
    ),
    FieldRule(
        name="jurisdiction",
        kind=Kind.JURISDICTION,
        description="The courts with jurisdiction over disputes.",
        patterns=[
            r"(?i)(?:exclusive jurisdiction of\s+the courts of|courts of)\s+"
            r"(?P<value>[A-Z][\w\s]+?)(?=\s+have\b|[,.;])",
            r"(?i)the courts of\s+(?P<value>[A-Z][\w\s]+?)\s+have exclusive jurisdiction",
        ],
        clause_hints=("governing law", "applicable law", "jurisdiction"),
        base_confidence=0.88,
    ),
    FieldRule(
        name="data_breach_notice_hours",
        kind=Kind.DURATION_HOURS,
        description="Hours to notify a personal data breach.",
        patterns=[
            r"(?i)(?:personal data breach|data breach)[^.]{0,120}?within\s+(?P<value>"
            + QUANTITY
            + r")\s*(?P<unit>hours?|days?)",
            r"(?i)within\s+(?P<value>"
            + QUANTITY
            + r")\s*(?P<unit>hours?|days?)[^.]{0,80}?(?:personal data breach|data breach)",
        ],
        clause_hints=("data protection", "confidentiality and data", "data"),
        base_confidence=0.85,
    ),
    FieldRule(
        name="insurance_requirement",
        kind=Kind.MONEY,
        description="Minimum insurance the supplier must carry.",
        patterns=[
            r"(?i)insurance[^.]{0,120}?(?:of not less than|of at least|not less than|at least)\s*"
            r"(?P<value>[^.;]{3,60})",
        ],
        clause_hints=("key obligations", "obligations", "insurance"),
        base_confidence=0.8,
    ),
]
