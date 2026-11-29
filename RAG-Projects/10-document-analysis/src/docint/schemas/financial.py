"""The financial-statement schema, and why it is table-driven rather than prose-driven.

A contract states its facts in sentences; a financial statement states them in a
grid. So the extraction strategy is different in kind: instead of regexes over
clauses, this schema declares **row labels and column headers**, and the
extractor reads cells — which is also what gives each figure a cell-sized
rectangle rather than a paragraph-sized one.

The line items chosen here are the ones that reconcile against each other:

    gross profit      = revenue − cost of sales
    operating profit  = gross profit − operating expenses
    profit before tax = operating profit − finance costs
    net income        = profit before tax − tax

That is the point of extracting them together. Any one figure in isolation
cannot be checked; the set can, and `extract/validate.py` does. When the
arithmetic fails — as it does in `fs-brightline-2025.pdf`, by 41 — the right
answer is not to pick a winner but to say so and route it to a human, because a
discrepancy might be a restatement, a rounding convention, or a transcription
error, and those have three different remedies.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

SCHEMA_NAME = "financial_statement"
SCHEMA_VERSION = "1"


class LineItem(BaseModel):
    """One figure, with the period and units that make it meaningful.

    `units` is on every item rather than once on the statement, because a single
    document can mix them — a set of accounts in thousands with a directors'
    remuneration note in units is entirely normal, and a query that sums across
    them without noticing is off by a thousand.
    """

    model_config = ConfigDict(frozen=True)

    label: str
    value: float
    period: str
    """The column header as printed: "2025", "FY24", "Six months to 30 June"."""
    currency: str = "GBP"
    units: str = "thousands"
    """"units", "thousands", "millions" — as stated in the statement's own note."""


class FinancialStatement(BaseModel):
    """The structured view of a set of accounts."""

    doc_id: str
    entity_name: str = ""
    statement_type: str = ""
    """"Income Statement", "Statement of Comprehensive Income", "Balance Sheet"."""
    period_end: str = ""
    currency: str = "GBP"
    units: str = "thousands"
    periods: list[str] = Field(default_factory=list)
    line_items: list[LineItem] = Field(default_factory=list)

    def item(self, label: str, period: str | None = None) -> LineItem | None:
        wanted = label.strip().lower()
        for candidate in self.line_items:
            if candidate.label.strip().lower() == wanted and (period is None or candidate.period == period):
                return candidate
        return None

    def value_of(self, label: str, period: str) -> float | None:
        found = self.item(label, period)
        return found.value if found else None


# The rows to read, and the canonical name each maps to. The aliases matter:
# "Statement of Comprehensive Income" and "Income Statement" are the same
# statement, "Cost of sales" and "Cost of revenue" the same line, and a schema
# that knows only one spelling works on one filer's accounts.
LINE_ITEMS: dict[str, tuple[str, ...]] = {
    "revenue": ("revenue", "turnover", "total revenue", "net revenue", "sales"),
    "cost_of_sales": ("cost of sales", "cost of revenue", "cost of goods sold", "cogs"),
    "gross_profit": ("gross profit", "gross margin"),
    "operating_expenses": ("operating expenses", "operating costs", "administrative expenses"),
    "operating_profit": ("operating profit", "operating income", "profit from operations"),
    "finance_costs": ("finance costs", "interest expense", "finance expense"),
    "profit_before_tax": ("profit before tax", "income before tax", "profit before taxation"),
    "tax": ("tax", "taxation", "income tax expense", "tax expense"),
    "net_income": ("net income", "profit for the year", "net profit", "profit after tax"),
}

STATEMENT_TYPES: tuple[str, ...] = (
    "statement of comprehensive income",
    "income statement",
    "statement of profit or loss",
    "balance sheet",
    "statement of financial position",
    "statement of cash flows",
)

# The reconciliations, as (result, [positive terms], [negative terms]). Written
# as data so `validate.py` can report which rule failed by name, and so a new
# one is a line here rather than a new branch.
RECONCILIATIONS: list[tuple[str, tuple[str, ...], tuple[str, ...]]] = [
    ("gross_profit", ("revenue",), ("cost_of_sales",)),
    ("operating_profit", ("gross_profit",), ("operating_expenses",)),
    ("profit_before_tax", ("operating_profit",), ("finance_costs",)),
    ("net_income", ("profit_before_tax",), ("tax",)),
]

UNIT_PHRASES: dict[str, tuple[str, ...]] = {
    "thousands": ("in thousands", "thousands of", "£000", "eur thousands", "gbp thousands", "figures gbp thousands"),
    "millions": ("in millions", "millions of", "£m", "eur millions", "gbp millions"),
    "units": (
        "in units",
        "in full",
    ),
}

CURRENCY_PHRASES: dict[str, tuple[str, ...]] = {
    "GBP": ("gbp", "pounds sterling", "£", "sterling"),
    "EUR": ("eur", "euros", "€"),
    "USD": ("usd", "dollars", "$"),
}
