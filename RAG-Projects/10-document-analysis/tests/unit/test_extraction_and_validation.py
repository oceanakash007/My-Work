"""Extraction, confidence and the cross-field rules.

The validation tests carry most of the weight here. A confidence score says how
well-evidenced one value is; it says nothing about whether two well-evidenced
values can both be true, and in a contract set the second question is where the
expensive errors live. Every rule is driven in both directions — it must fire on
the contradiction and stay quiet on the legitimate case — because a rule that
fires on everything trains reviewers to approve without reading, which leaves
the queue looking healthy while the checking stops.
"""

from __future__ import annotations

from datetime import date

import pytest

from docint.extract.confidence import SIGNALS, Score, describe_signals
from docint.extract.engine import Extractor
from docint.extract.validate import apply_review_policy, validate_contract, validate_financial
from docint.models import ExtractedField, Extraction, FieldStatus, Money, parse_money
from docint.parsing.pipeline import parse_pdf
from docint.schemas.rules import parse_quantity, to_days, words_to_number
from docint.settings import REPO_ROOT, Settings, build_settings

CORPUS = REPO_ROOT / "data" / "corpus"


@pytest.fixture(scope="module")
def settings() -> Settings:
    return build_settings("test")


@pytest.fixture(scope="module")
def northwind(settings: Settings) -> Extraction:
    document = parse_pdf(CORPUS / "msa-northwind.pdf", settings)
    return Extractor(settings).extract_contract(document)


@pytest.fixture(scope="module")
def brightline(settings: Settings) -> Extraction:
    document = parse_pdf(CORPUS / "msa-brightline.pdf", settings)
    return Extractor(settings).extract_contract(document)


def contract(**values: object) -> Extraction:
    """A synthetic extraction, for driving the validation rules directly."""
    return Extraction(
        extraction_id="ex_test",
        doc_id="test",
        schema_name="contract",
        schema_version="1",
        extractor_version="test",
        prompt_version="test",
        model_name="test",
        fields=[ExtractedField(name=name, value=value, confidence=0.95) for name, value in values.items()],
    )


# -- reading numbers out of contract prose ------------------------------------------ #


@pytest.mark.parametrize(
    ("text", "value", "how"),
    [
        ("sixty (60) days", 60, "bracketed_figure"),
        ("within 45 days", 45, "figure"),
        ("three months", 3, "words"),
        ("eight hundred and fifty thousand", 850000, "words"),
        ("twenty-four (24) hours", 24, "bracketed_figure"),
        ("no number here", None, "not_found"),
    ],
)
def test_quantities(text: str, value: int | None, how: str) -> None:
    """Contracts write numbers twice; the bracketed figure is authoritative.

    Words matter too: `msa-brightline.pdf` states its notice period as "three
    months' notice" with no figure at all, and a digits-only parser returns
    nothing for it — silently.
    """
    assert parse_quantity(text) == (value, how)


def test_word_numbers_that_are_not_recognised_return_nothing() -> None:
    """A partly-parsed number is a wrong number with a plausible magnitude."""
    assert words_to_number("a couple of") is None
    assert words_to_number("") is None


def test_months_convert_at_thirty_days() -> None:
    """A documented simplification: the original wording is kept in `raw`."""
    assert to_days(3, "months") == 90
    assert to_days(45, "days") == 45


def test_money_keeps_its_currency() -> None:
    """A cap of 850,000 is meaningless without knowing which currency."""
    assert parse_money("shall not exceed GBP 1,200,000") == Money(amount=1200000, currency="GBP")
    assert parse_money("(EUR 850,000)") == Money(amount=850000, currency="EUR")
    assert parse_money("no amount stated") is None


# -- confidence ------------------------------------------------------------------------ #


def test_confidence_is_monotonic() -> None:
    """More corroboration never lowers the score.

    Absolute values here are not calibrated probabilities and are not presented
    as such. The ordering is the property a reviewer's intuition relies on.
    """
    weak = Score(base=0.85).add("pattern_fallback").add("outside_hinted_clause").add("words_only")
    strong = Score(base=0.85).add("pattern_primary").add("in_hinted_clause").add("bracketed_figure")
    assert strong.value > weak.value


def test_every_signal_is_explained() -> None:
    for name, (_, why) in SIGNALS.items():
        assert why and why[0].islower(), f"{name} has no readable explanation"
    assert len(describe_signals()) == len(SIGNALS)


def test_an_unknown_signal_is_a_crash_not_a_shrug() -> None:
    """A typo in a rule must not silently produce a confidence of nothing."""
    with pytest.raises(KeyError):
        Score(base=0.9).add("not_a_real_signal")


def test_reasons_lead_with_the_worst() -> None:
    """A reviewer reads the first line and wants the reason it was flagged."""
    score = Score(base=0.9).add("in_hinted_clause").add("words_only")
    assert "words only" in score.reasons[0]


# -- what was extracted --------------------------------------------------------------- #


def test_the_clean_contract_extracts_cleanly(northwind: Extraction) -> None:
    assert northwind.value("liability_cap") == Money(amount=1200000, currency="GBP")
    assert northwind.value("effective_date") == date(2025, 3, 14)
    assert northwind.value("termination_notice_days") == 60
    assert northwind.value("governing_law") == "England and Wales"


def test_parties_keep_their_roles_and_numbers(northwind: Extraction) -> None:
    """Names alone mis-join: two companies routinely share a trading name."""
    parties = northwind.value("parties")
    assert [party["role"] for party in parties] == ["Supplier", "Customer"]
    assert parties[0]["registration_number"] == "08812234"
    assert parties[0]["name"] == "Northwind Analytics Limited"


def test_a_words_only_quantity_is_scored_lower(brightline: Extraction) -> None:
    """ "three months' notice" is read, and honestly marked as less certain."""
    notice = brightline.field("termination_notice_days")
    assert notice is not None
    assert notice.value == 90
    assert notice.confidence < 0.8
    assert any("words" in reason for reason in notice.reasons)


def test_roman_numeral_articles_are_handled(brightline: Extraction) -> None:
    cap = brightline.field("liability_cap")
    assert cap is not None and cap.anchor is not None
    assert cap.value == Money(amount=850000, currency="EUR")
    assert cap.anchor.clause_label == "5.1"


def test_absence_is_recorded_as_absence_not_as_unknown(brightline: Extraction) -> None:
    renews = brightline.field("auto_renews")
    assert renews is not None
    assert renews.value is False
    assert renews.confidence < 0.8, "an absence is a weaker claim than a sighting"


# -- cross-field validation: both directions ------------------------------------------- #


def test_an_expiry_before_the_effective_date_is_an_error(settings: Settings) -> None:
    """The case the whole review pipeline exists for.

    Both dates are stated plainly and extracted at high confidence. Only their
    relationship is impossible, which is precisely why confidence cannot catch
    it.
    """
    issues = validate_contract(contract(effective_date=date(2026, 6, 1), expiry_date=date(2026, 1, 12)), settings)
    rules = {issue.rule for issue in issues}
    assert "expiry_after_effective" in rules
    issue = next(item for item in issues if item.rule == "expiry_after_effective")
    assert issue.severity == "error"
    assert set(issue.fields) == {"effective_date", "expiry_date"}


def test_a_sensible_term_raises_nothing(settings: Settings) -> None:
    issues = validate_contract(contract(effective_date=date(2025, 3, 14), expiry_date=date(2028, 3, 13)), settings)
    assert not [issue for issue in issues if issue.severity == "error"]


def test_a_notice_period_longer_than_the_term_is_an_error(settings: Settings) -> None:
    issues = validate_contract(
        contract(
            effective_date=date(2025, 1, 1),
            expiry_date=date(2025, 3, 1),
            termination_notice_days=180,
        ),
        settings,
    )
    assert "notice_exceeds_term" in {issue.rule for issue in issues}


def test_mismatched_currencies_are_an_error(settings: Settings) -> None:
    issues = validate_contract(
        contract(
            liability_cap=Money(amount=1000, currency="GBP"),
            charges_cap=Money(amount=2000, currency="EUR"),
        ),
        settings,
    )
    assert "currency_mismatch" in {issue.rule for issue in issues}


def test_insurance_below_the_cap_is_a_warning_not_an_error(settings: Settings) -> None:
    """It may be deliberate. Conflating it with a contradiction buries real errors."""
    issues = validate_contract(
        contract(
            liability_cap=Money(amount=5_000_000, currency="GBP"),
            insurance_requirement=Money(amount=1_000_000, currency="GBP"),
        ),
        settings,
    )
    issue = next(item for item in issues if item.rule == "insurance_below_cap")
    assert issue.severity == "warning"


def test_law_and_jurisdiction_in_the_same_place_is_fine(settings: Settings) -> None:
    """Munich is in Germany; England and Wales is England and Wales."""
    for law, jurisdiction in (("Germany", "Munich"), ("England and Wales", "England and Wales")):
        issues = validate_contract(contract(governing_law=law, jurisdiction=jurisdiction), settings)
        assert "law_jurisdiction_mismatch" not in {issue.rule for issue in issues}


def test_law_and_jurisdiction_in_different_places_is_flagged(settings: Settings) -> None:
    issues = validate_contract(contract(governing_law="England and Wales", jurisdiction="Munich"), settings)
    assert "law_jurisdiction_mismatch" in {issue.rule for issue in issues}


def test_one_party_is_an_error(settings: Settings) -> None:
    issues = validate_contract(contract(parties=[{"name": "Solo Ltd", "role": "Supplier"}]), settings)
    assert "too_few_parties" in {issue.rule for issue in issues}


# -- financial reconciliation ------------------------------------------------------------ #


def financial(**line_items: float) -> Extraction:
    fields = [ExtractedField(name="periods", value=["2025"], confidence=0.95)]
    fields.extend(
        ExtractedField(name=f"line_item:{name}:2025", value=value, confidence=0.98)
        for name, value in line_items.items()
    )
    fields.append(ExtractedField(name="units", value="thousands", confidence=0.95))
    return Extraction(
        extraction_id="ex_fs",
        doc_id="fs",
        schema_name="financial_statement",
        schema_version="1",
        extractor_version="test",
        prompt_version="test",
        model_name="test",
        fields=fields,
    )


def test_a_statement_that_reconciles_raises_nothing(settings: Settings) -> None:
    issues = validate_financial(financial(revenue=48200, cost_of_sales=-19280, gross_profit=28920), settings)
    assert not issues


def test_a_statement_that_does_not_reconcile_is_an_error(settings: Settings) -> None:
    """The 41-unit discrepancy in `fs-brightline-2025.pdf`, in miniature."""
    issues = validate_financial(financial(revenue=29840, cost_of_sales=-17269, gross_profit=12530), settings)
    issue = next(item for item in issues if item.rule == "reconcile_gross_profit")
    assert issue.severity == "error"
    assert "41" in issue.detail


def test_rounding_is_tolerated(settings: Settings) -> None:
    """Published accounts round each line independently.

    Zero tolerance would flag every legitimate set of accounts, and a queue full
    of non-issues is a queue nobody reads.
    """
    assert not validate_financial(financial(revenue=48200, cost_of_sales=-19280, gross_profit=28921), settings)


def test_deductions_are_added_not_subtracted(settings: Settings) -> None:
    """ "(19,280)" already means minus nineteen thousand.

    Subtracting it doubles the deduction and makes every statement in the world
    fail reconciliation — the most likely way to get this backwards.
    """
    issues = validate_financial(financial(revenue=100, cost_of_sales=-40, gross_profit=60), settings)
    assert not issues


def test_unknown_units_are_an_error_not_a_warning(settings: Settings) -> None:
    """Every figure is then ambiguous by a factor of a thousand, and looks fine."""
    extraction = financial(revenue=100, cost_of_sales=-40, gross_profit=60)
    fields = [
        item.model_copy(update={"value": "units", "confidence": 0.35}) if item.name == "units" else item
        for item in extraction.fields
    ]
    issues = validate_financial(extraction.model_copy(update={"fields": fields}), settings)
    issue = next(item for item in issues if item.rule == "units_not_stated")
    assert issue.severity == "error"


# -- the review policy ------------------------------------------------------------------- #


def test_low_confidence_routes_to_review(settings: Settings) -> None:
    extraction = contract(liability_cap=Money(amount=1, currency="GBP"))
    weak = [item.model_copy(update={"confidence": 0.4}) for item in extraction.fields]
    routed = apply_review_policy(extraction.model_copy(update={"fields": weak}), settings)
    assert routed.needs_review
    assert "below the threshold" in routed.needs_review[0].reasons[0]


def test_a_validation_error_overrides_high_confidence(settings: Settings) -> None:
    """Two confident values that contradict each other is where confidence fails."""
    extraction = contract(effective_date=date(2026, 6, 1), expiry_date=date(2026, 1, 12))
    extraction = extraction.model_copy(update={"issues": validate_contract(extraction, settings)})
    routed = apply_review_policy(extraction, settings)
    flagged = {item.name for item in routed.needs_review}
    assert flagged == {"effective_date", "expiry_date"}
    assert all(item.confidence > settings.review.confidence_threshold for item in routed.needs_review)


def test_a_clean_extraction_is_auto_accepted(settings: Settings) -> None:
    extraction = contract(effective_date=date(2025, 1, 1), expiry_date=date(2027, 1, 1))
    routed = apply_review_policy(extraction, settings)
    assert not routed.needs_review
    assert all(item.status is FieldStatus.AUTO_ACCEPTED for item in routed.fields)


def test_a_human_decision_survives_the_policy(settings: Settings) -> None:
    """Re-running extraction must never silently discard a human judgement."""
    extraction = contract(liability_cap=Money(amount=1, currency="GBP"))
    approved = [
        item.model_copy(update={"status": FieldStatus.HUMAN_APPROVED, "confidence": 0.1}) for item in extraction.fields
    ]
    routed = apply_review_policy(extraction.model_copy(update={"fields": approved}), settings)
    assert routed.fields[0].status is FieldStatus.HUMAN_APPROVED


# -- idempotency --------------------------------------------------------------------------- #


def test_re_extraction_is_identical(settings: Settings) -> None:
    """The same bytes and the same extractor produce the same fingerprint.

    This is what "reproducible" means to an auditor, and it is the property that
    makes re-running extraction safe rather than a source of spurious new
    versions.
    """
    document = parse_pdf(CORPUS / "msa-northwind.pdf", settings)
    extractor = Extractor(settings)
    first = extractor.extract_contract(document)
    second = extractor.extract_contract(document)
    assert first.fingerprint() == second.fingerprint()
    assert first.extraction_id != second.extraction_id, "each run is its own record"


def test_the_fingerprint_moves_with_the_extractor_version(settings: Settings) -> None:
    document = parse_pdf(CORPUS / "msa-northwind.pdf", settings)
    first = Extractor(settings).extract_contract(document)
    bumped = build_settings("test")
    bumped.extraction.extractor_version = "rules-2"
    second = Extractor(bumped).extract_contract(document)
    assert first.fingerprint() != second.fingerprint()
