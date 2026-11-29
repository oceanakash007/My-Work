"""Claim extraction: what counts as a claim, and what a quote is allowed to be.

The load-bearing test in this file is the verbatim one. Everything downstream —
the citation gate, the eval's grounding metric, an auditor reading the report —
rests on a claim's quote being exactly what the source says, and the ways it can
stop being exact are boring: a stripped semicolon, a normalised space, an
appended full stop.
"""

from __future__ import annotations

import pytest

from researchagent.claims import (
    extract_claims,
    independent_clauses,
    is_claimlike,
    paragraphs,
    quantities,
    relevance,
)
from researchagent.models import Document, SourceKind, SourceRef, SubQuestion
from researchagent.settings import Settings, build_settings
from researchagent.textutils import stem_set

BODY = """# Suggested thresholds

We recommend a production retrieval target of 0.90 recall at k equals 10; below that,
generation quality is bounded by what the retriever failed to find.

# Sampling

Sample one percent of production traffic for online scoring. That is affordable at our
request volume.

# Not a claim

Is recall the right metric?
"""


@pytest.fixture
def settings() -> Settings:
    return build_settings("test")


@pytest.fixture
def document() -> Document:
    ref = SourceRef(source_id="S1", key="S-x", kind=SourceKind.WEB, title="Guide", url="https://example.org/g")
    return Document(source=ref, text=BODY)


@pytest.fixture
def sub_question() -> SubQuestion:
    return SubQuestion(
        id="SQ1",
        question="What retrieval target should production use?",
        seed_queries=["target threshold retrieval production recall"],
    )


# -- paragraph assembly -------------------------------------------------------- #


def test_hard_wrapped_lines_are_rejoined_before_splitting() -> None:
    """Splitting per line truncates most claims mid-clause, and the fragments
    still look like sentences — which is why this failed silently."""
    blocks = paragraphs(BODY)
    first = next(text for section, text in blocks if section == "Suggested thresholds")
    assert "k equals 10; below that, generation quality" in first


def test_sections_are_carried_with_their_paragraphs() -> None:
    expected = "Sample one percent of production traffic for online scoring. That is affordable at our request volume."
    assert ("Sampling", expected) in list(paragraphs(BODY))


# -- what counts as a claim ----------------------------------------------------- #


def test_a_question_is_not_a_claim(settings: Settings) -> None:
    assert not is_claimlike("Is recall the right metric for multi-hop retrieval questions?", settings)


def test_a_measured_sentence_is_a_claim_even_with_an_unlisted_verb(settings: Settings) -> None:
    """The verb list is an allowlist and allowlists are incomplete. This exact
    sentence was dropped, and it is half of the corpus's corroborated pair."""
    assert is_claimlike("We budget about 200 human annotations per quarter per domain.", settings)


def test_a_fragment_is_not_a_claim(settings: Settings) -> None:
    assert not is_claimlike("Sampling", settings)


# -- quotes stay verbatim -------------------------------------------------------- #


def test_every_quote_is_a_verbatim_substring_of_the_document(
    document: Document, sub_question: SubQuestion, settings: Settings
) -> None:
    haystack = " ".join(document.text.split())
    for claim in extract_claims(document, sub_question, settings):
        assert " ".join(claim.quote.split()) in haystack, claim.quote


def test_a_semicolon_splits_two_claims_without_adding_punctuation() -> None:
    sentence = (
        "We recommend a production retrieval target of 0.90 recall at k equals 10; below that, quality is bounded."
    )
    parts = independent_clauses(sentence)
    assert parts[0] == "We recommend a production retrieval target of 0.90 recall at k equals 10"
    assert not parts[0].endswith("."), "an appended full stop breaks the verbatim check"


def test_a_dependent_clause_is_not_published_as_its_own_claim() -> None:
    """ "below that, generation quality is bounded" is a claim about nothing."""
    parts = independent_clauses(
        "The target is 0.90 recall at k equals 10; below that, quality is bounded by retrieval."
    )
    assert len(parts) == 1


def test_a_short_clause_does_not_trigger_a_split() -> None:
    assert independent_clauses("Report both; always.") == ["Report both; always."]


# -- decontextualisation ---------------------------------------------------------- #


def test_a_leading_demonstrative_is_resolved_to_its_antecedent(settings: Settings) -> None:
    ref = SourceRef(source_id="S1", key="k", kind=SourceKind.WEB, title="t")
    text = (
        "# Counter-argument\n\nVendor guidance commonly suggests recall above 0.90. "
        "That is actively misleading for our multi-hop production workload.\n"
    )
    claims = extract_claims(
        Document(source=ref, text=text),
        SubQuestion(id="SQ1", question="q", seed_queries=["vendor guidance recall workload misleading"]),
        settings,
    )
    resolved = [c for c in claims if c.quote.startswith("That is")]
    assert resolved, "the demonstrative sentence was not extracted at all"
    assert resolved[0].text.startswith("Vendor guidance")
    assert resolved[0].quote.startswith("That is"), "the quote must stay verbatim"


def test_a_pronoun_is_never_used_as_an_antecedent(settings: Settings) -> None:
    """ "We find that…" has "We" for a subject; substituting it produces "We
    contradicts the common assumption", attributed to nothing."""
    ref = SourceRef(source_id="S1", key="k", kind=SourceKind.WEB, title="t")
    text = "# Budget\n\nWe find that 150 annotations suffice for a domain. This contradicts the common assumption.\n"
    claims = extract_claims(
        Document(source=ref, text=text),
        SubQuestion(id="SQ1", question="q", seed_queries=["annotations domain assumption contradicts"]),
        settings,
    )
    for claim in claims:
        assert not claim.text.startswith("We contradicts")


# -- quantities -------------------------------------------------------------------- #


def test_a_metric_name_is_not_a_measurement() -> None:
    """ "recall@10" must not yield the quantity 10, which then "disagrees" with
    a recall value of 0.90."""
    values = [q.value for q in quantities("recall@10 above 0.90 as a production threshold")]
    assert 10.0 not in values
    assert 0.90 in values


def test_two_metrics_in_one_sentence_do_not_share_a_context() -> None:
    found = quantities("faithfulness above 0.90, answer relevance above 0.70, context precision above 0.80")
    faithfulness = next(q for q in found if q.value == 0.90)
    relevance_value = next(q for q in found if q.value == 0.70)
    assert not faithfulness.comparable_to(relevance_value)


def test_a_rate_is_a_different_unit_from_a_count() -> None:
    per_quarter = quantities("We budget about 200 human annotations per quarter")[0]
    absolute = quantities("as few as 150 human annotations are sufficient")[0]
    assert not per_quarter.comparable_to(absolute), "200/quarter and 150 are not two measurements of one thing"


def test_the_seeded_conflict_is_comparable_and_different() -> None:
    vendor = quantities("We recommend a production retrieval target of 0.90 recall at k equals 10")[0]
    practitioner = quantities("We set our production retrieval target at 0.70 chain completion")[0]
    assert vendor.comparable_to(practitioner)
    assert vendor.differs_from(practitioner, 0.10)


# -- relevance ---------------------------------------------------------------------- #


def test_relevance_is_coverage_of_the_question_not_jaccard() -> None:
    terms = stem_set("cost budget spend evaluation")
    short = relevance("Evaluation cost is dominated by judge inference.", terms)
    padded = relevance(
        "Evaluation cost is dominated by judge inference, " + "and there are many other considerations too. " * 6,
        terms,
    )
    assert short == pytest.approx(padded), "a longer sentence must not be penalised for being longer"
