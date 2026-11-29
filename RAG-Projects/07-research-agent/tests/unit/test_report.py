"""The report schema, the renderer, and the gate that decides publication.

Every check here is run twice in spirit: once against a report that should pass
and once against one deliberately broken in the specific way the check exists to
catch. A gate that has never failed is not a gate.
"""

from __future__ import annotations

import pytest

from researchagent.models import (
    Claim,
    ClaimGroup,
    Confidence,
    Coverage,
    CoverageVerdict,
    Document,
    Finding,
    Report,
    SourceKind,
    SourceRef,
    Stance,
    cited_ids,
)
from researchagent.report.checks import METADATA_SECTIONS, check, substantive_sentences
from researchagent.report.render import render_markdown
from researchagent.report.schema import cite, overall_confidence, sentence_for
from researchagent.service import Outcome, ResearchService
from researchagent.settings import Settings, build_settings

QUOTE_A = "We recommend a production retrieval target of 0.90 recall at k equals 10."
QUOTE_B = "We set our production retrieval target at 0.70 chain completion."


@pytest.fixture(scope="module")
def settings() -> Settings:
    return build_settings("test")


@pytest.fixture(scope="module")
def outcome() -> Outcome:
    service = ResearchService.build("test")
    return service.research("What retrieval recall target should a production RAG system use?")


def ref(source_id: str, kind: SourceKind = SourceKind.WEB) -> SourceRef:
    return SourceRef(source_id=source_id, key=source_id, kind=kind, title=f"Source {source_id}", url="https://e.org")


def claim(source: str, text: str) -> Claim:
    return Claim.make(sub_question_id="SQ1", source_id=source, text=text, quote=text)


def built_report() -> tuple[Report, list[Document]]:
    groups = [
        ClaimGroup(
            group_id="g1",
            sub_question_id="SQ1",
            topic="production retrieval target",
            stance=Stance.DISAGREEMENT,
            claims=[claim("S1", QUOTE_A), claim("S2", QUOTE_B)],
            conflict="S1 vs S2: 0.90 against 0.70",
        )
    ]
    finding = Finding(
        sub_question_id="SQ1",
        question="What target should production use?",
        summary=sentence_for(groups[0]),
        groups=groups,
        confidence=Confidence.MEDIUM,
        coverage=Coverage(sub_question_id="SQ1", verdict=CoverageVerdict.CONFLICTED, reason="one-sided"),
        source_mix={"web": 2},
    )
    report = Report(
        question="What retrieval recall target should production use?",
        executive_summary=[sentence_for(groups[0])],
        findings=[finding],
        bibliography=[ref("S1"), ref("S2", SourceKind.ACADEMIC)],
    )
    documents = [
        Document(source=ref("S1"), text=QUOTE_A),
        Document(source=ref("S2", SourceKind.ACADEMIC), text=QUOTE_B),
    ]
    return report, documents


# -- the schema ------------------------------------------------------------------ #


def test_a_citation_marker_is_sorted_numerically() -> None:
    assert cite(["S10", "S2", "S1"]) == "[S1, S2, S10]"


def test_a_disagreement_sentence_cites_both_sides() -> None:
    report, _ = built_report()
    sentence = report.executive_summary[0]
    assert "[S1]" in sentence and "[S2]" in sentence
    assert "disagree" in sentence


def test_every_generated_sentence_carries_a_citation_by_construction() -> None:
    report, _ = built_report()
    for sentence in [*report.executive_summary, *(f.summary for f in report.findings)]:
        assert cited_ids(sentence)


def test_overall_confidence_is_the_weakest_finding_not_the_average() -> None:
    report, _ = built_report()
    report.findings.append(
        Finding(
            sub_question_id="SQ2",
            question="q",
            groups=[ClaimGroup(group_id="g2", sub_question_id="SQ2", claims=[claim("S1", QUOTE_A)])],
            confidence=Confidence.LOW,
        )
    )
    assert overall_confidence(report) is Confidence.LOW


# -- the gate -------------------------------------------------------------------- #


def test_a_well_formed_report_passes(settings: Settings) -> None:
    report, documents = built_report()
    markdown = render_markdown(report, settings)
    verdict = check(report, markdown, documents, settings)
    assert verdict.ok(settings), verdict.problems


def test_a_fabricated_citation_fails_the_gate(settings: Settings) -> None:
    report, documents = built_report()
    markdown = render_markdown(report, settings) + "\nRetrieval recall should be 0.95 in production systems [S9].\n"
    verdict = check(report, markdown, documents, settings)
    assert "S9" in verdict.dangling
    assert verdict.citation_integrity < 1.0
    assert not verdict.ok(settings)


def test_a_fabricated_quote_fails_the_gate(settings: Settings) -> None:
    """The failure that makes a cited report worse than an uncited one."""
    report, documents = built_report()
    fabricated = "We recommend a target of 0.99 recall, which S1 never said."
    report.findings[0].groups[0].claims.append(claim("S1", fabricated))
    markdown = render_markdown(report, settings)
    verdict = check(report, markdown, documents, settings)
    assert verdict.ungrounded
    assert not verdict.ok(settings)


def test_an_uncited_assertion_fails_the_gate(settings: Settings) -> None:
    report, documents = built_report()
    # Inserted into the findings, which is where the rule applies — the
    # metadata sections are exempt by design.
    markdown = render_markdown(report, settings).replace(
        "## Sources", "Retrieval recall above 0.95 is required for all production systems.\n\n## Sources"
    )
    verdict = check(report, markdown, documents, settings)
    assert verdict.uncited
    assert not verdict.ok(settings)


def test_a_source_listed_but_never_cited_fails_the_gate(settings: Settings) -> None:
    report, documents = built_report()
    report.bibliography.append(ref("S7"))
    markdown = render_markdown(report, settings)
    verdict = check(report, markdown, documents, settings)
    assert "S7" in verdict.unused_sources
    assert not verdict.ok(settings)


def test_a_block_quote_is_checked_as_one_unit(settings: Settings) -> None:
    """Sentence-splitting a quotation separates it from its attribution, and
    then every quotation in the report reads as uncited."""
    report, documents = built_report()
    markdown = render_markdown(report, settings)
    assert f"> {QUOTE_A} — [S1]" in markdown
    assert not check(report, markdown, documents, settings).uncited


def test_metadata_sections_are_exempt_and_enumerated(settings: Settings) -> None:
    report, _ = built_report()
    report.limitations = ["The run stopped on a budget, not because the question was answered."]
    markdown = render_markdown(report, settings)
    assert "Limitations" in METADATA_SECTIONS
    assert not [s for s in substantive_sentences(markdown, settings) if "stopped on a budget" in s]


# -- a real run ------------------------------------------------------------------- #


def test_a_real_run_passes_its_own_gate(outcome: Outcome, settings: Settings) -> None:
    assert outcome.ok(settings), outcome.verdict.problems


def test_a_real_report_surfaces_the_corpus_disagreement(outcome: Outcome) -> None:
    conflicts = [g for f in outcome.report.findings for g in f.groups if g.stance is Stance.DISAGREEMENT]
    assert conflicts, "the seeded conflict did not reach the report"
    assert any("0.90" in g.conflict and "0.70" in g.conflict for g in conflicts)


def test_a_real_report_lists_only_sources_it_cites(outcome: Outcome) -> None:
    cited = set(cited_ids(outcome.markdown))
    assert {ref.source_id for ref in outcome.report.bibliography} == cited


def test_a_real_report_says_how_the_run_ended(outcome: Outcome) -> None:
    assert f"Run stopped: {outcome.report.stop_reason.value}" in outcome.markdown
