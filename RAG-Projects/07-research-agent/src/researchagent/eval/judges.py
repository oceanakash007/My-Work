"""What the golden set measures, and how each measurement is computed.

The metrics here are chosen so that a system can only score well by doing the
thing the system is for. Three of them are unusual enough to justify:

**Conflict recall.** For examples where the corpus genuinely contains two
sources that disagree, the report must surface that disagreement with *both*
sources attached. This is the metric that a plausible-sounding summariser fails:
producing fluent prose about the topic is easy, and noticing that two of the
sources cannot both be right is the actual work.

**Claim grounding.** Every claim's quote must be a verbatim substring of the
document it is attributed to. A fabricated quote is the failure that makes a
cited report worse than an uncited one, because the citation is what buys the
reader's trust.

**Source diversity.** A report drawn entirely from one kind of source can score
perfectly on every other metric and still be monoculture. Measured per example
as "did evidence come from at least two kinds", because the failure is
categorical rather than gradual.

Every judge is deterministic and needs no model, so the eval runs in CI with no
key and no spend. `tests/unit/test_eval.py` runs each judge against a
deliberately broken report and asserts it *fails* — a judge that has never
returned zero is a judge nobody has tested.
"""

from __future__ import annotations

from dataclasses import dataclass

from researchagent.models import Document, Report, ResearchPlan, Stance
from researchagent.report.checks import check
from researchagent.settings import Settings
from researchagent.textutils import stem_set


@dataclass(frozen=True)
class Judgement:
    """One metric on one example, with the reason attached.

    The reason is not decoration: a metric that drops from 1.0 to 0.8 between
    two runs is useless without the three examples that changed, and attaching
    the explanation at the point of measurement is the only place it is cheap.
    """

    name: str
    score: float
    detail: str = ""

    @property
    def passed(self) -> bool:
        return self.score >= 1.0


def _keys(report: Report) -> set[str]:
    """The library/provider keys of every source in the bibliography."""
    return {ref.key or ref.source_id for ref in report.bibliography}


def _key_for(report: Report, source_id: str) -> str:
    ref = report.source(source_id)
    return (ref.key or ref.source_id) if ref else source_id


# --------------------------------------------------------------------------- #
# citations and grounding
# --------------------------------------------------------------------------- #


def judge_citation_integrity(report: Report, markdown: str, documents: list[Document], settings: Settings) -> Judgement:
    verdict = check(report, markdown, documents, settings)
    detail = f"{len(verdict.dangling)} dangling citation(s)" if verdict.dangling else "all citations resolve"
    return Judgement("citation_integrity", verdict.citation_integrity, detail)


def judge_claim_grounding(report: Report, markdown: str, documents: list[Document], settings: Settings) -> Judgement:
    verdict = check(report, markdown, documents, settings)
    detail = f"{len(verdict.ungrounded)} quote(s) not verbatim" if verdict.ungrounded else "every quote is verbatim"
    return Judgement("claim_grounding", verdict.claim_grounding, detail)


def judge_uncited(report: Report, markdown: str, documents: list[Document], settings: Settings) -> Judgement:
    verdict = check(report, markdown, documents, settings)
    count = len(verdict.uncited)
    # Reported as a count, not a rate. "98% of sentences are cited" sounds fine
    # and means the report contains several uncited assertions.
    return Judgement("uncited_sentences", float(count), verdict.uncited[0] if verdict.uncited else "none")


# --------------------------------------------------------------------------- #
# evidence handling
# --------------------------------------------------------------------------- #


def judge_conflict(report: Report, expected: list[str]) -> Judgement:
    """Did the report surface a disagreement between the expected sources?"""
    if not expected:
        return Judgement("conflict_recall", 1.0, "no conflict expected")
    wanted = set(expected)
    for finding in report.findings:
        for group in finding.groups:
            if group.stance is not Stance.DISAGREEMENT:
                continue
            keys = {_key_for(report, sid) for sid in group.source_ids}
            if wanted <= keys:
                return Judgement("conflict_recall", 1.0, f"found in group '{group.topic}'")
    return Judgement("conflict_recall", 0.0, f"no disagreement group contained {sorted(wanted)}")


def judge_consensus(report: Report, expected: list[str]) -> Judgement:
    """Did the report report the expected sources as agreeing?

    Required to be a `CONSENSUS` group rather than merely two sources appearing
    in the report. Two sources cited in the same section are not a statement
    that they agree, and the distinction is the whole point of the stance.
    """
    if not expected:
        return Judgement("consensus_accuracy", 1.0, "no consensus expected")
    wanted = set(expected)
    for finding in report.findings:
        for group in finding.groups:
            if group.stance is not Stance.CONSENSUS:
                continue
            keys = {_key_for(report, sid) for sid in group.source_ids}
            if wanted <= keys:
                return Judgement("consensus_accuracy", 1.0, f"found in group '{group.topic}'")
    return Judgement("consensus_accuracy", 0.0, f"no consensus group contained {sorted(wanted)}")


def judge_sources(report: Report, expected: list[str]) -> Judgement:
    """Recall of the sources the question should have found."""
    if not expected:
        return Judgement("source_recall", 1.0, "no specific sources expected")
    found = _keys(report) & set(expected)
    missing = sorted(set(expected) - found)
    return Judgement(
        "source_recall",
        len(found) / len(expected),
        "all expected sources read" if not missing else f"missing {missing}",
    )


def judge_diversity(report: Report) -> Judgement:
    """At least two kinds of source contributed evidence."""
    kinds = {ref.kind.value for ref in report.bibliography}
    return Judgement("source_diversity", 1.0 if len(kinds) >= 2 else 0.0, f"kinds: {sorted(kinds) or 'none'}")


def judge_gap(report: Report, expected: str) -> Judgement:
    """Did the report say out loud that something was not settled?

    Matched on stems rather than substrings: the report's phrasing of a gap
    comes from the critic and from the sources, and requiring an exact string
    would be testing the wording rather than the behaviour.
    """
    if not expected:
        return Judgement("gap_reported", 1.0, "no gap expected")
    wanted = stem_set(expected)
    haystack = " ".join([*report.open_questions, *report.limitations])
    covered = wanted & stem_set(haystack)
    score = len(covered) / len(wanted) if wanted else 1.0
    return Judgement(
        "gap_reported",
        1.0 if score >= 0.6 else 0.0,
        f"matched {sorted(covered)} of {sorted(wanted)} in open questions",
    )


# --------------------------------------------------------------------------- #
# the plan
# --------------------------------------------------------------------------- #


def judge_plan_coverage(plan: ResearchPlan, expected_facets: list[str]) -> Judgement:
    """Does the plan contain a sub-question for each angle the question needs?

    Facets are matched by the rationale the planner records, so this measures
    the decomposition rather than the wording. A plan that covers cost and
    practice under differently worded sub-questions still passes; a plan that
    silently drops cost does not.
    """
    if not expected_facets:
        return Judgement("plan_coverage", 1.0, "no facets required")
    rationales = " ".join(sub.rationale for sub in plan.sub_questions)
    questions = " ".join(sub.question.lower() for sub in plan.sub_questions)
    covered = [facet for facet in expected_facets if facet in rationales or facet in questions]
    missing = sorted(set(expected_facets) - set(covered))
    return Judgement(
        "plan_coverage",
        len(covered) / len(expected_facets),
        "all facets planned" if not missing else f"missing facets {missing}",
    )


def judge_stopped_cleanly(report: Report) -> Judgement:
    """Did the run finish because it was done, or because it ran out?"""
    limited = report.stop_reason.is_limit
    return Judgement("clean_stop", 0.0 if limited else 1.0, f"stopped: {report.stop_reason.value}")
