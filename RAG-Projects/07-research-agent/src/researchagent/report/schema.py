"""Filling the report structure. No prose is generated here that is not cited.

This is the module the architecture document argues about at length, so the
short version: **the report is a filled schema, not a written document.**

The alternative — hand an LLM the evidence and a prompt saying "write a report
and cite your sources" — produces text whose citations can only be verified by
a human reading every sentence against every source. It is exactly the failure
this system exists to avoid, and it is invisible: a fabricated citation looks
identical to a real one.

Here, every sentence is assembled *from a claim group*, and the claim group
already knows which sources it came from. A citation cannot be invented,
because nothing writes one: the renderer reads `group.source_ids`. A citation
cannot be dropped, because the sentence is built around it. "Every sentence
resolves to a source" stops being an instruction in a prompt and becomes a
property `report/checks.py` asserts — and the eval fails the build when it does
not hold.

The cost is that the prose is plainer than a model would write. That is the
right trade for a document whose purpose is to be checked, and an LLM can still
be used for the *wording* of an individual sentence, over evidence it is not
allowed to add to.
"""

from __future__ import annotations

from researchagent.loop import RunResult
from researchagent.models import (
    ClaimGroup,
    Confidence,
    CoverageVerdict,
    Finding,
    Report,
    SourceRef,
    Stance,
    StopReason,
    cited_ids,
)
from researchagent.settings import Settings
from researchagent.telemetry import REPORTS

_STANCE_LEAD = {
    Stance.CONSENSUS: "{count} sources agree",
    Stance.DISAGREEMENT: "Sources disagree",
    Stance.UNCORROBORATED: "One source reports",
}


def cite(source_ids: list[str]) -> str:
    """Render a citation marker, e.g. ``[S1, S4]``.

    Sorted numerically rather than as strings, so a report with ten or more
    sources does not cite `[S1, S10, S2]`.
    """
    ordered = sorted(source_ids, key=lambda sid: (len(sid), sid))
    return f"[{', '.join(ordered)}]" if ordered else ""


def _clause(text: str) -> str:
    """A claim as a clause: no trailing full stop, no leading list marker."""
    return text.strip().rstrip(".").strip()


def sentence_for(group: ClaimGroup) -> str:
    """One cited sentence stating what a claim group amounts to.

    The em dash is doing real work: it lets a claim be spliced into a sentence
    without rewriting its first word, and rewriting the first word of a claim
    is how a summariser quietly changes what a source said.
    """
    if group.stance is Stance.DISAGREEMENT:
        by_source: dict[str, ClaimGroup] = {}
        del by_source
        ordered = sorted(group.claims, key=lambda c: (c.source_id, c.claim_id))
        first = ordered[0]
        second = next((c for c in ordered if c.source_id != first.source_id), None)
        if second is not None:
            return (
                f"Sources disagree — {_clause(first.text)} {cite([first.source_id])}, "
                f"against {_clause(second.text)} {cite([second.source_id])}."
            )
    representative = group.representative()
    lead = _STANCE_LEAD[group.stance].format(count=group.support)
    return f"{lead} — {_clause(representative.text)} {cite(group.source_ids)}."


def summarise(finding: Finding, settings: Settings) -> str:
    """The finding's own summary: its strongest groups, in stance order.

    Consensus first, then disagreements, then the uncorroborated. Ordering by
    evidential weight rather than by score means the reader meets the confirmed
    material before the single-source material, which is the order in which
    they should be weighted.
    """
    order = {Stance.CONSENSUS: 0, Stance.DISAGREEMENT: 1, Stance.UNCORROBORATED: 2}
    groups = sorted(finding.groups, key=lambda g: (order[g.stance], -g.support, g.group_id))
    limit = max(1, settings.report.max_summary_points // 2)
    if not groups:
        return "No sources addressing this sub-question were read."
    return " ".join(sentence_for(group) for group in groups[:limit])


def _executive_summary(findings: list[Finding], settings: Settings) -> list[str]:
    """The points a reader gets if they read nothing else.

    Drawn across sub-questions rather than per sub-question, and weighted:
    corroborated findings first, then disagreements — a disagreement between
    sources is one of the most useful things a research report can surface, and
    an executive summary that hides it to sound decisive is worse than useless.
    """
    scored: list[tuple[tuple[int, int, str], str]] = []
    for finding in findings:
        for group in finding.groups:
            if group.stance is Stance.CONSENSUS:
                rank = 0
            elif group.stance is Stance.DISAGREEMENT:
                rank = 1
            else:
                rank = 2
            scored.append(((rank, -group.support, group.group_id), sentence_for(group)))
    scored.sort(key=lambda item: item[0])
    seen: set[str] = set()
    points: list[str] = []
    for _, sentence in scored:
        if sentence in seen:
            continue
        seen.add(sentence)
        points.append(sentence)
        if len(points) >= settings.report.max_summary_points:
            break
    return points


def _open_questions(findings: list[Finding]) -> list[str]:
    """What the sources did not settle. Never silently dropped.

    A research report that reports only what it found is a report that cannot
    be acted on: the reader has no way to tell "the literature is silent on
    cost" from "the agent did not look".
    """
    questions: list[str] = []
    for finding in findings:
        coverage = finding.coverage
        if coverage is None:
            questions.append(f"{finding.question} — not researched.")
            continue
        if coverage.verdict is CoverageVerdict.UNADDRESSED:
            questions.append(f"{finding.question} — no source read addressed this.")
        for gap in coverage.gaps:
            questions.append(f"{finding.question} — {gap}")
        for group in finding.groups:
            if group.stance is Stance.DISAGREEMENT:
                questions.append(
                    f"Unresolved disagreement on {group.topic} {cite(group.source_ids)}"
                    + (f": {group.conflict}" if group.conflict else "")
                )
    seen: set[str] = set()
    unique: list[str] = []
    for question in questions:
        if question not in seen:
            seen.add(question)
            unique.append(question)
    return unique


def _limitations(result: RunResult, settings: Settings) -> list[str]:
    """What the reader has to know to weigh the report correctly."""
    limitations: list[str] = []
    if result.stop_reason.is_limit:
        limitations.append(
            f"The run stopped on a budget ({result.stop_reason.value}), not because the question was "
            "answered; findings below may be under-researched."
        )
    elif result.stop_reason is StopReason.NO_NEW_QUERIES:
        limitations.append(
            "The critic ran out of new queries before every sub-question was satisfied; "
            "the remaining gaps are listed under open questions."
        )
    if result.usage.fetch_failures:
        limitations.append(
            f"{result.usage.fetch_failures} source(s) could not be read and were excluded; "
            "a paywalled or blocked source is invisible to this report."
        )
    truncated = sum(1 for document in result.documents if document.truncated)
    if truncated:
        limitations.append(
            f"{truncated} source(s) were truncated at {settings.fetch.max_chars} characters; "
            "claims appearing only in the tail of a long document were not seen."
        )
    kinds = {document.source.kind.value for document in result.documents}
    missing = sorted({"academic", "web", "internal"} - kinds)
    if missing:
        limitations.append(f"No {', '.join(missing)} sources contributed evidence to this report.")
    if settings.llm.provider == "extractive":
        limitations.append(
            "Claims were extracted heuristically rather than by a language model; "
            "statements split across sentences may have been missed."
        )
    return limitations


def build_report(result: RunResult, settings: Settings) -> Report:
    """Assemble the schema. Only sources that are actually cited are listed."""
    findings = list(result.findings)
    for finding in findings:
        finding.summary = summarise(finding, settings)

    summary_points = _executive_summary(findings, settings)
    open_questions = _open_questions(findings)

    referenced: set[str] = set()
    for text in [*summary_points, *open_questions, *(f.summary for f in findings)]:
        referenced.update(cited_ids(text))
    for finding in findings:
        for group in finding.groups:
            referenced.update(group.source_ids)

    bibliography: list[SourceRef] = [ref for ref in result.registry.refs if ref.source_id in referenced]

    report = Report(
        question=result.plan.question,
        executive_summary=summary_points,
        findings=findings,
        open_questions=open_questions,
        bibliography=bibliography,
        usage=result.usage,
        stop_reason=result.stop_reason,
        plan=result.plan,
        limitations=_limitations(result, settings),
    )
    REPORTS.labels(outcome="built").inc()
    return report


def overall_confidence(report: Report) -> Confidence:
    """The report's own confidence: the weakest finding that carries weight.

    Not an average. A report whose five findings are high, high, high, high and
    low is not a "mostly high confidence" report — the low one is where the
    reader will be wrong.
    """
    levels = [finding.confidence for finding in report.findings if finding.groups]
    if not levels:
        return Confidence.LOW
    if any(level is Confidence.LOW for level in levels):
        return Confidence.LOW
    if any(level is Confidence.MEDIUM for level in levels):
        return Confidence.MEDIUM
    return Confidence.HIGH
