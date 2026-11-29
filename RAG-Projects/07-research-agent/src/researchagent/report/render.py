"""Rendering a filled schema to markdown. Deliberately the dumbest module here.

Rendering makes no decisions. It adds no sentence that the schema does not
already contain, and it never rewrites one — because the moment rendering
starts paraphrasing, the citation guarantee established in `schema.py` stops
holding and nothing downstream can tell.

The one editorial choice is what appears next to a finding: its confidence, its
source mix and its coverage verdict, in a single line under the heading. A
reader deciding how much weight to put on a section should not have to infer it
from the tone of the prose.
"""

from __future__ import annotations

from researchagent.models import Confidence, Report, Stance
from researchagent.report.schema import cite, overall_confidence
from researchagent.settings import Settings

_CONFIDENCE_NOTE = {
    Confidence.HIGH: "corroborated across independent sources",
    Confidence.MEDIUM: "supported, with gaps or unresolved disagreement",
    Confidence.LOW: "thin evidence — treat as provisional",
}
_STANCE_LABEL = {
    Stance.CONSENSUS: "agreement",
    Stance.DISAGREEMENT: "disagreement",
    Stance.UNCORROBORATED: "single source",
}


def render_markdown(report: Report, settings: Settings) -> str:
    """The report as markdown."""
    lines: list[str] = []
    add = lines.append

    add(f"# {report.question}")
    add("")
    confidence = overall_confidence(report)
    add(
        f"Scope: {len(report.findings)} sub-questions, {len(report.bibliography)} sources, "
        f"{report.claim_count} claims, {report.disagreement_count} unresolved disagreement(s). "
        f"Overall confidence: {confidence.value} — {_CONFIDENCE_NOTE[confidence]}."
    )
    add("")
    add(
        f"Method: sources were searched, fetched and read in full, then reconciled claim by claim. "
        f"Run stopped: {report.stop_reason.value}."
    )
    add("")

    add("## Executive summary")
    add("")
    if report.executive_summary:
        for point in report.executive_summary:
            add(f"- {point}")
    else:
        add("- No evidence was gathered.")
    add("")

    add("## Findings")
    add("")
    for finding in report.findings:
        add(f"### {finding.question}")
        add("")
        mix = ", ".join(f"{count} {kind}" for kind, count in sorted(finding.source_mix.items())) or "no sources"
        verdict = finding.coverage.verdict.value if finding.coverage else "not researched"
        add(
            f"Scope: confidence {finding.confidence.value}; coverage {verdict}; "
            f"sources {mix}; {len(finding.groups)} claim group(s)."
        )
        add("")
        add(finding.summary)
        add("")
        for group in finding.groups:
            add(
                f"**{group.topic}** — {_STANCE_LABEL[group.stance]}, {group.support} source(s) {cite(group.source_ids)}"
            )
            add("")
            if group.conflict:
                add(f"Conflict: {group.conflict} {cite(group.source_ids)}")
                add("")
            if settings.report.include_quotes:
                for claim in sorted(group.claims, key=lambda c: (c.source_id, c.claim_id)):
                    add(f"> {claim.quote} — {cite([claim.source_id])}")
                    add("")
    if report.open_questions:
        add("## Open questions")
        add("")
        for question in report.open_questions:
            add(f"- {question}")
        add("")

    if report.limitations:
        add("## Limitations")
        add("")
        for limitation in report.limitations:
            add(f"- {limitation}")
        add("")

    add("## Sources")
    add("")
    for ref in report.bibliography:
        add(f"- {ref.source_id}. {ref.citation()} ({ref.kind.value})")
    add("")

    add("## Run")
    add("")
    usage = report.usage
    add(
        f"- searches {usage.searches}, fetches {usage.fetches} ({usage.fetch_failures} failed), "
        f"documents read {usage.documents}, claims {usage.claims}, critic calls {usage.critic_calls}, "
        f"iterations {usage.iterations}"
    )
    add(f"- {usage.seconds}s, {usage.tokens} tokens, ${usage.cost_usd:.4f}")
    if report.plan is not None:
        approved = f"approved by {report.plan.approved_by}" if report.plan.approved else "not approved"
        add(f"- plan {report.plan.plan_id} revision {report.plan.revision}, {approved}")
    add("")
    return "\n".join(lines).rstrip() + "\n"


def render_plan(report: Report) -> str:
    """The plan alone, for the approval step."""
    plan = report.plan
    if plan is None:
        return "no plan recorded\n"
    lines = [f"# Plan for: {plan.question}", "", f"plan {plan.plan_id}, revision {plan.revision}", ""]
    for sub in plan.sub_questions:
        mix = ", ".join(f"{count} {kind}" for kind, count in sorted(sub.target_mix.items())) or "any"
        lines.extend(
            [
                f"## {sub.id}. {sub.question}",
                "",
                f"- rationale: {sub.rationale or '—'}",
                f"- source mix (minimum): {mix}",
                f"- seed queries: {'; '.join(sub.seed_queries) or '—'}",
                "",
            ]
        )
    return "\n".join(lines)
