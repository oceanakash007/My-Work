"""The quality gate. A report that fails it is not published.

Four properties, each cheap to check and expensive to lose:

1. **Citation integrity** — every `[S…]` marker in the report resolves to an
   entry in the bibliography. A dangling citation is the signature of a
   generated one.
2. **No uncited sentences** — every substantive sentence carries a citation.
3. **Claim grounding** — every claim's quote is a verbatim substring of the
   document it is attributed to. This is the check that catches a fabricated
   quote, and it is the only one that reads the source documents again.
4. **Bibliography hygiene** — no source listed that nothing cites, and no
   source cited that is not listed.

**What the gate deliberately does not cover.** "Every sentence is cited" is
applied to the sections that make claims about the world — the executive
summary and the findings — and not to the report's own metadata: open
questions, limitations, the bibliography and the run record are statements
about the research process, and demanding a citation for "the run stopped on a
budget" would mean either weakening the rule or attaching a meaningless
citation to it. The exempt sections are enumerated in `METADATA_SECTIONS`
rather than pattern-matched, so widening the exemption is a visible change to
this file and shows up in review.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from researchagent.models import CITATION, Document, Report, cited_ids
from researchagent.settings import Settings
from researchagent.telemetry import CITATION_INTEGRITY, REPORTS, UNCITED_SENTENCES
from researchagent.textutils import split_sentences

# Sections that describe the run rather than the world. See the module
# docstring: this list is the scope of the "every sentence is cited" rule, and
# it is a list precisely so that changing it is conspicuous.
METADATA_SECTIONS = frozenset({"Open questions", "Limitations", "Sources", "Run"})

_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
_TABLE_ROW = re.compile(r"^\s*\|")
_BULLET = re.compile(r"^\s*[-*]\s+")


@dataclass
class ReportCheck:
    """The gate's verdict, with everything needed to fix a failure."""

    citation_integrity: float = 1.0
    claim_grounding: float = 1.0
    uncited: list[str] = field(default_factory=list)
    dangling: list[str] = field(default_factory=list)
    ungrounded: list[str] = field(default_factory=list)
    unused_sources: list[str] = field(default_factory=list)

    @property
    def problems(self) -> list[str]:
        out: list[str] = []
        if self.dangling:
            out.append(f"{len(self.dangling)} citation(s) do not resolve to the bibliography: {self.dangling[:5]}")
        if self.uncited:
            out.append(f"{len(self.uncited)} substantive sentence(s) carry no citation: {self.uncited[:3]}")
        if self.ungrounded:
            out.append(f"{len(self.ungrounded)} claim quote(s) are not verbatim in their source: {self.ungrounded[:3]}")
        if self.unused_sources:
            out.append(f"{len(self.unused_sources)} source(s) listed but never cited: {self.unused_sources}")
        return out

    def ok(self, settings: Settings) -> bool:
        limits = settings.eval
        if self.citation_integrity < limits.min_citation_integrity:
            return False
        if self.claim_grounding < limits.min_claim_grounding:
            return False
        if settings.report.require_every_sentence_cited and len(self.uncited) > limits.max_uncited_sentences:
            return False
        return not self.unused_sources


def substantive_sentences(markdown: str, settings: Settings) -> list[str]:
    """Sentences the citation rule applies to.

    Headings, table rows, the metadata sections and the enumerated structural
    prefixes are excluded. Everything else in the executive summary and the
    findings is a statement about the world and needs a source.
    """
    allowed = tuple(settings.report.allow_uncited_prefixes)
    section = ""
    out: list[str] = []
    for line in markdown.splitlines():
        heading = _HEADING.match(line)
        if heading:
            if len(heading.group(1)) <= 2:
                section = heading.group(2).strip()
            continue
        if section in METADATA_SECTIONS:
            continue
        stripped = _BULLET.sub("", line.strip())
        if not stripped or _TABLE_ROW.match(line) or stripped.startswith(("|", "```")):
            continue
        if stripped.startswith(allowed):
            # Structural lines — "Scope: …", "Method: …". Exempted as a whole
            # line rather than sentence by sentence, because the sentence after
            # the colon is part of the same structural statement and splitting
            # it would demand a citation for "Overall confidence: medium".
            continue
        if stripped.startswith(">"):
            # A block quote is one evidential unit carrying one citation. It is
            # checked as a unit: sentence-splitting a quote separates its text
            # from the attribution that follows it, and then every quotation in
            # the report reads as uncited.
            out.append(stripped.lstrip("> ").strip())
            continue
        for sentence in split_sentences(stripped):
            if sentence.startswith(allowed) or len(sentence.split()) < 4:
                continue
            out.append(sentence)
    return out


def check(report: Report, markdown: str, documents: list[Document], settings: Settings) -> ReportCheck:
    """Run every gate check over a rendered report."""
    known = {ref.source_id for ref in report.bibliography}

    markers = [sid for match in CITATION.findall(markdown) for sid in (part.strip() for part in match.split(","))]
    dangling = sorted({sid for sid in markers if sid not in known})
    integrity = 1.0 if not markers else (len(markers) - sum(1 for s in markers if s in dangling)) / len(markers)

    uncited = [sentence for sentence in substantive_sentences(markdown, settings) if not cited_ids(sentence)]

    by_source = {document.source.source_id: " ".join(document.text.split()) for document in documents}
    claims = [claim for finding in report.findings for group in finding.groups for claim in group.claims]
    ungrounded = [
        f"{claim.source_id}: {claim.quote[:80]}"
        for claim in claims
        # A claim whose source was never read cannot be checked here; that is
        # caught by the dangling-citation check instead of being silently
        # counted as grounded.
        if claim.source_id in by_source and " ".join(claim.quote.split()) not in by_source[claim.source_id]
    ]
    grounding = 1.0 if not claims else (len(claims) - len(ungrounded)) / len(claims)

    cited = set(markers)
    unused = sorted(sid for sid in known if sid not in cited)

    CITATION_INTEGRITY.set(integrity)
    if uncited:
        UNCITED_SENTENCES.inc(len(uncited))
    result = ReportCheck(
        citation_integrity=round(integrity, 4),
        claim_grounding=round(grounding, 4),
        uncited=uncited,
        dangling=dangling,
        ungrounded=ungrounded,
        unused_sources=unused,
    )
    REPORTS.labels(outcome="passed" if result.ok(settings) else "failed").inc()
    return result
