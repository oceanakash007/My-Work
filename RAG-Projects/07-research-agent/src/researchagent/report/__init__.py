"""Report construction, rendering and the quality gate."""

from __future__ import annotations

from researchagent.report.checks import METADATA_SECTIONS, ReportCheck, check, substantive_sentences
from researchagent.report.render import render_markdown, render_plan
from researchagent.report.schema import build_report, cite, overall_confidence, sentence_for, summarise

__all__ = [
    "METADATA_SECTIONS",
    "ReportCheck",
    "build_report",
    "check",
    "cite",
    "overall_confidence",
    "render_markdown",
    "render_plan",
    "sentence_for",
    "substantive_sentences",
    "summarise",
]
