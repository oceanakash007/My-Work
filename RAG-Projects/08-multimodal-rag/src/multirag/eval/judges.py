"""What the golden set measures.

The metric that matters is **visual grounding**, and it exists because of one
specific way this system can fail without anyone noticing: retrieval quietly
stops returning figures, every chart question is answered from the surrounding
prose, and every *text* metric stays exactly where it was. Text-RAGAS-style
scores cannot see that failure. This can:

    of the questions that can ONLY be answered by looking at an image,
    what fraction were answered correctly AND cited a figure?

Both halves are required. Citing a figure while getting the answer wrong is a
system that retrieved the right picture and could not read it; getting the
answer right while citing prose means the corpus leaked the answer into the text
and the question was never image-only — which is a bug in the *golden set*, and
`test_eval.py` checks for it.

Everything here is deterministic and needs no model, so the evaluation runs in
CI with no key and no spend.
"""

from __future__ import annotations

from dataclasses import dataclass

from multirag.models import Answer, Modality, cited_markers
from multirag.textutils import stem_set


@dataclass(frozen=True)
class Judgement:
    name: str
    score: float
    detail: str = ""


def _contains(text: str, expected: str) -> bool:
    """Substring match, then a stem-overlap fallback.

    Exact substring first because most expected answers are a name or a
    number; stem overlap second so an answer that says "Pumped storage" still
    matches an expectation of "pumped", and a run is not failed over
    inflection.
    """
    if not expected:
        return True
    if expected.lower() in text.lower():
        return True
    wanted = stem_set(expected)
    return bool(wanted) and wanted <= stem_set(text)


def judge_accuracy(answer: Answer, expected: list[str]) -> Judgement:
    if not expected:
        return Judgement("answer_accuracy", 1.0, "nothing asserted")
    missing = [item for item in expected if not _contains(answer.text, item)]
    score = (len(expected) - len(missing)) / len(expected)
    return Judgement("answer_accuracy", score, "all present" if not missing else f"missing {missing}")


def judge_visual_grounding(answer: Answer, expected: list[str], expected_figure: str) -> Judgement:
    """Correct *and* grounded in an image. Both halves, or zero."""
    cited = [citation for citation in answer.citations if citation.modality is Modality.FIGURE]
    if not cited:
        return Judgement("visual_grounding", 0.0, "no figure cited — answered from text")
    if expected_figure and not any(expected_figure.lower() in citation.marker.lower() for citation in cited):
        return Judgement("visual_grounding", 0.0, f"cited {[c.marker for c in cited]}, expected {expected_figure}")
    correct = judge_accuracy(answer, expected)
    if correct.score < 1.0:
        return Judgement("visual_grounding", 0.0, f"figure cited but answer wrong: {correct.detail}")
    return Judgement("visual_grounding", 1.0, f"answered from {[c.marker for c in cited]}")


def judge_citation_integrity(answer: Answer) -> Judgement:
    """Every marker in the text resolves to a chunk that was retrieved.

    A marker that resolves to nothing is the signature of a generated citation,
    and it is the failure that makes a cited answer worse than an uncited one.
    """
    markers = cited_markers(answer.text)
    if not markers:
        return Judgement("citation_integrity", 0.0 if answer.text and not answer.abstained else 1.0, "no citations")
    known = {citation.marker for citation in answer.citations}
    dangling = sorted({marker for marker in markers if marker not in known})
    score = (len(markers) - sum(1 for marker in markers if marker in dangling)) / len(markers)
    return Judgement("citation_integrity", score, "all resolve" if not dangling else f"dangling {dangling}")


def judge_modality(answer: Answer, expected: str) -> Judgement:
    """Did the answer rest on the kind of evidence the question needs?

    A question whose answer is in a table, answered from prose that mentions
    the table, is wrong in a way that reads as right.
    """
    if not expected:
        return Judgement("modality_precision", 1.0, "no modality asserted")
    present = {citation.modality.value for citation in answer.citations}
    return Judgement(
        "modality_precision",
        1.0 if expected in present else 0.0,
        f"cited {sorted(present)}, expected {expected}",
    )


def judge_abstention(answer: Answer, should_abstain: bool) -> Judgement:
    if not should_abstain:
        return Judgement("abstention", 1.0, "not an abstention case")
    lowered = answer.text.lower()
    # Matched against the refusals this system actually emits, not a guess.
    # A judge whose phrase list has drifted from the generator scores every
    # correct abstention as a failure.
    refused = answer.abstained or any(
        phrase in lowered for phrase in ("do not address", "does not address", "no evidence", "cannot answer")
    )
    return Judgement("abstention", 1.0 if refused else 0.0, "abstained" if refused else "answered anyway")
