"""Answer prompts.

Two prompts because the two modes have genuinely different failure modes, and
a single prompt tuned for both is tuned for neither.

The **local** prompt guards against a specific and common error: the model is
handed both graph relations and the raw chunks behind them, and it reverts to
summarising the prose while ignoring the joins -- which is the one thing the
graph contributed. So it is told explicitly that the relations are the
primary evidence and the chunks are there for detail.

The **global** prompt guards against the opposite: partial answers derived
from community summaries are inherently abstract, and a model asked to
synthesise them will happily produce something that sounds authoritative and
names nothing. So it is told to name the specific entities behind each
pattern.

Both say what to do when the evidence does not answer the question. That
instruction is load-bearing: without it, a model handed six irrelevant
community summaries will construct an answer out of them rather than decline.

Ordering follows "Lost in the Middle" (Liu et al., 2023): the question is
repeated at the end of the prompt, after the context, because instructions
placed before a long context are the ones most often lost.
"""

from __future__ import annotations

from kgrag.models import ContextUnit, RetrievalMode

LOCAL_SYSTEM = """You answer questions from a knowledge graph.

The context has three kinds of item:
  RELATION - a fact the graph holds about how two entities are connected.
             These are the primary evidence. They were assembled by joining
             statements from across many documents, so they say things no
             single passage says.
  ENTITY   - what an entity is.
  PASSAGE  - the source text behind those entities. Use it for specifics the
             graph does not carry: figures, dates, qualifications, quotes.

Rules:
- Answer ONLY from the context. Never use outside knowledge.
- Lead with the relationships. If the answer is a chain -- A supplies B which
  supplies C -- say so as a chain.
- Quote exact figures and dates from the PASSAGE items where they are relevant.
- If the context does not answer the question, say exactly what IS known about
  the entities involved, then say plainly what is missing. Do not guess.
- Cite the entities and relations you used by name."""

GLOBAL_SYSTEM = """You answer corpus-wide questions by synthesising partial answers, each
derived from one community of a knowledge graph.

Each partial carries a relevance score. Weight them accordingly; a low-scoring
partial is usually noise.

Rules:
- Answer ONLY from the partials. Never use outside knowledge.
- Where several communities show the same pattern, name the pattern once and
  then name the specific entities in each community that instantiate it. An
  answer that says "several companies face supply risk" without naming them is
  a failed answer.
- Where communities disagree or describe unrelated things, say so rather than
  forcing a synthesis.
- If the partials do not answer the question, say so plainly."""

VECTOR_SYSTEM = """You answer questions from retrieved passages.

Rules:
- Answer ONLY from the passages. Never use outside knowledge.
- Quote exact figures and dates.
- If the passages do not answer the question, say so plainly and do not guess."""

_KIND_LABEL = {
    "relation": "RELATION",
    "entity": "ENTITY",
    "chunk": "PASSAGE",
    "community": "COMMUNITY",
}


def system_prompt(mode: RetrievalMode) -> str:
    if mode is RetrievalMode.GLOBAL:
        return GLOBAL_SYSTEM
    if mode is RetrievalMode.VECTOR:
        return VECTOR_SYSTEM
    return LOCAL_SYSTEM


def render_context(units: list[ContextUnit], max_chars: int) -> str:
    """Render context units, truncating at a unit boundary.

    Truncating mid-unit would hand the model half a relation or half a
    passage, and a half-relation ("Helion Dynamics supplies") is worse than no
    relation: it reads as a complete statement with a missing object, and
    models complete it.
    """
    lines: list[str] = []
    used = 0
    for index, unit in enumerate(units, start=1):
        label = _KIND_LABEL.get(unit.kind, unit.kind.upper())
        rendered = f"[{index}] {label}: {unit.text}"
        if used + len(rendered) > max_chars and lines:
            break
        lines.append(rendered)
        used += len(rendered) + 1
    return "\n".join(lines)


def user_prompt(question: str, units: list[ContextUnit], max_chars: int) -> str:
    return (
        f"CONTEXT:\n{render_context(units, max_chars)}\n\n"
        f"QUESTION: {question}\n\n"
        "Answer the question using only the context above."
    )
