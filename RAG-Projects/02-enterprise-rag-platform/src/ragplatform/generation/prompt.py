"""Prompt assembly with citation markers and a context budget.

Two jobs:

1. Turn retrieved chunks into numbered context blocks whose `[n]` markers the
   model is told to reuse, and keep the mapping n -> chunk so every marker in
   the answer resolves to a real page and line range.

2. Enforce a token budget. Retrieval returns top_k chunks; nothing guarantees
   they fit. Silently letting the provider truncate is the worst outcome,
   because it drops the *tail* of the context -- exactly where the lower-ranked
   but sometimes decisive chunks live -- with no signal anywhere. We instead
   drop whole chunks from the bottom of the ranking and record how many were
   dropped.

The "lost in the middle" effect (Liu et al. 2023) says model attention to
context is U-shaped: material at the start and end of a long context is
recalled far better than material in the middle. `ordering="edges"` exploits
that by placing rank 1 first, rank 2 last, and the rest inward -- so the two
strongest chunks land in the two strongest positions.
"""

from __future__ import annotations

from dataclasses import dataclass

from ragplatform.generation.providers import LLMMessage, estimate_tokens
from ragplatform.models import Citation, ScoredChunk

SYSTEM_PROMPT = """\
You are a careful question-answering assistant. You answer ONLY from the \
numbered context passages provided by the user. You have no other knowledge \
for the purposes of this task.

Rules, in priority order:

1. GROUNDING. Every factual claim in your answer must be supported by one of \
the numbered passages. If the passages do not contain the answer, reply \
exactly: "I don't know based on the provided documents." Do not guess, do not \
fill gaps from general knowledge, and do not tell the user what is "likely".

2. CITATION. Cite the passage that supports each claim with its bracketed \
number, e.g. [2]. Place the marker immediately after the claim it supports. A \
claim drawn from two passages gets both, e.g. [1][3]. Never cite a number that \
was not given to you.

3. FIDELITY. Prefer the passages' own wording for technical terms, names, \
figures and dates. Do not round numbers, do not convert units, and do not \
"correct" the source.

3b. SCOPE. The passages you have been given are the ONLY ones this user is \
authorised to see. Other documents exist that they may not read. Never refer to \
the existence of material you were not given, never speculate about what other \
documents might say, and never explain that information was withheld -- say \
only that the available documents do not contain the answer.

4. CONFLICT. If passages disagree, say so explicitly and cite both sides \
rather than silently choosing one.

5. BREVITY. Answer the question that was asked and stop. No preamble, no \
restating the question, no offers of further help.\
"""

LOW_CONFIDENCE_NOTE = """\

RETRIEVAL CONFIDENCE IS LOW for this query: the passages below were the best \
available but may not be relevant. Apply rule 1 strictly -- if they do not \
actually answer the question, say you don't know rather than stretching them.\
"""

ABSTAIN_TEXT = "I don't know based on the documents available to you."


@dataclass
class BuiltPrompt:
    messages: list[LLMMessage]
    citations: list[Citation]
    included_chunks: int
    dropped_chunks: int
    context_tokens: int


def _preview(text: str, limit: int = 200) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 1].rstrip() + "…"


def order_for_attention(chunks: list[ScoredChunk], ordering: str) -> list[ScoredChunk]:
    """`relevance` = plain rank order. `edges` = strongest at both ends."""
    if ordering != "edges" or len(chunks) < 3:
        return list(chunks)
    head: list[ScoredChunk] = []
    tail: list[ScoredChunk] = []
    for i, chunk in enumerate(chunks):
        (head if i % 2 == 0 else tail).append(chunk)
    return head + list(reversed(tail))


def build_prompt(
    query: str,
    chunks: list[ScoredChunk],
    max_context_tokens: int = 6000,
    low_confidence: bool = False,
    ordering: str = "edges",
) -> BuiltPrompt:
    """Assemble the system+user messages and the citation table.

    Citation numbers follow *relevance* rank, not the order the passages appear
    in the prompt, so [1] always means "the best-matching passage" no matter how
    they were laid out for attention.
    """
    budget = max_context_tokens
    kept: list[ScoredChunk] = []
    used = 0

    for chunk in chunks:
        cost = estimate_tokens(chunk.chunk.text) + 16  # +16 for the marker/header
        if used + cost > budget and kept:
            break
        kept.append(chunk)
        used += cost

    dropped = len(chunks) - len(kept)

    citations = [
        Citation(
            marker=i,
            chunk_id=sc.chunk.chunk_id,
            doc_id=sc.chunk.doc_id,
            title=str(sc.chunk.metadata.get("title", sc.chunk.doc_id)),
            page=sc.chunk.page,
            score=round(float(sc.score), 6),
            preview=_preview(sc.chunk.text),
        )
        for i, sc in enumerate(kept, start=1)
    ]
    marker_of = {c.chunk_id: c.marker for c in citations}

    blocks: list[str] = []
    for sc in order_for_attention(kept, ordering):
        marker = marker_of[sc.chunk.chunk_id]
        blocks.append(
            f"[{marker}] (document: {sc.chunk.doc_id}, p.{sc.chunk.page})\n{sc.chunk.text.strip()}"
        )

    context = "\n\n".join(blocks)
    system = SYSTEM_PROMPT + (LOW_CONFIDENCE_NOTE if low_confidence else "")
    user = (
        "<context>\n"
        f"{context}\n"
        "</context>\n\n"
        "<question>\n"
        f"{query}\n"
        "</question>\n\n"
        "Answer using only the context above, citing passage numbers."
    )

    return BuiltPrompt(
        messages=[LLMMessage(role="system", content=system), LLMMessage(role="user", content=user)],
        citations=citations,
        included_chunks=len(kept),
        dropped_chunks=dropped,
        context_tokens=used,
    )
