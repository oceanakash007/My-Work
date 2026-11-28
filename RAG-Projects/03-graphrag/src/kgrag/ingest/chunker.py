"""Chunking for extraction, which is a different problem from chunking for retrieval.

In a vector RAG system a chunk boundary in the wrong place costs some answer
quality: the retrieved passage is slightly less complete. In a graph system it
costs a *relation*. If "Helion Dynamics purchases cobalt and lithium from
Calder Minerals" is split between two chunks, that edge does not exist in the
graph, and no amount of retrieval tuning will find it, because there is nothing
to find. Every downstream question that depended on the edge fails, silently.

That changes three decisions:

1. **Never split mid-sentence.** A sentence is the smallest unit that can carry
   a complete triple, so it is the atomic unit here. Paragraph boundaries are
   preferred over sentence boundaries, and sentence boundaries over nothing;
   character positions are never cut into.

2. **Overlap by whole sentences, not characters.** A half-sentence of overlap
   gives the extractor a fragment with no subject, which produces either
   nothing or, worse, a triple attached to the wrong subject. The overlap here
   is a sentence count, converted to characters only for the offset
   bookkeeping.

3. **Carry the title into every chunk.** News prose uses the headline as an
   antecedent -- "The company said" in paragraph four refers to a name that
   appeared only in the headline and the first paragraph. Prefixing the title
   costs a few tokens per chunk and recovers a meaningful share of the
   subjects that would otherwise be unresolvable pronouns.
"""

from __future__ import annotations

from kgrag.models import Chunk
from kgrag.settings import ChunkSettings
from kgrag.textutils import prose_lines, split_sentences


def _paragraph_sentences(body: str) -> list[list[str]]:
    """Sentences grouped by paragraph, with headings and bullets removed."""
    paragraphs: list[list[str]] = []
    current: list[str] = []
    for line in prose_lines(body):
        current.extend(split_sentences(line))
        if current:
            paragraphs.append(current)
            current = []
    return [p for p in paragraphs if p]


def chunk_document(doc_id: str, body: str, settings: ChunkSettings, title: str = "") -> list[Chunk]:
    """Split a document body into overlapping, sentence-aligned chunks.

    Offsets are reported against ``body`` and are approximate when a sentence
    appears more than once: the search is forward-only from the previous
    match, so offsets are monotonic even when they are not exact. They are used
    for operator display and for locating a mention inside a chunk, never for
    slicing, so monotonicity is the property that matters.
    """
    paragraphs = _paragraph_sentences(body)
    if not paragraphs:
        return []

    flat: list[str] = [s for para in paragraphs for s in para]
    # Index of the first sentence of each paragraph, so a chunk can prefer to
    # end on a paragraph boundary.
    para_starts = set()
    running = 0
    for para in paragraphs:
        para_starts.add(running)
        running += len(para)

    chunks: list[Chunk] = []
    index = 0
    ordinal = 0
    cursor = 0  # character position in `body`, for monotonic offsets

    while index < len(flat):
        taken: list[str] = []
        size = 0
        end_index = index
        while end_index < len(flat):
            sentence = flat[end_index]
            if size and size + len(sentence) + 1 > settings.target_chars:
                break
            taken.append(sentence)
            size += len(sentence) + 1
            end_index += 1

        if not taken:  # one sentence longer than target_chars: emit it whole
            taken = [flat[index]]
            end_index = index + 1

        # Prefer to end on a paragraph boundary if one is within the last 25%
        # of the chunk. Ending mid-paragraph is what most often separates a
        # pronoun from its antecedent.
        if end_index < len(flat):
            window_start = index + max(1, int(len(taken) * 0.75))
            candidates = [p for p in para_starts if window_start <= p < end_index]
            if candidates:
                end_index = max(candidates)
                taken = flat[index:end_index]

        text = " ".join(taken)
        start = body.find(taken[0], cursor)
        if start < 0:
            start = cursor
        end = start + len(text)
        cursor = start + len(taken[0])

        chunks.append(
            Chunk.make(
                doc_id=doc_id,
                ordinal=ordinal,
                text=f"{title}\n\n{text}" if title else text,
                start=start,
                end=end,
                title=title,
            )
        )
        ordinal += 1

        # Overlap: step back whole sentences until the overlap budget is spent.
        step_back = 0
        budget = settings.overlap_chars
        while step_back < len(taken) - 1 and budget > 0:
            step_back += 1
            budget -= len(taken[-step_back]) + 1
        next_index = end_index - step_back
        # Guard against a zero-length step when one sentence exceeds the whole
        # overlap budget, which would loop forever.
        index = next_index if next_index > index else end_index

    # A trailing chunk far below min_chars carries almost no extractable
    # content but still costs a full LLM call. Fold it into its predecessor.
    if len(chunks) > 1 and len(chunks[-1].text) < settings.min_chars:
        tail = chunks.pop()
        prev = chunks.pop()
        merged_text = prev.text
        # The tail overlaps the previous chunk; append only what is new.
        tail_body = tail.text.split("\n\n", 1)[-1] if title else tail.text
        prev_body = prev.text.split("\n\n", 1)[-1] if title else prev.text
        for sentence in split_sentences(tail_body):
            if sentence not in prev_body:
                merged_text = f"{merged_text} {sentence}"
        chunks.append(
            Chunk.make(
                doc_id=doc_id,
                ordinal=prev.ordinal,
                text=merged_text,
                start=prev.start,
                end=tail.end,
                title=title,
            )
        )
    return chunks
