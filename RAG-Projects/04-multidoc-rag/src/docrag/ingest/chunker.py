"""Parent-child ("small-to-big") chunking.

The trade-off this solves has a name in every retrieval paper and is usually
resolved badly: **retrieval precision versus context sufficiency**.

A vector for a 1500-token section is the average of everything in it. A query
about the termination-notice period matches that vector weakly, because the
notice period is one sentence in forty and the other thirty-nine pull the
vector toward "a contract about services in general". Chunk small, and the
query lands squarely on the sentence -- but then the generator receives a
200-token fragment with no defined terms, no exceptions, and no idea that the
next paragraph says "except as provided in Section 9".

So: match on children, read parents. Every child carries a pointer to the
section it was cut from, retrieval returns children, and the context that
reaches the generator is the union of their parents. Precision comes from the
small vector; sufficiency comes from the large text.

Two details matter more than they look.

**Parents follow headings when the document has them.** A section boundary is
the author's own statement that the topic changed, and a chunker that ignores
it in favour of a token budget will cut "Termination" in half and glue the
tail onto "Governing Law". When a section overruns the parent budget it is
split at paragraph boundaries; when a document has no headings at all, parents
are built from paragraphs up to the budget.

**Children overlap by whole sentences, never characters.** A child that begins
mid-sentence embeds a fragment whose first clause has no subject, and matches
queries badly for that reason alone.

Token counts are approximated as words × 1.3, which is within 10% of BPE
counts on English prose and needs no tokenizer dependency. The budgets are
targets, not contracts; nothing downstream relies on an exact count.
"""

from __future__ import annotations

import re

from docrag.models import ChildChunk, ParentChunk
from docrag.settings import ChunkSettings
from docrag.textutils import split_sentences

_HEADING = re.compile(r"^\s{0,3}(#{1,6})\s+(.+?)\s*#*\s*$")
_NUMBERED_HEADING = re.compile(r"^\s{0,3}(\d+(?:\.\d+)*)[.)]?\s+([A-Z][^\n]{2,80})$")
_TOKENS_PER_WORD = 1.3


def approx_tokens(text: str) -> int:
    return int(len(text.split()) * _TOKENS_PER_WORD) or (1 if text.strip() else 0)


def _sections(body: str) -> list[tuple[str, str]]:
    """Split on markdown or numbered headings. Returns (heading, text) pairs."""
    sections: list[tuple[str, list[str]]] = []
    heading = ""
    buffer: list[str] = []
    for line in body.splitlines():
        match = _HEADING.match(line) or _NUMBERED_HEADING.match(line)
        if match:
            if buffer and "".join(buffer).strip():
                sections.append((heading, buffer))
            heading = (
                match.group(2).strip()
                if match.re is _HEADING
                else (f"{match.group(1)} {match.group(2).strip()}")
            )
            buffer = []
            continue
        buffer.append(line)
    if buffer and "".join(buffer).strip():
        sections.append((heading, buffer))
    return [(h, "\n".join(lines).strip()) for h, lines in sections]


def _paragraphs(text: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]


def _units(text: str, max_tokens: int) -> list[str]:
    """Paragraphs, except that a paragraph over the budget becomes sentences.

    Legal text runs to single paragraphs of 400 tokens. Splitting only at
    paragraph boundaries left such a paragraph whole and produced a parent
    over the maximum -- caught by the test that asserts the maximum.
    """
    # Per-sentence token estimates round down, so their sum understates the
    # joined text by up to one token per sentence; the budget is applied
    # with a margin so the assembled parent stays under the maximum.
    budget = int(max_tokens * 0.9)
    units: list[str] = []
    for paragraph in _paragraphs(text):
        if approx_tokens(paragraph) <= budget:
            units.append(paragraph)
            continue
        current: list[str] = []
        size = 0
        for sentence in split_sentences(paragraph):
            tokens = approx_tokens(sentence)
            if current and size + tokens > budget:
                units.append(" ".join(current))
                current, size = [], 0
            current.append(sentence)
            size += tokens
        if current:
            units.append(" ".join(current))
    return units


def _split_oversized(heading: str, text: str, max_tokens: int) -> list[tuple[str, str]]:
    """Split a section that exceeds the parent budget at paragraph (or sentence) boundaries."""
    paragraphs = _units(text, max_tokens)
    out: list[tuple[str, str]] = []
    current: list[str] = []
    size = 0
    part = 1
    budget = int(max_tokens * 0.95)
    for paragraph in paragraphs:
        tokens = approx_tokens(paragraph)
        if current and size + tokens > budget:
            out.append((f"{heading} (part {part})" if heading else f"part {part}", "\n\n".join(current)))
            part += 1
            current, size = [], 0
        current.append(paragraph)
        size += tokens
    if current:
        label = (
            (f"{heading} (part {part})" if part > 1 else heading)
            if heading
            else (f"part {part}" if part > 1 else "")
        )
        out.append((label, "\n\n".join(current)))
    return out


def build_parents(doc_id: str, body: str, settings: ChunkSettings) -> list[ParentChunk]:
    sections = _sections(body)
    if not sections:
        return []

    # Documents with no headings: pack paragraphs up to the target.
    if len(sections) == 1 and not sections[0][0]:
        packed: list[tuple[str, str]] = []
        current: list[str] = []
        size = 0
        for paragraph in _paragraphs(sections[0][1]):
            tokens = approx_tokens(paragraph)
            if current and size + tokens > settings.parent_target_tokens:
                packed.append(("", "\n\n".join(current)))
                current, size = [], 0
            current.append(paragraph)
            size += tokens
        if current:
            packed.append(("", "\n\n".join(current)))
        sections = packed

    parents: list[ParentChunk] = []
    for heading, text in sections:
        pieces = (
            _split_oversized(heading, text, settings.parent_max_tokens)
            if approx_tokens(text) > settings.parent_max_tokens
            else [(heading, text)]
        )
        for piece_heading, piece_text in pieces:
            if not piece_text.strip():
                continue
            parents.append(
                ParentChunk.make(
                    doc_id=doc_id,
                    ordinal=len(parents),
                    heading=piece_heading,
                    text=piece_text,
                    token_count=approx_tokens(piece_text),
                )
            )
    return parents


def build_children(parent: ParentChunk, settings: ChunkSettings) -> list[ChildChunk]:
    """Cut a parent into overlapping, sentence-aligned children.

    The heading is prefixed to every child's text. It is a few tokens and it
    is frequently the only thing in a child that says what the passage is
    *about*: "The notice period is thirty days" embeds very differently under
    "Termination" than it does bare.
    """
    sentences: list[str] = []
    for paragraph in _paragraphs(parent.text):
        sentences.extend(split_sentences(paragraph))
    if not sentences:
        return []

    prefix = f"{parent.heading}: " if parent.heading else ""
    children: list[ChildChunk] = []
    index = 0
    while index < len(sentences):
        taken: list[str] = []
        size = 0
        end = index
        while end < len(sentences):
            tokens = approx_tokens(sentences[end])
            if taken and size + tokens > settings.child_target_tokens:
                break
            taken.append(sentences[end])
            size += tokens
            end += 1
        if not taken:
            taken, end = [sentences[index]], index + 1

        text = prefix + " ".join(taken)
        children.append(
            ChildChunk.make(
                doc_id=parent.doc_id,
                parent_id=parent.parent_id,
                ordinal=len(children),
                text=text,
                token_count=approx_tokens(text),
            )
        )

        # Step back whole sentences until the overlap budget is spent.
        step_back, budget = 0, settings.child_overlap_tokens
        while step_back < len(taken) - 1 and budget > 0:
            step_back += 1
            budget -= approx_tokens(taken[-step_back])
        next_index = end - step_back
        index = next_index if next_index > index else end

    # A trailing sliver carries almost nothing and still costs a vector.
    if len(children) > 1 and children[-1].token_count < settings.child_min_tokens:
        tail = children.pop()
        last = children[-1]
        merged = ChildChunk.make(
            doc_id=last.doc_id,
            parent_id=last.parent_id,
            ordinal=last.ordinal,
            text=last.text + " " + tail.text.removeprefix(prefix),
            token_count=last.token_count + tail.token_count,
        )
        children[-1] = merged
    return children


def chunk_document(
    doc_id: str, body: str, settings: ChunkSettings
) -> tuple[list[ParentChunk], list[ChildChunk]]:
    parents = build_parents(doc_id, body, settings)
    children = [child for parent in parents for child in build_children(parent, settings)]
    return parents, children
