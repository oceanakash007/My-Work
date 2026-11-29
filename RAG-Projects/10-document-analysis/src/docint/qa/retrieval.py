"""Anchored retrieval for open-ended questions.

Chunks are **clauses**, not token windows. In a legal document the clause is the
unit a citation has to name: an answer that says "page 2" makes a reader search
the page, and an answer citing "Section 5.1, page 2" with the sentence quoted
can be checked in seconds. A token-window chunk spanning the end of 5.1 and the
start of 5.2 cannot be cited as either.

Retrieval itself is lexical — IDF-weighted term overlap with a boost for a
clause heading match. Deliberately so, for two reasons specific to this domain:

* **Reproducibility.** The same corpus and question return the same passages, on
  every machine, with no key and no spend. A compliance answer that depends on
  which embedding-model version was loaded is an answer nobody can reproduce for
  an auditor.
* **Exact terms matter more than paraphrase here.** "Section 5.1", "GBP
  1,200,000", "seventy-two hours" — the questions asked of contracts are full of
  literal strings, and that is precisely where dense retrieval is weakest.

A dense or hybrid retriever belongs here for a large corpus of varied documents,
and the interface is the seam for it. The anchoring, the citation format and the
clause chunking do not change.
"""

from __future__ import annotations

import math
import re
from collections import Counter

from docint.logging_setup import get_logger
from docint.models import Anchor, BlockKind, Chunk, Document, Retrieved
from docint.settings import Settings
from docint.telemetry import RETRIEVALS

log = get_logger(__name__)

_WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9.,%£€$-]*")

STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "if",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "shall",
        "that",
        "the",
        "their",
        "there",
        "this",
        "to",
        "was",
        "were",
        "what",
        "when",
        "which",
        "who",
        "will",
        "with",
        "would",
        "you",
    ]
)


def tokens(text: str) -> list[str]:
    """Lower-cased tokens, keeping the characters that carry meaning here.

    `.`, `,`, `%`, and currency symbols stay inside a token so that "1,200,000",
    "£1.2m", "5.1" and "72" survive as single terms. A whitespace-and-alpha
    tokeniser turns a liability cap into three meaningless numbers, and every
    question about a specific figure then fails.
    """
    return [match.group(0).lower().strip(".,") for match in _WORD.finditer(text) if match.group(0).strip(".,")]


def content_terms(text: str) -> list[str]:
    return [token for token in tokens(text) if token not in STOPWORDS]


def chunk_document(document: Document, settings: Settings) -> list[Chunk]:
    """One chunk per clause, or per block where there is no clause structure.

    A financial statement has no clauses, so it falls back to blocks — and the
    fallback is recorded in the chunk's `kind` rather than pretended away, so a
    citation from such a document says "page 1" and not a clause label it does
    not have.
    """
    chunks: list[Chunk] = []
    if settings.retrieval.chunk_strategy == "clause" and document.clauses:
        for clause in document.clauses:
            text = " ".join(clause.text.split())
            if len(text) < 30:
                continue
            for index, piece in enumerate(_split(text, settings.retrieval.max_chunk_chars)):
                chunks.append(
                    Chunk(
                        chunk_id=f"{clause.clause_id}:{index}",
                        doc_id=document.doc_id,
                        text=piece,
                        anchor=Anchor(
                            doc_id=document.doc_id,
                            page=clause.page,
                            bbox=clause.bbox,
                            quote=piece[:300],
                            clause_label=clause.label,
                            clause_id=clause.clause_id,
                        ),
                        clause_label=clause.label,
                        heading=clause.heading,
                        kind=BlockKind.CLAUSE,
                    )
                )
        if chunks:
            return chunks

    for block in document.blocks:
        if block.kind is BlockKind.FOOTER or len(block.text) < 30:
            continue
        chunks.append(
            Chunk(
                chunk_id=block.block_id,
                doc_id=document.doc_id,
                text=" ".join(block.text.split()),
                anchor=Anchor(
                    doc_id=document.doc_id,
                    page=block.page,
                    bbox=block.bbox,
                    quote=" ".join(block.text.split())[:300],
                    block_ids=(block.block_id,),
                ),
                kind=block.kind,
            )
        )
    for table in document.tables:
        # A table is chunked as its linearised rows: "Revenue: 48,200 | 41,650".
        # Flattened as a bare grid of numbers it embeds as noise and retrieves
        # for any question mentioning any of them.
        rendered = " ; ".join(
            f"{row[0]}: "
            + ", ".join(f"{header}={cell}" for header, cell in zip(table.header[1:], row[1:], strict=False))
            for row in table.rows
            if row
        )
        if len(rendered) < 30:
            continue
        chunks.append(
            Chunk(
                chunk_id=table.table_id,
                doc_id=document.doc_id,
                text=f"{' | '.join(table.header)} ; {rendered}",
                anchor=Anchor(
                    doc_id=document.doc_id,
                    page=table.page,
                    bbox=table.bbox,
                    quote=rendered[:300],
                    clause_label="table",
                ),
                kind=BlockKind.TABLE_ROW,
            )
        )
    return chunks


def _split(text: str, limit: int) -> list[str]:
    """Split an over-long clause on sentence boundaries, never mid-sentence.

    A chunk that begins mid-sentence cannot be quoted in a citation, and a
    citation whose quote reads "...within thirty (30) days of being notified" is
    a citation a reviewer has to go and complete by hand.
    """
    if len(text) <= limit:
        return [text]
    parts: list[str] = []
    current = ""
    for sentence in re.split(r"(?<=[.;])\s+", text):
        if len(current) + len(sentence) + 1 > limit and current:
            parts.append(current.strip())
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        parts.append(current.strip())
    return parts


class ClauseRetriever:
    """IDF-weighted lexical retrieval over anchored clause chunks."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.chunks: list[Chunk] = []
        self._document_frequency: Counter[str] = Counter()
        self._term_counts: list[Counter[str]] = []
        self._lengths: list[int] = []

    def add(self, document: Document) -> None:
        self.chunks.extend(chunk_document(document, self.settings))

    def build(self) -> None:
        self._term_counts = []
        self._lengths = []
        self._document_frequency = Counter()
        for chunk in self.chunks:
            counts = Counter(content_terms(f"{chunk.clause_label} {chunk.heading} {chunk.text}"))
            self._term_counts.append(counts)
            self._lengths.append(sum(counts.values()) or 1)
            self._document_frequency.update(counts.keys())
        log.info("retriever_built", chunks=len(self.chunks), vocabulary=len(self._document_frequency))

    def search(self, question: str, top_k: int | None = None) -> list[Retrieved]:
        if not self.chunks:
            return []
        RETRIEVALS.inc()
        limit = top_k or self.settings.retrieval.top_k
        terms = content_terms(question)
        if not terms:
            return []
        total = len(self.chunks)
        scored: list[tuple[float, int, str]] = []
        for index, counts in enumerate(self._term_counts):
            score = 0.0
            for term in terms:
                if term not in counts:
                    continue
                # IDF, so "shall" and "agreement" -- in every clause of every
                # contract -- contribute almost nothing, and "1,200,000"
                # contributes a great deal. Without it every query matches every
                # clause and the ranking is by length.
                idf = math.log((total + 1) / (self._document_frequency[term] + 0.5))
                score += idf * (counts[term] / self._lengths[index]) * 10.0
            heading = f"{self.chunks[index].clause_label} {self.chunks[index].heading}".lower()
            if heading.strip() and any(term in heading for term in terms if len(term) > 3):
                # A clause heading naming a question's term is strong evidence:
                # the drafter put the subject in the title.
                score *= 1.35
            if score > 0:
                scored.append((score, index, self.chunks[index].chunk_id))
        # Ties broken by chunk id so the same question returns the same order on
        # every run -- a requirement for reproducing an answer for an auditor.
        scored.sort(key=lambda item: (-item[0], item[2]))
        results: list[Retrieved] = []
        for rank, (score, index, _) in enumerate(scored[:limit]):
            if score < self.settings.retrieval.min_score:
                break
            results.append(Retrieved(chunk=self.chunks[index], rank=rank, score=round(score, 5), matched_on="text"))
        return results

    def counts(self) -> dict[str, int]:
        by_kind: Counter[str] = Counter(chunk.kind.value for chunk in self.chunks)
        return {"chunks": len(self.chunks), **by_kind}
