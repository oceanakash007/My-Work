"""Clause and section detection, and defined terms.

A legal document's structure is its address space. An obligation is not "on page
two", it is "Section 5.1", and that label is how the counterparty's email, the
dispute letter and the auditor's request all refer to it. Chunking on token
windows discards the labels and leaves the system unable to answer the question
every reviewer actually asks: *which clause says that?*

The hard part is that there is no single numbering convention. This corpus alone
contains three, on purpose:

    Section 1. Definitions          heading with a number and a title
    3.1 Either party may ...        a numbered sub-clause, inline
    ARTICLE IV — ENDING THIS ...    roman numerals, em-dash, all caps
    Schedule 1                      an annex, numbered separately

and real document sets add "(a)", "(i)", "Clause 4.2.1", "§ 5", and numbering
that restarts inside schedules. So detection is a set of patterns with a
*normalised* output, and `docs/OPERATIONS.md` documents how to add another —
because a new numbering scheme is a normal event, not a defect.
"""

from __future__ import annotations

import hashlib
import re

from docint.models import BBox, BlockKind, Clause, TextBlock

# Ordered most specific first. "Section 5.1" must match before the bare "5.1"
# pattern, or the label loses the word that makes it citable.
PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "named_numbered",
        re.compile(
            r"^\s*(?P<label>(?:section|clause|article|schedule|annex|appendix|exhibit|part)\s+"
            r"(?P<number>[\dIVXLC]+(?:\.\d+)*))\s*[.—–:-]?\s*(?P<heading>.*)$",
            re.I,
        ),
    ),
    (
        "section_symbol",
        re.compile(r"^\s*(?P<label>§\s*(?P<number>\d+(?:\.\d+)*))\s*[.—–:-]?\s*(?P<heading>.*)$"),
    ),
    (
        "decimal",
        re.compile(r"^\s*(?P<label>(?P<number>\d+\.\d+(?:\.\d+)*))\s+(?P<heading>.*)$"),
    ),
    (
        "top_level",
        re.compile(r"^\s*(?P<label>(?P<number>\d{1,2})\.)\s+(?P<heading>[A-Z].*)$"),
    ),
    (
        "lettered",
        re.compile(r"^\s*(?P<label>\((?P<number>[a-z]|[ivx]+)\))\s+(?P<heading>.*)$"),
    ),
]

ROMAN = {
    "i": 1,
    "ii": 2,
    "iii": 3,
    "iv": 4,
    "v": 5,
    "vi": 6,
    "vii": 7,
    "viii": 8,
    "ix": 9,
    "x": 10,
    "xi": 11,
    "xii": 12,
    "xiii": 13,
    "xiv": 14,
    "xv": 15,
    "xvi": 16,
    "xvii": 17,
    "xviii": 18,
    "xix": 19,
    "xx": 20,
}

# A defined term: a quoted capitalised phrase, which is how a contract
# introduces one. Looking for bare capitalised phrases instead would return
# every proper noun in the document.
DEFINED_TERM = re.compile(r"[“\"']([A-Z][A-Za-z ]{2,40}?)[”\"']")


def normalise_label(label: str) -> str:
    """Canonical form, so "Section 5.1", "5.1" and "§5.1" compare equal.

    Roman numerals are converted, because "ARTICLE IV" and "Section 4" are the
    same address written two ways and a reviewer searching for one expects to
    find the other. The word is dropped from the canonical form and kept in
    `label` for display: the citation shown to a human must read the way the
    document reads.
    """
    text = label.strip().rstrip(".")
    text = re.sub(r"(?i)^(section|clause|article|schedule|annex|appendix|exhibit|part)\s+", "", text)
    # Brackets and the section symbol are presentation, not address: "(a)",
    # "a." and "a" are the same sub-clause, and a register that treats them as
    # three cannot answer "what does 4.2(a) say".
    text = text.replace("§", "").strip().strip("()").strip()
    parts = []
    for part in text.split("."):
        piece = part.strip().lower()
        if piece in ROMAN:
            parts.append(str(ROMAN[piece]))
        elif piece:
            parts.append(piece)
    return ".".join(parts)


def match_clause(text: str) -> tuple[str, str, str, str] | None:
    """(pattern name, label as printed, normalised label, heading) or None."""
    head = text.strip()
    if not head:
        return None
    for name, pattern in PATTERNS:
        match = pattern.match(head)
        if not match:
            continue
        label = match.group("label").strip()
        heading = match.group("heading").strip()
        # A "heading" that runs on for a sentence is the clause's text, not its
        # title. Keeping it would make the clause list unreadable and would put
        # half a paragraph in every citation.
        if len(heading) > 90 or heading.endswith((".", ";")):
            heading = ""
        return name, label, normalise_label(label), heading
    return None


def depth_of(normalised: str) -> int:
    return normalised.count(".") if normalised else 0


def clause_id(doc_id: str, normalised: str, page: int, bbox: BBox) -> str:
    box = bbox.rounded()
    payload = f"{doc_id}|{normalised}|{page}|{box.top}"
    return hashlib.blake2b(payload.encode("utf-8"), digest_size=8).hexdigest()


def find_clauses(doc_id: str, blocks: list[TextBlock]) -> list[Clause]:
    """Every clause in the document, with the text that belongs to it.

    A clause owns every block from its own heading up to the next clause at the
    same depth or shallower. That rule is what makes "Section 5" contain 5.1,
    5.2 and 5.3 — which is what a reader means by "what does section 5 say".
    """
    starts: list[tuple[int, str, str, str]] = []
    for index, block in enumerate(blocks):
        if block.kind is BlockKind.FOOTER:
            continue
        found = match_clause(block.text)
        if found:
            _, label, normalised, heading = found
            starts.append((index, label, normalised, heading))

    clauses: list[Clause] = []
    for position, (index, label, normalised, heading) in enumerate(starts):
        depth = depth_of(normalised)
        end = len(blocks)
        for next_index, _, next_normalised, _ in starts[position + 1 :]:
            if depth_of(next_normalised) <= depth:
                end = next_index
                break
        owned = [block for block in blocks[index:end] if block.kind is not BlockKind.FOOTER]
        if not owned:
            continue
        bbox = owned[0].bbox
        for block in owned[1:]:
            if block.page == owned[0].page:
                bbox = bbox.union(block.bbox)
        text = " ".join(block.text for block in owned)
        clauses.append(
            Clause(
                clause_id=clause_id(doc_id, normalised, owned[0].page, owned[0].bbox),
                label=label,
                normalised=normalised,
                heading=heading,
                depth=depth,
                page=owned[0].page,
                bbox=bbox.rounded(),
                text=text,
                defined_terms=tuple(sorted(set(DEFINED_TERM.findall(text)))),
            )
        )
    return clauses


def clause_containing(clauses: list[Clause], page: int, bbox: BBox) -> Clause | None:
    """The deepest clause whose span covers a rectangle.

    Deepest, not first: a block inside 5.1 is inside 5 as well, and the useful
    citation is the specific one. Returning "Section 5" for a fact stated in
    5.1 sends a reviewer to the right page and the wrong sentence.
    """
    candidates = [
        clause
        for clause in clauses
        if clause.page == page and clause.bbox.top - 1.0 <= bbox.top and bbox.top <= clause.bbox.bottom + 1.0
    ]
    if not candidates:
        # Nothing covers it on this page. Fall back to the last clause that
        # began at or before this point, which is the one a reader would be
        # inside -- a clause that runs over a page break has no box on this page.
        earlier = [clause for clause in clauses if (clause.page, clause.bbox.top) <= (page, bbox.top)]
        return max(earlier, key=lambda clause: (clause.page, clause.bbox.top)) if earlier else None
    return max(candidates, key=lambda clause: (clause.depth, clause.bbox.top))


def defined_terms(clauses: list[Clause]) -> dict[str, str]:
    """Every defined term, mapped to the clause label that defines it.

    Useful in its own right — "where is 'Deliverables' defined?" is a real
    question — and used by the extractor to prefer the clause that *defines* a
    term over one that merely uses it.
    """
    out: dict[str, str] = {}
    for clause in clauses:
        for term in clause.defined_terms:
            out.setdefault(term, clause.label or clause.normalised)
    return out
