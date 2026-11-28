"""Shared lexical utilities: light stemming, question-word removal, table linearisation.

These exist because three different components need the same notion of "do
these two pieces of text talk about the same thing" without a model:

    * the extractive provider at the end of the failover chain
    * the post-generation ATTRIBUTION check, deciding whether a claim in the
      answer is traceable to an authorised chunk
    * the offline eval judge

Keeping one implementation means a change to the matching rules moves all three
together, and that the eval judge and the generator cannot silently disagree
about what "overlap" means.

None of this is a substitute for embeddings. It is the deterministic, offline
floor that makes the demo, the tests and the CI gate work without a model.
"""

from __future__ import annotations

import re

from ragplatform.lexical import tokenize

_SENTENCE_END = re.compile(
    r"""
    (?<![A-Z][a-z]\.)          # not an abbreviation like "Dr."
    (?<=[.!?])                 # sentence-ending punctuation
    ["')\]]*                   # optional closing quote/bracket
    \s+                        # followed by whitespace
    """,
    re.VERBOSE,
)


def split_sentences(text: str) -> list[tuple[int, int]]:
    """Return (start, end) character spans of sentences. Regex-based on purpose:
    an NLP dependency here would hide the mechanism, and for the semantic
    splitter we only need approximately-right boundaries."""
    spans: list[tuple[int, int]] = []
    cursor = 0
    for match in _SENTENCE_END.finditer(text):
        end = match.start()
        if end > cursor:
            spans.append((cursor, end))
        cursor = match.end()
    if cursor < len(text):
        spans.append((cursor, len(text)))
    return [(s, e) for s, e in spans if text[s:e].strip()]


# Interrogatives and framing verbs. They appear in nearly every question and
# almost never in the sentence that answers it, so counting them as content
# terms systematically depresses every coverage score by a constant factor --
# which is exactly the kind of silent miscalibration that makes a threshold
# impossible to reason about.
QUESTION_WORDS = frozenset(
    [
        "what",
        "which",
        "who",
        "whom",
        "whose",
        "when",
        "where",
        "why",
        "how",
        "whether",
        "do",
        "does",
        "did",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "am",
        "can",
        "could",
        "should",
        "would",
        "will",
        "shall",
        "may",
        "might",
        "must",
        "list",
        "name",
        "tell",
        "explain",
        "describe",
        "give",
        "show",
        "define",
        "state",
        "mean",
        "means",
        "i",
        "me",
        "my",
        "we",
        "our",
        "you",
        "your",
        "there",
        "here",
        "about",
        "many",
        "much",
        "long",
        "often",
        "far",
        "old",
        "soon",
        "quickly",
        "allowed",
        "permitted",
        "apply",
        "applies",
        "applied",
        "affect",
        "affects",
        "effect",
        "differ",
        "differs",
        "difference",
        "see",
        "get",
        "happen",
        "happens",
        "use",
        "used",
        "kept",
        "keep",
        "held",
        "hold",
        "have",
        "has",
        "need",
        "needs",
        "want",
    ]
)
# The second and third blocks above are *question-frame* vocabulary, not
# content. They matter more than they look: "how many people does Meridian
# employ" contains "many", which appears nowhere in any corpus because no
# document writes "many". Counting it as a content term makes every
# how-many question look 1/6th unanswerable, and -- worse -- makes the
# unknown-term abstention gate fire on a question the corpus answers perfectly.
# Curating this list is the maintenance cost of a lexical matcher; an embedding
# model gets it for free. See docs/OPERATIONS.md -> "tuning the abstain gate".


_VOWELS = frozenset("aeiou")


def _undouble(stem: str) -> str:
    """Undo English consonant doubling before -ed/-ing.

    Without this, "capped" stems to "capp" while "cap" stems to "cap", so a
    question about a liability *cap* does not match a clause saying liability is
    *capped* -- a miss that looks exactly like a retrieval failure and is
    actually a tokenisation one. Same for run/running, stop/stopped, ship/shipped.

    Guarded to real doublings: the final two characters must be the same
    consonant and the character before them a vowel, so "fall", "small" and
    "class" (which never had a suffix stripped) are untouched.
    """
    if len(stem) > 2 and stem[-1] == stem[-2] and stem[-1] not in _VOWELS and stem[-3] in _VOWELS:
        return stem[:-1]
    return stem


def light_stem(token: str) -> str:
    """A deliberately small suffix stripper.

    Not Porter, not Snowball, not lemmatisation -- roughly 20 lines that collapse
    the English inflections that actually break lexical matching in practice:
    plural -s, gerund -ing, past -ed, final -e, and final -y/-ie.

    It over-stems ("business" -> "busin") and under-stems ("ran" -> "ran" but
    "run" -> "run"). That is acceptable because it is applied to BOTH sides of
    every comparison: over-stemming costs a little precision, never recall, and
    a term that stems to the same thing on both sides still matches.

    Install a real stemmer (nltk, snowballstemmer) if you need better; the
    signature is the only thing the rest of the codebase depends on.
    """
    t = token
    if len(t) > 4 and t.endswith("ies"):
        t = t[:-3] + "i"
    elif len(t) > 3 and t.endswith("s") and not t.endswith(("ss", "us", "is")):
        t = t[:-1]
    if len(t) > 5 and t.endswith("ing"):
        t = t[:-3]
        t = _undouble(t)
    elif len(t) > 3 and t.endswith("ed"):
        t = t[:-2]
        t = _undouble(t)
    # Final -e is stripped at length > 2 rather than > 4 so that the pair
    # ("gate", "gated") collapses to one stem. At the stricter length these
    # stemmed to "gate" and "gat", and a question asking whether merges are
    # "gated" failed to match a document saying "not gated on a percentage".
    if len(t) > 2 and t.endswith("e"):
        t = t[:-1]
    if len(t) > 3 and t.endswith("y"):
        t = t[:-1] + "i"
    return t


def content_terms(text: str, drop_question_words: bool = False) -> set[str]:
    """Stemmed content tokens.

    Identifiers containing digits or hyphens are kept verbatim *as well as*
    stemmed, because `MX-4471-B` and `E-306` must match exactly and stemming
    them would be meaningless. A decimal written `95.0` also yields `95`, so a
    question asking about "95%" matches a table cell reading "95.0%" -- a
    tokenisation mismatch that otherwise looks exactly like a retrieval failure.
    """
    out: set[str] = set()
    for token in tokenize(text):
        if drop_question_words and token in QUESTION_WORDS:
            continue
        out.update(term_variants(token))
    return out


def term_variants(token: str) -> set[str]:
    """Every form of `token` that should be considered the same term.

    Used by both `content_terms` and the service's IDF publication, so the
    generator's vocabulary and the retriever's vocabulary cannot drift apart --
    a term that exists for one and not the other produces a false abstention
    that is very hard to diagnose from the outside.
    """
    variants = {light_stem(token)}
    if any(ch.isdigit() for ch in token) or "-" in token:
        variants.add(token)
        # "95.0" also means "95". A dotted version like "4.2.0" does NOT also
        # mean "4.2" -- those are different releases -- so only single-dot
        # decimals are collapsed.
        if token.endswith(".0") and token.count(".") == 1:
            variants.add(token[:-2])
    return variants


IdfFn = "Callable[[str], float]"


def weighted_coverage(
    query_terms: set[str],
    passage_terms: set[str],
    idf: dict[str, float] | None = None,
) -> float:
    """Fraction of the query's *information* present in the passage.

    Unweighted coverage counts "error", "code" and "E-306" equally, which is
    wrong in the way that matters: matching the identifier is almost the whole
    answer, and matching the two generic nouns is almost none of it. Weighting
    each term by its inverse document frequency fixes that, and it is the same
    insight BM25 is built on -- so the weights come from the live BM25 index
    rather than from a second, divergent notion of rarity.

    A term the corpus has never seen gets the maximum weight. That is the
    behaviour that makes abstention work: "salary" appears nowhere in the
    corpus, so a question about salary can never reach the coverage threshold
    no matter how many of its other terms match.
    """
    if not query_terms:
        return 0.0
    if not idf:
        return len(query_terms & passage_terms) / len(query_terms)

    default = max(idf.values(), default=1.0) * 1.3
    total = sum(idf.get(t, default) for t in query_terms)
    if total <= 0:
        return 0.0
    matched = sum(idf.get(t, default) for t in query_terms & passage_terms)
    return matched / total


def coverage(query: str, passage: str) -> float:
    """Unweighted convenience wrapper."""
    q = content_terms(query, drop_question_words=True)
    if not q:
        return 0.0
    return len(q & content_terms(passage)) / len(q)


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


# --------------------------------------------------------------------------- #
# Markdown structure handling
# --------------------------------------------------------------------------- #

_HEADING = re.compile(r"^\s{0,3}#{1,6}\s")
_BLOCKQUOTE = re.compile(r"^\s{0,3}>\s?")
_TABLE_SEPARATOR = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)+\|?\s*$")
_TABLE_ROW = re.compile(r"^\s*\|.*\|\s*$")
_SOURCE_HEADER = re.compile(r"^\s*\(source:[^)]*\)\s*$")
_LIST_BULLET = re.compile(r"^\s*[-*+]\s+")
_INLINE_CODE = re.compile(r"`([^`]*)`")
_BOLD = re.compile(r"\*\*([^*]*)\*\*")


def _table_cells(line: str) -> list[str]:
    cells = [c.strip() for c in line.strip().strip("|").split("|")]
    cells = [_BOLD.sub(r"\1", _INLINE_CODE.sub(r"\1", c)).strip() for c in cells]
    return [c for c in cells if c]


def linearise_table_row(
    line: str, headers: list[str] | None = None, caption: str = ""
) -> str | None:
    """Turn `| E-306 | Buffer full | Restore connectivity |` into a sentence.

    Tables are where a surprising share of a technical corpus's facts live --
    error codes, retention periods, SLA credit tiers. Splitting the raw pipe
    syntax into "sentences" produces garbage, and dropping the rows loses the
    facts, so each row becomes a readable clause instead.

    The column headers are carried into every row, which matters more than it
    looks. A bare row "E-306: Buffer full. Restore connectivity." contains none
    of the words in the question "what does error code E-306 mean and what
    should an operator do?" except the identifier. With headers it reads
    "Code E-306. Meaning: buffer full. Operator action: restore connectivity."
    and the row now says what it *is*, not just what it contains -- which is
    precisely the context a reader gets from the table's shape and a linearised
    row otherwise throws away.
    """
    if _TABLE_SEPARATOR.match(line):
        return None
    cells = _table_cells(line)
    if len(cells) < 2:
        return None

    prefix = f"{caption} — " if caption else ""

    if headers and len(headers) == len(cells):
        head_label, *rest_labels = headers
        # Joined with semicolons, not full stops: the row must survive sentence
        # splitting as ONE unit, or the key ends up in one "sentence" and its
        # value in the next, and a lookup like "credit below 95%" retrieves the
        # key row without the number that answers it.
        first = f"{head_label} {cells[0]}"
        rest = [f"{label}: {value}" for label, value in zip(rest_labels, cells[1:], strict=True)]
        return f"{prefix}{first}; {'; '.join(rest)}."

    head, *rest = cells
    return f"{prefix}{head}: {'; '.join(rest)}."


def prose_lines(text: str) -> str:
    """Strip markdown scaffolding, keeping the prose and the table facts.

    Headings and blockquotes are removed because they are not statements: a
    retrieved chunk beginning "## Flow sensors" will otherwise be offered as the
    answer to "what flow sensors are there", which is true and useless.
    """
    out: list[str] = []
    headers: list[str] | None = None
    prev_table_line: str | None = None
    caption: str = ""

    for raw in text.splitlines():
        line = raw.rstrip()
        if not line.strip():
            out.append("")
            headers, prev_table_line = None, None
            continue
        if _SOURCE_HEADER.match(line):
            continue
        if _HEADING.match(line):
            # The heading is dropped from the output (it is not a statement),
            # but retained as a caption for any table that follows it. A row
            # reading "Code E-411; Meaning: signature verification failed" does
            # not contain the words "error code", which is how the reader knows
            # what the table is; the heading "Error codes" is where that lives.
            caption = _BOLD.sub(r"\1", _INLINE_CODE.sub(r"\1", _HEADING.sub("", line))).strip()
            continue
        if _BLOCKQUOTE.match(line):
            continue
        if _TABLE_ROW.match(line):
            if _TABLE_SEPARATOR.match(line):
                # The row above the separator was the header row; adopt it and
                # retract it from the output, where it was emitted as a row.
                if prev_table_line is not None:
                    headers = _table_cells(prev_table_line)
                    if out and out[-1] == linearise_table_row(prev_table_line, caption=caption):
                        out.pop()
                prev_table_line = line
                continue
            row = linearise_table_row(line, headers, caption=caption)
            if row:
                out.append(row)
            prev_table_line = line
            continue
        prev_table_line = None
        line = _BOLD.sub(r"\1", _INLINE_CODE.sub(r"\1", line))
        line = _LIST_BULLET.sub("", line)
        out.append(line)
    # Collapse the hard line wrapping inside a paragraph so sentence splitting
    # sees real sentences rather than lines.
    collapsed = re.sub(r"(?<!\n)\n(?!\n)", " ", "\n".join(out))
    return re.sub(r"\n{2,}", "\n\n", collapsed).strip()
