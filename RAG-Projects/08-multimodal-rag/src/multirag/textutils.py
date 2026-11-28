"""Tokenisation, sentence splitting and proper-noun phrase detection.

No spaCy, no NLTK. That is a deliberate constraint, not laziness: the offline
extractor has to run in CI and in a container with no model download, and a
50 MB statistical model that silently changes behaviour between versions is a
poor foundation for a test suite that asserts exact graph structure. What is
here is a small, readable, deterministic layer that handles news-style English
prose well and says plainly where it stops.

Where it stops is documented in ARCHITECTURE.md under "the offline extractor is
a baseline": nested clauses, coreference beyond simple surname anaphora, and
non-English text are all out of scope, and the LLM extractor exists for corpora
that need them.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator

# --------------------------------------------------------------------------- #
# numbers
# --------------------------------------------------------------------------- #

# Thousands separators must be removed BEFORE tokenisation, not after. Splitting
# "9,000,000" on punctuation first yields ["9", "000", "000"], which then matches
# any other number containing a "000" group -- so "250,000" and "9,000,000" score
# as overlapping evidence. That defect is silent: it makes a grounding check pass
# on a fabricated figure. (Found the hard way in an earlier system in this
# playbook; the fix is ported here deliberately.)
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}\b)")


def normalise_numbers(text: str) -> str:
    return _THOUSANDS.sub("", text)


# --------------------------------------------------------------------------- #
# tokenisation
# --------------------------------------------------------------------------- #

_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9.\-]*")

STOPWORDS = frozenset(
    [
        "a",
        "an",
        "the",
        "and",
        "or",
        "but",
        "if",
        "then",
        "than",
        "that",
        "this",
        "these",
        "those",
        "of",
        "to",
        "in",
        "on",
        "at",
        "by",
        "for",
        "with",
        "from",
        "as",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "it",
        "its",
        "it's",
        "he",
        "she",
        "they",
        "them",
        "his",
        "her",
        "their",
        "we",
        "you",
        "i",
        "not",
        "no",
        "nor",
        "so",
        "such",
        "very",
        "can",
        "could",
        "would",
        "should",
        "may",
        "might",
        "will",
        "shall",
        "do",
        "does",
        "did",
        "done",
        "have",
        "has",
        "had",
        "having",
        "about",
        "into",
        "over",
        "under",
        "between",
        "per",
        "each",
        "any",
        "all",
        "more",
        "most",
        "other",
        "some",
        "there",
        "here",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "whose",
        "what",
        "how",
        "why",
        "also",
        "said",
        "says",
        "say",
        "according",
        "new",
        "must",
        "need",
        "needs",
    ]  # noqa: E501 - one word list per line is unreadable; the wrapping is the data
)

# Words that appear at the start of a sentence in title case but are not part of a
# name. Without this list every sentence-initial "The", "But" or "Because" becomes
# the head of a spurious proper-noun phrase.
SENTENCE_INITIAL = frozenset(
    [
        "the",
        "a",
        "an",
        "and",
        "but",
        "or",
        "if",
        "then",
        "because",
        "while",
        "although",
        "however",
        "asked",
        "under",
        "over",
        "analysts",
        "because",
        "since",
        "after",
        "before",
        "during",
        "despite",
        "when",
        "where",
        "that",
        "this",
        "those",
        "these",
        "it",
        "he",
        "she",
        "they",
        "we",
        "there",
        "his",
        "her",
        "their",
        "its",
    ]  # noqa: E501 - one word list per line is unreadable; the wrapping is the data
)

# Lowercase words allowed *inside* a proper-noun phrase: "Bank of England",
# "Department for Work and Pensions".
# "and" is deliberately NOT an infix. It appears in a handful of real names
# ("Marks and Spencer") and in every coordination in the corpus, and treating
# it as an infix turns "Northwind Motors and Anvil Silicon" into a single
# invented company. Losing the rare real case is much the cheaper error.
NAME_INFIX = frozenset({"of", "for", "de", "van", "von", "der", "la", "le", "du", "da"})


def tokenize(text: str) -> list[str]:
    return [t.lower().strip(".-") for t in _TOKEN.findall(normalise_numbers(text)) if t.strip(".-")]


def content_tokens(text: str) -> list[str]:
    """Content-bearing tokens: stopwords out, hyphenated compounds split.

    "termination-for-convenience" is one token to the regex and matches
    nothing; as "termination", "for", "convenience" it matches the clause
    it names. Measured: the compound form scored the *renewal* sentence
    ("notice ... periods") above the convenience clause on every contract
    because only the two non-compound words could match.
    """
    out: list[str] = []
    for token in tokenize(text):
        for part in token.split("-") if "-" in token else (token,):
            if part and part not in STOPWORDS and len(part) > 1:
                out.append(part)
    return out


_DOUBLE = re.compile(r"([b-df-hj-np-tv-z])\1$")


def _undouble(stem: str) -> str:
    """English consonant undoubling: "capp" -> "cap", "stopp" -> "stop".

    Without this, ``capped -> capp`` and ``cap -> cap`` are different tokens, so
    a query about a "liability cap" fails to match text saying liability "is
    capped". Doubling only ever happens before a suffix, so undoubling is safe
    at this point in the pipeline and wrong before it.
    """
    return _DOUBLE.sub(r"\1", stem)


def light_stem(token: str) -> str:
    """A conservative suffix stripper.

    Aggressive stemming is actively harmful here: entity names are the primary
    matching target, and a stemmer that turns "Verano" and "Verani" into the
    same token creates entity-resolution false positives that are very hard to
    trace back to their cause.
    """
    if len(token) <= 3:
        return token
    for suffix in ("ies", "ied"):
        if token.endswith(suffix) and len(token) > 4:
            return token[: -len(suffix)] + "y"
    if token.endswith("ation") and len(token) > 7:
        # "termination" and "terminate" must meet: -ation -> -at, and the
        # trailing-e rule below takes "terminate" to "terminat" as well.
        # Measured miss without it: "What is the termination notice period?"
        # matched only "notice" in "Customer may terminate ... on 14 days'
        # notice", and the content gate refused an answerable question.
        return token[:-5] + "at"
    if token.endswith("ly") and len(token) > 5:
        # "quarterly" -> "quarter", "monthly" -> "month". Standard, and load-
        # bearing here: a question asking about "last quarter" did not match
        # the section headed "Revenue" inside the *Quarterly* Business Review,
        # so the passage containing the answer was graded irrelevant.
        token = token[:-2]
    for suffix in ("ing", "ed", "es", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            candidate = token[: -len(suffix)]
            token = _undouble(candidate) if suffix in {"ing", "ed"} else candidate
            break
    if token.endswith("e") and len(token) > 4:
        token = token[:-1]
    if token.endswith(("anc", "enc")) and len(token) > 4:
        # Latinate derivational pairs, normalised last so that every form
        # reaches it: "relevance" and "relevant" are one word to a reader and
        # two tokens to a suffix stripper. Measured: a question about
        # "relevance judgements" scored 0.10 against the one paper that answers
        # it — whose every sentence says "relevant" — just under the relevance
        # floor, so the source was read and produced no claims at all.
        #
        # Rewriting rather than stripping, because stripping "-ance/-ence/-ant/
        # -ent" outright mangles words whose stem merely ends that way
        # ("content" -> "cont", "percent" -> "perc") and, worse, split
        # singulars from plurals. This rule is applied to whatever the earlier
        # rules produced, so "difference", "differences" and "different" all
        # land on the same token.
        token = token[:-1] + "t"
    return token


def stems(text: str) -> list[str]:
    return [light_stem(t) for t in content_tokens(text)]


def stem_set(text: str) -> frozenset[str]:
    return frozenset(stems(text))


# --------------------------------------------------------------------------- #
# sentences
# --------------------------------------------------------------------------- #

# Abbreviations that end in a period but not a sentence. Short and
# domain-relevant rather than exhaustive; an unknown abbreviation costs one
# spurious sentence break, which the extractor tolerates.
_ABBREV = frozenset(
    {
        "mr",
        "mrs",
        "ms",
        "dr",
        "prof",
        "inc",
        "corp",
        "co",
        "ltd",
        "plc",
        "llc",
        "sa",
        "ag",
        "no",
        "vs",
        "etc",
        "jr",
        "sr",
        "st",
        "u.s",
        "e.g",
        "i.e",
    }
)

_SENT_END = re.compile(r"([.!?])(\s+)")


def split_sentences(text: str) -> list[str]:
    """Split prose into sentences.

    Two guards, and deliberately not a third. Known abbreviations ("Corp.")
    and single capital initials ("J. Smith") do not end a sentence, and a
    following lowercase word means the period was not a full stop either.

    There is NO "preceded by a digit" guard, though the obvious reading of
    "3.4 billion" suggests one. It would be wrong twice over: the pattern
    requires whitespace after the period, so "3.4" can never match it in the
    first place, and the guard instead suppresses every real sentence break
    after a year -- "...by the end of 2027. Lindqvist said..." becomes one
    sentence. In a graph builder that is not a cosmetic problem: the extractor
    reads relations from the gap between adjacent entity spans, so a
    run-together sentence puts two unrelated entities next to each other with
    a plausible-looking verb between them, and invents an edge.
    """
    text = text.strip()
    if not text:
        return []

    out: list[str] = []
    start = 0
    for match in _SENT_END.finditer(text):
        end = match.end(1)
        head = text[start:end]
        last = head.rstrip(".!?").rsplit(" ", 1)[-1].lower().strip("(\"'")
        following = text[match.end() : match.end() + 1]

        if match.group(1) == "." and (
            last in _ABBREV or (len(last) == 1 and last.isalpha()) or (following.isalpha() and following.islower())
        ):
            continue

        stripped = head.strip()
        if stripped:
            out.append(stripped)
        start = match.end()

    tail = text[start:].strip()
    if tail:
        out.append(tail)
    return out


_HEADING = re.compile(r"^\s{0,3}#{1,6}\s")
_FRONTMATTER_FENCE = re.compile(r"^---\s*$")


def strip_frontmatter(text: str) -> tuple[dict[str, str], str]:
    """Split a leading YAML front-matter block from the body.

    Returns raw string values only -- the front matter in this corpus is flat
    metadata, and pulling in a YAML parser here would invite documents whose
    metadata can nest arbitrarily deep into a field typed as ``str``.
    """
    lines = text.splitlines()
    if not lines or not _FRONTMATTER_FENCE.match(lines[0]):
        return {}, text

    meta: dict[str, str] = {}
    for index in range(1, len(lines)):
        if _FRONTMATTER_FENCE.match(lines[index]):
            body = "\n".join(lines[index + 1 :]).lstrip("\n")
            return meta, body
        if ":" in lines[index]:
            key, _, value = lines[index].partition(":")
            meta[key.strip()] = value.strip().strip("\"'")
    return {}, text


def prose_lines(text: str) -> list[str]:
    """Body lines only: markdown headings and list bullets removed.

    Extraction over headings produces relations with no verb and no context
    ("Helion Dynamics unveils Aurora-7 at Ridgeport" is a title, not a
    sentence with a resolvable subject), and those relations are
    disproportionately likely to be wrong because the title compresses.
    """
    out: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or _HEADING.match(raw):
            continue
        out.append(line.lstrip("-*• ").strip() if line[:1] in "-*•" else line)
    return out


# --------------------------------------------------------------------------- #
# proper-noun phrases
# --------------------------------------------------------------------------- #

_WORD = re.compile(r"[A-Za-z0-9][\w'’\-]*")
_CAPITALISED = re.compile(r"^[A-Z][\w'’\-]*$")
_ALLCAPS_OR_CODE = re.compile(r"^(?:[A-Z]{2,}|[A-Z]+[\-–][A-Z0-9]+|[A-Z][a-z]+\-\d+)$")
_POSSESSIVE = re.compile(r"['’]s?$")  # "Anvil Silicon's" and the plural "Motors'"

# Capitalised words that are never part of a name, wherever they appear.
# Restricting the exclusion to sentence-initial position is not enough: news
# prose is full of mid-sentence capitalised function words ("Because Calder
# Minerals supplies Helion Dynamics, ...") and of dates, and every one of them
# otherwise becomes the head of a span that swallows the real name behind it.
_CALENDAR = frozenset(
    [
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
        "friday",
        "saturday",
        "sunday",
        "january",
        "february",
        "march",
        "april",
        "may",
        "june",
        "july",
        "august",
        "september",
        "october",
        "november",
        "december",
    ]  # noqa: E501 - one word list per line is unreadable; the wrapping is the data
)

NON_NAME_WORDS = (
    SENTENCE_INITIAL
    | _CALENDAR
    | frozenset(
        [
            "under",
            "over",
            "asked",
            "analysts",
            "both",
            "each",
            "many",
            "most",
            "some",
            "other",
            "another",
            "such",
            "one",
            "two",
            "three",
            "four",
            "five",
            "six",
            "seven",
            "eight",
            "nine",
            "ten",
            "i",
        ]
    )
)


def _is_name_word(word: str) -> bool:
    if _POSSESSIVE.sub("", word).lower() in NON_NAME_WORDS:
        return False
    return bool(_CAPITALISED.match(word) or _ALLCAPS_OR_CODE.match(word))


def _canonical_case(phrase: str) -> str:
    """Title-case a shouted dateline token.

    "RIDGEPORT — Helion Dynamics introduced ..." gives the location as
    ``RIDGEPORT``; the same place appears mid-article as ``Ridgeport``. Left
    alone these are two surface forms with two independent piles of type
    evidence, and they only reunite if entity resolution happens to merge
    them. Normalising the case at the span level is simpler and strictly
    better. Short all-caps tokens are left alone, because those are acronyms
    (``ACA``, ``GGC``), where case is meaningful.
    """
    words = phrase.split()
    if all(len(w) > 3 and w.isupper() and w.isalpha() for w in words):
        return " ".join(w.title() for w in words)
    return phrase


def proper_noun_spans(sentence: str) -> list[tuple[str, int]]:
    """Find capitalised multi-word spans and their character offsets.

    Two rules carry the precision:

    *Words in a span must be separated by exactly one space* (optionally with
    a lowercase infix, as in "Bank of England"). Without this check the
    scanner walks straight through the punctuation between words and produces
    spans like "Aurora-6 Helion Dynamics" (across a full stop) and "RIDGEPORT
    Helion Dynamics" (across an em dash) -- each of which is a brand new
    entity that exists nowhere in the corpus and whose relations are all
    wrong.

    *A possessive ends a span.* "Verano Bio's PHAROS-2" is a possessor and a
    possessed thing, not one four-word name, so ``'s`` both terminates the
    span and is stripped from it.
    """
    spans: list[tuple[str, int]] = []
    words = [(m.group(0), m.start(), m.end()) for m in _WORD.finditer(sentence)]

    index = 0
    while index < len(words):
        word, offset, word_end = words[index]
        if not _is_name_word(word):
            index += 1
            continue

        parts = [_POSSESSIVE.sub("", word)]
        start = offset
        cursor = index + 1
        previous_end = word_end
        terminated = bool(_POSSESSIVE.search(word))

        while cursor < len(words) and not terminated:
            nxt, nxt_start, nxt_end = words[cursor]
            # Only a single plain space may separate two words of one name.
            if sentence[previous_end:nxt_start] != " ":
                break
            if _is_name_word(nxt):
                parts.append(_POSSESSIVE.sub("", nxt))
                terminated = bool(_POSSESSIVE.search(nxt))
                previous_end = nxt_end
                cursor += 1
            elif (
                nxt.lower() in NAME_INFIX
                and cursor + 1 < len(words)
                and sentence[nxt_end : words[cursor + 1][1]] == " "
                and _is_name_word(words[cursor + 1][0])
            ):
                parts.append(nxt)
                previous_end = nxt_end
                cursor += 1
            else:
                break

        phrase = _canonical_case(" ".join(parts))
        # A lone capitalised word at the very start of a sentence is usually a
        # sentence-initial common noun; mid-sentence it is usually a name.
        # All-caps and code-like tokens ("ACA", "VB-114") are names anywhere.
        if len(parts) > 1 or index > 0 or _ALLCAPS_OR_CODE.match(word):
            spans.append((phrase, start))
        index = max(cursor, index + 1)

    return spans


def ngrams(tokens: list[str], size: int) -> Iterator[tuple[str, ...]]:
    for index in range(len(tokens) - size + 1):
        yield tuple(tokens[index : index + size])


def char_ngrams(text: str, size: int = 3) -> frozenset[str]:
    """Character n-grams over the normalised name, used for cheap blocking.

    Character-level rather than token-level because the mistakes entity
    resolution needs to catch are frequently sub-token: "Nystrom" vs
    "Nyström", "Anvil Silicon" vs "Anvil Silicon Inc".
    """
    padded = f"  {text}  "
    return frozenset("".join(g) for g in ngrams(list(padded), size))


def jaccard(left: Iterable[str], right: Iterable[str]) -> float:
    a, b = frozenset(left), frozenset(right)
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def acronym_of(name: str) -> str:
    """Initialism of a multi-word name: "Atlantic Commerce Authority" -> "ACA".

    Infix words are skipped, so "Bank of England" yields "BE" rather than
    "BOE". Both conventions exist in the wild; the resolver treats an acronym
    match as evidence rather than proof, so the cost of choosing the less
    common convention is bounded.
    """
    words = [w for w in name.split() if w.lower() not in NAME_INFIX]
    return "".join(w[0].upper() for w in words if w)
