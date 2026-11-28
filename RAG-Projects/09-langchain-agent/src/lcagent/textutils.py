"""Small text helpers, shared by the model fixture, the reranker and the judges.

Deliberately one module. Three copies of "what counts as a word" drift, and the
first symptom is a grader disagreeing with the retriever about whether a
document is relevant — which reads as a grading bug and is not one.
"""

from __future__ import annotations

import re

_WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9._%+$-]*")
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[])")

STOPWORDS = frozenset(
    [
        "a",
        "about",
        "above",
        "after",
        "again",
        "against",
        "all",
        "am",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "because",
        "been",
        "before",
        "being",
        "below",
        "between",
        "both",
        "but",
        "by",
        "can",
        "cannot",
        "could",
        "did",
        "do",
        "does",
        "doing",
        "down",
        "during",
        "each",
        "few",
        "for",
        "from",
        "further",
        "had",
        "has",
        "have",
        "having",
        "he",
        "her",
        "here",
        "hers",
        "him",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "itself",
        "just",
        "me",
        "more",
        "most",
        "my",
        "no",
        "nor",
        "not",
        "of",
        "off",
        "on",
        "once",
        "only",
        "or",
        "other",
        "our",
        "ours",
        "out",
        "over",
        "own",
        "same",
        "she",
        "should",
        "so",
        "some",
        "such",
        "than",
        "that",
        "the",
        "their",
        "theirs",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "to",
        "too",
        "under",
        "until",
        "up",
        "very",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "whom",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
        "yours",
    ]
)


def words(text: str) -> list[str]:
    """Tokens, lowercased, with trailing punctuation removed.

    The token pattern keeps `.`, `%`, `$` and `-` *inside* a word so that
    "0.18", "99.95%" and "TLS-1.3" survive as single terms -- which is the
    whole reason a custom tokeniser exists here rather than a whitespace split.
    The cost is that a word ending a sentence comes out as "administrator.",
    which matches nothing. That cost me a correct answer: a follow-up asking
    whether an administrator can delete the audit index was graded irrelevant
    against the paragraph that answers it, because the paragraph's
    "administrator." and the question's "administrator" were different terms.
    """
    return [match.group(0).lower().rstrip(".,-") for match in _WORD.finditer(text) if match.group(0).strip(".,-")]


def stem(token: str) -> str:
    """A tiny suffix stemmer. Enough to join singular and plural, no more.

    Full Porter stemming was tried and rejected: it turns "billing" into "bill"
    and "limits" into "limit" correctly, but also "analysis" into "analysi",
    and the judges then disagree with a human reading the same two strings.
    Matching what a reader would call the same word matters more here than
    linguistic completeness.
    """
    for suffix in ("ations", "ation", "ingly", "edly", "ings", "ing", "ies", "ied", "es", "ed", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 4:
            base = token[: -len(suffix)]
            if suffix in {"ies", "ied"}:
                return f"{base}y"
            return _final_e(base)
    return _final_e(token)


def _final_e(token: str) -> str:
    """Drop a trailing silent "e", last.

    Without it "delete" and "deleted" stem to different things -- "-ed" strips
    to "delet", but the bare verb keeps its "e" -- and a question using one
    form fails to match a document using the other. Applied after the suffix
    rules, and only when enough word is left that the result is still a word
    ("use" stays "use", "storage" becomes "storag" consistently with
    "storages").
    """
    return token[:-1] if token.endswith("e") and len(token) >= 5 else token


def stem_set(text: str) -> set[str]:
    return {stem(token) for token in words(text) if token not in STOPWORDS}


def question_terms(question: str) -> set[str]:
    """The content words of a question, with the interrogative framing dropped."""
    framing = {"what", "which", "how", "why", "when", "where", "who", "does", "do", "is", "are", "can", "much", "many"}
    return {term for term in stem_set(question) if term not in framing}


def overlap_score(query: set[str], candidate: set[str]) -> float:
    """Fraction of the query's terms present in the candidate.

    Not Jaccard: a long, thorough paragraph should not be penalised for
    containing words the question did not ask about. Recall of the question's
    terms is what "does this passage address the question" means.
    """
    if not query:
        return 0.0
    return len(query & candidate) / len(query)


def sentences(text: str) -> list[str]:
    parts = [part.strip() for part in _SENTENCE.split(" ".join(text.split()))]
    return [part for part in parts if part]


def truncate(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"
