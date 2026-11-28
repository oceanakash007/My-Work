"""Detecting when a newer chunk contradicts an older one.

The situation this exists for: a wiki page said the rollout was paused, it has
since been edited to say the rollout resumed, and both versions — or the wiki
and a news item — are in the retrieved set. Ranking alone handles the common
case, because the newer one usually wins on recency. But "usually" is doing a
lot of work there, and the failure when it does not is that the answer states a
fact that was reversed three hours ago, with a citation.

Three steps, in increasing cost, and a claim only survives all three.

**1. Same subject.** Two chunks must be about the same thing before they can
disagree about it. Measured as overlap of *content* terms after removing the
generic vocabulary the whole corpus shares, plus a boost when they name the
same entity or come from the same document. Two chunks about different
incidents are not contradicting each other, however opposite their verbs.

**2. Meaningfully apart in time.** Two reports published within a minute are
corroborating, not superseding — a newsfeed and its own follow-up. The gap
threshold is configurable and exists because without it every duplicated live
event reads as a contradiction.

**3. Actually disagreeing.** Two signals, either of which is sufficient:

* **a polarity flip** — one says "paused/cancelled/denied/down", the other says
  "resumed/approved/confirmed/restored" about the same subject;
* **a changed figure** — the same measured quantity with different numbers
  ("99.9 percent" then "99.5 percent", "three days" then "five days"). This is
  the one that catches the quiet edits, and it is deliberately narrow: the
  figures must be attached to overlapping context, or every document that
  mentions a different date contradicts every other.

What it deliberately does not do: semantic entailment. That needs a model, it
is wrong in ways that are hard to explain, and a false "these contradict" is
worse than a miss because it makes every answer hedge. This is a lexical
detector that is honest about being lexical, and `confidence` is reported so
the caller can tell the user "information may have changed recently" instead of
silently choosing — which is what the low-confidence branch does.
"""

from __future__ import annotations

import re

from liverag.models import Contradiction, Passage
from liverag.settings import ContradictionSettings
from liverag.textutils import content_tokens, light_stem, normalise_numbers

# Antonym pairs, grouped so that any word in one group contradicts any word in
# its partner. Deliberately short: a long list drawn from a thesaurus produces
# pairs like "open"/"closed" that are contradictory in one domain and unrelated
# in another.
_POLARITY: tuple[tuple[frozenset[str], frozenset[str]], ...] = (
    (frozenset({"paus", "halt", "suspend", "stop", "freez"}), frozenset({"resum", "restart", "continu", "unpaus"})),
    (frozenset({"approv", "accept", "grant", "confirm"}), frozenset({"reject", "deni", "declin", "refus"})),
    (frozenset({"up", "onlin", "restor", "recov", "heal"}), frozenset({"down", "outag", "offlin", "degrad", "fail"})),
    (frozenset({"open", "activ", "live", "enabl"}), frozenset({"close", "inactiv", "disabl", "retir"})),
    (frozenset({"increas", "rais", "grew", "grow", "rose"}), frozenset({"decreas", "lower", "fell", "drop", "cut"})),
    (frozenset({"complet", "finish", "ship", "releas"}), frozenset({"delay", "postpon", "slip", "defer"})),
)

_QUANTITY = re.compile(
    r"(\d[\d,]*(?:\.\d+)?)\s*(%|percent|per cent|days?|hours?|minutes?|weeks?|months?|years?|"
    r"dollars?|usd|users?|requests?|ms|milliseconds?|seconds?)",
    re.I,
)


def _stems(text: str) -> set[str]:
    return {light_stem(t) for t in content_tokens(normalise_numbers(text))}


def quantities(text: str) -> dict[str, set[str]]:
    """{unit: {values}} — the measured quantities a chunk asserts."""
    out: dict[str, set[str]] = {}
    for value, unit in _QUANTITY.findall(text):
        key = _canonical_unit(unit)
        out.setdefault(key, set()).add(value.replace(",", "").rstrip("."))
    return out


def _canonical_unit(unit: str) -> str:
    unit = unit.lower().rstrip("s")
    return {"per cent": "%", "percent": "%", "millisecond": "ms", "usd": "dollar"}.get(unit, unit)


_NEGATION_RE = re.compile(r"\b(?:not|no|never|without|cancell?ed|ceased)\b", re.I)


def polarity_flip(left: set[str], right: set[str], left_text: str = "", right_text: str = "") -> str:
    """The first opposed pair found, described, or "" if none.

    Negation is checked against the RAW text, not the stem sets. The tokenizer
    drops "not" as a stopword — correctly, for retrieval — so a negation check
    over content stems can never fire, and "the migration is finished" against
    "the migration is not finished" would look like two identical statements.
    That is the one contradiction a lexical detector should never miss, since
    the two sentences share every content word.
    """
    for group_a, group_b in _POLARITY:
        a_left, b_left = left & group_a, left & group_b
        a_right, b_right = right & group_a, right & group_b
        if (a_left and b_right) or (b_left and a_right):
            said = sorted(a_left | b_left)[:2]
            says = sorted(a_right | b_right)[:2]
            return f"{said} became {says}"
    if left_text or right_text:
        negated_left = bool(_NEGATION_RE.search(left_text))
        negated_right = bool(_NEGATION_RE.search(right_text))
        if negated_left != negated_right and len(left & right) / max(len(left | right), 1) > 0.5:
            return "one statement is negated and the other is not"
    return ""


def changed_quantity(older: str, newer: str) -> str:
    """A shared unit carrying different values, described, or ""."""
    old_q, new_q = quantities(older), quantities(newer)
    for unit in sorted(set(old_q) & set(new_q)):
        if old_q[unit] != new_q[unit] and not (old_q[unit] & new_q[unit]):
            return f"{sorted(old_q[unit])} {unit} became {sorted(new_q[unit])} {unit}"
    return ""


class ContradictionDetector:
    def __init__(self, settings: ContradictionSettings) -> None:
        self._s = settings

    def subject_overlap(self, left: Passage, right: Passage) -> float:
        """How much two passages are about the same thing, in [0, 1].

        Jaccard over content stems, boosted when they share a named entity or
        come from the same document — a wiki page's two revisions are the
        clearest case of "the same subject" there is, and pure lexical overlap
        understates it when the edit rewrote a sentence.
        """
        a, b = _stems(left.chunk.text), _stems(right.chunk.text)
        if not a or not b:
            return 0.0
        overlap = len(a & b) / len(a | b)
        if left.chunk.doc_id == right.chunk.doc_id:
            overlap = min(1.0, overlap + 0.35)
        shared_entities = {e.lower() for e in left.chunk.entities} & {e.lower() for e in right.chunk.entities}
        if shared_entities:
            overlap = min(1.0, overlap + 0.25)
        return overlap

    def detect(self, passages: list[Passage]) -> list[Contradiction]:
        if not self._s.enabled or len(passages) < 2:
            return []
        found: list[Contradiction] = []
        superseded: set[str] = set()
        ordered = sorted(passages, key=lambda p: p.chunk.published_at)
        for i, older in enumerate(ordered):
            for newer in ordered[i + 1 :]:
                gap = (newer.chunk.published_at - older.chunk.published_at).total_seconds()
                if gap < self._s.min_gap_seconds:
                    continue
                overlap = self.subject_overlap(older, newer)
                if overlap < self._s.subject_overlap:
                    continue
                detail = polarity_flip(
                    _stems(older.chunk.text),
                    _stems(newer.chunk.text),
                    older.chunk.text,
                    newer.chunk.text,
                ) or changed_quantity(older.chunk.text, newer.chunk.text)
                if not detail:
                    continue
                found.append(
                    Contradiction(
                        subject=_subject(newer),
                        newer=newer.locator,
                        older=older.locator,
                        newer_published_at=newer.chunk.published_at,
                        older_published_at=older.chunk.published_at,
                        detail=detail,
                    )
                )
                superseded.add(older.chunk.chunk_id)
        # Marked, not removed. The older passage stays in the context so the
        # generator can say what changed; dropping it would leave the answer
        # unable to explain itself.
        for passage in passages:
            if passage.chunk.chunk_id in superseded:
                passage.superseded_by = next(
                    (c.newer for c in found if c.older == passage.locator), passage.superseded_by
                )
        return found

    def confidence(self, contradiction: Contradiction, passages: list[Passage]) -> float:
        """How sure we are that the newer statement is the one to believe.

        Rises with the time gap (a week apart is a clearer supersession than an
        hour) and with the newer passage's own rank. Below the configured
        threshold the answer tells the user information may have changed rather
        than choosing silently — which is the honest behaviour when a lexical
        detector is the thing doing the choosing.
        """
        newer = next((p for p in passages if p.locator == contradiction.newer), None)
        gap_hours = contradiction.gap_seconds / 3600
        gap_term = min(1.0, gap_hours / 24.0)
        rank_term = newer.final_score if newer else 0.0
        return round(0.4 + 0.4 * gap_term + 0.2 * min(1.0, rank_term), 3)

    def is_low_confidence(self, value: float) -> bool:
        return value < self._s.low_confidence_below


def _subject(passage: Passage) -> str:
    if passage.chunk.entities:
        return passage.chunk.entities[0]
    return passage.chunk.title or passage.chunk.heading or passage.chunk.doc_id
