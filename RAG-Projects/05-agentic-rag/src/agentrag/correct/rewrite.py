"""Query rewriting, the AMBIGUOUS branch of Corrective RAG.

CRAG (Yan et al., 2024) grades a retrieval and, when it is neither clearly
good nor clearly hopeless, rewrites the query and tries again. The rewrite is
where the loop earns its budget: a rewrite that does not change what the
retriever sees is a wasted retrieval, and three of those are a wasted request.

So each strategy makes a *specific, different* change, and they are applied in
a fixed order so that successive attempts are guaranteed to differ from each
other rather than oscillating:

1. **Resolve references.** "What is its notice period?" retrieves nothing
   useful because "its" carries no signal. The subject comes from the
   conversation or from the best passage retrieved so far.
2. **Add corpus vocabulary.** The query says "cancel", the contracts say
   "terminate". Terms are lifted from the highest-scoring passages actually
   retrieved, so the expansion uses words that exist in this corpus rather
   than a generic thesaurus.
3. **Narrow to the salient entity.** Drop framing words and keep the names,
   numbers and nouns. Short, specific queries beat long ones on BM25, and the
   lexical half of the hybrid is what a rewrite is usually trying to reach.

Every rewrite is recorded in the trace with which strategy produced it, so
"the rewrite loop is not improving anything" is a diagnosable statement rather
than an impression. `docs/OPERATIONS.md` has the check.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

from agentrag.chat import ChatModel
from agentrag.logging_setup import get_logger
from agentrag.models import Passage
from agentrag.textutils import content_tokens, light_stem, proper_noun_spans

log = get_logger(__name__)

# Stemmed, because every membership test stems its input. Storing the raw
# words meant "please" (stem: "pleas") was never found in the set, so
# `narrow_to_entities` kept it and the "narrowed" query still carried the
# politeness of the original -- a silent no-op in one of the three rewrite
# strategies.
_FRAMING = frozenset(
    light_stem(word)
    for word in """
    what which who whom whose when where why how many much does did do is are was were will
    would can could should tell describe explain list name give show me please our the a an
    of for to in on at by with from as that this these those it its their there here
    """.split()
)

_PRONOUN = re.compile(r"\b(it|its|they|them|their|this|that|these|those|he|she|his|her)\b", re.I)


@dataclass
class Rewrite:
    query: str
    strategy: str
    reason: str


class QueryRewriter:
    """Deterministic rewrites, with an optional model-backed one first."""

    def __init__(self, model: ChatModel | None = None, idf: Callable[[str], float] | None = None) -> None:
        self._model = model
        # Term weights, so vocabulary expansion adds *discriminating* words.
        self._idf = idf

    def rewrite(
        self,
        original: str,
        attempt: int,
        passages: list[Passage] | None = None,
        subject: str = "",
        history: list[str] | None = None,
    ) -> Rewrite:
        """Produce attempt-`attempt` rewrite, guaranteed different from `history`."""
        history = history or []
        passages = passages or []
        candidates: list[Rewrite] = []

        if self._model is not None:
            proposed = self._llm_rewrite(original, passages)
            if proposed:
                candidates.append(proposed)

        candidates.extend(
            [
                self._resolve_references(original, subject, passages),
                self._add_corpus_vocabulary(original, passages),
                self._narrow_to_entities(original),
            ]
        )

        seen = {h.strip().lower() for h in [original, *history]}
        for candidate in candidates:
            if candidate.query.strip().lower() not in seen and len(candidate.query.split()) >= 2:
                return candidate
        # Everything collapsed to something already tried. Say so rather than
        # returning the original and pretending a rewrite happened: the graph
        # reads this and stops rewriting.
        return Rewrite(
            query=original, strategy="exhausted", reason="no rewrite differs from what has already been tried"
        )

    # -- strategies ---------------------------------------------------------- #

    def _resolve_references(self, query: str, subject: str, passages: list[Passage]) -> Rewrite:
        if not _PRONOUN.search(query):
            return Rewrite(query, "noop", "no unresolved reference")
        replacement = subject
        if not replacement and passages:
            best = max(passages, key=lambda p: p.score)
            replacement = best.chunk.doc_title or best.chunk.doc_id
        if not replacement:
            return Rewrite(query, "noop", "a reference to resolve but nothing to resolve it to")
        rewritten = _PRONOUN.sub(replacement, query, count=1)
        return Rewrite(rewritten, "resolve_references", f"replaced the leading reference with {replacement!r}")

    def _add_corpus_vocabulary(self, query: str, passages: list[Passage]) -> Rewrite:
        """Expand with vocabulary from the passages that were judged RELEVANT.

        Two mistakes an obvious implementation makes, both measured here:

        * drawing from the top-*scoring* passages rather than the
          top-*relevant* ones. The whole reason a rewrite is happening is that
          the retrieval was weak, so its highest-scoring passages are exactly
          the ones not to trust. "Retrieve last quarter's revenue figures and
          calculate the QoQ growth rate" picked up "exceeds" from an on-call
          runbook that ISREL had already rejected.
        * ranking candidate terms by *frequency*. The most frequent words in
          any passage are the least discriminating ones -- "dollars",
          "contributed" -- and adding them moves the query toward the centre
          of the corpus, which is the opposite of what a rewrite is for.

        So: relevant passages only, ranked by IDF, headings first because a
        heading is the passage's own summary of its subject.
        """
        relevant = [p for p in passages if p.relevant] or []
        if not relevant:
            return Rewrite(query, "noop", "no relevant passages to draw vocabulary from")
        query_terms = {light_stem(t) for t in content_tokens(query)}
        candidates: dict[str, float] = {}
        for passage in sorted(relevant, key=lambda p: -p.relevance_score)[:3]:
            # Headings weighted above body text: "Approval thresholds" says
            # what the section is about in two words.
            for token, boost in ((t, 1.5) for t in content_tokens(passage.chunk.heading)):
                candidates[token] = max(candidates.get(token, 0.0), self._weight(token) * boost)
            for token in content_tokens(passage.chunk.text):
                candidates.setdefault(token, self._weight(token))
        added = [
            t
            for t, _ in sorted(candidates.items(), key=lambda kv: -kv[1])
            if light_stem(t) not in query_terms and light_stem(t) not in _FRAMING and len(t) > 3
        ][:3]
        if not added:
            return Rewrite(query, "noop", "no new vocabulary in the relevant passages")
        return Rewrite(f"{query} {' '.join(added)}", "add_vocabulary", f"added discriminating corpus terms {added}")

    def _weight(self, token: str) -> float:
        return self._idf(light_stem(token)) if self._idf is not None else 1.0

    def _narrow_to_entities(self, query: str) -> Rewrite:
        names = [span for span, _ in proper_noun_spans(query)]
        numbers = re.findall(r"\b[\dA-Z][\w.\-]*\d[\w.\-]*\b", query)
        nouns = [t for t in content_tokens(query) if light_stem(t) not in _FRAMING and len(t) > 3]
        kept = list(dict.fromkeys([*names, *numbers, *nouns]))
        if len(kept) < 2:
            return Rewrite(query, "noop", "too little left after dropping framing words")
        return Rewrite(" ".join(kept[:8]), "narrow_to_entities", "kept names, identifiers and content nouns only")

    # -- model ---------------------------------------------------------------- #

    _SYSTEM = """Rewrite a search query that returned poor results against a private document corpus.

Rules:
- Keep every proper noun, identifier and figure from the original.
- Resolve pronouns to what they refer to.
- Prefer the vocabulary used in the sample passages, if any are given.
- Return ONLY the rewritten query, on one line, no quotes, no explanation."""

    def _llm_rewrite(self, query: str, passages: list[Passage]) -> Rewrite | None:
        assert self._model is not None
        sample = "\n".join(f"- {p.chunk.heading}: {p.chunk.text[:200]}" for p in passages[:3])
        try:
            raw = self._model.complete(
                self._SYSTEM, f"ORIGINAL QUERY: {query}\n\nSAMPLE PASSAGES:\n{sample or '(none)'}", 120
            )
        except Exception as exc:
            log.warning("rewrite_model_failed", error=str(exc)[:200])
            return None
        proposed = raw.strip().splitlines()[0].strip().strip('"')
        if not proposed or len(proposed) > 400 or proposed.lower() == query.lower():
            return None
        return Rewrite(proposed, "llm", "model-proposed reformulation")
