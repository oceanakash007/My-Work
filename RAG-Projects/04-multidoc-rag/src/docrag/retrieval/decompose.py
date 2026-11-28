"""Query decomposition for broad and comparative questions.

"Compare the termination clauses across all vendor contracts" is not one
retrieval. It is one retrieval *per contract*, each scoped by filter to that
contract, followed by a synthesis that lines the answers up. Run as a single
unscoped search it returns the three contracts whose termination clauses
happen to embed closest to the word "termination" and says nothing about the
other nine -- confidently, and with citations.

Two strategies, and the heuristic one is not a fallback:

**Per-document fan-out** (heuristic). When the question is comparative or
uses an "across all / every / each" construction AND a metadata filter or a
document-type word identifies the population, the question is re-issued once
per document in that population with a ``doc_ids`` filter. This is exact,
deterministic, costs nothing, and covers the large majority of real
comparative questions -- which are almost always "across all <type>".

**Facet decomposition** (LLM). For questions that break down along topics
rather than documents -- "what are the financial, legal and operational risks
in the vendor relationship?" -- a model proposes sub-questions. Each is
validated: it must be shorter than the original, must not repeat another, and
must share at least one content term with the original, or it is dropped.
Decomposition that produces irrelevant sub-questions is a listed failure
mode; the validation is the mitigation.

The fan-out is capped. Twelve contracts is twelve retrievals and twelve
sub-answers; twelve hundred is not a question, it is a report, and the
system says so rather than running for a minute.
"""

from __future__ import annotations

import re
from typing import Protocol

from docrag.logging_setup import get_logger
from docrag.models import Decomposition, DocType, SearchFilter, SubQuestion
from docrag.settings import DecompositionSettings
from docrag.telemetry import SUB_QUESTIONS
from docrag.textutils import stem_set

log = get_logger(__name__)

COMPARATIVE = re.compile(
    r"\b(compare|comparison|contrast|differ|differences?|versus|vs\.?|across (?:all|every|each|the)|"
    r"in (?:all|every|each) (?:of )?(?:the |our )?|for (?:all|every|each) |"
    r"which (?:of (?:the|our) )?(?:\w+ )?(?:contracts?|agreements?|vendors?|suppliers?|policies|policy|reports?|memos?|documents?)\b|"
    r"how do(?:es)? (?:the |each |every )?\w+ (?:vary|differ)|side[- ]by[- ]side|"
    r"(?:summari[sz]e|list|enumerate) (?:all|every|each)|(?:all|every|each) (?:of (?:the|our) )?(?:\w+ )?"
    r"(?:contracts?|agreements?|vendors?|suppliers?|policies|reports?|memos?))\b",
    re.IGNORECASE,
)
# "Which vendor provides payment processing?" is an enumeration question --
# every contract has a Services clause and exactly one of them answers it --
# and it is here, not only "compare", because of a measured failure: the
# Services clause across contracts differs by three words, one pair of them
# is flagged as a near-duplicate at Jaccard 0.85 (see ingest/dedup.py), and
# an unscoped search then never sees the flagged copy. Fan-out with a
# ``doc_ids`` filter is the path on which duplicates are always visible.


class DocumentCatalogue(Protocol):
    def documents_matching(self, search_filter: SearchFilter) -> list[tuple[str, str]]:
        """(doc_id, title) pairs for the population a filter selects."""
        ...


class DecomposerModel(Protocol):
    def decompose(self, question: str, max_parts: int) -> list[str]: ...


class Decomposer:
    def __init__(
        self,
        settings: DecompositionSettings,
        catalogue: DocumentCatalogue,
        model: DecomposerModel | None = None,
    ) -> None:
        self._s = settings
        self._catalogue = catalogue
        self._model = model if settings.use_llm else None

    def decompose(self, question: str, search_filter: SearchFilter) -> Decomposition:
        if not self._s.enabled:
            return Decomposition(original=question, strategy="none")

        if COMPARATIVE.search(question):
            population, population_type = self._population(question, search_filter)
            total = len(population)
            if population_type is not None and self._names_other_source(question, population_type):
                # "Which vendors did Security review in 2025?" enumerates
                # vendors, but the answer is a list in ONE report. Fanning
                # out over the contracts would search nine documents that
                # do not contain it and miss the one that does. When the
                # question names a source of a different type from the
                # population, the population word is the answer's shape,
                # not the search's scope.
                log.info("decomposition_skipped", reason="question names another source type")
                total = 0
            if total >= self._s.min_documents_for_per_document:
                capped = total > self._s.max_sub_questions
                if capped:
                    log.warning("decomposition_capped", population=total, cap=self._s.max_sub_questions)
                    population = population[: self._s.max_sub_questions]
                subs = [
                    SubQuestion(
                        text=self._rescope(question, title),
                        filter=search_filter.model_copy(update={"doc_ids": [doc_id]}),
                        reason=f"per-document fan-out over {len(population)} documents",
                    )
                    for doc_id, title in population
                ]
                SUB_QUESTIONS.observe(len(subs))
                return Decomposition(
                    original=question,
                    sub_questions=subs,
                    strategy="per_document",
                    population=total,
                    capped=capped,
                )

        if self._model is not None:
            parts = self._facets(question)
            if len(parts) > 1:
                subs = [SubQuestion(text=p, filter=search_filter, reason="facet") for p in parts]
                SUB_QUESTIONS.observe(len(subs))
                return Decomposition(original=question, sub_questions=subs, strategy="llm")

        return Decomposition(original=question, strategy="none")

    # -- per-document ------------------------------------------------------ #

    def _population(
        self, question: str, search_filter: SearchFilter
    ) -> tuple[list[tuple[str, str]], DocType | None]:
        """Which documents does "all X" refer to, and of what type?

        The filter the caller supplied wins. Failing that, a document-type
        word in the question ("all vendor contracts") selects by type. With
        neither, the population is undefined and per-document fan-out does
        not apply -- fanning out over the whole corpus would be the
        thousand-sub-question report the cap exists to prevent.
        """
        from_question: DocType | None = None
        for word, doc_type in self._s.type_words.items():
            if re.search(rf"\b{re.escape(word)}\b", question, re.IGNORECASE):
                from_question = DocType(doc_type)
                break
        if not search_filter.is_empty:
            # The caller's filter defines the population; a type word in the
            # question narrows it further when the filter is silent on type.
            # "Compare the fees across all contracts" in Finance means the
            # Finance contracts, not the Finance spend report as well.
            flt = search_filter
            if not flt.doc_types and from_question is not None:
                flt = flt.model_copy(update={"doc_types": [from_question]})
            types = flt.doc_types
            return self._catalogue.documents_matching(flt), (types[0] if len(types) == 1 else None)
        if from_question is not None:
            return self._catalogue.documents_matching(SearchFilter(doc_types=[from_question])), from_question
        return [], None

    def _names_other_source(self, question: str, population_type: DocType) -> bool:
        """Does the question mention a document type other than the population's?"""
        for word, doc_type in self._s.type_words.items():
            if DocType(doc_type) != population_type and re.search(
                rf"\b{re.escape(word)}\b", question, re.IGNORECASE
            ):
                return True
        return False

    @staticmethod
    def _rescope(question: str, title: str) -> str:
        """Drop the population phrase: "across all vendor contracts" goes.

        The sub-question is embedded for the scoped search and scored by the
        extractive generator. The phrase "across all contracts" pulls the
        vector toward comparison vocabulary that no single clause contains,
        so it is removed. The document's title is deliberately NOT inserted
        in its place: an earlier version did that, and the title's words
        ("Master Services Agreement -- Harbor Payments") matched every
        contract's preamble better than the clause the question was about,
        so the preamble was retrieved and quoted instead. The ``doc_ids``
        filter already scopes the search; the query text should be only the
        question. ``title`` is kept in the signature for the log line.
        """
        del title
        rewritten = re.sub(
            r"\s+(across|in|for|of|among)\s+(all|every|each|the|our)(?:\s+(?:of\s+)?(?:the|our))?\s+(?:[\w-]+\s+)?"
            r"(contracts?|agreements?|vendors?|suppliers?|policies|policy|reports?|memos?|documents?)\b",
            "",
            question,
            flags=re.IGNORECASE,
        )
        rewritten = re.sub(r"\b[Cc]ompare\b", "What are", rewritten, count=1)
        return rewritten.strip()

    # -- facets -------------------------------------------------------------- #

    def _facets(self, question: str) -> list[str]:
        assert self._model is not None
        try:
            proposed = self._model.decompose(question, self._s.max_sub_questions)
        except Exception as exc:
            log.warning("decomposition_model_failed", error=str(exc)[:200])
            return [question]
        original_terms = stem_set(question)
        kept: list[str] = []
        seen: set[frozenset[str]] = set()
        for part in proposed:
            text = part.strip().rstrip(".")
            terms = stem_set(text)
            if not text or len(text) >= len(question) * 1.2:
                continue  # longer than the original is not a decomposition
            if not (terms & original_terms):
                continue  # shares nothing with the question: irrelevant
            if any(len(terms & prior) / max(len(terms | prior), 1) > 0.8 for prior in seen):
                continue  # a restatement of one already kept
            seen.add(terms)
            kept.append(text)
        return kept if len(kept) > 1 else [question]
