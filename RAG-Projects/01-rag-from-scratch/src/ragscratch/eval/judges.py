"""Evaluation metrics, implemented from first principles.

RAGAS is wired up as a cross-check in `ragas_bridge.py`, but the primary
implementations live here, because "our faithfulness score dropped to 0.71" is
an unactionable sentence if you cannot say what the number counts.

The four metrics, and what each one localises
---------------------------------------------

    faithfulness       Of the claims in the answer, what fraction is supported
                       by the retrieved context? Low => the generator is
                       hallucinating. This is the only metric that can be
                       computed without a ground-truth answer, which is why it
                       is the one you can also run in production on live traffic.

    context_precision  Of the retrieved chunks, what fraction is relevant?
                       Low => retrieval is returning noise, the context window
                       is being wasted, and the generator is being distracted.

    context_recall     Of the claims in the *expected* answer, what fraction is
                       present in the retrieved context? Low => the answer was
                       never retrievable. No amount of prompt engineering fixes
                       this; it is a chunking or indexing problem.

    answer_relevancy   Does the answer actually address the question?
                       Low with high faithfulness => the system is reciting
                       true-but-irrelevant passages.

Read them as a 2x2. Faithfulness and context_recall together tell you *where*
a bad answer went wrong:

    recall high, faithfulness low   -> generation failure. The evidence was
                                       there and the model did not use it.
    recall low,  faithfulness high  -> retrieval failure. The model behaved
                                       correctly on bad evidence (often by
                                       abstaining, which is the right answer).
    both low                        -> retrieval failure that the generator
                                       then papered over. The worst case.
    both high, relevancy low        -> the question was misunderstood.

Two judges
----------
`BuiltinJudge` is lexical: deterministic, free, offline, and used in CI. It
measures token-level claim support, which correlates well with human judgement
when the answer is extractive and less well when it paraphrases heavily.

`LLMJudge` uses an LLM-as-judge with structured output and is closer to human
agreement on paraphrase. It costs money and is non-deterministic, so it gates
releases, not every commit. Both implement the same interface.
"""

from __future__ import annotations

import abc
import json
import re
from dataclasses import dataclass
from typing import Any

from ragscratch.generation.base import LLMMessage, LLMProvider
from ragscratch.ingestion.chunking import split_sentences
from ragscratch.logging_setup import get_logger
from ragscratch.textutils import content_terms

log = get_logger(__name__)

_CITATION = re.compile(r"\[\d{1,2}\]")


@dataclass
class ClaimSupport:
    claim: str
    supported: bool
    best_overlap: float
    best_chunk: int


def extract_claims(text: str, min_chars: int = 20) -> list[str]:
    """Split an answer into atomic claims.

    Sentence-level, with citation markers stripped. Sub-sentence claim
    decomposition (splitting "X is 5 and Y is 7" into two claims) is what the
    RAGAS paper does with an LLM; we approximate it by also splitting on
    coordinating conjunctions that join two finite clauses.
    """
    cleaned = _CITATION.sub("", text)
    claims: list[str] = []
    for start, end in split_sentences(cleaned):
        sentence = cleaned[start:end].strip()
        if len(sentence) < min_chars:
            continue
        parts = re.split(
            r",\s+(?:and|but|while|whereas)\s+(?=\w+\s+(?:is|are|was|were|has|have))", sentence
        )
        for part in parts:
            trimmed = part.strip(" ;,")
            if len(trimmed) >= min_chars:
                claims.append(trimmed)
    return claims


def _hard_terms(terms: set[str]) -> set[str]:
    """Terms that must match exactly: figures, dates, versions, identifiers."""
    return {t for t in terms if any(ch.isdigit() for ch in t)}


def _support_score(claim: str, context: str) -> float:
    """How well the context supports the claim, in [0, 1].

    Two rules, not one:

    1. HARD TERMS ARE MANDATORY. Any token carrying a digit -- a figure, a year,
       a version, an error code -- must appear in the context or the claim
       scores zero. Proportional credit is exactly wrong here: "retained for 400
       days" against a context saying 90 days shares four of its five terms and
       would score 0.8, comfortably "supported", while being the single most
       dangerous kind of hallucination a RAG system produces. A fabricated
       figure is not 80% correct; it is wrong.

    2. Everything else is scored proportionally, so a faithful paraphrase that
       reuses most of the context's content words passes.
    """
    claim_terms = content_terms(claim)
    if not claim_terms:
        return 1.0
    context_terms = content_terms(context)

    missing_hard = _hard_terms(claim_terms) - context_terms
    if missing_hard:
        return 0.0

    return len(claim_terms & context_terms) / len(claim_terms)


class Judge(abc.ABC):
    name: str = "abstract"

    @abc.abstractmethod
    def faithfulness(
        self, answer: str, contexts: list[str]
    ) -> tuple[float, list[ClaimSupport]]: ...

    @abc.abstractmethod
    def context_precision(self, question: str, contexts: list[str]) -> float: ...

    @abc.abstractmethod
    def context_recall(self, expected_answer: str, contexts: list[str]) -> float: ...

    @abc.abstractmethod
    def answer_relevancy(self, question: str, answer: str) -> float: ...


class BuiltinJudge(Judge):
    """Deterministic lexical judge. No network, no cost, no variance."""

    name = "builtin"

    def __init__(self, support_threshold: float = 0.6) -> None:
        # A claim counts as supported when this fraction of its content tokens
        # appears in some single retrieved chunk. 0.6 is calibrated so that a
        # faithful paraphrase passes while a claim with an invented number or
        # entity fails (the invented token is one of few, so it costs a lot).
        self.support_threshold = support_threshold

    def faithfulness(self, answer: str, contexts: list[str]) -> tuple[float, list[ClaimSupport]]:
        claims = extract_claims(answer)
        if not claims:
            return 1.0, []
        if not contexts:
            return 0.0, [ClaimSupport(c, False, 0.0, -1) for c in claims]

        supports: list[ClaimSupport] = []
        for claim in claims:
            # Best *single* chunk, not the concatenation: a claim assembled from
            # fragments scattered across five unrelated chunks is exactly the
            # kind of synthesis-that-is-actually-hallucination we want to catch.
            scores = [_support_score(claim, ctx) for ctx in contexts]
            best = max(range(len(scores)), key=lambda i: scores[i])
            supports.append(
                ClaimSupport(
                    claim=claim,
                    supported=scores[best] >= self.support_threshold,
                    best_overlap=round(scores[best], 4),
                    best_chunk=best,
                )
            )
        return sum(s.supported for s in supports) / len(supports), supports

    def context_precision(self, question: str, contexts: list[str]) -> float:
        """Rank-weighted precision (average precision over the retrieved list).

        Plain precision treats rank 1 and rank 5 identically. AP does not, and
        rank matters enormously here: an irrelevant chunk at rank 1 occupies the
        highest-attention position in the prompt.
        """
        if not contexts:
            return 0.0
        q_terms = content_terms(question, drop_question_words=True)
        if not q_terms:
            return 0.0

        relevant_flags = [
            len(q_terms & content_terms(ctx)) / len(q_terms) >= 0.3 for ctx in contexts
        ]
        if not any(relevant_flags):
            return 0.0

        hits = 0
        precision_sum = 0.0
        for i, is_relevant in enumerate(relevant_flags, start=1):
            if is_relevant:
                hits += 1
                precision_sum += hits / i
        return precision_sum / sum(relevant_flags)

    def context_recall(self, expected_answer: str, contexts: list[str]) -> float:
        claims = extract_claims(expected_answer, min_chars=12)
        if not claims:
            claims = [expected_answer]
        if not contexts:
            return 0.0
        joined = "\n".join(contexts)
        covered = sum(_support_score(c, joined) >= self.support_threshold for c in claims)
        return covered / len(claims)

    def answer_relevancy(self, question: str, answer: str) -> float:
        """Does the answer engage with the question's content terms?

        The RAGAS formulation generates hypothetical questions from the answer
        and measures their similarity to the real one. Lexically we approximate
        it as recall of the question's content terms in the answer, damped for
        answers that are much longer than needed (padding is not relevance).
        """
        q_terms = content_terms(question, drop_question_words=True)
        a_terms = content_terms(answer)
        if not q_terms or not a_terms:
            return 0.0
        coverage = len(q_terms & a_terms) / len(q_terms)
        verbosity_penalty = min(1.0, 8.0 * len(q_terms) / max(1, len(a_terms)))
        return round(coverage * (0.75 + 0.25 * verbosity_penalty), 4)


JUDGE_SYSTEM = """\
You are a strict evaluation judge for a retrieval-augmented generation system. \
You return ONLY a JSON object, no prose, no code fences. Be harsh: a claim is \
supported only if the context states it, not if the context makes it plausible.\
"""


class LLMJudge(Judge):
    """LLM-as-judge with structured output. Falls back to the builtin judge on
    any parse failure, so a flaky judge can never fail a build spuriously."""

    name = "llm"

    def __init__(self, llm: LLMProvider) -> None:
        self.llm = llm
        self._fallback = BuiltinJudge()

    def _ask_json(self, prompt: str) -> dict[str, Any] | None:
        try:
            text, _usage = self.llm.complete(
                [
                    LLMMessage(role="system", content=JUDGE_SYSTEM),
                    LLMMessage(role="user", content=prompt),
                ]
            )
            match = re.search(r"\{.*\}", text, re.DOTALL)
            return json.loads(match.group(0)) if match else None
        except Exception as exc:
            log.warning("llm_judge_failed", error=str(exc))
            return None

    def faithfulness(self, answer: str, contexts: list[str]) -> tuple[float, list[ClaimSupport]]:
        claims = extract_claims(answer)
        if not claims:
            return 1.0, []
        context_blob = "\n\n".join(f"[{i}] {c}" for i, c in enumerate(contexts, 1))
        payload = self._ask_json(
            "For each numbered claim, decide whether the CONTEXT explicitly supports it.\n\n"
            f"CONTEXT:\n{context_blob}\n\n"
            "CLAIMS:\n" + "\n".join(f"{i}. {c}" for i, c in enumerate(claims, 1)) + "\n\n"
            'Return exactly: {"verdicts": [{"claim": 1, "supported": true, "reason": "..."}]}'
        )
        if not payload or "verdicts" not in payload:
            return self._fallback.faithfulness(answer, contexts)

        verdicts = {
            int(v["claim"]): bool(v.get("supported")) for v in payload["verdicts"] if "claim" in v
        }
        supports = [
            ClaimSupport(claim=c, supported=verdicts.get(i, False), best_overlap=0.0, best_chunk=-1)
            for i, c in enumerate(claims, 1)
        ]
        return sum(s.supported for s in supports) / len(supports), supports

    def context_precision(self, question: str, contexts: list[str]) -> float:
        if not contexts:
            return 0.0
        blob = "\n\n".join(f"[{i}] {c}" for i, c in enumerate(contexts, 1))
        payload = self._ask_json(
            f"QUESTION: {question}\n\nPASSAGES:\n{blob}\n\n"
            "Which passages are useful for answering the question?\n"
            'Return exactly: {"useful": [1, 3]}'
        )
        if not payload or "useful" not in payload:
            return self._fallback.context_precision(question, contexts)
        useful = {int(i) for i in payload["useful"]}
        hits = 0
        total = 0.0
        for rank in range(1, len(contexts) + 1):
            if rank in useful:
                hits += 1
                total += hits / rank
        return total / len(useful) if useful else 0.0

    def context_recall(self, expected_answer: str, contexts: list[str]) -> float:
        if not contexts:
            return 0.0
        blob = "\n\n".join(contexts)
        payload = self._ask_json(
            f"REFERENCE ANSWER:\n{expected_answer}\n\nCONTEXT:\n{blob}\n\n"
            "What fraction of the reference answer's factual claims is present in the context?\n"
            'Return exactly: {"recall": 0.0}'
        )
        if not payload or "recall" not in payload:
            return self._fallback.context_recall(expected_answer, contexts)
        return max(0.0, min(1.0, float(payload["recall"])))

    def answer_relevancy(self, question: str, answer: str) -> float:
        payload = self._ask_json(
            f"QUESTION: {question}\n\nANSWER: {answer}\n\n"
            "How well does the answer address the question? 0.0 = ignores it, 1.0 = fully addresses it. "
            "An honest 'I don't know' scores 0.5.\n"
            'Return exactly: {"relevancy": 0.0}'
        )
        if not payload or "relevancy" not in payload:
            return self._fallback.answer_relevancy(question, answer)
        return max(0.0, min(1.0, float(payload["relevancy"])))


def build_judge(kind: str, llm: LLMProvider | None = None) -> Judge:
    if kind == "llm":
        if llm is None:
            raise ValueError("the llm judge requires an LLM provider")
        return LLMJudge(llm)
    return BuiltinJudge()
