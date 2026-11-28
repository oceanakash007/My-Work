"""Answer generation: retrieve -> build prompt -> stream -> validate citations."""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from ragscratch.generation.base import LLMProvider, LLMUsage, estimate_cost
from ragscratch.generation.prompt import ABSTAIN_TEXT, build_prompt
from ragscratch.logging_setup import get_logger
from ragscratch.models import Answer, Citation, RetrievalDiagnostics, RetrievalMode, RetrievalResult
from ragscratch.retrieval.pipeline import HybridRetriever
from ragscratch.security import redact_pii
from ragscratch.settings import Settings
from ragscratch.telemetry import (
    ABSTENTIONS,
    LLM_COST,
    LLM_TOKENS,
    QUERY_COUNT,
    QUERY_LATENCY,
    stage_span,
)

log = get_logger(__name__)

_MARKER = re.compile(r"\[(\d{1,2})\]")

_GREETINGS = {
    "hi": "Hello! I am your RAG assistant. How can I help you with your indexed documents today?",
    "hello": "Hello! I am your RAG assistant. How can I help you with your indexed documents today?",
    "hey": "Hey there! Ask me any question about your indexed knowledge base.",
    "greetings": "Greetings! What would you like to look up in the documents?",
    "good morning": "Good morning! What can I help you research today?",
    "good afternoon": "Good afternoon! Feel free to ask any question about your documents.",
    "good evening": "Good evening! How can I assist you with your knowledge base?",
    "how are you": "I am operating normally and ready to answer questions based on your indexed documents. What would you like to know?",
    "who are you": "I am a Retrieval-Augmented Generation (RAG) assistant. I search your indexed documents and provide grounded answers with verified citations.",
    "what can you do": "I can search your indexed documents using hybrid retrieval (vector embeddings + BM25 keyword matching) and provide direct answers with citation sources.",
    "thanks": "You're welcome! Let me know if you have any other questions.",
    "thank you": "You're welcome! Feel free to ask more questions whenever you need.",
    "help": "You can ask me questions about your uploaded documents, like project specifications, error codes, team members, or company policies.",
}


def _match_conversational(query: str) -> str | None:
    norm = re.sub(r"[^\w\s]", "", query.strip().lower())
    return _GREETINGS.get(norm)


@dataclass
class StreamedAnswer:
    """A streaming answer. Consume `deltas`, then read `final()`."""

    deltas: Iterator[str]
    _finaliser: Generator
    _state: dict[str, Any]

    def final(self) -> Answer:
        if "answer" not in self._state:
            raise RuntimeError("consume the deltas before calling final()")
        answer: Answer = self._state["answer"]
        return answer


class Generator:
    def __init__(self, retriever: HybridRetriever, llm: LLMProvider, settings: Settings) -> None:
        self.retriever = retriever
        self.llm = llm
        self.settings = settings

    # ------------------------------------------------------------------ #

    def _validate_citations(
        self, text: str, citations: list[Citation]
    ) -> tuple[str, list[Citation]]:
        """Drop citations the model never used; strip markers it invented.

        A hallucinated `[7]` when only 5 passages were supplied is a real and
        common failure -- and a citation that does not resolve is worse than no
        citation, because it looks authoritative. We remove the marker and log
        it as a quality signal rather than shipping a dangling reference.
        """
        valid = {c.marker for c in citations}
        used = {int(m) for m in _MARKER.findall(text)}
        invented = used - valid

        if invented:
            log.warning("hallucinated_citation_markers", markers=sorted(invented))
            text = _MARKER.sub(lambda m: "" if int(m.group(1)) in invented else m.group(0), text)
            text = re.sub(r"\s+([.,;:])", r"\1", text)
            text = re.sub(r"[ \t]{2,}", " ", text).strip()
            used -= invented

        # Keep only cited passages, renumbering so the answer stays consistent.
        if used:
            kept = [c for c in citations if c.marker in used]
            renumber = {c.marker: i for i, c in enumerate(sorted(kept, key=lambda c: c.marker), 1)}
            text = _MARKER.sub(lambda m: f"[{renumber.get(int(m.group(1)), m.group(1))}]", text)
            citations = [c.model_copy(update={"marker": renumber[c.marker]}) for c in kept]
            citations.sort(key=lambda c: c.marker)
        return text, citations

    def _finalise(
        self,
        query: str,
        text: str,
        citations: list[Citation],
        retrieval: RetrievalResult,
        usage: LLMUsage,
    ) -> Answer:
        text = text.strip()
        abstained = not text or ABSTAIN_TEXT.lower()[:24] in text.lower()

        if not abstained:
            text, citations = self._validate_citations(text, citations)
        else:
            citations = []
            ABSTENTIONS.inc()

        if self.settings.security.redact_pii_in_output:
            text, redactions = redact_pii(text)
            if redactions:
                log.warning("pii_redacted_from_answer", kinds=sorted(redactions))

        model = self.llm.model
        LLM_TOKENS.labels(direction="prompt", model=model).inc(usage.prompt_tokens)
        LLM_TOKENS.labels(direction="completion", model=model).inc(usage.completion_tokens)
        cost = estimate_cost(model, usage)
        if cost:
            LLM_COST.labels(model=model).inc(cost)

        QUERY_COUNT.labels(outcome="abstained" if abstained else "answered").inc()

        return Answer(
            query=query,
            text=text or ABSTAIN_TEXT,
            citations=citations,
            diagnostics=retrieval.diagnostics,
            abstained=abstained,
            model=model,
            usage={
                "prompt_tokens": usage.prompt_tokens,
                "completion_tokens": usage.completion_tokens,
                "total_tokens": usage.total_tokens,
            },
        )

    # ------------------------------------------------------------------ #

    def answer(
        self, query: str, top_k: int | None = None, mode: RetrievalMode | None = None
    ) -> Answer:
        convo_reply = _match_conversational(query)
        if convo_reply:
            return Answer(
                query=query,
                text=convo_reply,
                citations=[],
                diagnostics=RetrievalDiagnostics(mode=mode or RetrievalMode.HYBRID),
                abstained=False,
                model=self.llm.model,
            )

        with QUERY_LATENCY.time():
            retrieval = self.retriever.retrieve(query, top_k=top_k, mode=mode)

            if not retrieval.chunks:
                QUERY_COUNT.labels(outcome="empty_retrieval").inc()
                ABSTENTIONS.inc()
                return Answer(
                    query=query,
                    text=ABSTAIN_TEXT,
                    citations=[],
                    diagnostics=retrieval.diagnostics,
                    abstained=True,
                    model=self.llm.model,
                )

            prompt = build_prompt(
                query=query,
                chunks=retrieval.chunks,
                max_context_tokens=self.settings.llm.max_context_tokens,
                low_confidence=retrieval.diagnostics.low_confidence,
            )
            if prompt.dropped_chunks:
                log.warning(
                    "context_budget_exceeded",
                    dropped=prompt.dropped_chunks,
                    budget=self.settings.llm.max_context_tokens,
                )

            with stage_span("generation.complete") as span:
                text, usage = self.llm.complete(prompt.messages)
                span["completion_tokens"] = usage.completion_tokens

            return self._finalise(query, text, prompt.citations, retrieval, usage)

    def answer_stream(
        self, query: str, top_k: int | None = None, mode: RetrievalMode | None = None
    ) -> StreamedAnswer:
        convo_reply = _match_conversational(query)
        if convo_reply:
            state: dict[str, Any] = {
                "citations": [],
                "answer": Answer(
                    query=query,
                    text=convo_reply,
                    citations=[],
                    diagnostics=RetrievalDiagnostics(mode=mode or RetrievalMode.HYBRID),
                    abstained=False,
                    model=self.llm.model,
                ),
            }

            def _reply() -> Iterator[str]:
                words = convo_reply.split(" ")
                for i in range(0, len(words), 3):
                    yield " ".join(words[i : i + 3]) + (" " if i + 3 < len(words) else "")

            return StreamedAnswer(deltas=_reply(), _finaliser=self, _state=state)

        retrieval = self.retriever.retrieve(query, top_k=top_k, mode=mode)
        state: dict[str, Any] = {"retrieval": retrieval}

        if not retrieval.chunks:
            QUERY_COUNT.labels(outcome="empty_retrieval").inc()
            ABSTENTIONS.inc()
            answer = Answer(
                query=query,
                text=ABSTAIN_TEXT,
                citations=[],
                diagnostics=retrieval.diagnostics,
                abstained=True,
                model=self.llm.model,
            )
            state["answer"] = answer

            def _empty() -> Iterator[str]:
                yield ABSTAIN_TEXT

            return StreamedAnswer(deltas=_empty(), _finaliser=self, _state=state)

        prompt = build_prompt(
            query=query,
            chunks=retrieval.chunks,
            max_context_tokens=self.settings.llm.max_context_tokens,
            low_confidence=retrieval.diagnostics.low_confidence,
        )
        state["citations"] = prompt.citations

        def _gen() -> Iterator[str]:
            parts: list[str] = []
            stream = self.llm.stream(prompt.messages)
            try:
                for delta in stream.chunks:
                    parts.append(delta)
                    yield delta
            finally:
                # Runs on normal completion AND on client disconnect (GeneratorExit),
                # so a cancelled request still produces a logged, costed answer.
                state["answer"] = self._finalise(
                    query, "".join(parts), prompt.citations, retrieval, stream.usage
                )

        return StreamedAnswer(deltas=_gen(), _finaliser=self, _state=state)
