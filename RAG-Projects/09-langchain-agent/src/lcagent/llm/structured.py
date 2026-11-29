"""Structured output for the deterministic model — the graders' backend.

`with_structured_output(Schema)` returns this. It is a `Runnable`, so the nodes
call `.invoke(prompt)` and receive a parsed pydantic object, exactly as they
would against OpenAI or Anthropic. Swapping providers changes the object's
provenance and nothing about the node.

The grading logic lives here rather than in the nodes on purpose. A grader
implemented inside a node is a grader nobody can test in isolation, and these
are the decisions the whole control flow hangs on: whether to rewrite the
query, whether to search the web, whether to regenerate the answer, whether to
refuse. `tests/unit/test_grading.py` calls every one of them directly, with
inputs built to make them say no.
"""

from __future__ import annotations

import re
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.prompt_values import PromptValue
from langchain_core.runnables import Runnable, RunnableConfig
from pydantic import BaseModel, Field

from lcagent.textutils import overlap_score, question_terms, sentences, stem_set

_TAG = "<{name}>(.*?)</{name}>"


class DocumentGrade(BaseModel):
    """Is one retrieved document relevant to the question? (Self-RAG / CRAG)"""

    relevant: bool = Field(description="True when the document could contribute to an answer")
    score: float = Field(default=0.0, ge=0.0, le=1.0, description="Fraction of question terms the document covers")
    reason: str = Field(default="", description="Why, in one clause")


class AnswerGrade(BaseModel):
    """Is the generated answer supported by the retrieved context?"""

    grounded: bool = Field(description="True when every claim traces to the context")
    groundedness: float = Field(default=0.0, ge=0.0, le=1.0, description="Fraction of sentences supported")
    addresses_question: bool = Field(default=True, description="True when the answer is about what was asked")
    unsupported: list[str] = Field(default_factory=list, description="Sentences with no support in the context")


class RewrittenQuery(BaseModel):
    """A reformulated search query, after retrieval graded badly."""

    query: str = Field(description="The reformulated query")
    changed: bool = Field(default=True, description="False when reformulation produced nothing new")


class StructuredDeterministic(Runnable[Any, Any]):
    """Dispatches on the requested schema and computes the judgement."""

    def __init__(self, model: BaseChatModel, schema: type[BaseModel]) -> None:
        self.model = model
        self.schema = schema

    @property
    def InputType(self) -> type:  # noqa: N802 - the Runnable protocol's name
        return object

    @property
    def OutputType(self) -> type:  # noqa: N802
        return self.schema

    def invoke(self, input: Any, config: RunnableConfig | None = None, **kwargs: Any) -> Any:  # noqa: A002
        prompt = _flatten(input)
        if self.schema is DocumentGrade:
            return grade_document(_tagged(prompt, "question"), _tagged(prompt, "document"))
        if self.schema is AnswerGrade:
            return grade_answer(
                _tagged(prompt, "question"),
                _tagged(prompt, "answer"),
                _tagged(prompt, "context"),
            )
        if self.schema is RewrittenQuery:
            original = _tagged(prompt, "question")
            rewritten = self.model._rewrite(prompt)  # type: ignore[attr-defined]  # noqa: SLF001
            return RewrittenQuery(query=rewritten or original, changed=rewritten.lower() != original.lower())
        raise TypeError(f"no deterministic implementation for schema {self.schema.__name__}")


# -- the judgements, as plain functions so the tests can reach them ------------- #


def grade_document(question: str, document: str) -> DocumentGrade:
    """Relevance as term coverage, with a floor for exact rare-term matches.

    Term coverage alone under-rates the document that contains the one word
    that matters — "50,000" or "413" — inside a paragraph about something else.
    So an exact match on a rare token (a number, a status code, an identifier)
    is sufficient on its own. This is the difference between "the document
    talks about the same subject" and "the document contains the answer", and
    retrieval grading needs the second one.
    """
    terms = question_terms(question)
    covered = overlap_score(terms, stem_set(document))
    rare = rare_terms(terms)
    exact = bool(rare) and bool(rare & stem_set(document))
    relevant = covered >= 0.34 or exact
    reason = (
        "covers the question's terms" if covered >= 0.34 else ("exact match on a rare term" if exact else "off topic")
    )
    return DocumentGrade(relevant=relevant, score=round(covered, 3), reason=reason)


def rare_terms(terms: set[str]) -> set[str]:
    """The tokens specific enough that an exact match means something.

    A number with two or more digits ("413", "0.18", "50,000"), or a long word.
    The obvious rule -- "contains a digit" -- lets a bare "2" through, and "2"
    matches "12%" and "$2,000" in a paragraph about something else entirely.
    That is not hypothetical: it is how "What is a SOC 2 Type II report?", a
    question the documentation does not answer, was graded relevant against the
    support-tiers section and answered from it. A question the corpus cannot
    answer must reach the corrective branch, and a grader that says yes to
    everything never lets it.
    """
    out: set[str] = set()
    for term in terms:
        digits = sum(1 for character in term if character.isdigit())
        if len(term) >= 3 and (digits >= 2 or len(term) > 11):
            out.add(term)
    return out


_REFUSAL = re.compile(r"(?i)\b(does not cover|do not cover|no evidence|cannot answer|not addressed)\b")


def grade_answer(question: str, answer: str, context: str) -> AnswerGrade:
    """Groundedness, sentence by sentence, against the context actually used.

    A sentence is supported when most of its content words appear in the
    context. Coarse, and that is the point: this has to be able to *fail*, and
    a judge that shares the generator's own notion of a good answer never does.
    `tests/unit/test_grading.py` runs it against answers with a fabricated
    sentence spliced in and requires a zero.

    A refusal is grounded by definition — "the documentation does not cover
    this" makes no claim about the world that the context could contradict.
    Scoring it as unsupported would teach the graph to stop refusing, which is
    the opposite of what is wanted.
    """
    if not answer.strip():
        return AnswerGrade(grounded=False, groundedness=0.0, addresses_question=False, unsupported=[])
    if _REFUSAL.search(answer):
        return AnswerGrade(grounded=True, groundedness=1.0, addresses_question=True, unsupported=[])

    supply = stem_set(context)
    unsupported: list[str] = []
    supported = 0
    claims = sentences(answer)
    for sentence in claims:
        content = {term for term in stem_set(sentence) if len(term) > 2}
        if not content:
            supported += 1
            continue
        if overlap_score(content, supply) >= 0.75:
            supported += 1
        else:
            unsupported.append(sentence)
    groundedness = supported / len(claims) if claims else 0.0
    addresses = overlap_score(question_terms(question), stem_set(answer)) >= 0.2
    return AnswerGrade(
        grounded=groundedness >= 0.75 and not unsupported,
        groundedness=round(groundedness, 3),
        addresses_question=addresses,
        unsupported=unsupported[:5],
    )


def _tagged(prompt: str, name: str) -> str:
    match = re.search(_TAG.format(name=name), prompt, re.DOTALL)
    return match.group(1).strip() if match else ""


def _flatten(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, PromptValue):
        return value.to_string()
    if isinstance(value, BaseMessage):
        return str(value.content)
    if isinstance(value, list):
        return "\n".join(_flatten(item) for item in value)
    return str(value)
