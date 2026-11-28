"""A real `BaseChatModel` that needs no provider, no key and no network.

Why this exists, since it is the first thing a reader will question.

The graph in `agent/graph.py` is the product: conditional edges driven by
grading decisions, bounded correction loops, tool calls, streaming, checkpointed
memory. Every one of those behaviours is a property of the *graph*, and every
one of them can be wrong in a way that no amount of reading catches. Testing
them against a hosted model means the suite needs a key, costs money per run,
and returns a different answer every time — so in practice it gets run once,
and the graph's edges go untested for the rest of the project's life.

So this is a chat model in the LangChain sense — it subclasses `BaseChatModel`,
it implements `bind_tools` and `with_structured_output`, it streams — whose
outputs are a deterministic function of its inputs. The graph does not know the
difference. `LCA_LLM__PROVIDER=openai` swaps in the real thing at the single
seam in `llm/factory.py`, and nothing else in the codebase changes.

What it is *not*: a language model. It extracts and assembles text from the
context it is given; it cannot paraphrase, reason or summarise. That is why
`prod` refuses to start with `llm.provider=deterministic` — this is a fixture
for exercising control flow, and shipping it would be shipping a search engine
that claims to be an agent.

The one design rule it follows religiously: **it never invents a fact that is
not in its context.** A fixture model that hallucinated would make the
groundedness grader pass on nonsense and the whole eval meaningless.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator, Sequence
from typing import Any, Literal

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from pydantic import BaseModel

from lcagent.textutils import overlap_score, question_terms, sentences, stem_set

# Markers the nodes use to ask this model for a specific job. Real prompts carry
# the same instructions in prose; the marker is how a deterministic model knows
# which job it is being asked to do without parsing English.
TASK = "[[task:"

_ARITHMETIC = re.compile(r"(?:^|\s)(-?\d[\d,]*\.?\d*)\s*([+\-*/x×])\s*(-?\d[\d,]*\.?\d*)")
_NUMBER = re.compile(r"-?\d[\d,]*\.?\d*")


class DeterministicChatModel(BaseChatModel):
    """Extractive, reproducible, and honest about what it does not know."""

    temperature: float = 0.0
    max_tokens: int = 800
    tokens_per_second: float = 60.0
    # Tools bound through `bind_tools`. Held here rather than in a wrapper so
    # `model.bind_tools([...]).invoke(...)` behaves the way every LangChain
    # example expects it to.
    bound_tools: list[dict[str, Any]] = []
    calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "deterministic"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {"temperature": self.temperature, "max_tokens": self.max_tokens}

    # -- tool calling -------------------------------------------------------- #

    def bind_tools(  # type: ignore[override]  # the base signature is broader than we need
        self,
        tools: Sequence[dict[str, Any] | type | Any],
        **kwargs: Any,
    ) -> Runnable[Any, BaseMessage]:
        """Bind tools the way a tool-calling provider does.

        Deliberately returns a bound *model*, not a wrapper that post-processes
        text. The graph then calls tools through `AIMessage.tool_calls`, which
        is the real tool-calling path — so swapping in OpenAI changes nothing
        about how the graph reads the response.
        """
        described: list[dict[str, Any]] = []
        for item in tools:
            if isinstance(item, BaseTool):
                described.append(
                    {
                        "name": item.name,
                        "description": item.description,
                        "schema": item.args_schema,
                    }
                )
            elif isinstance(item, dict):
                described.append(item)
            else:  # pragma: no cover - a bare callable or pydantic class
                described.append({"name": getattr(item, "__name__", str(item)), "description": "", "schema": None})
        clone = self.model_copy(update={"bound_tools": described})
        return clone.bind(**kwargs)

    def with_structured_output(
        self,
        schema: type[BaseModel] | dict[str, Any],
        **kwargs: Any,
    ) -> Runnable[Any, Any]:
        """Structured output, through the same public API a provider exposes.

        The grading nodes use this. Returning a parsed pydantic object rather
        than text is what stops a grader from being a regex over prose, which
        is the failure that makes "the agent graded the documents" mean
        nothing.
        """
        from lcagent.llm.structured import StructuredDeterministic  # noqa: PLC0415

        if not isinstance(schema, type):  # pragma: no cover - dict schemas unsupported here
            raise TypeError("DeterministicChatModel.with_structured_output requires a pydantic model class")
        return StructuredDeterministic(model=self, schema=schema)

    # -- generation ---------------------------------------------------------- #

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.calls += 1
        text, tool_calls = self._respond(messages)
        message = AIMessage(
            content=text,
            tool_calls=tool_calls,
            response_metadata={"model_name": "deterministic", "finish_reason": "stop"},
            usage_metadata={
                # Counted in words rather than BPE tokens. The number is for
                # cost *shape* -- which node is expensive, whether a loop ran
                # twice -- and a fixture that pretended to know a provider's
                # tokenisation would be lying with more decimal places.
                "input_tokens": sum(len(str(m.content).split()) for m in messages),
                "output_tokens": len(text.split()),
                "total_tokens": sum(len(str(m.content).split()) for m in messages) + len(text.split()),
            },
        )
        return ChatResult(generations=[ChatGeneration(message=message)])

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        """Stream word by word, at a configured rate.

        The rate is the point. Cancellation on client disconnect cannot be
        tested against a model that returns its whole answer in one
        microsecond — there is no window in which to disconnect. `_astream`
        (inherited, via the sync iterator) paces the same way.
        """
        text, tool_calls = self._respond(messages)
        words = text.split()
        for index, word in enumerate(words):
            piece = word if index == 0 else f" {word}"
            chunk = ChatGenerationChunk(message=AIMessageChunk(content=piece))
            if run_manager:
                run_manager.on_llm_new_token(piece, chunk=chunk)
            yield chunk
        if tool_calls:
            yield ChatGenerationChunk(message=AIMessageChunk(content="", tool_calls=tool_calls))

    # -- the actual behaviour -------------------------------------------------- #

    def _respond(self, messages: list[BaseMessage]) -> tuple[str, list[dict[str, Any]]]:
        prompt = "\n".join(str(message.content) for message in messages)
        task = self._task(prompt)
        if task == "tool_decision":
            return self._tool_decision(messages)
        if task == "rewrite":
            return self._rewrite(prompt), []
        return self._answer(messages), []

    @staticmethod
    def _task(prompt: str) -> str:
        marker = prompt.rfind(TASK)
        if marker == -1:
            return "answer"
        end = prompt.find("]]", marker)
        return prompt[marker + len(TASK) : end].strip() if end != -1 else "answer"

    def _tool_decision(self, messages: list[BaseMessage]) -> tuple[str, list[dict[str, Any]]]:
        """Decide whether a tool is needed, before retrieval — the tool-calling path.

        Both tools are bound, so the model *could* call either. This one only
        ever reaches for the calculator, and that restraint is the interesting
        part.

        Searching the web before consulting the corpus is the wrong order.
        The documentation is free, authoritative and already indexed; the web
        is neither of the first two. So leaving the corpus is a decision the
        **graph** makes, in the `web_search` node, after retrieval has actually
        been graded and found wanting — which is the corrective-RAG pattern,
        and which is a decision an operator can see on an edge rather than one
        buried in a model's choice of tool.

        A real model bound to these same tools may well call `web_search` here.
        The graph handles that: `route_after_tools` still sends it to
        retrieval, so a premature web call costs one tool call and skips
        nothing.
        """
        question = self._latest_human(messages)
        already = {message.name for message in messages if isinstance(message, ToolMessage)}
        names = {tool["name"] for tool in self.bound_tools}

        if "calculator" in names and "calculator" not in already:
            expression = _arithmetic_expression(question)
            if expression:
                return "", [
                    {
                        "name": "calculator",
                        "args": {"expression": expression},
                        "id": f"call_calc_{abs(hash(expression)) % 10**8}",
                        "type": "tool_call",
                    }
                ]
        return "no tool needed", []

    @staticmethod
    def _rewrite(prompt: str) -> str:
        """Reformulate a query that retrieved badly.

        A real model paraphrases. This one does the two things that actually
        move retrieval and can be done without understanding: it drops the
        conversational framing that dilutes the query's terms, and it adds the
        corpus's own vocabulary for the concepts the question names. Both are
        lexical operations, and both are what a human does first when a search
        returns nothing.
        """
        # The `<question>` fence, not "the last line before the task marker".
        # The latter returned the literal string "<question>Can an account
        # administrator delete it?</question>", which was then used as the
        # search query -- angle brackets and all -- so every rewrite retrieved
        # the same nothing as the attempt before it, twice, before falling
        # through to the web.
        question = _tagged(prompt, "question") or (
            prompt.rsplit(TASK, 1)[0].strip().splitlines()[-1] if TASK in prompt else prompt
        )
        cleaned = re.sub(
            r"(?i)\b(can you|could you|please|i want to know|tell me|i was wondering|what is the deal with)\b",
            " ",
            question,
        )
        expansions = {
            "cost": "price billing rate per GB",
            "price": "pricing rate per GB billed",
            "bill": "billing pricing invoice charged",
            "slow": "latency timeout scan limit query",
            "limit": "limits maximum quota per minute",
            "down": "availability SLA outage incident",
            "lag": "index lag backlog indexer queue",
            "keys": "API key capability scope",
            "login": "SSO SAML OIDC role mapping",
        }
        extra = [value for key, value in expansions.items() if key in cleaned.lower()]
        return " ".join((" ".join(cleaned.split()), *extra)).strip()

    def _answer(self, messages: list[BaseMessage]) -> str:
        """Answer from the context, or say the context does not cover it.

        Extraction, not generation: the sentences most on-topic for the
        question, in document order, with their citation markers. It cannot
        produce a fact the context does not contain, which is exactly the
        property that makes the groundedness grader meaningful — a grader whose
        generator cannot fail it is measuring nothing, so the eval also runs
        the grader against deliberately corrupted answers.
        """
        context = _context_block("\n".join(str(message.content) for message in messages))
        question = self._latest_human(messages)
        tool_results = [str(message.content) for message in messages if isinstance(message, ToolMessage)]

        if not context.strip() and not tool_results:
            return "The indexed documentation does not cover this question."

        # Scored against the question AND the resolved search query. "What is
        # the time limit for the same thing?" has four content words, two of
        # which are "same" and "thing"; the resolved query carries the subject
        # forward from the previous turn, and without it the ranking is decided
        # by the word "limit" alone.
        prompt = "\n".join(str(message.content) for message in messages)
        terms = question_terms(question) | question_terms(_tagged(prompt, "search_query"))
        scored: list[tuple[float, int, str]] = []
        for position, line in enumerate(context.splitlines()):
            marker, _, body = line.partition("] ")
            if not marker.startswith("["):
                marker, body = "", line
            for sentence in sentences(body):
                score = overlap_score(terms, stem_set(sentence))
                if score > 0:
                    prefix = f"{marker}] " if marker else ""
                    scored.append((score, position, f"{prefix}{sentence}"))
        scored.sort(key=lambda item: (-item[0], item[1]))
        chosen = [text for _, _, text in scored[:3]]

        if tool_results:
            # A tool's result leads. It was called because the retrieved text
            # could not answer the question, so burying it under three
            # documentation sentences would waste the call.
            chosen = [*tool_results, *chosen[:2]]
        if not chosen:
            return "The indexed documentation does not cover this question."
        return " ".join(chosen)

    @staticmethod
    def _latest_human(messages: list[BaseMessage]) -> str:
        """The question, not the prompt that carries it.

        The nodes send one `HumanMessage` containing the fenced context *and*
        the question, so taking the last human message verbatim hands the
        scorer every word of the retrieved documents as if the user had typed
        them. Every sentence then scores as relevant, the ranking collapses to
        document order, and the answer is whatever happened to be retrieved
        first -- which is exactly what it looked like: correct-sounding,
        cited, and about the wrong paragraph. The `<question>` fence is the
        fix, and it is also why the fences exist.
        """
        for message in reversed(messages):
            if isinstance(message, HumanMessage):
                raw = str(message.content)
                tagged = _tagged(raw, "question")
                return tagged or raw.split(TASK, maxsplit=1)[0].strip()
        return str(messages[-1].content) if messages else ""


def _tagged(text: str, name: str) -> str:
    match = re.search(f"<{name}>(.*?)</{name}>", text, re.DOTALL)
    return match.group(1).strip() if match else ""


def _context_block(prompt: str) -> str:
    """The retrieved context, which the nodes fence explicitly.

    Fenced rather than "everything after the word context:" because the
    conversation history contains previous answers, and letting those count as
    context is how an agent cites itself.
    """
    start = prompt.find("<context>")
    end = prompt.find("</context>")
    if start == -1 or end == -1 or end < start:
        return ""
    return prompt[start + len("<context>") : end]


def _arithmetic_expression(question: str) -> str:
    """Pull a two-operand expression out of a question, or return nothing.

    Two-operand on purpose. A fixture that tried to parse arbitrary expressions
    would be a small, buggy parser, and the tool it calls has a real one.
    """
    match = _ARITHMETIC.search(question)
    if not match:
        return ""
    left, operator, right = match.group(1), match.group(2), match.group(3)
    operator = {"x": "*", "×": "*"}.get(operator, operator)
    return f"{left.replace(',', '')} {operator} {right.replace(',', '')}"


_PURE_ARITHMETIC = re.compile(r"^[\s\d+\-*/().,%$x×^]+$")


def is_pure_arithmetic(question: str) -> bool:
    """Is the question *only* a sum, with no documentation in it?

    "what is 4500 * 0.18" needs the calculator and nothing else; retrieving
    five documents to answer it wastes a round trip and gives the groundedness
    grader five irrelevant documents to judge an arithmetic result against.
    `route_after_tools` uses this, and it is deliberately strict -- anything
    that mentions a rate, a limit or a product concept goes through retrieval.
    """
    stripped = re.sub(r"(?i)^\s*(what\s+is|what\'s|calculate|compute|how much is|evaluate)\b", "", question)
    stripped = stripped.strip().rstrip("?")
    return bool(stripped) and bool(_PURE_ARITHMETIC.fullmatch(stripped)) and any(ch.isdigit() for ch in stripped)


def dumps(value: Any) -> str:
    return json.dumps(value, sort_keys=True, default=str)


Task = Literal["answer", "rewrite", "tool_decision"]
