"""The nodes. One job each, and every decision recorded in the state.

Two conventions hold throughout and both exist for debugging:

**Every node appends to `trail`.** The trail is the path actually taken through
the graph — `retrieve → grade_documents → rewrite → retrieve → generate →
grade_answer` — and it is returned with the answer. When an agent does
something surprising, the first question is always "which way did it go", and a
trail answers it without a trace backend, a log search or a reproduction.

**Every node is a plain function of state.** No node reaches for a global, and
the collaborators (retriever, model, tools) are bound once in `graph.py`. That
is what makes `tests/unit/test_nodes.py` able to call `grade_documents` with a
hand-built state and assert on the routing decision, rather than running the
whole graph and inferring what must have happened.
"""

from __future__ import annotations

import re
from typing import Any, cast

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.retrievers import BaseRetriever
from langchain_core.tools import BaseTool

from lcagent.agent.state import AgentState
from lcagent.llm.deterministic import is_pure_arithmetic
from lcagent.llm.structured import AnswerGrade, DocumentGrade, RewrittenQuery
from lcagent.logging_setup import get_logger
from lcagent.settings import Settings
from lcagent.telemetry import GRADES, ROUTE, TOKENS, timed
from lcagent.textutils import question_terms, truncate

log = get_logger(__name__)

TASK_ANSWER = "[[task:answer]]"
TASK_REWRITE = "[[task:rewrite]]"
TASK_TOOLS = "[[task:tool_decision]]"

# The exact opening the deterministic generator emits when its context is
# empty. `finish` matches it as a prefix; see the comment there.
REFUSAL_PREFIX = "The indexed documentation does not cover"


def render_context(documents: list[Document]) -> str:
    """One line per document, each prefixed with its citation marker.

    Markers are handed to the model rather than invented by it — the difference
    between a citation that resolves and one that looks like it should.
    """
    lines = []
    for document in documents:
        marker = str(document.metadata.get("citation", "[source]"))
        body = " ".join(document.page_content.split())
        # The heading trail is prefixed onto the chunk at ingest so that it
        # reaches the *embedding* -- a paragraph beginning "It divides the
        # whole-life cost" is unretrievable without it. The generator does not
        # need it: the citation marker already names the document and section,
        # and leaving it in produces answers that read "[pricing > Retention
        # pricing] Meridian Platform Pricing > Retention pricing Retention
        # beyond..." -- the same words three times before the content starts.
        heading = " ".join(str(document.metadata.get("heading", "")).split())
        if heading and body.startswith(heading):
            body = body[len(heading) :].strip()
        lines.append(f"{marker} {body}")
    return "\n".join(lines)


class Nodes:
    """The node implementations, bound to their collaborators once."""

    def __init__(
        self,
        retriever: BaseRetriever,
        model: BaseChatModel,
        tools: list[BaseTool],
        settings: Settings,
    ) -> None:
        self.retriever = retriever
        self.model = model
        self.tools = {tool.name: tool for tool in tools}
        self.settings = settings
        self.model_with_tools = model.bind_tools(list(tools))
        self.document_grader = model.with_structured_output(DocumentGrade)
        self.answer_grader = model.with_structured_output(AnswerGrade)
        self.rewriter = model.with_structured_output(RewrittenQuery)

    # -- retrieval ----------------------------------------------------------- #

    def retrieve(self, state: AgentState) -> AgentState:
        with timed("retrieve"):
            query = contextualise(
                state.get("search_query") or state["question"],
                state.get("messages", []),
                is_first_attempt=state.get("rewrites", 0) == 0,
            )
            documents = self.retriever.invoke(query)
        log.info("retrieve", query=truncate(query, 90), documents=len(documents))
        # The resolved query is written back to state, not kept local. It is
        # what was actually searched, so it is what `mr ask --json` should
        # show, and it is what generation scores against -- a follow-up whose
        # subject lives in the previous turn has to carry that subject into
        # both stages or only retrieval benefits from resolving it.
        return AgentState(
            documents=documents,
            search_query=query,
            trail=[*state.get("trail", []), "retrieve"],
        )

    def grade_documents(self, state: AgentState) -> AgentState:
        """Grade each document for relevance. The CRAG entry point.

        Graded one at a time rather than as a batch on purpose: a single
        judgement over a list is a judgement about the list, and what the
        routing decision needs is *how many* of them are usable.
        """
        with timed("grade_documents"):
            documents = state.get("documents", [])
            graded: list[dict[str, Any]] = []
            keep: list[Document] = []
            for document in documents:
                prompt = f"<question>{state['question']}</question>\n<document>{document.page_content}</document>"
                # `with_structured_output` is typed as returning a dict-or-model
                # because a provider may be given a dict schema. We always pass a
                # pydantic class, so the cast states what the call site already
                # guarantees rather than loosening the variable's type.
                grade = cast(DocumentGrade, self.document_grader.invoke(prompt))
                graded.append(
                    {
                        "citation": document.metadata.get("citation", ""),
                        "relevant": grade.relevant,
                        "score": grade.score,
                        "reason": grade.reason,
                    }
                )
                GRADES.labels(grader="documents", verdict="relevant" if grade.relevant else "irrelevant").inc()
                if grade.relevant:
                    keep.append(document)
            fraction = len(keep) / len(documents) if documents else 0.0
        log.info("grade_documents", kept=len(keep), of=len(documents), fraction=round(fraction, 2))
        return AgentState(
            documents=keep,
            graded=graded,
            relevant_fraction=fraction,
            trail=[*state.get("trail", []), "grade_documents"],
        )

    def rewrite_query(self, state: AgentState) -> AgentState:
        """Reformulate and go back to retrieval. Bounded by `max_rewrites`."""
        with timed("rewrite_query"):
            prompt = f"<question>{state['question']}</question>\n{TASK_REWRITE}"
            rewritten = cast(RewrittenQuery, self.rewriter.invoke(prompt))
        log.info("rewrite_query", was=truncate(state.get("search_query", ""), 60), now=truncate(rewritten.query, 60))
        return AgentState(
            search_query=rewritten.query,
            rewrites=state.get("rewrites", 0) + 1,
            trail=[*state.get("trail", []), "rewrite_query"],
        )

    # -- tools ---------------------------------------------------------------- #

    def call_tools(self, state: AgentState) -> AgentState:
        """Decide on and execute tool calls, through real tool-calling.

        The model returns `AIMessage.tool_calls`; this node executes them and
        appends `ToolMessage`s. No prompt-parsed faux tool use anywhere — which
        matters because the moment a provider is swapped in, the real path is
        the only one that exists.
        """
        with timed("call_tools"):
            history = _history(state, self.settings)
            decision = self.model_with_tools.invoke(
                [*history, HumanMessage(content=f"{state['question']}\n{TASK_TOOLS}")]
            )
            calls = getattr(decision, "tool_calls", []) or []
            arithmetic_only = is_pure_arithmetic(state["question"])
            if not calls:
                log.info("call_tools", decided="none")
                return AgentState(
                    arithmetic_only=False,
                    trail=[*state.get("trail", []), "call_tools:none"],
                )

            budget = self.settings.agent.max_tool_calls - state.get("tool_calls", 0)
            messages: list[BaseMessage] = [decision]
            used_web = state.get("used_web", False)
            for call in calls[: max(0, budget)]:
                tool = self.tools.get(call["name"])
                if tool is None:  # pragma: no cover - the model can only call what was bound
                    continue
                try:
                    result = tool.invoke(call["args"])
                except Exception as exc:  # a tool raising must not fail the turn
                    log.warning("tool_failed", tool=call["name"], error=str(exc)[:200])
                    result = f"{call['name']} failed: {type(exc).__name__}"
                messages.append(ToolMessage(content=str(result), tool_call_id=call["id"], name=call["name"]))
                used_web = used_web or call["name"] == "web_search"
                log.info("tool_called", tool=call["name"], args=call["args"], result=truncate(str(result), 120))
        return AgentState(
            messages=messages,
            tool_calls=state.get("tool_calls", 0) + len(calls),
            used_web=used_web,
            arithmetic_only=arithmetic_only and {call["name"] for call in calls} == {"calculator"},
            trail=[*state.get("trail", []), f"call_tools:{','.join(call['name'] for call in calls)}"],
        )

    def web_search(self, state: AgentState) -> AgentState:
        """The CRAG fallback: retrieval failed twice, go outside the corpus.

        A separate node from `call_tools` even though it calls the same tool.
        The distinction is *why*: a tool call is the agent deciding it needs
        arithmetic or background; this is the graph admitting the corpus did
        not answer. They deserve different metrics, and an operator asking "how
        often are we falling back to the web" is asking about this one.
        """
        tool = self.tools.get("web_search")
        if tool is None or not self.settings.agent.web_search_fallback:
            return AgentState(trail=[*state.get("trail", []), "web_search:disabled"])
        with timed("web_search"):
            result = str(tool.invoke({"query": state["question"]}))
        found = "returned nothing" not in result and "unavailable" not in result
        log.info("web_search", found=found)
        if not found:
            return AgentState(used_web=True, trail=[*state.get("trail", []), "web_search:empty"])
        # Fenced as an outside source, never mixed into the corpus documents.
        document = Document(
            page_content=result,
            metadata={"citation": "[web]", "doc_id": "web", "source": "web_search", "trusted": False},
        )
        return AgentState(
            documents=[*state.get("documents", []), document],
            used_web=True,
            trail=[*state.get("trail", []), "web_search"],
        )

    # -- generation ------------------------------------------------------------ #

    def generate(self, state: AgentState) -> AgentState:
        with timed("generate"):
            documents = state.get("documents", [])
            context = render_context(documents)
            history = _history(state, self.settings)
            prompt = (
                f"<context>\n{context}\n</context>\n"
                f"<question>{state['question']}</question>\n"
                f"<search_query>{state.get('search_query', '')}</search_query>\n"
                f"{TASK_ANSWER}"
            )
            response = self.model.invoke([*history, HumanMessage(content=prompt)])
            text = str(response.content)
            usage = getattr(response, "usage_metadata", None) or {}
            TOKENS.labels(node="generate", kind="input").inc(usage.get("input_tokens", 0))
            TOKENS.labels(node="generate", kind="output").inc(usage.get("output_tokens", 0))
        citations = [str(document.metadata.get("citation", "")) for document in documents]
        citations.extend(f"[{name}]" for name in _tool_names(state))
        log.info("generate", chars=len(text), documents=len(documents))
        return AgentState(
            answer=text,
            citations=[citation for citation in citations if citation],
            generations=state.get("generations", 0) + 1,
            trail=[*state.get("trail", []), "generate"],
        )

    def grade_answer(self, state: AgentState) -> AgentState:
        """Groundedness check. The Self-RAG half of the pattern."""
        with timed("grade_answer"):
            # Tool output is evidence. A calculator result is the *only*
            # support "4500 * 0.18 = 810" can ever have, and grading it against
            # the documents alone scored it zero and refused a correct answer.
            context = "\n".join([render_context(state.get("documents", [])), *_tool_evidence(state)]).strip()
            prompt = (
                f"<question>{state['question']}</question>\n"
                f"<answer>{state.get('answer', '')}</answer>\n"
                f"<context>{context}</context>"
            )
            grade = cast(AnswerGrade, self.answer_grader.invoke(prompt))
        GRADES.labels(grader="answer", verdict="grounded" if grade.grounded else "ungrounded").inc()
        log.info(
            "grade_answer",
            grounded=grade.grounded,
            groundedness=grade.groundedness,
            unsupported=len(grade.unsupported),
        )
        return AgentState(
            groundedness=grade.groundedness,
            addresses_question=grade.addresses_question,
            unsupported=grade.unsupported,
            trail=[*state.get("trail", []), "grade_answer"],
        )

    def finish(self, state: AgentState) -> AgentState:  # noqa: PLR0912
        """Commit the turn to the conversation, or refuse.

        The refusal text is produced *here* rather than by the model, because
        by this point the graph knows something the model does not: that it
        already tried rewriting, already tried the web, and already regenerated.
        A refusal that says which of those happened is a refusal a user can act
        on.
        """
        answer = state.get("answer", "")
        grounded = state.get("groundedness", 0.0) >= self.settings.agent.min_groundedness
        exhausted = state.get("generations", 0) >= self.settings.agent.max_generations
        # A generator that says "the documentation does not cover this" has
        # refused, whatever the groundedness grader thinks of it -- and the
        # grader thinks well of it, because a refusal makes no claim the
        # context could contradict. Without this check the turn was reported as
        # `web_assisted` with `groundedness 1.0`: fields all technically true,
        # describing a turn that answered nothing.
        #
        # Matched as a prefix, not a substring. Searching the whole answer for
        # "does not cover" turned a correct answer into a refusal the first
        # time it was tried, because the architecture document contains the
        # sentence "It does not cover the UI, alert delivery, or the federated
        # query endpoint" -- a phrase about the SLA, quoted verbatim, read as
        # the agent declining to answer. A sentinel has to be something only
        # the generator can say.
        refused_by_generator = answer.strip().startswith(REFUSAL_PREFIX)

        if not answer or refused_by_generator or (not grounded and exhausted):
            attempts = []
            if state.get("rewrites", 0):
                attempts.append(f"reformulated the query {state['rewrites']} time(s)")
            if state.get("used_web"):
                attempts.append("searched outside the documentation")
            if state.get("generations", 0) > 1:
                attempts.append("regenerated the answer")
            suffix = f" I {', and '.join(attempts)}." if attempts else ""
            answer = (
                "I could not find support for an answer to that in the indexed documentation."
                f"{suffix} Rather than answer from something I cannot cite, I would rather say so."
            )
            outcome = "refused"
        elif state.get("used_web"):
            outcome = "web_assisted"
        elif state.get("generations", 0) > 1 or state.get("rewrites", 0) > 0:
            outcome = "corrected"
        else:
            outcome = "answered"

        ROUTE.labels(decision=f"finish:{outcome}").inc()
        return AgentState(
            answer=answer,
            outcome=outcome,
            messages=[AIMessage(content=answer)],
            trail=[*state.get("trail", []), f"finish:{outcome}"],
        )


# -- the conditional edges ------------------------------------------------------- #
#
# Kept as free functions, separate from the nodes, because these ARE the control
# flow. Reading them in one block is reading what the agent can and cannot do,
# and every one of them is bounded.


def route_after_grading(state: AgentState, settings: Settings) -> str:
    """generate | rewrite_query | web_search — the CRAG decision.

    The criterion is **at least one document graded relevant**, not a fraction
    of them. A fraction was tried first and is wrong in a way worth recording:
    with `top_k=5` and one perfect document, the fraction is 0.2, below any
    sensible floor, so the graph rewrote a query that had just worked
    perfectly, twice, and then went to the web. Precise retrieval was punished
    for being precise.

    `relevant_fraction` is still computed and returned, because it is a good
    *metric* -- a corpus-wide drop in it is a real signal -- it is just a bad
    gate.
    """
    if state.get("documents"):
        decision = "generate"
    elif state.get("rewrites", 0) < settings.agent.max_rewrites:
        decision = "rewrite_query"
    elif settings.agent.web_search_fallback and not state.get("used_web", False):
        decision = "web_search"
    else:
        decision = "generate"
    ROUTE.labels(decision=f"after_grading:{decision}").inc()
    return decision


def route_after_answer_grading(state: AgentState, settings: Settings) -> str:
    """generate | web_search | finish — the Self-RAG decision.

    Two different failures, two different corrections, and conflating them is
    the mistake:

    * **Ungrounded** — the answer says things the context does not support.
      Regenerating from the same context can fix that, so it does, once.
    * **Off-topic** — the answer is perfectly grounded in documents that are
      not about the question. Regenerating cannot fix that; the context is the
      problem. If the corpus has not been left yet, this is the moment to go
      outside it. This is the second entry into `web_search`, and it is the one
      that catches the question the corpus *nearly* matches -- the case where
      retrieval returns something, grading accepts it, and the answer is a
      confident paragraph about the wrong thing.
    """
    grounded = state.get("groundedness", 0.0) >= settings.agent.min_groundedness
    on_topic = state.get("addresses_question", True)

    if not on_topic and settings.agent.web_search_fallback and not state.get("used_web", False):
        decision = "web_search"
    elif not grounded and state.get("generations", 0) < settings.agent.max_generations:
        decision = "generate"
    else:
        decision = "finish"
    ROUTE.labels(decision=f"after_answer:{decision}").inc()
    return decision


def route_after_tools(state: AgentState) -> str:
    """retrieve | generate — does this question need the documentation at all?

    Almost always yes, and the default is yes. The one exception is a question
    that is purely a sum: "what is 4500 * 0.18" is answered by the calculator,
    and retrieving five documents to sit beside the result only gives the
    groundedness grader five irrelevant paragraphs to judge an arithmetic
    answer against.

    Note what this edge does *not* do: it never skips retrieval because a tool
    already produced something. A model that decided to search the web before
    reading the corpus still goes through retrieval here, which is what keeps
    one over-eager tool call from bypassing the authoritative source.
    """
    decision = "generate" if state.get("arithmetic_only") else "retrieve"
    ROUTE.labels(decision=f"after_tools:{decision}").inc()
    return decision


_DEICTIC = re.compile(
    r"(?i)\b(it|its|that|this|these|those|the same( thing)?|there|then|they|them)\b|^\s*(and|what about|how about)\b"
)


def contextualise(query: str, messages: list[Any], is_first_attempt: bool) -> str:
    """Resolve a follow-up against the conversation, for retrieval only.

    "Can an account administrator delete it?" retrieves nothing useful, because
    the subject of the question is in the previous turn. LangChain's
    `create_history_aware_retriever` solves this with an LLM call that rewrites
    the question; this does the cheap lexical half of the same job -- when the
    question contains a pronoun or opens like a continuation, the previous
    question's content words are appended to the *search query*.

    Two deliberate limits. It touches the search query only, never the question
    the user asked or the question the graph answers -- a contextualiser that
    edited the question would change what the user gets told they asked. And it
    runs only on the first attempt: once `rewrite_query` has produced a
    reformulation, that reformulation is the considered one, and stacking
    history terms on top of it drifts the search away from both.
    """
    if not is_first_attempt or not messages or not _DEICTIC.search(query):
        return query
    previous = [
        str(message.content)
        for message in messages
        if isinstance(message, HumanMessage) and str(message.content).strip() != query.strip()
    ]
    if not previous:
        return query
    carried = " ".join(sorted(question_terms(previous[-1])))
    expanded = f"{query} {carried}".strip()
    log.info("contextualised", query=truncate(query, 60), carried=truncate(carried, 60))
    return expanded


def _tool_evidence(state: AgentState) -> list[str]:
    """Tool results, rendered as citable context lines."""
    return [
        f"[{message.name}] {message.content}"
        for message in state.get("messages", [])
        if isinstance(message, ToolMessage)
    ]


def _tool_names(state: AgentState) -> list[str]:
    seen = []
    for message in state.get("messages", []):
        if isinstance(message, ToolMessage) and message.name and message.name not in seen:
            seen.append(str(message.name))
    return seen


def _history(state: AgentState, settings: Settings) -> list[Any]:
    """The last few turns, for follow-up questions.

    Trimmed to `memory.max_turns_in_context`. Unbounded history is how a
    long-running thread's prompt grows until it costs more than the answer and
    eventually exceeds the context window — and it degrades retrieval long
    before that, because the question gets diluted by everything before it.
    """
    messages = state.get("messages", [])
    return list(messages[-(settings.memory.max_turns_in_context * 2) :])
