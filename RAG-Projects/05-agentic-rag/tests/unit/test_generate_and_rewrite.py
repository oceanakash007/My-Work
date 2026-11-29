"""Generation and query rewriting.

Generation's contract is that every sentence carries the locator it rests on
and that nothing is answered from parametric memory. Rewriting's contract is
that each attempt differs from the last — a rewrite that does not change what
the retriever sees has spent a retrieval to learn nothing.
"""

from __future__ import annotations

from agentrag.correct.rewrite import QueryRewriter
from agentrag.generate import Generator
from agentrag.models import Chunk, Passage
from agentrag.settings import Settings

RETENTION = Chunk.make(
    "policy-security",
    "Information Security Policy",
    "Retention",
    "Security logs are retained for one year. Access review records are retained for three years.",
    0,
)
ROTATION = Chunk.make(
    "runbook-oncall", "On-call Runbook", "Rotation", "The primary rotation hands over on Wednesdays at 10:00 UTC.", 1
)
REVENUE = Chunk.make(
    "report-q3-fy2025",
    "Quarterly Business Review — Q3 FY2025",
    "Revenue",
    "Total revenue for Q3 FY2025 was 4,830,000 dollars, against 4,410,000 dollars in Q2 FY2025.",
    2,
)


def relevant(chunk: Chunk, score: float = 0.9) -> Passage:
    return Passage(chunk=chunk, score=score, relevant=True, relevance_score=score)


# -- generation ---------------------------------------------------------------- #


def test_every_sentence_carries_its_locator(settings: Settings) -> None:
    text, claims = Generator(settings).generate("How long are security logs retained?", [relevant(RETENTION)], [])
    assert claims and all(c.locators for c in claims)
    assert "[policy-security § Retention]" in text


def test_nothing_relevant_means_saying_so(settings: Settings) -> None:
    """The premise of a system that grades its own retrieval is that a bad
    retrieval produces no answer. Answering anyway would make every reflection
    downstream a lie."""
    text, claims = Generator(settings).generate("What is the capital of Mongolia?", [], [])
    assert not claims
    assert "don't know" in text.lower()


def test_a_passage_ISREL_rejected_is_not_used(settings: Settings) -> None:
    rejected = Passage(chunk=ROTATION, score=0.8, relevant=False, relevance_score=0.0)
    text, claims = Generator(settings).generate("How long are security logs retained?", [rejected], [])
    assert "Wednesday" not in text
    assert not claims


def test_tool_output_leads_the_answer(settings: Settings) -> None:
    """When the question says "…and calculate the growth rate", the computed
    value is what was asked for; the retrieved figures are its support. Before
    the tool bonus, an on-call runbook's "error rate" outranked it."""
    text, claims = Generator(settings).generate(
        "Retrieve the revenue figures and calculate the growth rate",
        [relevant(REVENUE, 0.8), relevant(ROTATION, 0.4)],
        ["calculator: (4830000 - 4410000) / 4410000 * 100 = 9.523809524"],
    )
    assert claims[0].locators == ["tool:1"]
    assert "9.52" in text


def test_a_computed_answer_is_not_mistaken_for_an_abstention(settings: Settings) -> None:
    """A tool result shares almost no vocabulary with the question, so an
    abstention check that reads only the top-ranked item made every computed
    answer an abstention."""
    text, _ = Generator(settings).generate("What is 17 * 23?", [], ["calculator: 17 * 23 = 391"])
    assert "391" in text
    assert "don't know" not in text.lower()


def test_a_fabricated_citation_is_dropped() -> None:
    claims = Generator._parse_claims(
        "Logs are kept for one year [policy-security § Retention]. The fee is waived [contract-acme § 9. Fees].",
        valid={"policy-security § Retention"},
        external=set(),
    )
    assert [c.locators for c in claims] == [["policy-security § Retention"], []]


def test_a_locator_containing_a_full_stop_is_not_cut_in_half() -> None:
    """ "4. Termination" contains a full stop, and the sentence splitter used to
    cut every such citation in two, so none of them matched and all of them
    were dropped as fabricated."""
    claims = Generator._parse_claims(
        "Either party may terminate for material breach [contract-northwind § 4. Termination].",
        valid={"contract-northwind § 4. Termination"},
        external=set(),
    )
    assert claims[0].locators == ["contract-northwind § 4. Termination"]


def test_an_external_source_is_labelled_in_the_answer(settings: Settings) -> None:
    web = Passage(
        chunk=Chunk.make("web", "web", "", "Ulaanbaatar is the capital of Mongolia.", 0),
        source="web",
        url="https://example.test/mongolia",
        relevant=True,
        relevance_score=0.9,
    )
    text, claims = Generator(settings).generate("What is the capital of Mongolia?", [web], [])
    assert any(c.external for c in claims)
    assert "external" in text.lower()
    assert "example.test" in text


# -- rewriting ------------------------------------------------------------------ #


def test_a_pronoun_is_resolved_from_the_best_passage() -> None:
    rewrite = QueryRewriter().rewrite("What is its notice period?", attempt=1, passages=[relevant(RETENTION)])
    assert rewrite.strategy == "resolve_references"
    assert "its" not in rewrite.query.split()


def test_vocabulary_comes_only_from_passages_ISREL_kept() -> None:
    """The retrieval that triggered the rewrite is weak by assumption, so its
    highest-*scoring* passages are exactly the ones not to trust. Drawing from
    them added "exceeds" from a runbook ISREL had already rejected."""
    rejected = Passage(chunk=ROTATION, score=0.99, relevant=False)
    rewrite = QueryRewriter().rewrite("how long are records kept", attempt=1, passages=[rejected])
    assert rewrite.strategy != "add_vocabulary"


def test_narrowing_drops_framing_words() -> None:
    rewrite = QueryRewriter()._narrow_to_entities(
        "Could you please tell me what the retention period for security logs is?"
    )
    assert rewrite.strategy == "narrow_to_entities"
    assert "please" not in rewrite.query.lower()
    assert "retention" in rewrite.query.lower()


def test_successive_attempts_never_repeat_a_query() -> None:
    rewriter = QueryRewriter()
    original = "how long are security logs retained for compliance purposes"
    history: list[str] = []
    for attempt in range(1, 4):
        rewrite = rewriter.rewrite(original, attempt, passages=[relevant(RETENTION)], history=history)
        if rewrite.strategy == "exhausted":
            break
        assert rewrite.query.lower() not in {h.lower() for h in [original, *history]}
        history.append(rewrite.query)
    assert history


def test_running_out_of_rewrites_says_so_rather_than_pretending() -> None:
    """The graph reads this and stops rewriting. Returning the original with a
    strategy name attached would spend a retrieval on a query already run."""
    rewriter = QueryRewriter()
    original = "security log retention"
    first = rewriter.rewrite(original, 1, passages=[])
    second = rewriter.rewrite(original, 2, passages=[], history=[first.query])
    third = rewriter.rewrite(original, 3, passages=[], history=[first.query, second.query])
    assert third.strategy == "exhausted"
