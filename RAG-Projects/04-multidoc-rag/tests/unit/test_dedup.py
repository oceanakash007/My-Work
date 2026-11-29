"""Near-duplicate detection: what it must catch, what it must not, and that the
test itself is not vacuous."""

from __future__ import annotations

import pytest

from docrag.ingest.dedup import Deduplicator, digit_signature, fingerprint, shingles
from docrag.models import ChildChunk
from docrag.settings import DedupSettings

BOILERPLATE = (
    "EXCEPT FOR BREACHES OF SECTION 9 OR A PARTY'S INDEMNIFICATION OBLIGATIONS, IN NO EVENT SHALL "
    "EITHER PARTY BE LIABLE TO THE OTHER FOR ANY INDIRECT, INCIDENTAL, SPECIAL, CONSEQUENTIAL OR "
    "PUNITIVE DAMAGES, INCLUDING LOST PROFITS, LOSS OF DATA OR BUSINESS INTERRUPTION, HOWEVER CAUSED "
    "AND UNDER ANY THEORY OF LIABILITY, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGES. EACH "
    "PARTY'S TOTAL CUMULATIVE LIABILITY UNDER THIS AGREEMENT SHALL NOT EXCEED THE FEES PAID OR "
    "PAYABLE BY CUSTOMER TO {vendor} IN THE TWELVE MONTHS PRECEDING THE EVENT GIVING RISE TO THE CLAIM. "
    "THIS LIMITATION APPLIES TO THE FULLEST EXTENT PERMITTED BY APPLICABLE LAW."
)

TERM = (
    "The initial term of this Agreement is {months} months from the Effective Date (the Initial Term). "
    "This Agreement renews automatically for successive twelve-month periods unless either party gives "
    "notice of non-renewal at least 30 days before the end of the then-current term. Any extension "
    "beyond that requires a written amendment signed by both parties before the end of the Initial Term, "
    "and the parties agree to negotiate any such extension in good faith."
)


def child(doc: str, ordinal: int, text: str) -> ChildChunk:
    return ChildChunk.make(doc, f"p_{doc}", ordinal, text, token_count=len(text.split()))


def test_identical_boilerplate_across_documents_is_flagged() -> None:
    dd = Deduplicator(DedupSettings())
    kids = [child(f"doc{i}", 0, BOILERPLATE.format(vendor="ACME")) for i in range(5)]
    dd.process(kids)
    assert not kids[0].is_duplicate, "the first copy is the canonical"
    assert all(k.duplicate_of == kids[0].child_id for k in kids[1:])
    assert dd.stats.largest_family == 5


def test_boilerplate_with_only_the_name_changed_is_flagged() -> None:
    dd = Deduplicator(DedupSettings())
    kids = [
        child(f"doc{i}", 0, BOILERPLATE.format(vendor=v))
        for i, v in enumerate(["ACME LOGISTICS", "BOREALIS CLOUD", "CINDER SECURITY"])
    ]
    dd.process(kids)
    assert kids[1].is_duplicate and kids[2].is_duplicate
    assert kids[1].duplicate_similarity >= 0.8


def test_the_same_clause_with_a_different_number_is_NOT_flagged() -> None:
    """36 months vs 24 months: Jaccard ~0.9, and still two different contracts."""
    dd = Deduplicator(DedupSettings())
    a, b = child("a", 0, TERM.format(months=36)), child("b", 0, TERM.format(months=24))
    assert fingerprint(a.text, DedupSettings()).jaccard(fingerprint(b.text, DedupSettings())) > 0.8, (
        "the test premise: these ARE above threshold on similarity alone"
    )
    dd.process([a, b])
    assert not b.is_duplicate
    assert dd.stats.vetoed_by_digits == 1


def test_digit_signature_is_order_independent_and_exact() -> None:
    assert digit_signature("30 days and 36 months") == digit_signature("36 months and 30 days")
    assert digit_signature("30 days") != digit_signature("60 days")


def test_unrelated_text_is_not_flagged() -> None:
    dd = Deduplicator(DedupSettings())
    kids = [
        child("a", 0, BOILERPLATE.format(vendor="ACME")),
        child("b", 0, TERM.format(months=36)),
    ]
    dd.process(kids)
    assert not kids[1].is_duplicate


def test_short_chunks_are_not_fingerprinted() -> None:
    dd = Deduplicator(DedupSettings(min_tokens_to_consider=40))
    kids = [child("a", 0, "Signed by both parties."), child("b", 0, "Signed by both parties.")]
    dd.process(kids)
    assert dd.stats.skipped_short == 2 and not kids[1].is_duplicate


def test_the_index_persists_and_deduplicates_a_later_batch_against_it() -> None:
    """The 501st contract's disclaimer must be a duplicate of the first's."""
    first = Deduplicator(DedupSettings())
    a = child("a", 0, BOILERPLATE.format(vendor="ACME"))
    first.process([a])
    exported, digits = first.export(), first.export_digits()

    later = Deduplicator(DedupSettings())
    later.load(exported)
    later.load_digits(digits)
    b = child("b", 0, BOILERPLATE.format(vendor="ZENITH"))
    later.process([b])
    assert b.duplicate_of == a.child_id


def test_forgetting_a_canonical_makes_the_next_copy_canonical() -> None:
    dd = Deduplicator(DedupSettings())
    a = child("a", 0, BOILERPLATE.format(vendor="ACME"))
    dd.process([a])
    dd.forget([a.child_id])
    b = child("b", 0, BOILERPLATE.format(vendor="ACME"))
    dd.process([b])
    assert not b.is_duplicate and dd.canonical_ids() == [b.child_id]


def test_disabled_dedup_flags_nothing() -> None:
    dd = Deduplicator(DedupSettings(enabled=False))
    kids = [child(f"doc{i}", 0, BOILERPLATE.format(vendor="ACME")) for i in range(3)]
    dd.process(kids)
    assert not any(k.is_duplicate for k in kids)


def test_shingles_ignore_punctuation_but_keep_numbers() -> None:
    assert shingles("Pay within 30 days, please.", 3) == shingles("pay within 30 days please", 3)
    assert shingles("pay within 30 days", 3) != shingles("pay within 60 days", 3)


# -- test the test ---------------------------------------------------------- #


class _DoNothingDeduplicator(Deduplicator):
    def process(self, children: list[ChildChunk]) -> list[ChildChunk]:
        return children


def test_the_suite_would_fail_against_a_do_nothing_deduplicator() -> None:
    """If flagging nothing passed these tests, they would be testing nothing."""
    dd = _DoNothingDeduplicator(DedupSettings())
    kids = [child(f"doc{i}", 0, BOILERPLATE.format(vendor="ACME")) for i in range(5)]
    dd.process(kids)
    with pytest.raises(AssertionError):
        assert all(k.duplicate_of == kids[0].child_id for k in kids[1:])
