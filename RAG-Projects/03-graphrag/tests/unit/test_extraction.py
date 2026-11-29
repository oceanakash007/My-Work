"""The pattern extractor and the text layer underneath it.

Most of these cases are regressions. Each one is a defect that produced a
plausible-looking graph containing statements that were simply false, and each
is named after what actually went wrong rather than after the function it
covers.
"""

from __future__ import annotations

import pytest

from kgrag.extract.patterns import PatternExtractor
from kgrag.ingest.chunker import chunk_document
from kgrag.models import Chunk, EntityType
from kgrag.settings import ChunkSettings
from kgrag.textutils import (
    acronym_of,
    normalise_numbers,
    proper_noun_spans,
    split_sentences,
    stem_set,
)


def make_chunk(text: str, doc_id: str = "d1", title: str = "") -> Chunk:
    body = f"{title}\n\n{text}" if title else text
    return Chunk.make(doc_id=doc_id, ordinal=0, text=body, start=0, end=len(body), title=title)


def triples(text: str, title: str = "") -> set[tuple[str, str, str]]:
    chunk = make_chunk(text, title=title)
    results = PatternExtractor().extract_corpus([chunk])
    return {(t.subject, t.predicate, t.object) for t in results[0].triples}


def types(text: str) -> dict[str, EntityType]:
    chunk = make_chunk(text)
    results = PatternExtractor().extract_corpus([chunk])
    return {m.surface: m.type for m in results[0].mentions}


# --------------------------------------------------------------------------- #
# span detection
# --------------------------------------------------------------------------- #


def test_a_span_does_not_cross_a_full_stop() -> None:
    """The defect: "Aurora-6 Helion Dynamics" -- an entity that exists nowhere.

    The scanner walked from one capitalised word to the next without looking at
    the characters between them, so a name at the end of one sentence merged
    with a name at the start of the next.
    """
    spans = [s for s, _ in proper_noun_spans("It replaced the Aurora-6. Helion Dynamics said so.")]
    assert "Aurora-6" in spans
    assert "Helion Dynamics" in spans
    assert not any("Aurora-6 Helion" in s for s in spans)


def test_a_span_does_not_cross_a_dateline_dash() -> None:
    spans = [s for s, _ in proper_noun_spans("RIDGEPORT — Helion Dynamics introduced a cell.")]
    assert "Helion Dynamics" in spans
    assert not any("Helion" in s and "Ridgeport" in s for s in spans)


def test_a_shouted_dateline_is_normalised_to_title_case() -> None:
    """Otherwise RIDGEPORT and Ridgeport are two entities with two piles of evidence."""
    spans = [s for s, _ in proper_noun_spans("RIDGEPORT — Helion Dynamics introduced a cell.")]
    assert "Ridgeport" in spans


def test_short_acronyms_keep_their_case() -> None:
    spans = [s for s, _ in proper_noun_spans("The ACA opened a review of Calder Minerals.")]
    assert "ACA" in spans


def test_a_possessive_ends_a_span() -> None:
    """ "Verano Bio's PHAROS-2" is a possessor and a possessed thing."""
    spans = [s for s, _ in proper_noun_spans("Verano Bio's PHAROS-2 trial met its endpoint.")]
    assert "Verano Bio" in spans
    assert "PHAROS-2" in spans
    assert not any("Bio PHAROS" in s for s in spans)


def test_a_plural_possessive_is_stripped() -> None:
    spans = [s for s, _ in proper_noun_spans("Analysts asked about Northwind Motors' supply.")]
    assert "Northwind Motors" in spans


def test_and_does_not_join_two_names() -> None:
    """ "Northwind Motors and Anvil Silicon" must not become one company."""
    spans = [s for s, _ in proper_noun_spans("Northwind Motors and Anvil Silicon are above it.")]
    assert spans == [("Northwind Motors"), ("Anvil Silicon")] or set(spans) == {
        "Northwind Motors",
        "Anvil Silicon",
    }


def test_of_does_join_a_name() -> None:
    spans = [s for s, _ in proper_noun_spans("He joined the Bank of England last year.")]
    assert "Bank of England" in spans


def test_a_mid_sentence_function_word_is_not_a_name() -> None:
    spans = [
        s
        for s, _ in proper_noun_spans(
            "Because Calder Minerals supplies Helion Dynamics, it matters."
        )
    ]
    assert "Calder Minerals" in spans
    assert not any(s.startswith("Because") for s in spans)


def test_days_and_months_are_not_entities() -> None:
    spans = [s for s, _ in proper_noun_spans("Orders opened on Monday in February for the Drift.")]
    assert "Monday" not in spans
    assert "February" not in spans


# --------------------------------------------------------------------------- #
# sentence splitting
# --------------------------------------------------------------------------- #


def test_a_sentence_ends_after_a_year() -> None:
    """The defect: a "preceded by a digit" guard suppressed every break after a year.

    Two sentences ran together, so the extractor saw two unrelated entities as
    adjacent with a plausible verb between them, and invented an edge.
    """
    sentences = split_sentences("Capacity doubles by the end of 2027. Lindqvist said so.")
    assert len(sentences) == 2


def test_a_decimal_does_not_end_a_sentence() -> None:
    assert len(split_sentences("Revenue was 3.4 billion dollars in 2025.")) == 1


def test_an_abbreviation_does_not_end_a_sentence() -> None:
    assert len(split_sentences("Anvil Silicon Inc. sells accelerators to datacentres.")) == 1


def test_a_lowercase_continuation_does_not_end_a_sentence() -> None:
    assert len(split_sentences("The cell meets GGC-441. it does not need a waiver.")) == 1


# --------------------------------------------------------------------------- #
# numbers
# --------------------------------------------------------------------------- #


def test_thousands_separators_are_removed_before_tokenising() -> None:
    """Otherwise "9,000,000" fragments into ["9","000","000"] and matches "250,000"."""
    assert normalise_numbers("9,000,000") == "9000000"
    assert stem_set("9,000,000") & stem_set("250,000") == set()


def test_a_decimal_point_survives() -> None:
    assert normalise_numbers("4.2 billion") == "4.2 billion"


# --------------------------------------------------------------------------- #
# relation direction
# --------------------------------------------------------------------------- #


def test_the_passive_supplies_form_points_the_right_way() -> None:
    """The defect: an ungrouped alternation in the gap pattern.

    `supplies?|supplied|supplying` bound looser than the anchors, so a bare
    "supplied" anywhere in the gap matched the ACTIVE rule -- and the graph
    recorded that the battery cell supplies the company that makes it.
    """
    found = triples(
        "Northwind Motors uses a pack built from Aurora-7 cells supplied by Helion Dynamics."
    )
    assert ("Helion Dynamics", "SUPPLIES", "Aurora-7") in found
    assert ("Aurora-7", "SUPPLIES", "Helion Dynamics") not in found


def test_the_active_supplies_form_points_the_right_way() -> None:
    assert ("Calder Minerals", "SUPPLIES", "Helion Dynamics") in triples(
        "Lindqvist said Calder Minerals supplies Helion Dynamics under a contract."
    )


def test_operated_by_is_reversed() -> None:
    assert ("Sable Compute", "OPERATES", "Meridian") in triples(
        "Orinoco AI trains on the Meridian cluster operated by Sable Compute."
    )


def test_a_role_binds_the_person_to_the_organisation() -> None:
    assert ("Marisol Vance", "CHIEF_EXECUTIVE_OF", "Helion Dynamics") in triples(
        "Marisol Vance, the chief executive of Helion Dynamics, said the cell is ready."
    )


def test_a_role_with_a_definite_article_still_binds() -> None:
    assert ("Halvard Nystrom", "COMMISSIONER_OF", "Atlantic Commerce Authority") in triples(
        "Halvard Nystrom, the commissioner of the Atlantic Commerce Authority, said so."
    )


def test_a_subject_first_sentence_produces_a_relation() -> None:
    """The defect: for a span at offset 0 the gap was computed from position 0,
    so it included the entity's own name and no rule could match. Subject-first
    sentences are most of a news corpus."""
    assert ("Helion Dynamics", "MANUFACTURES", "Aurora-7") in triples(
        "Helion Dynamics manufactures the Aurora-7 at the Ridgeport Gigafactory."
    )


def test_a_commercial_verb_requires_an_organisation_subject() -> None:
    """The defect: adjacency alone let a TOWN use a battery company.

    "...at the Fellgate campus using Helion Dynamics cells" puts Fellgate
    immediately before "using".
    """
    found = triples(
        "Sable Compute is installing storage at the Fellgate campus using Helion Dynamics cells."
    )
    assert not any(subject == "Fellgate" and predicate == "USES" for subject, predicate, _ in found)


def test_a_head_noun_does_not_block_the_verb() -> None:
    assert ("Sable Compute", "OPERATES", "Meridian") in triples(
        "Halvorsen said the Meridian cluster operated by Sable Compute is full."
    )


def test_the_possessive_genitive_is_read_as_ownership() -> None:
    assert ("Verano Bio", "OWNS", "VB-114") in triples("VB-114 is Verano Bio's lead candidate.")


# --------------------------------------------------------------------------- #
# typing
# --------------------------------------------------------------------------- #


def test_a_role_cue_types_both_sides() -> None:
    found = types("Marisol Vance, the chief executive of Helion Dynamics, said the cell is ready.")
    assert found["Marisol Vance"] is EntityType.PERSON
    assert found["Helion Dynamics"] is EntityType.ORGANISATION


def test_an_appositive_types_a_product() -> None:
    found = types("Pelagic Therapeutics won approval for Tidewell, its first commercial product.")
    assert found["Tidewell"] is EntityType.PRODUCT


def test_a_facility_word_types_a_facility() -> None:
    assert (
        types("Calder Minerals operates the Tarn Valley Refinery today.")["Tarn Valley Refinery"]
        is EntityType.FACILITY
    )


def test_headquartered_in_types_a_location() -> None:
    found = types("Verano Bio is a biotechnology company headquartered in Oldhaven.")
    assert found["Oldhaven"] is EntityType.LOCATION
    assert found["Verano Bio"] is EntityType.ORGANISATION


def test_a_weakly_attested_single_word_is_dropped() -> None:
    """ "European" in "a European vehicle manufacturer" must not become an entity.

    Otherwise it is an isolated node that never participates in a relation and
    that drags down every structural statistic operators read.
    """
    found = types("Adeyemi spent eleven years at a European vehicle manufacturer before 2021.")
    assert "European" not in found


def test_a_code_like_name_survives_a_single_mention() -> None:
    """The attestation filter must not eat "VB-114"; those are never accidental."""
    assert "VB-114" in types("Tanaka said VB-114 met the primary endpoint of the study.")


# --------------------------------------------------------------------------- #
# the corpus as a whole
# --------------------------------------------------------------------------- #


def test_extraction_is_deterministic(corpus_dir) -> None:  # type: ignore[no-untyped-def]
    from kgrag.ingest.loader import load_corpus  # noqa: PLC0415 - test-only path

    documents = load_corpus(corpus_dir)
    chunks = [
        c
        for d in documents
        for c in chunk_document(d.doc_id, d.text, ChunkSettings(), title=d.title)
    ]
    first = PatternExtractor().extract_corpus(chunks)
    second = PatternExtractor().extract_corpus(chunks)
    assert [r.triples for r in first] == [r.triples for r in second]


def test_the_corpus_yields_the_expected_backbone(result) -> None:  # type: ignore[no-untyped-def]
    """The supply chain the corpus was written around must be in the graph.

    Asserting specific edges rather than a count: a count stays green while the
    graph fills up with different, wrong edges.
    """
    names = {e.entity_id: e.name for e in result.entities}
    edges = {
        (names[r.subject_id], r.predicate, names[r.object_id])
        for r in result.relations
        if r.subject_id in names and r.object_id in names
    }
    for edge in (
        ("Calder Minerals", "SUPPLIES", "Helion Dynamics"),
        ("Helion Dynamics", "SUPPLIES", "Northwind Motors"),
        ("Anvil Silicon", "SUPPLIES", "Sable Compute"),
        ("Marisol Vance", "CHIEF_EXECUTIVE_OF", "Helion Dynamics"),
        ("Halvard Nystrom", "COMMISSIONER_OF", "Atlantic Commerce Authority"),
        ("Calder Minerals", "OPERATES", "Tarn Valley Refinery"),
        ("Verano Bio", "RENTS_FROM", "Sable Compute"),
        ("Northwind Motors", "LICENSES_FROM", "Orinoco AI"),
    ):
        assert edge in edges, f"missing backbone relation: {edge}"


@pytest.mark.parametrize(
    "forbidden",
    [
        ("Aurora-7", "SUPPLIES", "Helion Dynamics"),
        ("Fellgate", "USES", "Helion Dynamics"),
        ("Helion Dynamics", "MANUFACTURES", "Ridgeport Gigafactory"),
    ],
)
def test_the_corpus_does_not_yield_known_false_edges(result, forbidden) -> None:  # type: ignore[no-untyped-def]
    """Each of these was produced by a real defect and must stay absent."""
    names = {e.entity_id: e.name for e in result.entities}
    edges = {
        (names[r.subject_id], r.predicate, names[r.object_id])
        for r in result.relations
        if r.subject_id in names and r.object_id in names
    }
    assert forbidden not in edges


def test_chunking_never_splits_a_sentence() -> None:
    """A relation whose subject and object fall either side of a cut is lost.

    Not degraded -- lost. Nothing downstream can recover it, so sentence
    integrity is the chunker's hard constraint, not a preference.
    """
    sentences = [
        "Helion Dynamics manufactures the Aurora-7 cell at the Ridgeport Gigafactory each year.",
        "Calder Minerals supplies the refined cobalt used in that cell under a long contract.",
        "Northwind Motors buys the finished cells under an agreement that runs through 2029.",
        "Sable Compute installs grid storage built from the same cells at its Fellgate campus.",
    ]
    text = " ".join(sentences)
    chunks = chunk_document("d", text, ChunkSettings(target_chars=200, min_chars=50), title="")
    assert len(chunks) > 1, "the fixture must actually be split for this to test anything"
    for chunk in chunks:
        for sentence in split_sentences(chunk.text):
            assert sentence.strip() in sentences, f"chunking cut a sentence: {sentence!r}"


def test_acronyms_skip_infix_words() -> None:
    assert acronym_of("Atlantic Commerce Authority") == "ACA"
    assert acronym_of("Bank of England") == "BE"
