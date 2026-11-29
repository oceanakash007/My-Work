"""Entity resolution: the cascade, the guards, and the measured score.

The measured precision/recall on the labelled set is asserted here as a gate,
not merely printed, so a threshold change that quietly trades precision for
recall fails the build rather than being noticed later in the graph.
"""

from __future__ import annotations

import pytest

from kgrag.embeddings import HashingEmbedder
from kgrag.models import EntityType, Mention, digit_signature, normalise_name, strip_person_title
from kgrag.resolve import EntityResolver, evaluate_resolver, load_labels
from kgrag.settings import REPO_ROOT, ResolutionSettings

LABELS = REPO_ROOT / "data" / "labels" / "merge_decisions.yaml"

ORG = EntityType.ORGANISATION
PERSON = EntityType.PERSON
PRODUCT = EntityType.PRODUCT
FACILITY = EntityType.FACILITY
LOCATION = EntityType.LOCATION


@pytest.fixture
def resolver() -> EntityResolver:
    return EntityResolver(ResolutionSettings(use_llm_judge=False), embedder=HashingEmbedder(384))


def decide(resolver: EntityResolver, left: str, right: str, left_type=ORG, right_type=None, **kw):  # type: ignore[no-untyped-def]
    types = {left: left_type, right: right_type or left_type}
    return resolver.decide(left, right, types, {}, **kw)


MERGE_RULES = {"exact", "surname", "acronym", "fuzzy_high", "embedding", "judge"}


# --------------------------------------------------------------------------- #
# normalisation
# --------------------------------------------------------------------------- #


def test_diacritics_are_folded() -> None:
    """One source writes Nyström, another Nystrom. They are one commissioner."""
    assert normalise_name("Nyström") == normalise_name("Nystrom")


def test_case_and_punctuation_are_folded() -> None:
    assert normalise_name("The Atlantic Commerce Authority.") == "the atlantic commerce authority"


def test_a_title_is_not_part_of_a_name() -> None:
    assert strip_person_title("Commissioner Nystrom") == "Nystrom"
    assert strip_person_title("Dr Aiko Tanaka") == "Aiko Tanaka"


def test_a_name_with_no_title_is_unchanged() -> None:
    assert strip_person_title("Marisol Vance") == "Marisol Vance"


def test_digit_signature_separates_identifiers() -> None:
    assert digit_signature("aurora 7") != digit_signature("aurora 6")
    assert digit_signature("aurora 7") == digit_signature("aurora-7")
    assert digit_signature("kestrel") != digit_signature("kestrel 2")


# --------------------------------------------------------------------------- #
# the cascade
# --------------------------------------------------------------------------- #


def test_identical_names_merge_exactly(resolver: EntityResolver) -> None:
    assert decide(resolver, "Helion Dynamics", "helion dynamics").rule == "exact"


def test_an_acronym_merges_with_its_expansion(resolver: EntityResolver) -> None:
    assert decide(resolver, "ACA", "Atlantic Commerce Authority").rule == "acronym"


def test_a_surname_merges_with_the_full_name(resolver: EntityResolver) -> None:
    assert decide(resolver, "Vance", "Marisol Vance", PERSON).rule == "surname"


def test_a_short_form_merges_for_organisations_too(resolver: EntityResolver) -> None:
    """ "the Act" is the same linguistic move as "Vance"."""
    assert (
        decide(resolver, "Act", "Critical Materials Act", EntityType.REGULATION).rule == "surname"
    )


def test_a_short_form_does_not_apply_to_products(resolver: EntityResolver) -> None:
    """ "Aurora" for "Aurora-7" collapses a product family into one generation."""
    assert decide(resolver, "Aurora", "Aurora-7", PRODUCT).rule not in MERGE_RULES


def test_a_type_mismatch_blocks_a_merge(resolver: EntityResolver) -> None:
    """Fellgate the town and the Fellgate campus in it are different things."""
    assert (
        decide(resolver, "Fellgate", "Fellgate campus", LOCATION, FACILITY).rule not in MERGE_RULES
    )


# --------------------------------------------------------------------------- #
# the guards
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ("Aurora-7", "Aurora-6"),
        ("VB-114", "VB-141"),
        ("GGC-441", "GGC-442"),
        ("Kestrel", "Kestrel-2"),
    ],
)
def test_a_differing_identifier_blocks_a_merge(
    resolver: EntityResolver, left: str, right: str
) -> None:
    """Every string metric scores these far too high; only the digits separate them."""
    record = decide(resolver, left, right, PRODUCT)
    assert record.rule == "version_mismatch"


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ("Helion Dynamics", "Helion Therapeutics"),
        ("Sable Compute", "Sable Capital"),
        ("Calder Minerals", "Calder Mining"),
        ("Atlantic Commerce Authority", "Atlantic Commerce Commission"),
    ],
)
def test_companies_sharing_a_first_word_do_not_merge(
    resolver: EntityResolver, left: str, right: str
) -> None:
    assert decide(resolver, left, right).rule not in MERGE_RULES


def test_an_ambiguous_surname_is_not_resolved(resolver: EntityResolver) -> None:
    """Once two Tanakas exist, a bare "Tanaka" is a coin flip.

    Abstaining is the correct outcome: a wrong merge of two people is silent
    and unrecoverable, while two unmerged nodes are visible in the graph and
    an operator can fix them.
    """
    contested = frozenset({"tanaka"})
    record = decide(resolver, "Tanaka", "Akio Tanaka", PERSON, ambiguous_surnames=contested)
    assert record.rule not in MERGE_RULES
    assert record.rule == "surname_ambiguous"


def test_an_unambiguous_surname_still_resolves(resolver: EntityResolver) -> None:
    """The guard must not disable the rule wholesale."""
    assert (
        decide(resolver, "Tanaka", "Aiko Tanaka", PERSON, ambiguous_surnames=frozenset()).rule
        == "surname"
    )


def test_the_ambiguity_set_is_derived_correctly() -> None:
    names = ["Aiko Tanaka", "Akio Tanaka", "Marisol Vance"]
    types = dict.fromkeys(names, PERSON)
    contested = EntityResolver.ambiguous_surnames(names, types)
    assert "tanaka" in contested
    assert "vance" not in contested


def test_the_transitivity_guard_blocks_a_chain(resolver: EntityResolver) -> None:
    """A~B and B~C must not silently produce A~C when A and C are unrelated."""
    mentions = [
        Mention.make("Northwind Motors", ORG, "c1", "d1"),
        Mention.make("Northwind Motor", ORG, "c2", "d1"),
        Mention.make("Northwind Energy", ORG, "c3", "d1"),
    ]
    report = resolver.resolve(mentions)
    names = {e.name for e in report.entities}
    assert "Northwind Energy" in names, "an unrelated company was chained into the cluster"


# --------------------------------------------------------------------------- #
# clustering
# --------------------------------------------------------------------------- #


def test_provenance_survives_a_merge(resolver: EntityResolver) -> None:
    """Undoing a bad merge is only possible if the merged mentions were kept."""
    mentions = [
        Mention.make("Marisol Vance", PERSON, "c1", "d1"),
        Mention.make("Vance", PERSON, "c2", "d2"),
    ]
    report = resolver.resolve(mentions)
    assert len(report.entities) == 1
    entity = report.entities[0]
    assert entity.name == "Marisol Vance"
    assert "Vance" in entity.aliases
    assert sorted(entity.doc_ids) == ["d1", "d2"]
    assert entity.support == 2


def test_the_canonical_name_is_the_full_form_not_the_frequent_one(
    resolver: EntityResolver,
) -> None:
    """The short form is usually the more frequent; a graph labelled with
    abbreviations is much harder to read and to link against."""
    mentions = [
        *[Mention.make("ACA", ORG, f"c{i}", "d1") for i in range(6)],
        Mention.make("Atlantic Commerce Authority", ORG, "c9", "d1"),
        Mention.make("Atlantic Commerce Authority", ORG, "c10", "d2"),
    ]
    report = resolver.resolve(mentions)
    assert report.entities[0].name == "Atlantic Commerce Authority"


def test_resolution_is_deterministic(resolver: EntityResolver) -> None:
    mentions = [
        Mention.make(name, ORG, f"c{i}", "d1")
        for i, name in enumerate(["Helion Dynamics", "helion dynamics", "Calder Minerals"])
    ]
    first = resolver.resolve(mentions)
    second = resolver.resolve(mentions)
    assert [e.entity_id for e in first.entities] == [e.entity_id for e in second.entities]


# --------------------------------------------------------------------------- #
# the measured gate
# --------------------------------------------------------------------------- #


def test_resolution_meets_its_measured_thresholds(resolver: EntityResolver) -> None:
    """The Definition-of-Done number, asserted rather than printed."""
    evaluation = evaluate_resolver(resolver, load_labels(LABELS))
    assert evaluation.overall.precision == 1.0, (
        f"a false merge appeared: {[m[0].decision for m in evaluation.mistakes]}"
    )
    assert evaluation.overall.recall >= 0.90
    assert evaluation.overall.f1 >= 0.92
    # The hard slice is where the signal is. A resolver excellent overall and
    # mediocre on hard pairs is one that will merge two companies sharing a
    # first word the first time both appear.
    assert evaluation.by_difficulty["hard"].precision == 1.0
    assert evaluation.by_difficulty["hard"].recall >= 0.85


def test_the_label_set_contains_enough_hard_pairs() -> None:
    """Test the test: an easy label set makes any resolver look good."""
    pairs = load_labels(LABELS)
    hard = [p for p in pairs if p.decision.difficulty == "hard"]
    assert len(pairs) >= 50
    assert len(hard) / len(pairs) > 0.5
    assert sum(1 for p in hard if p.decision.should_merge) >= 10
    assert sum(1 for p in hard if not p.decision.should_merge) >= 15


# --------------------------------------------------------------------------- #
# packaging
# --------------------------------------------------------------------------- #


def test_the_repo_root_is_found_by_marker_not_by_parent_count() -> None:
    """The defect: `Path(__file__).parents[2]`.

    Correct for an editable install and wrong for every other kind. After a
    plain `pip install .` the module lives in `site-packages/kgrag/`, so two
    levels up is `lib/python3.11` and every relative path resolves inside the
    virtualenv -- including the corpus directory, so `kg build` fails at first
    run. The Dockerfile does a non-editable install, so the image was broken
    too, and a workflow that only ever uses `pip install -e` hides it
    completely.
    """
    from kgrag.settings import CONFIG_DIR, REPO_ROOT  # noqa: PLC0415 - test-only path

    assert (CONFIG_DIR / "base.yaml").is_file(), (
        f"config directory not found at {CONFIG_DIR}; the repo-root search is wrong"
    )
    assert (REPO_ROOT / "data" / "corpus").is_dir()
    assert "site-packages" not in str(REPO_ROOT)


def test_the_repo_root_can_be_overridden(tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """Deployments that keep configs and data outside the package need this."""
    import importlib  # noqa: PLC0415 - test-only path

    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "base.yaml").write_text("corpus_dir: data/corpus\n")
    monkeypatch.setenv("RAG_REPO_ROOT", str(tmp_path))

    import kgrag.settings as settings_module  # noqa: PLC0415 - test-only path

    importlib.reload(settings_module)
    try:
        assert tmp_path.resolve() == settings_module.REPO_ROOT
    finally:
        monkeypatch.delenv("RAG_REPO_ROOT")
        importlib.reload(settings_module)
