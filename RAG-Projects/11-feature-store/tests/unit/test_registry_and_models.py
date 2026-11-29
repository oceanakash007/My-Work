"""Definitions, versions and types.

The registry's job is to refuse the definitions that produce a silently wrong
*answer* rather than a loud error, so most of these tests are about what it
rejects.
"""

from __future__ import annotations

from datetime import timedelta
from typing import Any

import pytest

from fstore.models import Feature, FeatureRef, FeatureView, ValueType
from fstore.registry import Registry, RegistryError, parse_duration
from fstore.service import REGISTRY_FILE

# -- durations ---------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("7d", timedelta(days=7)),
        ("36h", timedelta(hours=36)),
        ("90m", timedelta(minutes=90)),
        ("30s", timedelta(seconds=30)),
        ("1d12h", timedelta(days=1, hours=12)),
    ],
)
def test_durations_parse(text: str, expected: timedelta) -> None:
    assert parse_duration(text) == expected


@pytest.mark.parametrize("text", ["7 days", "one week", "7", "d7", "7dd", "-7d"])
def test_an_unreadable_duration_is_refused(text: str) -> None:
    """Refused rather than guessed.

    A TTL misread by a factor of sixty is a feature that looks fresh for two
    months, and nothing downstream would notice.
    """
    with pytest.raises(ValueError, match="cannot read"):
        parse_duration(text)


def test_a_bare_number_of_seconds_is_allowed() -> None:
    assert parse_duration(3600) == timedelta(hours=1)


# -- types -------------------------------------------------------------------------- #


def test_coercion_is_one_function_for_both_paths() -> None:
    """Because equality across the two paths is how skew is detected."""
    assert ValueType.INT.coerce("7") == 7
    assert ValueType.FLOAT.coerce("0.1") == 0.1
    assert ValueType.BOOL.coerce("true") is True
    assert ValueType.BOOL.coerce("no") is False
    assert ValueType.STRING.coerce(7) == "7"
    assert ValueType.INT.coerce(None) is None


def test_a_bool_is_not_quietly_an_int() -> None:
    """`int(True) == 1` is exactly the kind of coercion that hides a wrong schema."""
    with pytest.raises(TypeError, match="not an int"):
        ValueType.INT.coerce(True)


def test_an_unreadable_bool_is_refused() -> None:
    with pytest.raises(ValueError, match="not a boolean"):
        ValueType.BOOL.coerce("maybe")


def test_floats_are_rounded_identically_on_both_paths() -> None:
    """Nine decimal places, in one place.

    Two coercion sites is two rounding conventions, and a float that is 0.1 offline
    and 0.09999999 online is a skew alert nobody can explain.
    """
    assert ValueType.FLOAT.coerce(1 / 3) == ValueType.FLOAT.coerce(0.3333333334)


# -- references --------------------------------------------------------------------- #


def test_a_reference_must_be_view_colon_feature() -> None:
    assert FeatureRef.parse("a_view:a_feature").view == "a_view"
    for bad in ("no_colon", "too:many:colons", "Upper:case", ":empty"):
        with pytest.raises(ValueError, match=r"reference|snake_case"):
            FeatureRef.parse(bad)


# -- definitions -------------------------------------------------------------------- #


def definition(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "name": "a_view",
        "entity": "customer",
        "source": "a.parquet",
        "features": [{"name": "a_feature", "dtype": "int"}],
    }
    base.update(overrides)
    return {"entities": [{"name": "customer", "join_key": "customer_id"}], "feature_views": [base]}


def test_a_view_keyed_by_an_unknown_entity_is_refused() -> None:
    with pytest.raises(RegistryError, match="unknown entity"):
        Registry.from_dict(definition(entity="ghost"))


def test_one_feature_name_in_two_views_for_one_entity_is_refused() -> None:
    """Nothing collides mechanically, which is exactly why this matters.

    Two `risk_score` columns for one entity, computed differently, will be used
    interchangeably by whoever inherits the project — and they are not
    interchangeable.
    """
    payload = definition()
    payload["feature_views"].append(
        {
            "name": "another_view",
            "entity": "customer",
            "source": "b.parquet",
            "features": [{"name": "a_feature", "dtype": "int"}],
        }
    )
    with pytest.raises(RegistryError, match="defined in"):
        Registry.from_dict(payload)


def test_a_timestamp_column_cannot_also_be_a_feature() -> None:
    with pytest.raises(ValueError, match="timestamp column as a feature"):
        FeatureView(
            name="a_view",
            entity="customer",
            source="a.parquet",
            features=(Feature(name="event_time", dtype=ValueType.INT),),
        )


def test_a_view_with_no_features_is_refused() -> None:
    with pytest.raises(ValueError, match="declares no features"):
        FeatureView(name="a_view", entity="customer", source="a.parquet", features=())


def test_a_non_positive_ttl_is_refused() -> None:
    with pytest.raises(ValueError, match="non-positive ttl"):
        FeatureView(
            name="a_view",
            entity="customer",
            source="a.parquet",
            features=(Feature(name="a_feature", dtype=ValueType.INT),),
            ttl=timedelta(0),
        )


def test_an_unknown_feature_in_a_reference_is_refused() -> None:
    """A store that answers with a null has invented a feature."""
    registry = Registry.from_dict(definition())
    with pytest.raises(RegistryError, match="has no feature"):
        registry.resolve(["a_view:not_a_feature"])


# -- versioning --------------------------------------------------------------------- #


def test_the_version_changes_with_meaning_and_not_with_prose() -> None:
    registry = Registry.from_dict(definition())
    before = registry.view("a_view").definition_hash()

    prose = Registry.from_dict(definition(description="a much better explanation", owner="someone"))
    assert prose.view("a_view").definition_hash() == before, (
        "a docstring fix must not invalidate every training set built from this view"
    )

    ttl = Registry.from_dict(definition(ttl="7d"))
    assert ttl.view("a_view").definition_hash() != before, "a TTL change changes which rows come back"

    dtype = Registry.from_dict(definition(features=[{"name": "a_feature", "dtype": "float"}]))
    assert dtype.view("a_view").definition_hash() != before

    source = Registry.from_dict(definition(source="elsewhere.parquet"))
    assert source.view("a_view").definition_hash() != before


def test_a_freshness_sla_does_not_change_the_version() -> None:
    """It changes what serving *reports*, not which value the join returns.

    A version that churns on an SLA tweak is a version people stop reading.
    """
    registry = Registry.from_dict(definition())
    before = registry.view("a_view").definition_hash()
    after = Registry.from_dict(definition(freshness_sla="2h")).view("a_view").definition_hash()
    assert after == before


# -- the committed registry --------------------------------------------------------- #


def test_the_shipped_registry_is_valid() -> None:
    registry = Registry.load(REGISTRY_FILE)
    assert set(registry.entities) == {"customer", "merchant"}
    assert set(registry.views) == {"customer_profile", "customer_txn_7d", "merchant_risk"}


def test_every_shipped_feature_declares_whether_it_is_pii_derived() -> None:
    """Declared, never inferred.

    Inferring it wrongly in the permissive direction is a breach; inferring it
    wrongly in the strict direction is a column nobody can use.
    """
    registry = Registry.load(REGISTRY_FILE)
    assert registry.pii_references() == {"customer_profile:home_region"}


def test_star_expansion_covers_a_whole_view() -> None:
    registry = Registry.load(REGISTRY_FILE)
    assert registry.expand(["customer_txn_7d:*"]) == [
        "customer_txn_7d:txn_count_7d",
        "customer_txn_7d:txn_amount_7d",
    ]


def test_lineage_names_a_source_and_an_owner_for_every_feature() -> None:
    """The question asked when a source is about to be deleted."""
    for item in Registry.load(REGISTRY_FILE).lineage():
        assert item.source
        assert item.owner, f"{item.reference} has no owner"
