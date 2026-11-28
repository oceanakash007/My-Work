"""Tenant and role isolation, end to end through the real service.

These are the tests the platform exists to pass. The conformance suite proves
the *store* isolates; these prove the *platform* does — including the paths that
bypass the store entirely, which is where isolation bugs actually live: the
cache, the document listing, the audit log, and the answer text itself.
"""

from __future__ import annotations

import pytest

from ragplatform.models import AccessScope, Role
from ragplatform.service import PlatformService
from tests.conftest import scope

pytestmark = pytest.mark.integration


# --------------------------------------------------------------------------- #
# Tenant isolation
# --------------------------------------------------------------------------- #


def test_same_question_gets_different_tenant_answers(loaded: PlatformService) -> None:
    """The headline test. Identical question, identical document name, two
    tenants, two different correct answers."""
    question = "How many days of annual leave do employees get?"
    acme = loaded.query(scope("acme", Role.READER), question)
    globex = loaded.query(scope("globex", Role.READER), question)

    assert "25 days" in acme.text
    assert "30 days" in globex.text
    assert "30 days" not in acme.text, "GLOBEX DATA LEAKED INTO AN ACME ANSWER"
    assert "25 days" not in globex.text, "ACME DATA LEAKED INTO A GLOBEX ANSWER"


def test_no_citation_ever_crosses_a_tenant(loaded: PlatformService) -> None:
    questions = [
        "How many days of annual leave?",
        "What are the expense limits?",
        "What is the median engineering band?",
        "What is the liability cap?",
        "Rotterdam office opening hours",
        "Portland office opening hours",
    ]
    for tenant in ("acme", "globex"):
        for roles in ([Role.READER], [Role.HR], [Role.LEGAL], [Role.TENANT_ADMIN]):
            for question in questions:
                answer = loaded.query(scope(tenant, *roles), question, bypass_cache=True)
                for citation in answer.citations:
                    chunk = loaded.store.get(citation.chunk_id)  # type: ignore[attr-defined]
                    assert chunk is not None
                    assert chunk.tenant_id == tenant, (
                        f"TENANT LEAK: {tenant}/{[r.value for r in roles]} cited "
                        f"{citation.chunk_id} from {chunk.tenant_id}"
                    )


def test_globex_terms_never_appear_in_acme_answers(loaded: PlatformService) -> None:
    """Content-level check, independent of chunk ids.

    A leak that citations miss -- text copied into the answer without a citation
    -- would still be a breach, so the answer *text* is checked too.
    """
    forbidden = ["Rotterdam", "Globex", "G7", "100 EUR", "30 days of annual leave"]
    for roles in ([Role.READER], [Role.HR], [Role.LEGAL], [Role.TENANT_ADMIN]):
        for question in ["annual leave", "compensation bands", "office hours", "expenses"]:
            answer = loaded.query(scope("acme", *roles), question, bypass_cache=True)
            for term in forbidden:
                assert term not in answer.text, f"LEAK: {term!r} in an acme answer"


def test_platform_admin_cannot_cross_tenants(loaded: PlatformService) -> None:
    """A support engineer is an operational role, not a data-access role."""
    answer = loaded.query(scope("acme", Role.PLATFORM_ADMIN), "annual leave")
    for citation in answer.citations:
        chunk = loaded.store.get(citation.chunk_id)  # type: ignore[attr-defined]
        assert chunk is not None and chunk.tenant_id == "acme"
    assert "Rotterdam" not in answer.text


def test_document_listing_is_tenant_and_acl_scoped(loaded: PlatformService) -> None:
    """A listing that shows titles the caller cannot open leaks the existence
    and naming of restricted material, which is often sensitive by itself."""
    reader_docs = {d.doc_id for d in loaded.documents(scope("acme", Role.READER))}
    hr_docs = {d.doc_id for d in loaded.documents(scope("acme", Role.HR))}
    globex_docs = {d.doc_id for d in loaded.documents(scope("globex", Role.TENANT_ADMIN))}

    assert "hr-handbook.md" in reader_docs
    assert "compensation.md" not in reader_docs
    assert "vendor-msa.md" not in reader_docs
    assert "compensation.md" in hr_docs
    assert globex_docs == {"hr-handbook.md", "compensation.md"}


# --------------------------------------------------------------------------- #
# Role isolation
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("roles", "question", "should_answer", "marker"),
    [
        ([Role.READER], "How many days of annual leave?", True, "25 days"),
        ([Role.READER], "What is the median engineering band?", False, "L4"),
        ([Role.HR], "What is the median engineering band?", True, "L4"),
        ([Role.READER], "What is the liability cap?", False, "2,000,000"),
        ([Role.LEGAL], "What is the liability cap in the Northwind agreement?", True, "250,000"),
        ([Role.TENANT_ADMIN], "What is the median engineering band?", True, "L4"),
    ],
)
def test_role_gates_the_answer(
    loaded: PlatformService, roles: list[Role], question: str, should_answer: bool, marker: str
) -> None:
    answer = loaded.query(scope("acme", *roles), question, bypass_cache=True)
    if should_answer:
        assert not answer.abstained, f"{[r.value for r in roles]} should answer: {question}"
        assert marker in answer.text
    else:
        assert marker not in answer.text, (
            f"ROLE LEAK: {[r.value for r in roles]} received {marker!r}"
        )


def test_a_scope_with_no_roles_gets_nothing(loaded: PlatformService) -> None:
    answer = loaded.query(scope("acme"), "How many days of annual leave?")
    assert answer.abstained
    assert answer.citations == []


def test_hr_cannot_read_legal_documents(loaded: PlatformService) -> None:
    answer = loaded.query(scope("acme", Role.HR), "What is the governing law of the MSA?")
    assert "Delaware" not in answer.text


# --------------------------------------------------------------------------- #
# The cache is the subtlest isolation surface
# --------------------------------------------------------------------------- #


def test_cache_does_not_serve_across_tenants(loaded: PlatformService) -> None:
    """Both tenants ask the identical question. The second must NOT get the
    first's cached answer."""
    question = "How many days of annual leave do employees get?"
    first = loaded.query(scope("acme", Role.READER), question)
    second = loaded.query(scope("globex", Role.READER), question)

    assert "25 days" in first.text
    assert "30 days" in second.text
    assert second.diagnostics.cache != "hit", "CACHE LEAK: served across a tenant boundary"


def test_cache_does_not_serve_across_roles(loaded: PlatformService) -> None:
    """The privilege-escalation case. An HR user's answer must never be served
    to a reader asking the same question -- retrieval never runs on a hit, so
    the store's ACL filter cannot save us here."""
    question = "What is the median engineering band?"
    hr_answer = loaded.query(scope("acme", Role.HR), question)
    assert "L4" in hr_answer.text

    reader_answer = loaded.query(scope("acme", Role.READER), question)
    assert reader_answer.diagnostics.cache != "hit", "CACHE LEAK: HR answer served to a reader"
    assert "L4" not in reader_answer.text
    assert reader_answer.abstained


def test_cache_hit_is_reported_and_reusable_for_the_same_principal(
    loaded: PlatformService,
) -> None:
    caller = scope("acme", Role.READER)
    question = "How many days of annual leave do employees get?"
    first = loaded.query(caller, question)
    second = loaded.query(caller, question)

    assert first.diagnostics.cache == "miss"
    assert second.diagnostics.cache == "hit"
    assert second.text == first.text
    assert second.request_id == caller.request_id


def test_cache_is_invalidated_when_the_document_changes(
    loaded: PlatformService, acme_admin: AccessScope, tmp_path
) -> None:  # type: ignore[no-untyped-def]
    caller = scope("acme", Role.READER)
    question = "How many days of annual leave do employees get?"
    assert "25 days" in loaded.query(caller, question).text
    assert loaded.query(caller, question).diagnostics.cache == "hit"

    updated = tmp_path / "hr-handbook.md"
    updated.write_text(
        "# Acme Robotics — Employee Handbook\n\n## Leave\n\n"
        "Full-time employees receive 27 days of annual leave plus public holidays.\n",
        encoding="utf-8",
    )
    loaded.ingest(acme_admin, str(updated), acl={Role.READER}, force=True)

    refreshed = loaded.query(caller, question)
    assert refreshed.diagnostics.cache != "hit", "served a stale cached answer after re-ingest"


def test_cache_does_not_store_abstentions(loaded: PlatformService) -> None:
    """Caching an abstention freezes a temporary gap into a 15-minute wrong
    answer: the document is ingested a minute later and the platform keeps
    saying it does not know."""
    caller = scope("acme", Role.READER)
    question = "What is the median engineering band?"
    assert loaded.query(caller, question).abstained
    assert loaded.cache.stats("acme")["entries"] == 0


def test_deleting_a_document_removes_it_from_answers(
    loaded: PlatformService, acme_admin: AccessScope
) -> None:
    hr = scope("acme", Role.HR)
    assert "L4" in loaded.query(hr, "What is the median engineering band?").text

    removed = loaded.delete_document(acme_admin, "compensation.md")
    assert removed > 0

    after = loaded.query(hr, "What is the median engineering band?")
    assert "L4" not in after.text
    assert loaded.store.count("acme") > 0, "deleting one document removed others"


def test_offboarding_removes_data_but_keeps_the_audit_trail(
    loaded: PlatformService, acme_admin: AccessScope
) -> None:
    """A customer's right to deletion does not extinguish the obligation to
    retain the record that the deletion happened."""
    before_records = sum(1 for r in loaded.audit if r.tenant_id == "acme")
    assert before_records > 0

    result = loaded.offboard_tenant(acme_admin, "acme")
    assert result["chunks_removed"] > 0
    assert loaded.store.count("acme") == 0
    assert loaded.store.count("globex") > 0, "offboarding one tenant removed another's data"

    after_records = sum(1 for r in loaded.audit if r.tenant_id == "acme")
    assert after_records >= before_records, "offboarding destroyed the audit trail"
    assert not loaded.tenants.exists("acme")
