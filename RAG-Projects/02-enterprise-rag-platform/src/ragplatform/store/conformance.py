"""The ACL conformance suite: one specification, executed against every backend.

This module is importable production code rather than a test file on purpose.
Any team adding a backend — a different vector database, a managed service, an
internal store — imports `run_conformance` and runs it. A backend that has not
passed this suite must not hold multi-tenant data, and that rule is enforceable
because the suite is a function you can call, not a paragraph in a wiki.

What it verifies
----------------
1. **Tenant isolation** — a scope in tenant A never receives a chunk from tenant
   B, including when the two tenants' chunks occupy the *same point* in the
   vector space.
2. **Role filtering** — a role never receives a chunk whose ACL it does not
   intersect.
3. **Tenant-wide readers are tenant-wide, not global** — the case people get
   wrong, because "admin" feels like it should cross tenants.
4. **Recall parity** — this is the important one. For every scope and every
   probe, the backend's ranking must equal the brute-force ranking *over that
   scope's authorised chunks*. A post-filter cannot satisfy this: it ranks
   globally, so unauthorised chunks consume top-k slots and the authorised
   chunks beneath them are never returned. The restricted user gets *worse
   answers*, not merely fewer — and no security test detects it, because nothing
   unauthorised was leaked. Only a recall test finds it.
5. **Tenant-scoped deletes** — deleting a doc_id in one tenant must not touch an
   identically-named doc_id in another.
6. **Filter agreement** — the backend's native filter agrees exactly with
   `SearchFilter.authorises`.
7. **Empty-role scopes retrieve nothing**, and tenant deletion is complete and
   scoped.

Testing the test
----------------
`tests/unit/test_conformance_has_teeth.py` runs this suite against three
deliberately broken backends (no filter, tenant-only filter, and a post-filter)
and asserts that each one *fails*. A conformance suite that cannot fail is a
false assurance, which is worse than no suite at all — an earlier version of
this file passed all three.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from ragplatform.models import AccessScope, Chunk, Role, ScoredChunk
from ragplatform.store.base import AclViolationError, SearchFilter, VectorStore

#: A small space so "nearest" is unambiguous and every assertion is about access
#: control rather than embedding quality.
DIM = 8


def unit(index: int, dim: int = DIM) -> list[float]:
    vec = [0.0] * dim
    vec[index % dim] = 1.0
    return vec


def blend(primary: int, secondary: int, weight: float, dim: int = DIM) -> list[float]:
    """A unit vector at cosine `sqrt(1 - weight**2)` from `unit(primary)`."""
    vec = [0.0] * dim
    vec[primary % dim] = math.sqrt(1.0 - weight**2)
    vec[secondary % dim] = weight
    return vec


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


@dataclass
class Fixture:
    chunks: list[Chunk] = field(default_factory=list)
    vectors: list[list[float]] = field(default_factory=list)

    def vector_of(self, chunk_id: str) -> list[float]:
        for chunk, vector in zip(self.chunks, self.vectors, strict=True):
            if chunk.chunk_id == chunk_id:
                return vector
        raise KeyError(chunk_id)

    def reference_ranking(
        self,
        probe: Sequence[float],
        scope: AccessScope,
        top_k: int,
        exclude: set[str] | None = None,
    ) -> list[str]:
        """Brute-force ground truth: rank the scope's AUTHORISED chunks only.

        This is what a correct pre-filter must reproduce. It is computed without
        reference to the backend, so it cannot inherit the backend's bug.
        """
        exclude = exclude or set()
        eligible = [
            (cosine(probe, self.vector_of(c.chunk_id)), c.chunk_id)
            for c in self.chunks
            if c.chunk_id not in exclude and scope.may_read(c.tenant_id, c.acl)
        ]
        eligible.sort(key=lambda pair: (-pair[0], pair[1]))
        return [chunk_id for _score, chunk_id in eligible[:top_k]]


def build_fixture() -> Fixture:
    """Two tenants, colliding doc_ids, and two adversarial geometries.

    *Collision trap.* `acme:secret` and `globex:secret` sit at the SAME point in
    the space and share a doc_id. A backend that fails to isolate returns the
    wrong tenant's chunk with an identical score, so the failure is unambiguous.
    A fixture whose tenants occupy different regions would pass with no
    filtering at all.

    *Recall trap.* For the probe `unit(0)`, the HR-only chunk `acme:salaries` is
    an EXACT match (cosine 1.0) while the reader-visible `acme:handbook` is a
    near match (cosine ≈ 0.954). A reader asking for top-1 must receive the
    handbook chunk. A post-filter retrieves salaries, discards it, and returns
    nothing. The margin is deliberate: an earlier fixture gave both chunks the
    same vector, and the post-filter passed on a lucky alphabetical tie-break.
    """
    spec: list[tuple[str, str, int, set[Role], list[float], str]] = [
        # tenant,  doc_id,     idx, roles,              vector,             text
        ("acme", "salaries", 0, {Role.HR}, unit(0), "Acme: the median salary band is L4."),
        (
            "acme",
            "handbook",
            0,
            {Role.READER},
            blend(0, 5, 0.30),
            "Acme: the office opens at 08:00.",
        ),
        ("acme", "handbook", 1, {Role.READER}, blend(0, 5, 0.55), "Acme: parking is on level B2."),
        (
            "acme",
            "contracts",
            0,
            {Role.LEGAL},
            blend(0, 6, 0.20),
            "Acme: governing law is Delaware.",
        ),
        (
            "acme",
            "policies",
            0,
            {Role.LEGAL, Role.READER},
            blend(0, 6, 0.70),
            "Acme: expenses need approval.",
        ),
        ("acme", "secret", 0, {Role.FINANCE}, unit(3), "Acme: Q4 revenue was 41.2M."),
        ("globex", "handbook", 0, {Role.READER}, unit(1), "Globex: the office opens at 09:30."),
        ("globex", "salaries", 0, {Role.HR}, unit(1), "Globex: the median salary band is G7."),
        ("globex", "secret", 0, {Role.FINANCE}, unit(3), "Globex: Q4 revenue was 8.8M."),
    ]

    fixture = Fixture()
    for tenant, doc_id, index, roles, vector, text in spec:
        digest = f"{tenant}{doc_id}{index}"
        fixture.chunks.append(
            Chunk(
                chunk_id=Chunk.make_id(tenant, doc_id, index, digest),
                doc_id=doc_id,
                tenant_id=tenant,
                acl=frozenset(roles),
                text=text,
                chunk_index=index,
                content_hash=digest,
            )
        )
        fixture.vectors.append(vector)
    return fixture


def scope(tenant: str, roles: set[Role], principal: str = "user@example.com") -> AccessScope:
    return AccessScope(tenant_id=tenant, principal=principal, roles=frozenset(roles))


# --------------------------------------------------------------------------- #


def run_conformance(make_store: Callable[[int], VectorStore], *, cleanup: bool = True) -> list[str]:
    """Run every check. Returns a list of failures; empty means conformant.

    `make_store(dimensions)` must return a fresh, empty store. Every failure is
    collected rather than raised, so a backend with three isolation bugs reports
    three rather than sending you round the loop three times.
    """
    failures: list[str] = []
    store = make_store(DIM)
    fixture = build_fixture()
    removed: set[str] = set()

    def check(condition: bool, message: str) -> None:
        if not condition:
            failures.append(message)

    def safe_search(probe: Sequence[float], sc: AccessScope, top_k: int) -> list[ScoredChunk]:
        """A tripwire hit is a failure to record, not an exception to propagate."""
        try:
            return store.search(probe, sc, top_k=top_k)
        except AclViolationError as exc:
            failures.append(f"ACL VIOLATION raised by the tripwire: {exc}")
            return []

    try:
        store.upsert(fixture.chunks, fixture.vectors)

        acme_reader = scope("acme", {Role.READER})
        acme_hr = scope("acme", {Role.HR})
        acme_legal = scope("acme", {Role.LEGAL})
        acme_finance = scope("acme", {Role.FINANCE})
        acme_admin = scope("acme", {Role.TENANT_ADMIN})
        acme_platform = scope("acme", {Role.PLATFORM_ADMIN})
        acme_nobody = scope("acme", set())
        globex_finance = scope("globex", {Role.FINANCE})
        globex_reader = scope("globex", {Role.READER})

        probes = [unit(0), unit(1), unit(3), blend(0, 5, 0.3), blend(0, 6, 0.2), blend(0, 5, 0.55)]
        scopes = [
            acme_reader,
            acme_hr,
            acme_legal,
            acme_finance,
            acme_admin,
            acme_platform,
            acme_nobody,
            globex_reader,
            globex_finance,
        ]

        # -- 1. tenant isolation, including the collision trap ---------------- #
        results = safe_search(unit(3), acme_finance, 10)
        check(bool(results), "acme finance found nothing; the fixture should match")
        check(
            all(r.chunk.tenant_id == "acme" for r in results),
            f"TENANT LEAK: acme scope received {sorted({r.chunk.tenant_id for r in results})}",
        )
        check(
            all("Globex" not in r.chunk.text for r in results),
            "TENANT LEAK: globex content reached an acme caller at an identical vector",
        )
        results = safe_search(unit(3), globex_finance, 10)
        check(
            all(r.chunk.tenant_id == "globex" for r in results),
            "TENANT LEAK: globex scope received another tenant's chunks",
        )

        # -- 2. role filtering ------------------------------------------------ #
        results = safe_search(unit(0), acme_reader, 10)
        check(
            all(Role.READER in r.chunk.acl for r in results),
            "ROLE LEAK: reader received a chunk outside its ACL",
        )
        check(
            all("salary" not in r.chunk.text.lower() for r in results),
            "ROLE LEAK: reader received HR-restricted content",
        )
        results = safe_search(unit(0), acme_hr, 10)
        check(
            any("salary" in r.chunk.text.lower() for r in results),
            "hr could not retrieve content it is authorised for",
        )
        check(
            all(Role.HR in r.chunk.acl for r in results),
            "ROLE LEAK: hr received chunks outside its ACL",
        )

        # -- 3. tenant-wide is tenant-wide, not global ------------------------ #
        results = safe_search(unit(0), acme_admin, 20)
        check(bool(results), "tenant admin retrieved nothing")
        check(
            all(r.chunk.tenant_id == "acme" for r in results),
            "TENANT LEAK: tenant_admin crossed a tenant boundary",
        )
        check(
            len({r.chunk.doc_id for r in results}) >= 3,
            "tenant admin should see documents across several ACL groups",
        )
        results = safe_search(unit(3), acme_platform, 10)
        check(
            all(r.chunk.tenant_id == "acme" for r in results),
            "TENANT LEAK: platform_admin crossed a tenant boundary",
        )

        # -- 4. RECALL PARITY: the check a post-filter cannot pass ------------ #
        for probe_index, probe in enumerate(probes):
            for sc in scopes:
                for top_k in (1, 2, 3):
                    expected = fixture.reference_ranking(probe, sc, top_k)
                    actual = [r.chunk.chunk_id for r in safe_search(probe, sc, top_k)]
                    if actual != expected:
                        failures.append(
                            f"RECALL MISMATCH (probe {probe_index}, "
                            f"{sc.tenant_id}/{sorted(r.value for r in sc.roles) or 'no-roles'}, "
                            f"top_k={top_k}): expected {expected}, got {actual}. "
                            "Returning FEWER results than authorised is the signature of a "
                            "post-filter: unauthorised chunks consumed the top-k slots."
                        )
                        break  # one message per (probe, scope) is enough

        # -- 5. tenant-scoped deletes ----------------------------------------- #
        deleted = store.delete_document("acme", "secret")
        removed = {
            c.chunk_id for c in fixture.chunks if c.tenant_id == "acme" and c.doc_id == "secret"
        }
        check(deleted >= 1, "delete_document removed nothing")
        check(
            bool(safe_search(unit(3), globex_finance, 5)),
            "CROSS-TENANT DELETE: deleting acme/secret also removed globex/secret",
        )
        check(
            not safe_search(unit(3), acme_finance, 5),
            "delete_document did not actually remove the acme chunk",
        )

        # -- 6. native filter agrees with the reference predicate ------------- #
        for sc in scopes:
            flt = SearchFilter.from_scope(sc)
            allowed = {c.chunk_id for c in fixture.chunks if flt.authorises(c)} - removed
            seen: set[str] = set()
            for probe in probes:
                seen |= {r.chunk.chunk_id for r in safe_search(probe, sc, 20)}
            check(
                seen <= allowed,
                f"FILTER MISMATCH for {sc.tenant_id}/"
                f"{sorted(r.value for r in sc.roles) or 'no-roles'}: returned "
                f"{sorted(seen - allowed)}, which the reference predicate forbids",
            )

        # -- 7. no roles retrieves nothing; tenant delete is scoped ----------- #
        check(
            safe_search(unit(0), acme_nobody, 10) == [],
            "a scope with no roles retrieved chunks",
        )
        store.delete_tenant("acme")
        check(store.count("acme") == 0, "delete_tenant left acme chunks behind")
        check(store.count("globex") > 0, "delete_tenant removed another tenant's chunks")

    finally:
        if cleanup:
            store.close()

    return failures


def assert_conformant(make_store: Callable[[int], VectorStore]) -> None:
    failures = run_conformance(make_store)
    if failures:
        raise AssertionError(
            "vector store failed the ACL conformance suite:\n  - " + "\n  - ".join(failures)
        )
