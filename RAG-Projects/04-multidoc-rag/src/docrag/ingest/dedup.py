"""Cross-document near-duplicate detection with MinHash and LSH.

The problem is concrete. Five hundred vendor contracts each end with the same
four-paragraph limitation-of-liability disclaimer, differing only in the
counterparty's name. Embed every child and ask "what does the corpus say about
liability?" and the top 50 results are 50 copies of the same paragraph -- every
one relevant, every one identical, and the contract with the *unusual*
liability clause is at rank 400 where nobody sees it.

The fix is to know, at ingest time, that a child is a near-copy of one seen
before, and to record that as a ``duplicate_of`` pointer. The duplicate is
still stored and still searchable -- filtering to that one contract must find
its own copy -- but an unscoped search collapses the family to its canonical
member and the unusual clause surfaces.

### The math, briefly

*Jaccard similarity* of two chunks is |A ∩ B| / |A ∪ B| over their sets of
word shingles (here: 5-word windows). Two copies of a disclaimer with one date
changed share nearly every shingle; two clauses that merely share a sentence
do not.

*MinHash* (Broder, 1997) estimates Jaccard without materialising the sets.
For a random hash h, P(min h(A) = min h(B)) = J(A, B) exactly; with k
independent hashes the fraction that agree is an unbiased estimate with
standard error √(J(1−J)/k). At k=128 and J=0.8 that is ±0.035 -- tight
enough that the threshold means what it says.

*LSH* (Indyk & Motwani, 1998; the banding construction from Leskovec et al.)
makes it sub-quadratic. The k hashes are split into b bands of r rows; two
signatures collide if any band matches exactly. The probability of collision
is 1 − (1 − Jʳ)ᵇ, an S-curve with its steep part near (1/b)^(1/r). For
k=128 at threshold 0.8, datasketch picks b and r to put the curve's midpoint
at 0.8, so a pair at J=0.9 collides with probability ≈0.99 and a pair at
J=0.5 with ≈0.01. Each new chunk is compared only against chunks it collides
with -- typically a handful -- rather than against all n.

### Threshold tuning

0.80 is the default because of a measured sweep over the bundled corpus
(nine vendor contracts on one template, 5-word shingles, 128 permutations,
digit veto on). Flagged children by section, at each threshold:

| threshold | flagged | vetoed by digits | liability boilerplate (name varies) | Services clause (false positive) |
|---|---|---|---|---|
| 0.70 | 85 | 41 | 14 flagged, J = 0.70–0.88 | 7 flagged, J = 0.76–0.85 |
| 0.75 | 76 | 26 | 9 flagged, J = 0.76–0.92 | 3 flagged |
| **0.80** | **71** | **18** | **6 flagged, J = 0.875–0.93** | **1 flagged, J = 0.85** |
| 0.85 | 70 | 8 | 5 flagged | 1 flagged |
| 0.88 | 67 | 1 | 3 flagged, J = 0.91–0.93 | 0 |
| 0.90 | 67 | 0 | 3 flagged | 0 |

Every other flagged pair at 0.80 -- Fees, Term, Governing Law, Termination,
Service Levels, Confidentiality, General Provisions -- is at J = 1.0:
literally identical text repeated across contracts. Those are duplicates by
any definition.

Two bands matter. The limitation-of-liability clause differs across contracts
only in the counterparty's name, and lands at 0.875–0.93: the canonical
boilerplate case, caught at 0.80 with margin and half-lost at 0.88. The
Services clause differs only in a three-word description of what the vendor
provides ("freight and warehousing" vs "payment processing"), and one pair of
them lands at 0.85 -- a **genuine false positive** that no lexical threshold
separates from the liability family, because Jaccard measures how much text
changed, not whether the change mattered. Numbers get an exact check (the
digit veto); a short material phrase does not. Where the two bands overlap,
0.80 is chosen to keep the boilerplate family whole and the false positive is
handled downstream: enumeration questions ("which vendor provides…") fan out
per document, and document-scoped search never filters duplicates. That is
the limitation, stated plainly, and OPERATIONS.md carries the check for it.

### What is deliberately not done

Duplicates are never discarded. A ``duplicate_of`` pointer is information; a
deleted chunk is a hole that a document-scoped query falls into. Canonical
choice is first-seen, which makes it order-dependent and deterministic for a
given ingest order -- the alternative, re-electing a canonical on every
insert, would move pointers under running queries.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from datasketch import MinHash, MinHashLSH

from docrag.models import ChildChunk
from docrag.settings import DedupSettings

_WORD = re.compile(r"[a-z0-9]+")
_DIGITS = re.compile(r"\d+")


def digit_signature(text: str) -> tuple[str, ...]:
    """The sorted digit runs in a passage.

    Two passages that are word-for-word the same except that one says
    "36 months" and the other "24 months" score around 0.89 on 5-word-shingle
    Jaccard -- comfortably above any threshold that still catches boilerplate
    with a name changed. But the number IS the fact: those are two different
    contract terms, and collapsing them to one canonical makes the unscoped
    question "which agreements run for three years?" unanswerable.

    So numbers are checked exactly, after the similarity estimate. Differing
    digit signatures veto a duplicate regardless of Jaccard. Names are left to
    the similarity threshold, because a name change in boilerplate is the
    duplicate case this whole module exists for.
    """
    return tuple(sorted(_DIGITS.findall(text)))


def shingles(text: str, size: int) -> set[str]:
    """Word shingles over a normalised token stream.

    Lowercased and stripped of punctuation so that a differing comma does not
    break a shingle, and numbers kept so that "30 days" and "60 days" do NOT
    match -- a notice period is the kind of difference that matters.
    """
    words = _WORD.findall(text.lower())
    if len(words) < size:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i : i + size]) for i in range(len(words) - size + 1)}


def fingerprint(text: str, settings: DedupSettings) -> MinHash:
    mh = MinHash(num_perm=settings.num_perm)
    for shingle in shingles(text, settings.shingle_size):
        mh.update(shingle.encode("utf-8"))
    return mh


@dataclass
class DedupStats:
    considered: int = 0
    skipped_short: int = 0
    flagged: int = 0
    vetoed_by_digits: int = 0
    families: int = 0
    largest_family: int = 0
    family_sizes: dict[str, int] = field(default_factory=dict)


class Deduplicator:
    """Stateful: an LSH index over every canonical child seen so far.

    Persisted alongside the manifest so that a later incremental ingest
    deduplicates against the *existing* corpus, not only against the batch.
    Without that, the 501st contract's disclaimer becomes a new canonical
    because the index was empty when it arrived.
    """

    def __init__(self, settings: DedupSettings) -> None:
        self._s = settings
        self._lsh = MinHashLSH(threshold=settings.threshold, num_perm=settings.num_perm)
        self._signatures: dict[str, MinHash] = {}
        self._digits: dict[str, tuple[str, ...]] = {}
        self.stats = DedupStats()

    @property
    def canonical_count(self) -> int:
        return len(self._signatures)

    def canonical_ids(self) -> list[str]:
        return sorted(self._signatures)

    def forget(self, child_ids: list[str]) -> None:
        """Remove canonical entries -- used when their document is deleted.

        Note what this does NOT do: re-point the duplicates of a deleted
        canonical at a new canonical. Their ``duplicate_of`` now names a
        chunk that no longer exists -- a *stale duplicate pointer*, listed in
        OPERATIONS.md as a failure mode with its own check. Re-election is
        deferred to the next full rebuild, because doing it at delete time
        means rewriting payloads on hundreds of points under live traffic.
        """
        for child_id in child_ids:
            if child_id in self._signatures:
                self._lsh.remove(child_id)
                del self._signatures[child_id]
                self._digits.pop(child_id, None)

    def process(self, children: list[ChildChunk]) -> list[ChildChunk]:
        """Flag near-duplicates in place and register the canonicals."""
        if not self._s.enabled:
            return children

        for child in children:
            if child.token_count < self._s.min_tokens_to_consider:
                self.stats.skipped_short += 1
                continue
            self.stats.considered += 1
            signature = fingerprint(child.text, self._s)

            candidates = self._lsh.query(signature)
            digits = digit_signature(child.text)
            best_id, best_sim = None, 0.0
            vetoed = 0
            # Candidates are visited in a stable order so that ties resolve
            # the same way on every run: the LSH returns a set.
            for candidate_id in sorted(candidates):
                # LSH returns *probable* collisions; the estimate below is the
                # actual decision. Skipping it would let the banding
                # construction's false positives through as duplicates.
                if self._digits.get(candidate_id) != digits:
                    vetoed += 1
                    continue
                sim = signature.jaccard(self._signatures[candidate_id])
                if sim > best_sim:
                    best_id, best_sim = candidate_id, sim
                    if sim >= 1.0:
                        # Identical text: no later candidate can beat it, and
                        # a family of 2,500 identical clauses would otherwise
                        # cost 2,500 signature comparisons per new member.
                        break
            if vetoed and best_id is None:
                # Counted per child, not per candidate pair: "this child
                # collided only with chunks that differ in their numbers".
                self.stats.vetoed_by_digits += 1

            if best_id is not None and best_sim >= self._s.threshold:
                child.duplicate_of = best_id
                child.duplicate_similarity = round(best_sim, 4)
                self.stats.flagged += 1
                size = self.stats.family_sizes.get(best_id, 1) + 1
                self.stats.family_sizes[best_id] = size
                self.stats.largest_family = max(self.stats.largest_family, size)
            else:
                self._lsh.insert(child.child_id, signature)
                self._signatures[child.child_id] = signature
                self._digits[child.child_id] = digits

        self.stats.families = sum(1 for n in self.stats.family_sizes.values() if n > 1)
        return children

    # -- persistence ---------------------------------------------------------- #

    SCHEME = "affine32"
    # Pinned explicitly. datasketch 2.0 changed its hashing scheme and refuses
    # to load signatures without being told which scheme produced them; a
    # signature reloaded under the wrong scheme silently compares as
    # unrelated to everything, and every re-ingested duplicate becomes a new
    # canonical. The scheme is part of the persisted format, checked on load.

    def export(self) -> dict[str, list[int]]:
        return {cid: [int(v) for v in mh.hashvalues] for cid, mh in self._signatures.items()}

    def export_digits(self) -> dict[str, list[str]]:
        return {cid: list(d) for cid, d in self._digits.items()}

    def load_digits(self, exported: dict[str, list[str]]) -> None:
        self._digits = {cid: tuple(d) for cid, d in exported.items()}

    def load(self, exported: dict[str, list[int]]) -> None:
        import numpy as np  # noqa: PLC0415 - only needed on load

        for child_id, values in exported.items():
            mh = MinHash(
                num_perm=self._s.num_perm,
                hashvalues=np.asarray(values, dtype=np.uint64),
                scheme=self.SCHEME,
            )
            self._signatures[child_id] = mh
            self._lsh.insert(child_id, mh)
