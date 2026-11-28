"""Deciding what a pile of claims amounts to.

This is the stage that separates a research agent from a summariser. A
summariser reads six sources and produces one voice. A research agent has to
notice that two of the six disagree, that three of them are the same press
release, and that one statement has no corroboration at all — and then say so.

The output is a `ClaimGroup` per proposition, carrying an explicit `Stance`:

* **consensus** — several *independent sources* say it. Independence is counted
  by source, never by claim: one document repeating itself is one source.
* **disagreement** — the group contains an incompatible pair. Surfaced as a
  finding rather than resolved, because a research agent that silently picks a
  winner is a research agent that hides the most interesting thing it found.
* **uncorroborated** — exactly one source. Reported, and marked, because "one
  blog post said this" and "four studies found this" must not render identically.

Two mechanisms do the work.

**Grouping** asks whether two claims are about the same proposition. Term
overlap alone is too brittle — "we recommend a target of 0.90 at k equals 10"
and "we set the production target at 0.70 chain completion" share almost no
vocabulary while being exactly the pair a reader needs to see — so grouping
combines an IDF-weighted term overlap with the embedding cosine and takes the
stronger signal. The IDF half catches shared rare terms; the embedding half
catches paraphrase. Either alone measurably misses the conflict above.

**Conflict detection** then asks whether a group's members can all be true. Two
tests, both narrow on purpose: comparable quantities that differ by more than a
tolerance, and explicit rebuttal language. Anything broader produces a report
full of "disagreements" between sources that are simply discussing different
things, and a conflict detector nobody trusts is one that gets switched off.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from researchagent.claims import Quantity, quantities
from researchagent.embeddings.base import Embedder, cosine
from researchagent.embeddings.hashing import HashingEmbedder
from researchagent.models import Claim, ClaimGroup, Stance, stable_id
from researchagent.settings import Settings
from researchagent.telemetry import CLAIM_GROUPS
from researchagent.textutils import STOPWORDS, stems

# Deliberately NOT a negation detector. An earlier version matched "not", "no"
# and "without", and reported a disagreement every time one source qualified a
# statement the other made plainly — "evaluation is not free" against
# "evaluation costs money" is agreement written two ways. What marks a source as
# contradicting another is *rebuttal* language, and there are two kinds of it,
# needing different evidence.
#
# A JUDGEMENT marker asserts that some position is wrong, and stands on its own:
# "misleading", "contradicts", "a poor fit".
#
# A SUBSTITUTION marker — "X rather than Y" — only rebuts a source that says Y.
# On its own it is just as likely to be a contrast *inside* one claim: "the
# humans are calibrating a judge rather than scoring a system" rebuts nobody,
# and matching it produced a confident, wrong "sources disagree" in the sample
# report between two sources that plainly agreed.
_JUDGEMENT = re.compile(
    r"\b(contrary to|misleading|mistaken|incorrect|refutes?|refuted|contradicts?|contradicted|"
    r"overstates?|overstated|disagrees?|is wrong|was wrong|does not hold|did not hold|"
    r"poor fit|weakly predictive)\b",
    re.I,
)
_SUBSTITUTION = re.compile(r"\b(rather than|instead of)\b", re.I)
# How much of what is being rejected has to appear in the other claim before a
# substitution counts as aimed at it.
_SUBSTITUTION_OVERLAP = 2
_MAX_TOPIC_TERMS = 4


@dataclass(frozen=True)
class Conflict:
    """A specific, quotable incompatibility between two claims."""

    left: Claim
    right: Claim
    kind: str
    detail: str

    def describe(self) -> str:
        return f"{self.left.source_id} vs {self.right.source_id}: {self.detail}"


class ConsensusBuilder:
    """Groups claims and assigns each group a stance."""

    def __init__(self, settings: Settings, embedder: Embedder | None = None) -> None:
        self._settings = settings
        self._embedder = embedder or HashingEmbedder(dim=settings.embedding_dim)

    # -- similarity --------------------------------------------------------- #

    def _idf(self, claims: list[Claim]) -> dict[str, float]:
        total = len(claims) or 1
        appearances: Counter[str] = Counter()
        for claim in claims:
            appearances.update(set(stems(claim.text)))
        return {term: math.log(1.0 + total / count) for term, count in appearances.items()}

    def _overlap(self, left: Claim, right: Claim, idf: dict[str, float]) -> float:
        a, b = set(stems(left.text)), set(stems(right.text))
        if not a or not b:
            return 0.0
        shared = a & b
        if not shared:
            return 0.0
        smaller = a if len(a) <= len(b) else b
        denominator = sum(idf.get(term, 1.0) for term in smaller) or 1.0
        return sum(idf.get(term, 1.0) for term in shared) / denominator

    def similarity(self, left: Claim, right: Claim, idf: dict[str, float], vectors: dict[str, list[float]]) -> float:
        """The stronger of the two signals, never their average.

        Averaging would let a strong lexical match be dragged under the
        threshold by a weak embedding match on a short claim, and vice versa.
        The two signals fail in different situations, so the useful combination
        is a disjunction.
        """
        import numpy as np  # noqa: PLC0415 - local to keep the import graph shallow

        left_vector = np.array([vectors[left.claim_id]], dtype=np.float32)
        right_vector = np.array([vectors[right.claim_id]], dtype=np.float32)
        embedded = float(cosine(left_vector, right_vector)[0][0])
        return max(self._overlap(left, right, idf), embedded)

    # -- grouping ----------------------------------------------------------- #

    def group(self, claims: list[Claim], sub_question_id: str) -> list[ClaimGroup]:
        """Cluster `claims` into propositions and assign stances."""
        if not claims:
            return []
        ordered = sorted(claims, key=lambda c: (-c.confidence, c.claim_id))
        idf = self._idf(ordered)
        matrix = self._embedder.encode([c.text for c in ordered])
        vectors = {claim.claim_id: matrix[index].tolist() for index, claim in enumerate(ordered)}

        clusters: list[list[Claim]] = []
        for claim in ordered:
            best_index, best_score = -1, 0.0
            for index, cluster in enumerate(clusters):
                # Seed linkage: a claim joins a group only if it is close to
                # that group's *seed* — the most confident claim, processed
                # first. Single linkage was tried and chains: claim A joins B,
                # B admits C, and a group about "what recall target to set"
                # ends up containing an internal RFC about which metrics are
                # mandatory. Averaging over members has the opposite failure,
                # dissolving a small group as soon as it acquires a member.
                # Anchoring on the seed keeps each group about one thing.
                score = self.similarity(claim, cluster[0], idf, vectors)
                if score > best_score:
                    best_index, best_score = index, score
            if best_index >= 0 and best_score >= self._settings.consensus.same_topic_overlap:
                clusters[best_index].append(claim)
            else:
                clusters.append([claim])

        groups = [self._build(cluster, sub_question_id) for cluster in clusters]
        # Most-supported first, then most confident. Ordering single-source
        # groups alphabetically by topic was deterministic and useless: the
        # report truncates to `max_groups_per_finding`, so the cut was made on
        # the first letter of a stemmed label and dropped the one source that
        # actually addressed the question.
        groups.sort(
            key=lambda g: (-g.support, -len(g.claims), -round(g.representative().confidence, 3), g.topic, g.group_id)
        )
        for group in groups:
            CLAIM_GROUPS.labels(stance=group.stance.value).inc()
        return groups

    def _build(self, cluster: list[Claim], sub_question_id: str) -> ClaimGroup:
        conflicts = self.conflicts(cluster)
        sources = {claim.source_id for claim in cluster}
        settings = self._settings.consensus

        if conflicts and len({c.left.source_id for c in conflicts} | {c.right.source_id for c in conflicts}) >= 2:
            stance = Stance.DISAGREEMENT
        elif len(sources) >= settings.min_sources_for_consensus:
            stance = Stance.CONSENSUS
        else:
            stance = Stance.UNCORROBORATED

        return ClaimGroup(
            group_id=stable_id("g", sub_question_id, min(c.claim_id for c in cluster)),
            sub_question_id=sub_question_id,
            topic=self._topic(cluster),
            stance=stance,
            claims=list(cluster),
            conflict="; ".join(conflict.describe() for conflict in conflicts[:3]),
        )

    def _topic(self, cluster: list[Claim]) -> str:
        """A short label from the terms the group's claims share.

        Rendered in surface form and in the order they appear in the leading
        claim, because the label becomes a heading in the report: "suggests
        recall above" is readable and "abov recal suggest" — the same terms as
        the stemmer left them, alphabetically — is not.
        """
        counts: Counter[str] = Counter()
        for claim in cluster:
            counts.update({term for term in stems(claim.text) if term not in STOPWORDS and len(term) > 2})
        shared = {term for term, count in counts.most_common() if count > 1} or set(counts)
        lead = max(cluster, key=lambda c: (c.confidence, len(c.text), c.claim_id))
        picked: list[str] = []
        for word in lead.text.split():
            bare = word.strip(",.;:()\"'").lower()
            if not bare or bare[0].isdigit():
                continue
            stem = next(iter(stems(bare)), "")
            if stem and stem in shared and bare not in picked:
                picked.append(bare)
            if len(picked) >= _MAX_TOPIC_TERMS:
                break
        if picked:
            return " ".join(picked)
        return " ".join(lead.text.split()[:8])

    # -- conflicts ---------------------------------------------------------- #

    def conflicts(self, cluster: list[Claim]) -> list[Conflict]:
        """Incompatible pairs from *different* sources.

        Same-source pairs are excluded deliberately: a paper that reports 0.78
        before an intervention and 0.91 after is not disagreeing with itself,
        and a detector that says it does buries the real conflicts in noise.
        """
        found: list[Conflict] = []
        tolerance = self._settings.consensus.numeric_tolerance
        for index, left in enumerate(cluster):
            for right in cluster[index + 1 :]:
                if left.source_id == right.source_id:
                    continue
                numeric = self._numeric_conflict(left, right, tolerance)
                if numeric is not None:
                    found.append(numeric)
                    continue
                rebuttal = self._rebuttal_conflict(left, right)
                if rebuttal is not None:
                    found.append(rebuttal)
        return found

    def _numeric_conflict(self, left: Claim, right: Claim, tolerance: float) -> Conflict | None:
        left_quantities = quantities(left.quote)
        right_quantities = quantities(right.quote)
        for a in left_quantities:
            for b in right_quantities:
                if not a.comparable_to(b) or not a.differs_from(b, tolerance):
                    continue
                return Conflict(
                    left=left,
                    right=right,
                    kind="numeric",
                    detail=f"{a.raw} against {b.raw} for the same measure ({self._shared_context(a, b)})",
                )
        return None

    @staticmethod
    def _shared_context(a: Quantity, b: Quantity) -> str:
        shared = sorted(a.context & b.context)[:4]
        return " ".join(shared) if shared else "unnamed measure"

    def _rebuttal_conflict(self, left: Claim, right: Claim) -> Conflict | None:
        for rebutting, plain in ((left, right), (right, left)):
            judgement = _JUDGEMENT.search(rebutting.quote)
            if judgement and not _JUDGEMENT.search(plain.quote):
                # Both sides carrying a judgement marker usually means two
                # sources agreeing about what to reject.
                return Conflict(
                    left=rebutting,
                    right=plain,
                    kind="rebuttal",
                    detail=f'"{judgement.group(0)}" against a source stating the position plainly',
                )
            substitution = _SUBSTITUTION.search(rebutting.quote)
            if substitution and self._rejects(rebutting.quote, substitution.end(), plain):
                return Conflict(
                    left=rebutting,
                    right=plain,
                    kind="substitution",
                    detail=(
                        f'"{substitution.group(0)} {" ".join(rebutting.quote[substitution.end() :].split()[:4])}" '
                        "against a source recommending exactly that"
                    ),
                )
        return None

    @staticmethod
    def _rejects(quote: str, after: int, other: Claim) -> bool:
        """Is what this claim rejects what the other claim recommends?"""
        rejected = {term for term in stems(" ".join(quote[after:].split()[:8])) if term not in STOPWORDS}
        return len(rejected & set(stems(other.text))) >= _SUBSTITUTION_OVERLAP
