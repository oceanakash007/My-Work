"""Entity resolution: merging duplicate mentions into canonical entities.

This is the stage that decides whether the graph is any good. Under-merge and
the graph has three Helion Dynamics nodes, each with a third of the edges, and
every traversal returns a third of the answer. Over-merge and Helion Dynamics
absorbs Helion Therapeutics, after which the graph confidently asserts that a
battery company runs a clinical trial -- and *no downstream stage can detect
it*, because a merged node is indistinguishable from a node that was always
one thing.

The asymmetry matters: under-merging is a recall problem that shows up as
missing answers, and over-merging is a precision problem that shows up as
confident falsehoods. This resolver is therefore biased toward precision, and
OPERATIONS.md documents how to find and undo a bad merge.

The pipeline, in order of cost:

1. **Blocking.** All-pairs comparison is O(n^2); at 40k entities that is 800
   million comparisons before any of the expensive checks. Blocking generates
   candidates from a character-n-gram inverted index plus an acronym index, so
   only plausible pairs are ever scored. Blocking recall is a hard ceiling on
   resolution recall -- a pair that never becomes a candidate can never merge
   -- so the threshold is deliberately generous.

2. **Strong rules**, which are free and decisive: identical normalised names,
   bare surname to full name, acronym to expansion.

3. **Fuzzy string similarity** (rapidfuzz token-set ratio). Above
   ``fuzzy_accept`` it decides alone; below ``fuzzy_reject`` it rejects alone.

4. **Embedding similarity of descriptions**, for the band in between. This is
   the only stage that can tell "Helion Dynamics, a battery manufacturer" from
   "Helion Therapeutics, a clinical-stage biotech", because the *names* are
   nearly identical and only the context separates them.

5. **LLM judge**, for what survives the band. Expensive, so it sees only the
   genuinely ambiguous pairs -- typically a fraction of a percent.

A note on the transitivity guard. Merge decisions are pairwise, but merging is
transitive, so A~B and B~C silently produce A~C even when A and C are plainly
different. That is the classic entity-resolution blow-up, and on a corpus with
many similar names it can collapse a whole type into one node. The guard here
is applied at merge time: joining two clusters through a *weak* rule (fuzzy,
embedding, judge) additionally requires the two cluster representatives to
score above the rejection floor. Strong rules are trusted transitively,
because "ACA" -> "Atlantic Commerce Authority" -> "Atlantic Commerce Auth."
is a correct chain whose endpoints have almost no string similarity.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
from rapidfuzz import fuzz

from kgrag.embeddings.base import Embedder
from kgrag.logging_setup import get_logger
from kgrag.models import (
    Entity,
    EntityType,
    Mention,
    digit_signature,
    normalise_name,
    strip_person_title,
)
from kgrag.settings import ResolutionSettings
from kgrag.telemetry import JUDGE_CALLS, MERGES
from kgrag.textutils import acronym_of, char_ngrams, jaccard

log = get_logger(__name__)

# Rules trusted transitively. These are all structural: they do not depend on a
# similarity score, so chaining them cannot drift.
STRONG_RULES = frozenset({"exact", "surname", "acronym"})


class MergeJudge(Protocol):
    def judge(
        self, left: str, left_context: str, right: str, right_context: str
    ) -> tuple[bool, str]:
        """Return (same_entity, reason)."""
        ...


@dataclass
class MergeRecord:
    """Provenance for one merge decision.

    Written to the resolution report and readable by an operator. "Why are
    these one entity?" is the first question asked when a merge is wrong, and
    an answer of "the algorithm decided" is not an answer.
    """

    left: str
    right: str
    rule: str
    score: float
    reason: str = ""


@dataclass
class ResolutionReport:
    entities: list[Entity] = field(default_factory=list)
    merges: list[MergeRecord] = field(default_factory=list)
    rejected: list[MergeRecord] = field(default_factory=list)
    surface_to_entity: dict[str, str] = field(default_factory=dict)
    judge_calls: int = 0
    candidate_pairs: int = 0


class _UnionFind:
    def __init__(self, items: list[str]) -> None:
        self._parent: dict[str, str] = {item: item for item in items}
        self._rank: dict[str, int] = dict.fromkeys(items, 0)

    def find(self, item: str) -> str:
        root = item
        while self._parent[root] != root:
            root = str(self._parent[root])
        while self._parent[item] != root:  # path compression
            parent = str(self._parent[item])
            self._parent[item] = root
            item = parent
        return root

    def union(self, left: str, right: str) -> bool:
        a, b = self.find(left), self.find(right)
        if a == b:
            return False
        if self._rank[a] < self._rank[b]:
            a, b = b, a
        self._parent[b] = a
        if self._rank[a] == self._rank[b]:
            self._rank[a] += 1
        return True

    def groups(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = defaultdict(list)
        for item in self._parent:
            out[self.find(item)].append(item)
        return out


class EntityResolver:
    def __init__(
        self,
        settings: ResolutionSettings,
        embedder: Embedder | None = None,
        judge: MergeJudge | None = None,
    ) -> None:
        self._s = settings
        self._embedder = embedder
        self._judge = judge if settings.use_llm_judge else None

    # -- candidate generation --------------------------------------------- #

    def _blocks(self, surfaces: list[str], types: dict[str, EntityType]) -> set[tuple[str, str]]:
        """Generate candidate pairs.

        Three sources, unioned:

        * a character-n-gram inverted index (catches typos, suffixes, word
          order),
        * an exact normalised-name index (catches case and punctuation),
        * an acronym index (catches "ACA" / "Atlantic Commerce Authority",
          which share almost no n-grams and would otherwise never be
          candidates at all).
        """
        pairs: set[tuple[str, str]] = set()
        grams: dict[str, frozenset[str]] = {
            s: char_ngrams(normalise_name(s), self._s.block_ngram_size) for s in surfaces
        }

        inverted: dict[str, list[str]] = defaultdict(list)
        for surface, gram_set in grams.items():
            for gram in gram_set:
                inverted[gram].append(surface)

        exact: dict[str, list[str]] = defaultdict(list)
        acronyms: dict[str, list[str]] = defaultdict(list)
        head_words: dict[str, list[str]] = defaultdict(list)
        for surface in surfaces:
            exact[normalise_name(surface)].append(surface)
            # Head-word index, the counterpart of the short-form rule. "Act"
            # and "Critical Materials Act" share almost no character n-grams
            # (Jaccard around 0.1), so the n-gram index alone never offers them
            # as a candidate and the short-form rule never gets to fire. A rule
            # that cannot be reached is not a rule.
            parts = normalise_name(surface).split()
            if parts:
                head_words[parts[-1]].append(surface)
            if self._s.allow_acronyms:
                initials = acronym_of(surface)
                if len(initials) >= 2:
                    acronyms[initials].append(surface)
                # A surface that IS an acronym indexes under itself.
                if surface.isupper() and 2 <= len(surface) <= 6:
                    acronyms[surface].append(surface)

        for bucket in (*exact.values(), *acronyms.values(), *head_words.values()):
            for i, left in enumerate(bucket):
                for right in bucket[i + 1 :]:
                    pairs.add(tuple(sorted((left, right))))  # type: ignore[arg-type]

        for surface in surfaces:
            neighbours: dict[str, int] = defaultdict(int)
            for gram in grams[surface]:
                for other in inverted[gram]:
                    if other != surface:
                        neighbours[other] += 1
            ranked = sorted(neighbours.items(), key=lambda kv: (-kv[1], kv[0]))
            for other, _shared in ranked[: self._s.max_candidates_per_entity]:
                if jaccard(grams[surface], grams[other]) >= self._s.block_jaccard_min:
                    pairs.add(tuple(sorted((surface, other))))  # type: ignore[arg-type]

        if self._s.require_same_type:
            pairs = {
                (a, b)
                for a, b in pairs
                if types.get(a, EntityType.OTHER) == types.get(b, EntityType.OTHER)
            }
        return pairs

    # -- pairwise decision ------------------------------------------------ #

    # Types for which a bare head word is a shortened definite reference to a
    # longer name. It is the same linguistic move in each case -- "Vance" for
    # "Marisol Vance", "the Act" for "the Critical Materials Act", "the
    # Authority" for "the Atlantic Commerce Authority" -- and news prose uses
    # all three constantly. PRODUCT is excluded: "Aurora" for "Aurora-7" looks
    # identical but is usually a product *family* containing several
    # generations, and collapsing the family into one member loses a
    # distinction the corpus draws.
    SHORT_FORM_TYPES = frozenset(
        {EntityType.PERSON, EntityType.ORGANISATION, EntityType.REGULATION, EntityType.FACILITY}
    )

    def _short_form_match(self, left: str, right: str, types: dict[str, EntityType]) -> bool:
        """A bare head word against the full name it abbreviates.

        Restricting this by type is essential. Without it, any single
        capitalised token that happens to end some other entity's name gets
        absorbed into it, and short generic tokens end up as aliases of
        whatever long name they happen to share a word with.

        Person titles are stripped first, so "Commissioner Nystrom" is treated
        as the bare surname it is rather than as a two-token full name that
        merely shares a word.
        """
        left_type, right_type = types.get(left), types.get(right)
        if left_type is not right_type or left_type not in self.SHORT_FORM_TYPES:
            return False
        if left_type is EntityType.PERSON:
            left, right = strip_person_title(left), strip_person_title(right)
        short, long = (left, right) if len(left.split()) < len(right.split()) else (right, left)
        return (
            len(short.split()) == 1
            and len(long.split()) >= 2
            and normalise_name(short) == normalise_name(long.split()[-1])
        )

    def _acronym_match(self, left: str, right: str) -> bool:
        if not self._s.allow_acronyms:
            return False
        short, long = (left, right) if len(left) < len(right) else (right, left)
        if len(short.split()) != 1 or len(long.split()) < 2:
            return False
        stripped = short.replace(".", "").upper()
        return len(stripped) >= 2 and stripped == acronym_of(long)

    def decide(
        self,
        left: str,
        right: str,
        types: dict[str, EntityType],
        contexts: dict[str, str],
        similarity: float | None = None,
        ambiguous_surnames: frozenset[str] = frozenset(),
    ) -> MergeRecord:
        """The decision cascade for one candidate pair.

        ``ambiguous_surnames`` is the set of surnames that more than one full
        name in the corpus ends with. It is the one piece of corpus-level
        context this otherwise-pairwise function needs, and withholding it
        makes the function wrong rather than merely uninformed: with only
        "Aiko Tanaka" present, "Tanaka" resolves to her with near-certainty;
        the moment "Akio Tanaka" also exists, the identical pair is a coin
        flip, and the surname rule must stop claiming to know.
        """
        if normalise_name(left) == normalise_name(right):
            return MergeRecord(left, right, "exact", 100.0)
        if self._s.require_same_type and types.get(left) != types.get(right):
            return MergeRecord(left, right, "type_mismatch", 0.0, "different entity types")

        # Identifiers embedded in a name are decisive, and they are decisive
        # BEFORE any similarity is computed: every string metric scores
        # "Kestrel"/"Kestrel-2" and "Aurora-7"/"Aurora-6" far too high.
        if digit_signature(normalise_name(left)) != digit_signature(normalise_name(right)):
            return MergeRecord(
                left, right, "version_mismatch", 0.0, "names carry different identifiers"
            )

        contested_surname = False
        if self._short_form_match(left, right, types):
            surname = normalise_name(
                min(
                    (strip_person_title(left), strip_person_title(right)),
                    key=lambda n: len(n.split()),
                )
            )
            if surname in ambiguous_surnames:
                # Neither merge nor reject outright: escalate. The string
                # evidence is exhausted -- and worth noticing, *every* string
                # metric scores this pair near 100, because one token set
                # contains the other -- so the fuzzy shortcut below must be
                # skipped and the decision left to the descriptions or the
                # judge. If neither can separate them, abstaining is correct:
                # a wrong merge of two people is silent and unrecoverable,
                # while two unmerged nodes are visible in the graph.
                contested_surname = True
                MERGES.labels(rule="surname_ambiguous", outcome="escalated").inc()
            else:
                return MergeRecord(
                    left, right, "surname", 100.0, "shortened reference to the full name"
                )
        if self._acronym_match(left, right):
            return MergeRecord(left, right, "acronym", 100.0, "initialism of the longer name")

        # token_set_ratio, not plain ratio: it is invariant to word order and
        # to extra tokens, which is what "Tarn Valley Refinery" vs "the Tarn
        # Valley refinery site" needs. Its weakness is the mirror image -- it
        # scores a short name contained in a longer one very highly -- which is
        # exactly what the length-ratio guard below exists to catch.
        score = float(fuzz.token_set_ratio(normalise_name(left), normalise_name(right)))
        long, short = sorted((left, right), key=len, reverse=True)
        if len(short) and len(long) / len(short) > self._s.max_length_ratio:
            return MergeRecord(left, right, "length_ratio", score, "one name contains the other")

        if score >= self._s.fuzzy_accept and not contested_surname:
            return MergeRecord(left, right, "fuzzy_high", score)
        if score < self._s.fuzzy_reject:
            return MergeRecord(left, right, "fuzzy_low", score, "strings too dissimilar")

        # --- the ambiguous band ---
        if similarity is None and self._embedder is not None:
            similarity = self._context_similarity(left, right, contexts)
        if similarity is not None and similarity >= self._s.embedding_accept:
            return MergeRecord(left, right, "embedding", similarity * 100.0, "descriptions agree")

        if self._judge is not None:
            JUDGE_CALLS.inc()
            same, reason = self._judge.judge(
                left, contexts.get(left, ""), right, contexts.get(right, "")
            )
            return MergeRecord(left, right, "judge" if same else "judge_reject", score, reason)
        if contested_surname:
            return MergeRecord(
                left,
                right,
                "surname_ambiguous",
                score,
                "more than one person in the corpus has this surname",
            )
        return MergeRecord(left, right, "ambiguous_reject", score, "no evidence either way")

    @classmethod
    def ambiguous_surnames(cls, names: list[str], types: dict[str, EntityType]) -> frozenset[str]:
        """Head words shared by more than one full name among ``names``.

        The guard that makes the short-form rule safe. "Vance" resolves to
        Marisol Vance only while she is the only Vance in the corpus; the
        moment a second one appears, the identical pair becomes a coin flip
        and the rule must stop claiming to know. The same applies to "the
        Authority" once two authorities are in play.
        """
        owners: dict[str, set[str]] = defaultdict(set)
        for name in names:
            entity_type = types.get(name)
            if entity_type not in cls.SHORT_FORM_TYPES:
                continue
            stripped = strip_person_title(name) if entity_type is EntityType.PERSON else name
            parts = stripped.split()
            if len(parts) >= 2:
                owners[normalise_name(parts[-1])].add(normalise_name(" ".join(parts)))
        return frozenset(surname for surname, full in owners.items() if len(full) > 1)

    def _context_similarity(self, left: str, right: str, contexts: dict[str, str]) -> float | None:
        if self._embedder is None:
            return None
        left_context, right_context = contexts.get(left, ""), contexts.get(right, "")
        if not left_context.strip() or not right_context.strip():
            # No description on either side means the embedding check has
            # nothing to work with. Returning None (rather than 0.0) routes the
            # pair to the judge instead of rejecting it on absent evidence.
            return None
        vectors = self._embedder.encode([left_context, right_context])
        return float(np.dot(vectors[0], vectors[1]))

    # -- driver ------------------------------------------------------------ #

    def resolve(self, mentions: list[Mention]) -> ResolutionReport:
        by_surface: dict[str, list[Mention]] = defaultdict(list)
        for mention in mentions:
            by_surface[mention.surface].append(mention)

        surfaces = sorted(by_surface)
        types = {s: by_surface[s][0].type for s in surfaces}
        contexts = {s: self._context_for(s, by_surface[s]) for s in surfaces}

        pairs = sorted(self._blocks(surfaces, types))
        contested = self.ambiguous_surnames(surfaces, types)
        report = ResolutionReport(candidate_pairs=len(pairs))

        union = _UnionFind(surfaces)
        representative: dict[str, str] = {s: s for s in surfaces}

        for left, right in pairs:
            record = self.decide(left, right, types, contexts, ambiguous_surnames=contested)
            merged = record.rule in STRONG_RULES or record.rule in {
                "fuzzy_high",
                "embedding",
                "judge",
            }
            if not merged:
                report.rejected.append(record)
                MERGES.labels(rule=record.rule, outcome="rejected").inc()
                continue

            if record.rule not in STRONG_RULES:
                # Transitivity guard: a weak rule may not chain two clusters
                # whose representatives are themselves dissimilar.
                rep_left = representative[union.find(left)]
                rep_right = representative[union.find(right)]
                chained = float(
                    fuzz.token_set_ratio(normalise_name(rep_left), normalise_name(rep_right))
                )
                if chained < self._s.fuzzy_reject:
                    blocked = MergeRecord(
                        left,
                        right,
                        "transitivity_guard",
                        chained,
                        f"would chain {rep_left!r} to {rep_right!r}",
                    )
                    report.rejected.append(blocked)
                    MERGES.labels(rule="transitivity_guard", outcome="rejected").inc()
                    continue

            if union.union(left, right):
                root = union.find(left)
                representative[root] = self._pick_canonical(
                    [
                        representative[union.find(left)],
                        representative[union.find(right)],
                        left,
                        right,
                    ],
                    by_surface,
                )
            report.merges.append(record)
            MERGES.labels(rule=record.rule, outcome="merged").inc()

        for root, members in sorted(union.groups().items()):
            canonical = self._pick_canonical(members, by_surface)
            entity = Entity.make(
                name=canonical,
                type=types.get(canonical, types.get(root, EntityType.OTHER)),
                description=contexts.get(canonical, ""),
            )
            for member in sorted(members):
                for mention in by_surface[member]:
                    entity.mention_ids.append(mention.mention_id)
                    if mention.chunk_id not in entity.chunk_ids:
                        entity.chunk_ids.append(mention.chunk_id)
                    if mention.doc_id not in entity.doc_ids:
                        entity.doc_ids.append(mention.doc_id)
                if member != canonical:
                    entity.aliases.append(member)
                report.surface_to_entity[member] = entity.entity_id
            report.entities.append(entity)

        report.judge_calls = sum(1 for m in report.merges if m.rule.startswith("judge"))
        log.info(
            "resolution_complete",
            surfaces=len(surfaces),
            entities=len(report.entities),
            candidate_pairs=len(pairs),
            merges=len(report.merges),
        )
        return report

    @staticmethod
    def _context_for(surface: str, mentions: list[Mention]) -> str:
        """The text used for embedding comparison and as the entity description.

        The longest available description, falling back to the name. Longest
        rather than first because descriptions are extracted opportunistically
        and most mentions carry none; the one informative appositive in the
        corpus is the one worth keeping.
        """
        descriptions = [m.description for m in mentions if m.description]
        best = max(descriptions, key=len) if descriptions else ""
        return f"{surface}: {best}" if best else surface

    @staticmethod
    def _pick_canonical(members: list[str], by_surface: dict[str, list[Mention]]) -> str:
        """Choose the cluster's canonical name.

        Not simply the most frequent surface: in news prose the short form
        ("ACA", "Vance") is often the most frequent, and a graph whose nodes
        are labelled with abbreviations is much harder to read and to link
        against. Not simply the longest either, since a one-off malformed
        surface would win.

        The rule: among surfaces with at least a quarter of the cluster's peak
        support, take the longest. That keeps the full form while requiring it
        to be attested more than once.
        """
        unique = sorted(set(members))
        support = {s: len(by_surface.get(s, [])) for s in unique}
        peak = max(support.values(), default=0)
        eligible = [s for s in unique if support[s] >= max(1, peak * 0.25)] or unique
        return max(eligible, key=lambda s: (len(s), support[s], s))
