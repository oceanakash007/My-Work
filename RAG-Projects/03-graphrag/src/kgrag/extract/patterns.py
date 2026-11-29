"""The deterministic pattern extractor.

This is a real, if narrow, information-extraction system, not a placeholder. It
exists so that the quickstart, the test suite and CI build the *same* graph
every time with no API key and no model download -- which in turn is what makes
it possible to assert exact graph structure in tests, and to measure the LLM
extractor against something rather than against nothing.

Its scope is news-style English prose: declarative sentences, appositive
descriptions, and a closed set of business relations. It does not do nested
clauses, cross-sentence coreference beyond the two cases below, or any
language other than English. ARCHITECTURE.md states this in the same terms,
because a baseline whose limits are hidden is worse than no baseline.

Three design decisions carry most of the quality:

**1. Typing is corpus-wide, not per-mention.**
A first pass collects *typed evidence* for each surface form across every
chunk, and a second pass assigns each mention the consensus type. "Helion
Dynamics" is typed ORGANISATION everywhere because one sentence somewhere says
"the chief executive of Helion Dynamics", even though most of its mentions
carry no local cue at all. Per-mention typing produces the same entity with
three different types, which then fails to merge because resolution blocks on
type -- a failure that looks like a resolution bug and is actually a typing
bug.

**2. Relations are read from the gap between ADJACENT entity spans.**
Given "Helion Dynamics manufactures the Aurora-7 at the Ridgeport
Gigafactory", the adjacent pairs are (Helion Dynamics, Aurora-7) and
(Aurora-7, Ridgeport Gigafactory). Allowing non-adjacent pairs would also
offer (Helion Dynamics, Ridgeport Gigafactory) whose gap still contains
"manufactures", yielding the confident falsehood that Helion manufactures a
building. Adjacency is the precision/recall dial of this extractor: it costs
genuine long-distance relations and buys a large reduction in exactly this
class of error.

**3. Two narrow coreference rules, and no more.**
"The company said X" resolves to the document's primary organisation, and a
bare surname resolves to a full name seen earlier in the same document. Both
are high-precision in news prose. Anything more ambitious -- pronouns,
bridging, ellipsis -- is where rule-based coreference starts inventing edges,
so it is left to the LLM extractor.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from itertools import pairwise

from kgrag.models import Chunk, EntityType, ExtractionResult, Mention, RawTriple
from kgrag.textutils import proper_noun_spans, split_sentences

# --------------------------------------------------------------------------- #
# type evidence
# --------------------------------------------------------------------------- #

ORG_SUFFIX = re.compile(
    r"\b(Inc|Corp|Corporation|Ltd|PLC|LLC|GmbH|AG|SA|NV|Company|Holdings|Group|Partners|"
    r"Dynamics|Motors|Minerals|Compute|Silicon|Systems|Labs|Laboratories|Technologies|"
    r"Therapeutics|Bio|Pharma|Bank|Authority|Council|Commission|Agency|Board|Institute|"
    r"Foundation|Ventures|Capital|Industries|Energy|Networks|AI)\b"
)

FACILITY_WORD = re.compile(
    r"\b(Gigafactory|Factory|Refinery|Mine|Plant|Campus|Cluster|Datacenter|Datacentre|"
    r"Facility|Terminal|Depot|Works|Yard|Port)\b",
    re.IGNORECASE,
)

REGULATION_WORD = re.compile(r"\b(Act|Directive|Regulation|Standard|Code|Rule|Treaty)\b")

# A product code: "Aurora-7", "VB-114", "GGC-441", "X-90". Distinguishing a
# product code from a standard number is done by the appositive, not here.
CODE_LIKE = re.compile(r"^(?:[A-Z][A-Za-z]*|[A-Z]{2,})[-–]\d+[A-Za-z]?$")

HONORIFIC = re.compile(r"\b(Mr|Mrs|Ms|Dr|Prof|Sir|Dame)\.?\s*$")

ROLE_WORDS = (
    "chief executive",
    "chief executive officer",
    "ceo",
    "chief operating officer",
    "chief financial officer",
    "chief technology officer",
    "commissioner",
    "chair",
    "chairman",
    "chairwoman",
    "president",
    "director",
    "head",
    "founder",
)

ROLE_PREDICATE = {
    "chief executive": "CHIEF_EXECUTIVE_OF",
    "chief executive officer": "CHIEF_EXECUTIVE_OF",
    "ceo": "CHIEF_EXECUTIVE_OF",
    "chief operating officer": "CHIEF_OPERATING_OFFICER_OF",
    "chief financial officer": "CHIEF_FINANCIAL_OFFICER_OF",
    "chief technology officer": "CHIEF_TECHNOLOGY_OFFICER_OF",
    "commissioner": "COMMISSIONER_OF",
    "chair": "CHAIR_OF",
    "chairman": "CHAIR_OF",
    "chairwoman": "CHAIR_OF",
    "president": "PRESIDENT_OF",
    "director": "DIRECTOR_OF",
    "head": "HEAD_OF",
    "founder": "FOUNDER_OF",
}

_ROLE_ALT = "|".join(sorted((re.escape(r) for r in ROLE_WORDS), key=len, reverse=True))

# Nouns that, in an appositive, identify what kind of thing the entity is.
ORG_NOUNS = re.compile(
    r"\b(company|manufacturer|maker|operator|developer|supplier|refiner|regulator|"
    r"body|firm|producer|retailer|insurer|lender|startup|laboratory|consultancy)\b",
    re.IGNORECASE,
)
PRODUCT_NOUNS = re.compile(
    r"\b(cell|model|product|vehicle|device|platform|candidate|drug|therapy|chip|"
    r"accelerator|battery|cluster|software|service|pack)\b",
    re.IGNORECASE,
)
EVENT_NOUNS = re.compile(r"\b(trial|study|programme|program|review|inquiry|round)\b", re.IGNORECASE)
REG_NOUNS = re.compile(r"\b(standard|act|regulation|rule|directive|requirement)\b", re.IGNORECASE)


@dataclass
class TypeEvidence:
    """Accumulated, weighted votes for one surface form's type."""

    scores: dict[EntityType, float] = field(default_factory=lambda: defaultdict(float))

    def add(self, entity_type: EntityType, weight: float) -> None:
        self.scores[entity_type] += weight

    def best(self) -> EntityType:
        if not self.scores:
            return EntityType.OTHER
        top = max(self.scores.values())
        # Ties are broken by a fixed priority rather than by dict order, so the
        # build is reproducible. ORGANISATION first because in a business
        # corpus a tie between ORGANISATION and anything else is almost always
        # an organisation that happens to share a word with a place.
        priority = [
            EntityType.ORGANISATION,
            EntityType.PERSON,
            EntityType.REGULATION,
            EntityType.PRODUCT,
            EntityType.FACILITY,
            EntityType.EVENT,
            EntityType.LOCATION,
            EntityType.OTHER,
        ]
        for candidate in priority:
            if self.scores.get(candidate, 0.0) == top:
                return candidate
        return EntityType.OTHER  # pragma: no cover - unreachable


# --------------------------------------------------------------------------- #
# relation rules
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class GapRule:
    """A relation read from the text BETWEEN two adjacent entity spans.

    ``reverse`` marks the passive forms: in "the Meridian cluster operated by
    Sable Compute" the left span is the object, not the subject.

    ``subject_types`` is the second precision lever after adjacency, and it
    closes a failure adjacency cannot. "Sable Compute is installing 400
    megawatt-hours of storage at the Fellgate campus using Helion Dynamics
    cells" puts *Fellgate* immediately before "using", so the adjacent pair is
    (Fellgate, Helion Dynamics) and the extractor cheerfully records that a
    town uses a battery company. Requiring the subject of a commercial verb to
    be an organisation drops it. The constraint is applied after the
    corpus-wide typing pass, so it has the consensus type to work with rather
    than a local guess.

    ``right_suffix``, when set, must also match the text immediately following
    the right-hand span. It exists for the possessive genitive -- "VB-114 is
    Verano Bio's lead candidate" -- where the evidence that makes the relation
    readable sits past the object, not between the two spans.
    """

    pattern: re.Pattern[str]
    predicate: str
    reverse: bool = False
    confidence: float = 0.9
    subject_types: frozenset[EntityType] | None = None
    right_suffix: re.Pattern[str] | None = None


# Verbs of commerce and control: whoever supplies, buys, operates or invests is
# an organisation or a person, never a place, a product or a regulation.
ACTOR = frozenset({EntityType.ORGANISATION, EntityType.PERSON})


# Common-noun heads that belong to the entity on the LEFT of the gap but that
# the span detector cannot see, because they are lowercase: "the Meridian
# *cluster* operated by Sable Compute", "Aurora-7 *cells* supplied by Helion".
# Allowing a gap to open with one of these is what lets the rule reach the verb.
# It is a closed list rather than "any one or two lowercase words" on purpose:
# the open version turns ", said the " and " and on a second paint line at the "
# into rule matches, and every one of those is a fabricated edge.
_HEAD_NOUN = (
    r"(?:(?:cluster|clusters|campus|cell|cells|pack|plant|refinery|mine|factory|"
    r"gigafactory|trial|study|act|standard|model|models|software|vehicle|product|"
    r"licence|license|agreement|contract|facility|site|division|unit|board|committee|"
    r"expansion|installation|programme|program|results?|part|parts|accelerator|"
    r"accelerators|cathode|stack)\s+)?"
)
# Adverbs that sit between a subject and its verb and would otherwise break the
# left anchor: "Northwind Motors *also* licenses ... from Orinoco AI".
_ADVERB = r"(?:(?:also|now|currently|recently|already|separately|deliberately|first)\s+)?"
# A possessive left behind by the span detector: it strips "'s" from the
# surface form, so the gap after "Anvil Silicon's" begins with "'s".
_POSSESSIVE_GAP = r"(?:['\u2019]s?\s*)?"


def _gap(expr: str) -> re.Pattern[str]:
    # Every gap pattern is anchored at both ends. An unanchored pattern matches
    # a verb buried in the middle of a long gap and attaches it to spans it has
    # nothing to do with -- the single largest source of wrong edges in a
    # pattern extractor.
    # `expr` is wrapped in a non-capturing group. Without it, an alternation at
    # the top level of `expr` -- "supplies?|supplied|supplying" -- binds looser
    # than the anchors, so the compiled pattern reads as
    #     (^\W*...supplies?) | (supplied) | (supplying\W*$)
    # and the middle branch matches a bare "supplied" ANYWHERE in the gap. That
    # silently defeated both anchors and the rule ordering: the active rule
    # fired on the passive sentence "Aurora-7 cells supplied by Helion
    # Dynamics", and the graph recorded that the battery cell supplies the
    # company that makes it. Every rule using an alternation was affected.
    return re.compile(rf"^\W*{_POSSESSIVE_GAP}{_HEAD_NOUN}{_ADVERB}(?:{expr})\W*$", re.IGNORECASE)


GAP_RULES: tuple[GapRule, ...] = (
    # Ordered by specificity: the first match wins, so every passive form must
    # precede the active form it would otherwise be swallowed by.
    # --- roles (person -> organisation) ---
    GapRule(
        _gap(rf"(?:,\s*)?(?:the\s+)?(?:{_ROLE_ALT})\s+of(?:\s+the)?"),
        "__ROLE__",
        confidence=0.95,
        subject_types=frozenset({EntityType.PERSON}),
    ),
    GapRule(
        _gap(rf"(?:is|was|became|has been)\s+(?:the\s+|a\s+)?(?:{_ROLE_ALT})\s+of(?:\s+the)?"),
        "__ROLE__",
        confidence=0.95,
        subject_types=frozenset({EntityType.PERSON}),
    ),
    GapRule(
        _gap(
            rf"(?:,\s*)?(?:who|which)\s+(?:is|was|became)\s+(?:the\s+)?(?:{_ROLE_ALT})"
            rf"\s+of(?:\s+the)?"
        ),
        "__ROLE__",
        confidence=0.9,
        subject_types=frozenset({EntityType.PERSON}),
    ),
    # --- location / seat ---
    GapRule(
        _gap(r"(?:,\s*)?(?:is\s+|was\s+)?(?:an?\s+)?[^,;]{0,70}?headquartered\s+in"),
        "HEADQUARTERED_IN",
        subject_types=ACTOR,
    ),
    GapRule(
        _gap(r"(?:,\s*)?(?:is\s+)?(?:an?\s+)?[^,;]{0,70}?based\s+in"),
        "HEADQUARTERED_IN",
        subject_types=ACTOR,
    ),
    # --- supply chain (passive before active) ---
    GapRule(_gap(r"supplied\s+by"), "SUPPLIES", reverse=True),
    GapRule(
        _gap(r"(?:supplies|supply|supplied|supplying)[^;]{0,40}?to"),
        "SUPPLIES",
        subject_types=ACTOR,
    ),
    GapRule(_gap(r"(?:sells|sold|selling)[^;]{0,40}?to"), "SUPPLIES", subject_types=ACTOR),
    GapRule(_gap(r"(?:supplies|supply|supplied|supplying)"), "SUPPLIES", subject_types=ACTOR),
    GapRule(
        _gap(r"(?:buys|buy|bought|purchases|purchase|purchased|sources|sourced)[^;]{0,40}?from"),
        "BUYS_FROM",
        subject_types=ACTOR,
    ),
    GapRule(
        _gap(r"(?:rents|rent|rented|leases|lease|leased)[^;]{0,40}?from"),
        "RENTS_FROM",
        subject_types=ACTOR,
    ),
    GapRule(_gap(r"(?:built|made|assembled|composed)\s+from"), "MADE_FROM"),
    # --- production ---
    GapRule(
        _gap(r"(?:made|manufactured|built|produced|designed|developed)\s+by"),
        "MANUFACTURES",
        reverse=True,
    ),
    GapRule(_gap(r"operated\s+by"), "OPERATES", reverse=True),
    GapRule(
        _gap(
            r"(?:manufactures|manufacture|makes|make|produces|produce|builds|build|built|"
            r"assembles|assemble|designs|design|develops|develop|developed)"
            r"(?:\s+(?:the|its|a|an))?"
        ),
        "MANUFACTURES",
        subject_types=ACTOR,
    ),
    GapRule(
        _gap(r"(?:operates|operate|operated|runs|run)(?:\s+(?:the|its))?"),
        "OPERATES",
        subject_types=ACTOR,
    ),
    # --- commercial agreements ---
    GapRule(
        _gap(r"(?:signed|signs|has signed|agreed)[^;]{0,60}?with"),
        "AGREEMENT_WITH",
        subject_types=ACTOR,
    ),
    GapRule(
        _gap(r"(?:licences|licenses|licence|license|licensed|licenced)[^;]{0,40}?from"),
        "LICENSES_FROM",
        subject_types=ACTOR,
    ),
    # Bare "X licenses Y" is genuinely ambiguous in English -- it is used for
    # both licensor and licensee -- and this corpus, like most business prose,
    # means the licensee. The predicate is therefore LICENSES ("operates under
    # licence to use"), not LICENSES_TO, because asserting a direction the text
    # does not carry is worse than recording the weaker true statement.
    GapRule(
        _gap(r"(?:licences|licenses|licence|license|licensed|licenced)(?:\s+(?:the|its))?"),
        "LICENSES",
        subject_types=ACTOR,
    ),
    GapRule(
        _gap(r"(?:acquires|acquire|acquired)"), "ACQUIRED", confidence=0.85, subject_types=ACTOR
    ),
    GapRule(
        _gap(r"(?:uses|use|used|using)(?:\s+(?:the|its))?"),
        "USES",
        confidence=0.75,
        subject_types=ACTOR,
    ),
    GapRule(
        _gap(r"(?:trains|train|trained|training)[^;]{0,40}?on(?:\s+the)?"),
        "TRAINS_ON",
        subject_types=ACTOR,
    ),
    GapRule(_gap(r"[^;]{0,45}?(?:is|was|are)\s+(?:an?\s+)?member\s+of(?:\s+the)?"), "MEMBER_OF"),
    GapRule(_gap(r"reports?\s+to"), "REPORTS_TO"),
    # --- regulation ---
    GapRule(_gap(r"administered\s+by"), "ADMINISTERS", reverse=True),
    GapRule(
        _gap(r"(?:has\s+been\s+|was\s+|were\s+)?asked\s+by(?:\s+the)?"),
        "REQUESTED_FROM",
        reverse=True,
        confidence=0.85,
    ),
    GapRule(
        _gap(r"(?:reviews|review|reviewed|is reviewing)(?:\s+the)?"),
        "REVIEWS",
        subject_types=ACTOR,
    ),
    GapRule(
        _gap(r"(?:administers|administer|administered|enforces|enforce)(?:\s+the)?"),
        "ADMINISTERS",
        subject_types=ACTOR,
    ),
    GapRule(
        _gap(r"(?:asked|requested|has asked|required)(?:\s+the)?"),
        "REQUESTED_FROM",
        confidence=0.8,
        subject_types=ACTOR,
    ),
    GapRule(_gap(r"(?:must|will|has to)\s+certify\s+against"), "CERTIFIES_AGAINST"),
    GapRule(_gap(r"(?:is|was|are)\s+(?:subject|governed)\s+(?:to|by)"), "GOVERNED_BY"),
    # "The Atlantic Commerce Authority reviews Calder Minerals under the
    # Critical Materials Act" -- the statute is the authority for the action,
    # and this is the only construction in which it ever attaches to a company.
    GapRule(_gap(r"under(?:\s+the)?"), "GOVERNED_BY", confidence=0.75),
    # --- people moving between organisations ---
    GapRule(
        _gap(r"(?:spent|worked)[^;]{0,40}?(?:years\s+)?at"),
        "FORMERLY_AT",
        confidence=0.8,
        subject_types=frozenset({EntityType.PERSON}),
    ),
    GapRule(
        _gap(r"(?:joined|joins|left|leaves)(?:\s+the)?"),
        "MOVED_BETWEEN",
        confidence=0.7,
        subject_types=frozenset({EntityType.PERSON}),
    ),
    # --- launches, money, studies ---
    GapRule(
        _gap(
            r"(?:introduced|introduces|unveiled|unveils|launched|launches|released|releases|"
            r"announced|announces|published|publishes|opened orders for)(?:\s+(?:the|its|a|an))?"
        ),
        "LAUNCHED",
        subject_types=ACTOR,
    ),
    GapRule(
        _gap(r"(?:financed|funded|paid for)(?:\s+(?:the|its))?"), "FINANCED", subject_types=ACTOR
    ),
    GapRule(
        _gap(r"(?:has\s+)?(?:reserved|reserves)[^;]{0,30}?(?:of\s+)?(?:the\s+)?"),
        "RESERVED_CAPACITY_ON",
        subject_types=ACTOR,
    ),
    GapRule(
        # `[^;]` rather than `[^.]`: every amount in this corpus is of the form
        # "4.2 billion dollars", and a class excluding "." can never cross it.
        # Sentence boundaries are handled by the caller, so no full stop remains.
        _gap(
            r"(?:plans to spend|will spend|spends|spend|spent|is spending)[^;]{0,70}?"
            r"\b(?:on|at|for|expanding)\b[^;]{0,25}"
        ),
        "INVESTS_IN",
        confidence=0.75,
        subject_types=ACTOR,
    ),
    GapRule(
        _gap(r"employs[^;]{0,40}?\bat\b(?:\s+(?:the|its))?"),
        "LOCATED_AT",
        confidence=0.7,
        subject_types=ACTOR,
    ),
    GapRule(
        _gap(r"[^;]{0,25}?(?:commitment|obligation|exposure|payment)s?\s+to(?:\s+the)?"),
        "AGREEMENT_WITH",
        confidence=0.7,
        subject_types=ACTOR,
    ),
    GapRule(_gap(r"(?:trials?|study|studies|programmes?)\s+of"), "STUDIES", confidence=0.85),
    # The possessive genitive: "VB-114 is Verano Bio's lead candidate".
    GapRule(
        _gap(r"(?:is|was|remains|became)"),
        "OWNS",
        reverse=True,
        confidence=0.8,
        right_suffix=re.compile(r"^['\u2019]s\s+\w+"),
    ),
    GapRule(_gap(r"(?:at|in)\s+(?:its|the)?"), "LOCATED_AT", confidence=0.65),
)


# Appositive description: "X, a battery manufacturer based in Ridgeport, said".
# Possessive determiners are included because the corpus is full of "Tidewell,
# its first commercial product" -- the construction that most often carries the
# only type cue a product ever gets.
_DET = r"(?:an?|the|its|his|her|their)"
APPOSITIVE = re.compile(rf",\s*{_DET}\s+([^,.;]{{4,120}})")
IS_A = re.compile(rf"\s+(?:is|was)\s+{_DET}\s+([^,.;]{{4,120}})")

# Verbs whose direct object is, in this corpus, reliably a product. This is the
# only cue many product names ever get: "opened orders for the Drift" is the
# entire type evidence for the Drift, because the name never appears next to
# the word "vehicle".
PRODUCT_OBJECT_CUE = re.compile(
    r"\b(?:manufactures?|makes?|builds?|assembles?|designs?|sells?|licen[sc]es?|launch(?:ed|es)?|"
    r"unveil(?:ed|s)?|introduc(?:ed|es)?|approval for|approved for|orders for|deliveries of)\s+"
    r"(?:the\s+|its\s+|a\s+|an\s+)?$",
    re.IGNORECASE,
)
PLACE_PREPOSITION = re.compile(r"\b(?:in|from|outside|across|near|throughout)\s+$", re.IGNORECASE)

THE_COMPANY = re.compile(r"^(?:The company|The firm|The group|It)\b", re.IGNORECASE)


# --------------------------------------------------------------------------- #
# extractor
# --------------------------------------------------------------------------- #


@dataclass
class _SpanHit:
    surface: str
    start: int
    width: int
    # `width` is kept separately from `len(surface)` for one reason: the
    # synthetic "the company" span is zero-width (it occupies no characters of
    # the sentence), and the surname-canonicalised spans have a surface longer
    # than the text they cover. Deriving the gap from `len(surface)` gets both
    # cases wrong, and the failure is silent -- the gap simply starts a few
    # characters into the wrong place and no rule matches.

    @property
    def end(self) -> int:
        return self.start + self.width


class PatternExtractor:
    """Two-pass, corpus-wide, deterministic extractor.

    Usage is deliberately batch-shaped -- ``extract_corpus`` takes every chunk
    at once -- because pass one needs the whole corpus before pass two can type
    anything. A streaming per-chunk interface would look more convenient and
    would silently lose the consensus typing that makes this work.
    """

    name = "pattern-v1"

    def __init__(self, min_confidence: float = 0.3) -> None:
        self._min_confidence = min_confidence
        # Populated by pass one; consumed by the attestation filter at the end
        # of pass one and by nothing else.
        self._occurrences: dict[str, int] = {}

    # -- pass 1 ------------------------------------------------------------ #

    def _collect_type_evidence(self, chunks: list[Chunk]) -> dict[str, EntityType]:
        evidence: dict[str, TypeEvidence] = defaultdict(TypeEvidence)
        seen_in_doc: dict[str, set[str]] = defaultdict(set)
        occurrences: dict[str, int] = defaultdict(int)

        for chunk in chunks:
            body = self._body(chunk)
            for sentence in split_sentences(body):
                spans = proper_noun_spans(sentence)
                for surface, start in spans:
                    seen_in_doc[chunk.doc_id].add(surface)
                    occurrences[surface] += 1
                    ev = evidence[surface]

                    # -- intrinsic cues (weak but always available) --
                    if ORG_SUFFIX.search(surface):
                        ev.add(EntityType.ORGANISATION, 3.0)
                    if FACILITY_WORD.search(surface):
                        ev.add(EntityType.FACILITY, 3.5)
                    if REGULATION_WORD.search(surface):
                        ev.add(EntityType.REGULATION, 3.0)
                    if CODE_LIKE.match(surface):
                        ev.add(EntityType.PRODUCT, 2.0)
                    if len(surface.split()) in (2, 3) and all(
                        w[:1].isupper() and w.isalpha() for w in surface.split()
                    ):
                        # Weak: "Northwind Motors" also matches. Real person
                        # evidence comes from the role and speech cues below.
                        ev.add(EntityType.PERSON, 0.6)

                    after = sentence[start + len(surface) :]
                    before = sentence[:start]

                    # -- contextual cues (strong) --
                    if HONORIFIC.search(before):
                        ev.add(EntityType.PERSON, 4.0)
                    if re.match(rf"\s*,\s*(?:the\s+)?(?:{_ROLE_ALT})\b", after, re.IGNORECASE):
                        ev.add(EntityType.PERSON, 4.0)
                    if re.match(r"\s*,?\s*(?:said|says|told|added|declined|acknowledged)\b", after):
                        ev.add(EntityType.PERSON, 1.5)
                    if re.search(rf"(?:{_ROLE_ALT})\s+of\s*$", before, re.IGNORECASE):
                        ev.add(EntityType.ORGANISATION, 4.0)
                    if re.search(r"\b(?:headquartered|based)\s+in\s*$", before, re.IGNORECASE):
                        ev.add(EntityType.LOCATION, 4.0)
                    if PRODUCT_OBJECT_CUE.search(before):
                        ev.add(EntityType.PRODUCT, 2.5)
                    elif PLACE_PREPOSITION.search(before):
                        # Weak on purpose: "at Helion Dynamics" is a company,
                        # not a place, and must lose to the ORG_SUFFIX cue.
                        ev.add(EntityType.LOCATION, 1.2)
                    # The determiner alternation here MUST match the one in
                    # APPOSITIVE/IS_A. When it did not, "Tidewell, its first
                    # commercial product" never triggered the description
                    # lookup, the product got no strong type evidence, and the
                    # attestation filter then dropped it entirely.
                    if re.match(rf"\s*,\s*{_DET}\s+", after) or re.match(
                        rf"\s+(?:is|was)\s+{_DET}\s+", after
                    ):
                        desc = self._description_after(surface, sentence, start)
                        self._type_from_description(ev, desc)
                    # "the PHAROS-2 trial", "the Aurora-7 cell"
                    following = after.lstrip()
                    if EVENT_NOUNS.match(following):
                        ev.add(EntityType.EVENT, 2.5)
                    elif PRODUCT_NOUNS.match(following):
                        ev.add(EntityType.PRODUCT, 2.5)
                    elif FACILITY_WORD.match(following):
                        ev.add(EntityType.FACILITY, 2.0)

            # A dateline is the leading all-caps token of the document body.
            first = body.lstrip().split(" —")[0].split(" --")[0].strip()
            if first and first.isupper() and 2 < len(first) < 40 and first.isalpha():
                evidence[first.title()].add(EntityType.LOCATION, 3.0)

        # Propagate person evidence from a full name to its bare surname.
        # News prose introduces "Elena Marchetti" once and then writes
        # "Marchetti" for the rest of the corpus; without this the surname
        # accumulates no evidence of its own, is typed OTHER, and then fails to
        # merge with the full name because resolution blocks on type. The
        # failure presents as an entity-resolution bug and is a typing bug.
        resolved = {surface: ev.best() for surface, ev in evidence.items()}
        for surface, entity_type in list(resolved.items()):
            parts = surface.split()
            if entity_type is EntityType.PERSON and len(parts) >= 2:
                evidence[parts[-1]].add(EntityType.PERSON, 3.0)

        self._occurrences = dict(occurrences)
        final = {surface: ev.best() for surface, ev in evidence.items()}

        # Drop weakly-attested single-token spans.
        #
        # A lone capitalised word mid-sentence is usually a name, but sometimes
        # it is an adjective ("a European vehicle manufacturer") or a passing
        # mention that carries no relation ("outside China"). Each one becomes
        # an isolated node: it never participates in a relation, it lands in
        # its own singleton community, and it drags down every structural
        # statistic operators read to judge whether the graph is healthy --
        # isolated-entity count, mean degree, largest-component fraction.
        #
        # The filter is a minimum-attestation rule rather than a stop list,
        # because stop lists do not transfer to the next corpus. A single-token
        # alphabetic span needs either two occurrences or a strong type cue to
        # earn a node; multi-token names and code-like names ("VB-114") are
        # exempt, since those are never accidental.
        keep: dict[str, EntityType] = {}
        for surface, entity_type in final.items():
            single_word = " " not in surface and surface.isalpha()
            strong = max(evidence[surface].scores.values(), default=0.0) >= 3.0
            if single_word and not strong and self._occurrences.get(surface, 0) < 2:
                continue
            keep[surface] = entity_type
        return keep

    @staticmethod
    def _description_after(surface: str, sentence: str, start: int) -> str:
        tail = sentence[start + len(surface) :]
        match = APPOSITIVE.match(tail) or IS_A.match(tail)
        return match.group(1).strip() if match else ""

    @staticmethod
    def _type_from_description(ev: TypeEvidence, description: str) -> None:
        if not description:
            return
        if ORG_NOUNS.search(description):
            ev.add(EntityType.ORGANISATION, 4.0)
        if REG_NOUNS.search(description):
            ev.add(EntityType.REGULATION, 3.5)
        if PRODUCT_NOUNS.search(description):
            ev.add(EntityType.PRODUCT, 3.0)
        if EVENT_NOUNS.search(description):
            ev.add(EntityType.EVENT, 2.5)
        if re.search(rf"\b(?:{_ROLE_ALT})\b", description, re.IGNORECASE):
            ev.add(EntityType.PERSON, 4.0)

    # -- pass 2 ------------------------------------------------------------ #

    @staticmethod
    def _body(chunk: Chunk) -> str:
        """Chunk text minus the prefixed headline.

        The headline is kept out of extraction (it is compressed, verbless and
        a reliable source of wrong triples) but is used to seed the primary
        organisation for "the company" resolution.
        """
        return chunk.text.split("\n\n", 1)[-1] if "\n\n" in chunk.text else chunk.text

    def extract_corpus(self, chunks: list[Chunk]) -> list[ExtractionResult]:
        types = self._collect_type_evidence(chunks)
        return [self._extract_chunk(chunk, types) for chunk in chunks]

    def _primary_org(self, chunk: Chunk, types: dict[str, EntityType]) -> str:
        """The organisation "the company" refers to in this chunk.

        The headline's first organisation, falling back to the body's first.
        In news prose the headline subject is the document's subject with very
        high reliability, and using it means the rule still fires in a chunk
        whose own first organisation is somebody else's.
        """
        headline = chunk.title or (chunk.text.split("\n\n", 1)[0] if "\n\n" in chunk.text else "")
        for source in (headline, self._body(chunk)):
            for surface, _ in proper_noun_spans(source):
                if types.get(surface) == EntityType.ORGANISATION:
                    return surface
        return ""

    @staticmethod
    def _surname_map(spans: list[tuple[str, int]], types: dict[str, EntityType]) -> dict[str, str]:
        """Bare surname -> full name, for people seen in this chunk.

        High precision in news prose, which introduces a person with a full
        name and thereafter uses the surname alone. It is restricted to the
        chunk rather than the document so that a surname shared by two people
        in different parts of a long document cannot cross-contaminate.
        """
        out: dict[str, str] = {}
        for surface, _ in spans:
            parts = surface.split()
            if len(parts) >= 2 and types.get(surface) == EntityType.PERSON:
                out.setdefault(parts[-1], surface)
        return out

    def _extract_chunk(self, chunk: Chunk, types: dict[str, EntityType]) -> ExtractionResult:
        body = self._body(chunk)
        sentences = split_sentences(body)
        all_spans = [s for sentence in sentences for s in proper_noun_spans(sentence)]
        surnames = self._surname_map(all_spans, types)
        primary = self._primary_org(chunk, types)

        mentions: dict[str, Mention] = {}
        triples: dict[tuple[str, str, str], RawTriple] = {}

        for sentence in sentences:
            hits: list[_SpanHit] = []

            # "The company said ..." -> treat the primary organisation as a
            # zero-width span at position 0, so the ordinary gap rules apply.
            company_match = THE_COMPANY.match(sentence)
            if primary and company_match:
                # Zero-width: the gap to the next span must start where "The
                # company" ends, not where the substituted name would end.
                hits.append(_SpanHit(primary, company_match.end(), 0))
                offset = company_match.end()
            else:
                offset = 0

            for surface, start in proper_noun_spans(sentence):
                if start < offset:
                    continue
                canonical = surnames.get(surface, surface) if " " not in surface else surface
                hits.append(_SpanHit(canonical, start, len(surface)))

                if canonical not in types and surface not in types:
                    continue  # filtered out in pass one as weakly attested
                entity_type = types.get(canonical, types.get(surface, EntityType.OTHER))
                description = self._description_after(surface, sentence, start)
                key = f"{canonical}@{start}"
                if key not in mentions:
                    mentions[key] = Mention.make(
                        surface=canonical,
                        type=entity_type,
                        chunk_id=chunk.chunk_id,
                        doc_id=chunk.doc_id,
                        description=description,
                        start=start,
                    )

            self._relations_from_sentence(sentence, hits, types, chunk, triples)

        if not triples:
            from kgrag.telemetry import EXTRACTION_EMPTY  # noqa: PLC0415 - avoid import cycle

            EXTRACTION_EMPTY.labels(extractor=self.name).inc()

        return ExtractionResult(
            chunk_id=chunk.chunk_id,
            mentions=tuple(mentions.values()),
            triples=tuple(triples.values()),
            extractor=self.name,
        )

    def _relations_from_sentence(
        self,
        sentence: str,
        hits: list[_SpanHit],
        types: dict[str, EntityType],
        chunk: Chunk,
        out: dict[tuple[str, str, str], RawTriple],
    ) -> None:
        # Collapse runs of the same surface so adjacency looks through a
        # repeated name ("Helion Dynamics ... Helion Dynamics has signed").
        ordered: list[_SpanHit] = []
        for hit in hits:
            if not ordered or ordered[-1].surface != hit.surface:
                ordered.append(hit)

        for left, right in pairwise(ordered):
            if left.surface == right.surface:
                continue
            gap = sentence[left.end : right.start]
            if len(gap) > 90:
                # A very long gap is a different clause. The rules are anchored
                # so most would not match anyway; this is a cheap guard that
                # also keeps the regex work bounded.
                continue

            for rule in GAP_RULES:
                if not rule.pattern.match(gap):
                    continue
                if rule.right_suffix is not None and not rule.right_suffix.match(
                    sentence[right.start + len(right.surface) :]
                ):
                    continue
                subject, obj = (
                    (right.surface, left.surface) if rule.reverse else (left.surface, right.surface)
                )
                if rule.subject_types is not None and (
                    types.get(subject, EntityType.OTHER) not in rule.subject_types
                ):
                    # `continue`, not `break`: a later, less specific rule may
                    # legitimately match this same gap with a different subject
                    # constraint. Breaking here would silently suppress it.
                    continue
                predicate = rule.predicate
                if predicate == "__ROLE__":
                    predicate = self._role_predicate(gap)
                if rule.confidence < self._min_confidence:
                    break
                key = (subject, predicate, obj)
                if key not in out:
                    out[key] = RawTriple(
                        subject=subject,
                        predicate=predicate,
                        object=obj,
                        description=sentence.strip()[:280],
                        chunk_id=chunk.chunk_id,
                        doc_id=chunk.doc_id,
                        confidence=rule.confidence,
                    )
                break  # first matching rule wins; rules are ordered by specificity

    @staticmethod
    def _role_predicate(gap: str) -> str:
        lowered = gap.lower()
        # Longest role name first, so "chief executive officer" is not matched
        # as "chief executive" and "chief operating officer" is not matched as
        # a bare "officer".
        for role in sorted(ROLE_WORDS, key=len, reverse=True):
            if role in lowered:
                return ROLE_PREDICATE[role]
        return "AFFILIATED_WITH"
