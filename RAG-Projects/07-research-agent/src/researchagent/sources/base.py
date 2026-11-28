"""What a source type has to provide, and how sources get their citation label.

Two ideas live here.

**A connector is search *and* fetch, never one of them.** The prompt is
explicit that the agent must read full sources rather than reason over
search-result snippets, and the way that requirement rots is by a connector
that returns a snippet-rich `SearchHit` and leaves `fetch` as an afterthought.
Splitting the protocol into the two calls makes the reading step visible in
every implementation and in every test.

**Citation labels are allocated centrally.** `S1`, `S2`, `S3` are assigned by
the registry on first sight of a source, so the same paper found twice — by two
sub-questions, or by both the academic and the web connector — is one entry in
the bibliography with one label. Letting each connector mint its own labels is
how a report ends up citing `[S4]` and `[S11]` for the same document.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Protocol, runtime_checkable

from researchagent.models import Document, SearchHit, SourceKind, SourceRef
from researchagent.textutils import stems


@runtime_checkable
class SourceConnector(Protocol):
    """One place the agent can look for evidence."""

    @property
    def kind(self) -> SourceKind:
        """The source kind this connector contributes to the plan's mix."""
        ...

    @property
    def name(self) -> str:
        """Operator-facing name, used in logs, traces and `ra sources`."""
        ...

    def search(self, query: str, limit: int) -> list[SearchHit]:
        """Candidates, cheapest first. Must not read full documents."""
        ...

    def fetch(self, ref: SourceRef) -> Document | None:
        """Read one candidate in full. `None` when it could not be read."""
        ...


class SourceRegistry:
    """Allocates the citation labels and keeps the bibliography.

    Keyed on `SourceRef.key` — the provider's stable identifier — rather than
    on the display label, so a source rediscovered under a different search
    query resolves to the label it already has.
    """

    def __init__(self, prefix: str = "S") -> None:
        self._prefix = prefix
        self._by_key: dict[str, SourceRef] = {}
        self._order: list[str] = []

    def __len__(self) -> int:
        return len(self._order)

    @property
    def refs(self) -> list[SourceRef]:
        """The bibliography, in the order the sources were first seen."""
        return [self._by_key[key] for key in self._order]

    def label(self, ref: SourceRef) -> SourceRef:
        """Return `ref` carrying its citation label, allocating one if new."""
        key = ref.key or ref.url or ref.title
        existing = self._by_key.get(key)
        if existing is not None:
            return existing
        labelled = ref.model_copy(update={"source_id": f"{self._prefix}{len(self._order) + 1}", "key": key})
        self._by_key[key] = labelled
        self._order.append(key)
        return labelled

    def get(self, source_id: str) -> SourceRef | None:
        return next((ref for ref in self._by_key.values() if ref.source_id == source_id), None)

    def by_key(self, key: str) -> SourceRef | None:
        return self._by_key.get(key)

    def known(self, ref: SourceRef) -> bool:
        return (ref.key or ref.url or ref.title) in self._by_key


# --------------------------------------------------------------------------- #
# offline ranking
# --------------------------------------------------------------------------- #

_K1 = 1.2
_B = 0.6


class Bm25Index:
    """A small BM25 over short metadata records.

    Used by the offline connectors to rank library entries against a query.
    BM25 rather than plain overlap because the library is small and topical:
    with eighteen sources, the word "evaluation" appears in most of them and
    must not be what decides a ranking, which is exactly the job of the inverse
    document frequency term.
    """

    def __init__(self, documents: dict[str, str]) -> None:
        self._tokens = {key: stems(text) for key, text in documents.items()}
        self._freqs = {key: Counter(toks) for key, toks in self._tokens.items()}
        lengths = [len(toks) for toks in self._tokens.values()]
        self._avg_len = (sum(lengths) / len(lengths)) if lengths else 0.0
        total = len(self._tokens) or 1
        appearances: Counter[str] = Counter()
        for toks in self._tokens.values():
            appearances.update(set(toks))
        self._idf = {term: math.log(1.0 + (total - count + 0.5) / (count + 0.5)) for term, count in appearances.items()}

    def score(self, key: str, query: str) -> float:
        freqs = self._freqs.get(key)
        if not freqs:
            return 0.0
        length = len(self._tokens[key]) or 1
        total = 0.0
        for term in set(stems(query)):
            tf = freqs.get(term, 0)
            if not tf:
                continue
            denominator = tf + _K1 * (1 - _B + _B * length / (self._avg_len or 1.0))
            total += self._idf.get(term, 0.0) * (tf * (_K1 + 1)) / denominator
        return total

    def rank(self, query: str, limit: int) -> list[tuple[str, float]]:
        scored = [(key, self.score(key, query)) for key in self._tokens]
        scored = [(key, value) for key, value in scored if value > 0.0]
        # Sorted by score, then by key: two sources with an identical score
        # must not swap places between runs, or the citation labels move and
        # every golden example becomes flaky.
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored[:limit]


_WHITESPACE = re.compile(r"[ \t]+")
_BLANKS = re.compile(r"\n{3,}")


def tidy(text: str) -> str:
    """Collapse the whitespace damage that HTML and PDF extraction leave behind."""
    lines = [_WHITESPACE.sub(" ", line).strip() for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    return _BLANKS.sub("\n\n", "\n".join(lines)).strip()


def make_document(ref: SourceRef, text: str, *, sections: tuple[str, ...] = (), note: str = "", limit: int) -> Document:
    """Build a `Document`, truncating on a sentence-ish boundary."""
    cleaned = tidy(text)
    truncated = len(cleaned) > limit
    if truncated:
        window = cleaned[:limit]
        cut = max(window.rfind(". "), window.rfind("\n"))
        cleaned = window[: cut + 1] if cut > limit // 2 else window
    return Document(source=ref, text=cleaned, sections=sections, truncated=truncated, fetch_note=note)
