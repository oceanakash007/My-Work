"""The committed research library.

Every offline connector reads from here. The point is not to simulate the
internet — it is to make the *whole* pipeline runnable, testable and gradeable
without a network, a key or a budget, while still exercising the real code
paths: three source kinds with different retrieval mechanics, documents long
enough that reading them differs from reading their snippets, and evidence that
genuinely agrees, genuinely conflicts and genuinely leaves gaps.

The fixture corpus is therefore *designed evidence*, and the design is part of
the test suite:

* ``S-vendor-eval`` recommends a retrieval-recall threshold that
  ``S-practitioner-recall`` and ``S-hotpot`` argue against with numbers. A
  consensus detector that cannot find that conflict is broken, and the golden
  set says so.
* The annotation-budget claims in ``S-ares`` and ``S-human-eval`` corroborate
  each other across independent sources, which is what separates a consensus
  from a single blog post.
* No source proposes a settled cost metric, and ``S-survey`` says so out loud.
  That gap has to survive into the report's open questions rather than being
  papered over.

Files are markdown with a YAML frontmatter block. The format is deliberately
one a human can edit: adding a source to the corpus is adding a file.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from researchagent.models import SourceKind

_FENCE = re.compile(r"^---\s*$", re.MULTILINE)


class LibraryError(RuntimeError):
    """A fixture source that cannot be parsed. Loud, because a silently skipped
    file becomes a golden-set failure three stages later with no explanation."""


@dataclass(frozen=True)
class LibraryEntry:
    """One committed source, parsed but not yet turned into a `SourceRef`.

    Kept as its own type rather than as a `Document` because a connector
    *searches* first and *fetches* second. The searcher ranks against the index
    (see `searchable`) and returns a snippet; only `fetch` produces the full
    text the agent reasons over. Collapsing the two would make the reading stage
    decorative, and the reading stage is where this system's claim to be a
    research agent rather than a search-results summariser actually lives.
    """

    key: str
    kind: SourceKind
    title: str
    body: str
    authors: tuple[str, ...] = ()
    published: str = ""
    venue: str = ""
    url: str = ""
    doi: str = ""
    arxiv_id: str = ""
    topics: tuple[str, ...] = ()
    path: Path | None = None
    sections: tuple[str, ...] = field(default=())

    @property
    def searchable(self) -> str:
        """The text the search stage ranks against.

        Full text, with the title, topics and section headings repeated so they
        count for more — the cheapest form of the field boosting every real
        index does, and necessary here: matching metadata alone missed five of
        eighteen sources on questions that name their subject in the body but
        not in the title.

        Indexing the body does not blur the search/fetch split. `search`
        returns a `SearchHit` carrying a *snippet*; reading the document is
        still a separate call, which is the property the agent's correctness
        depends on.
        """
        boost = " ".join([self.title, " ".join(self.topics), " ".join(self.sections)])
        return " ".join([boost, boost, self.venue, self.body])

    def snippet(self, width: int = 240) -> str:
        first = next((line for line in self.body.splitlines() if line.strip() and not line.startswith("#")), "")
        return first[:width]


def _as_tuple(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,)
    if isinstance(value, list):
        return tuple(str(item) for item in value)
    raise LibraryError(f"expected a string or a list, got {type(value).__name__}")


def parse_entry(text: str, path: Path | None = None) -> LibraryEntry:
    """Parse one ``---`` frontmatter + markdown body file."""
    where = str(path) if path else "<string>"
    if not text.lstrip().startswith("---"):
        raise LibraryError(f"{where}: missing YAML frontmatter")
    parts = _FENCE.split(text.lstrip(), maxsplit=2)
    # ["", frontmatter, body] once the leading fence is consumed.
    if len(parts) < 3:
        raise LibraryError(f"{where}: frontmatter is not closed by a second '---'")
    meta = yaml.safe_load(parts[1]) or {}
    if not isinstance(meta, dict):
        raise LibraryError(f"{where}: frontmatter must be a mapping")
    body = parts[2].strip()
    if not body:
        raise LibraryError(f"{where}: empty body")

    key = str(meta.get("id") or (path.stem if path else "")).strip()
    if not key:
        raise LibraryError(f"{where}: frontmatter needs an 'id'")
    raw_kind = str(meta.get("kind", "web")).strip().lower()
    try:
        kind = SourceKind(raw_kind)
    except ValueError as exc:
        kinds = ", ".join(k.value for k in SourceKind)
        raise LibraryError(f"{where}: kind '{raw_kind}' is not one of {kinds}") from exc
    title = str(meta.get("title", "")).strip()
    if not title:
        raise LibraryError(f"{where}: frontmatter needs a 'title'")

    sections = tuple(line.lstrip("# ").strip() for line in body.splitlines() if line.startswith("#"))
    return LibraryEntry(
        key=key,
        kind=kind,
        title=title,
        body=body,
        authors=_as_tuple(meta.get("authors")),
        published=str(meta.get("published", "")),
        venue=str(meta.get("venue", "")),
        url=str(meta.get("url", "")),
        doi=str(meta.get("doi", "")),
        arxiv_id=str(meta.get("arxiv_id", "")),
        topics=_as_tuple(meta.get("topics")),
        path=path,
        sections=sections,
    )


def load_library(directory: Path) -> list[LibraryEntry]:
    """Every ``*.md`` under `directory`, sorted by key for run-to-run stability."""
    if not directory.is_dir():
        raise LibraryError(
            f"research library not found at {directory}. "
            "Set RA_SEARCH__LIBRARY_DIR, or RA_REPO_ROOT if the package was installed "
            "without its data files."
        )
    entries = [parse_entry(path.read_text(encoding="utf-8"), path) for path in sorted(directory.glob("*.md"))]
    if not entries:
        raise LibraryError(f"research library at {directory} contains no *.md sources")
    seen: dict[str, Path | None] = {}
    for entry in entries:
        if entry.key in seen:
            raise LibraryError(f"duplicate source id '{entry.key}' in {entry.path} and {seen[entry.key]}")
        seen[entry.key] = entry.path
    return entries


@lru_cache(maxsize=8)
def cached_library(directory: Path) -> tuple[LibraryEntry, ...]:
    """Parsed once per process. The corpus is committed, so it cannot change
    underneath a run, and every connector wants the same list."""
    return tuple(load_library(directory))
