"""Shared fixtures.

The service fixture is function-scoped, not session-scoped, and that is
deliberate: almost every test here *changes the corpus*, which is the whole
subject of the repository. A shared index would make tests order-dependent in
exactly the way a live system is hard to reason about.
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import timedelta

import pytest

from liverag.models import Document, SourceKind, content_hash, now
from liverag.service import LiveService
from liverag.settings import Settings, build_settings


@pytest.fixture(scope="session")
def settings() -> Settings:
    return build_settings("test")


@pytest.fixture
def service(settings: Settings) -> Iterator[LiveService]:
    built = LiveService.build(settings)
    yield built
    built.bus.close()


def make_document(
    doc_id: str,
    text: str,
    *,
    kind: SourceKind = SourceKind.NEWS,
    age_hours: float = 0.0,
    source: str = "test",
    title: str = "",
    entities: tuple[str, ...] = (),
    revision: str | None = None,
) -> Document:
    """A document at a *relative* age.

    Relative, because every assertion in this suite is about the relationship
    between two documents' ages. Absolute timestamps would make the suite's
    behaviour depend on when it runs.
    """
    moment = now()
    return Document(
        doc_id=doc_id,
        source=source,
        kind=kind,
        title=title,
        text=text,
        published_at=moment - timedelta(hours=age_hours),
        observed_at=moment,
        revision=revision if revision is not None else content_hash(text),
        entities=entities,
    )


@pytest.fixture
def documents() -> list[Document]:
    return [
        make_document(
            "wiki-status",
            "# Status\n\nThe Helios rollout is paused pending a reconciliation review.",
            kind=SourceKind.WIKI,
            age_hours=72,
            entities=("Helios",),
        ),
        make_document(
            "news-resume",
            "The Helios rollout has resumed after the reconciliation review completed.",
            kind=SourceKind.NEWS,
            age_hours=0.1,
            entities=("Helios",),
        ),
        make_document(
            "wiki-support",
            "# Support\n\nCustomer support is reachable at support@example.com on working days.",
            kind=SourceKind.REFERENCE,
            age_hours=5000,
            entities=("Support",),
        ),
    ]
