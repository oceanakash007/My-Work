"""Ingestion, with LangChain's own loaders and splitters.

**Why `MarkdownHeaderTextSplitter` first, then a recursive character split.**

The corpus is structured documentation: every document is a hierarchy of
`##` sections that a human author already drew semantic boundaries around. The
three candidates, and why this one:

* `CharacterTextSplitter` / `RecursiveCharacterTextSplitter` alone cut on a
  token budget. They will happily split "Retention pricing" from the sentence
  giving the rate, and then neither chunk answers "what does retention cost".
  The split point is chosen by arithmetic, and arithmetic does not know that
  the heading is what makes the paragraph findable.
* `SemanticChunker` (embedding-distance splitting) finds boundaries that are
  often good and occasionally surprising, costs an embedding call per sentence
  at ingest, and is not reproducible across embedding-model versions. For a
  corpus that *already declares its boundaries in the markup*, it is paying to
  infer something the document states.
* `MarkdownHeaderTextSplitter` splits on the headers and — the part that
  matters — **promotes them to metadata**. Every chunk then carries its `h1`
  and `h2`, which are prepended to the indexed text. That single move is worth
  more than any clever boundary detection: a chunk reading "It divides the
  whole-life cost of a system by the energy it delivers" is unretrievable on
  its own and obvious once it is prefixed with "Meridian Platform Pricing >
  Retention pricing".

The recursive splitter still runs, but only as a *second* pass over sections
that are too long to embed well. Structure first, arithmetic only where
structure runs out.
"""

from __future__ import annotations

from pathlib import Path

from langchain_community.document_loaders import TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

from lcagent.logging_setup import get_logger
from lcagent.settings import Settings

log = get_logger(__name__)

HEADERS = [("#", "h1"), ("##", "h2"), ("###", "h3")]


def load_corpus(settings: Settings) -> list[Document]:
    """Load every markdown file under the corpus directory."""
    directory = settings.resolved_path(settings.ingest.corpus_dir)
    if not directory.is_dir():
        raise FileNotFoundError(
            f"corpus directory not found at {directory}. Set LCA_INGEST__CORPUS_DIR, or LCA_REPO_ROOT "
            "if you are running from an installed wheel."
        )
    documents: list[Document] = []
    for path in sorted(directory.glob("*.md")):
        # `TextLoader` rather than `DirectoryLoader`: the directory loader hides
        # which file failed behind a batch, and a corpus where one document
        # silently did not load is a corpus that answers some questions and not
        # others for no visible reason.
        loaded = TextLoader(str(path), encoding="utf-8").load()
        for document in loaded:
            document.metadata["source"] = path.name
            document.metadata["doc_id"] = path.stem
        documents.extend(loaded)
    if not documents:
        raise FileNotFoundError(f"no markdown documents found in {directory}")
    log.info("corpus_loaded", documents=len(documents), directory=str(directory))
    return documents


def split_documents(documents: list[Document], settings: Settings) -> list[Document]:
    """Structure-aware split, then a size pass only where needed."""
    if settings.ingest.splitter == "recursive":
        recursive = RecursiveCharacterTextSplitter(
            chunk_size=settings.ingest.chunk_size,
            chunk_overlap=settings.ingest.chunk_overlap,
        )
        return _finalise(recursive.split_documents(documents))

    # `strip_headers=True`: the header is promoted to metadata and re-attached
    # as a single clean trail by `_finalise`. Leaving it in the body as well
    # would double every heading in the embedded text, which quietly inflates
    # the lexical score of any query that happens to use a heading's words.
    header_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=HEADERS, strip_headers=True)
    size_splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.ingest.chunk_size,
        chunk_overlap=settings.ingest.chunk_overlap,
        separators=["\n\n", "\n", ". ", " "],
    )

    chunks: list[Document] = []
    for document in documents:
        sections = header_splitter.split_text(document.page_content)
        for section in sections:
            section.metadata = {**document.metadata, **section.metadata}
            if len(section.page_content) <= settings.ingest.chunk_size:
                chunks.append(section)
                continue
            # Only now does arithmetic get a say, and only inside one section.
            for piece in size_splitter.split_documents([section]):
                chunks.append(piece)
    return _finalise(chunks)


def _finalise(chunks: list[Document]) -> list[Document]:
    """Give every chunk a stable id and a retrievable heading prefix.

    The prefix is added to `page_content` and not only to metadata because it
    has to reach the *embedding*. Metadata a retriever never reads is metadata
    that cannot help it find anything.
    """
    out: list[Document] = []
    for position, chunk in enumerate(chunks):
        trail = " > ".join(str(chunk.metadata[key]) for key in ("h1", "h2", "h3") if chunk.metadata.get(key))
        body = chunk.page_content.strip()
        if not body:
            continue
        doc_id = str(chunk.metadata.get("doc_id", "doc"))
        # The citation names the file and the *deepest* heading. The full trail
        # is what gets embedded; a citation carrying it too reads as
        # "[pricing > Meridian Platform Pricing > Retention pricing]", which is
        # three ways of saying the same thing in a marker a human has to scan.
        section = next(
            (str(chunk.metadata[key]) for key in ("h3", "h2") if chunk.metadata.get(key)),
            str(chunk.metadata.get("h1", "")),
        )
        chunk.metadata["heading"] = trail
        chunk.metadata["section"] = section
        chunk.metadata["chunk_id"] = f"{doc_id}::{position:03d}"
        chunk.metadata["citation"] = f"[{doc_id}{f' > {section}' if section else ''}]"
        chunk.page_content = f"{trail}\n\n{body}" if trail else body
        out.append(chunk)
    log.info("corpus_split", chunks=len(out))
    return out


def corpus_chunks(settings: Settings) -> list[Document]:
    return split_documents(load_corpus(settings), settings)


def corpus_fingerprint(settings: Settings) -> str:
    """A hash of the corpus on disk, used to decide whether to re-index.

    Chroma persists between runs, which is what makes startup fast and also
    what makes a stale index possible: edit a document, restart, and the
    service answers from the old text with no sign that anything is wrong.
    """
    import hashlib  # noqa: PLC0415

    directory = settings.resolved_path(settings.ingest.corpus_dir)
    digest = hashlib.blake2b(digest_size=16)
    for path in sorted(Path(directory).glob("*.md")):
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    digest.update(str(settings.ingest.chunk_size).encode())
    digest.update(settings.ingest.splitter.encode())
    digest.update(str(settings.embeddings.dim).encode())
    return digest.hexdigest()
