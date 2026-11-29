"""The ingestion pipeline: PDF in, typed blocks and real image files out.

Three parser backends behind one function, selected by `ingest.parser`:

* **layout** (default) — the passes in `layout.py`, with figures extracted as
  actual image files and tables as structured rows.
* **unstructured** — the library's layout model, when a deployment already has
  it. Same output types, so nothing downstream changes.
* **linear** — naive `page.extract_text()`. Kept deliberately, and not as a
  curiosity: `tests/unit/test_layout.py` runs both over the same page and
  asserts that the naive one produces the interleaved sentence and the
  layout-aware one does not. An argument for layout-aware parsing that cannot
  be demonstrated is a claim; this one is a test.

Figures are written to disk as PNG rather than carried around as bytes. They are
passed to a vision model, returned in API responses, and looked at by a person
checking whether a caption was associated correctly — all of which want a file.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from multirag.ingest.layout import (
    Placed,
    Region,
    assign_columns,
    associate_caption,
    block_text,
    body_size,
    caption_label,
    classify,
    column_of,
    find_columns,
    group_blocks,
    group_lines,
    inside,
    make_block,
    reading_order,
    spans_columns,
    to_words,
)
from multirag.ingest.tables import extract_tables
from multirag.logging_setup import get_logger
from multirag.models import BBox, Block, BlockKind, Document, Figure, Table, stable_id
from multirag.settings import Settings
from multirag.telemetry import BLOCKS, FIGURES_FOUND, INGEST_SECONDS, TABLES_FOUND

log = get_logger(__name__)


def doc_id_for(path: Path) -> str:
    return path.stem


def _page_images(pdf_path: Path, page_number: int) -> list[Any]:
    """Embedded images for one page, as PIL images.

    pypdf rather than pdfplumber because pdfplumber's image objects carry the
    geometry but not the pixels, and rasterising the page to crop them would
    add a native dependency (poppler or pdfium) for something the file already
    contains.
    """
    from pypdf import PdfReader  # noqa: PLC0415

    reader = PdfReader(str(pdf_path))
    if page_number - 1 >= len(reader.pages):
        return []
    out: list[Any] = []
    for image in reader.pages[page_number - 1].images:
        try:
            out.append(image.image)
        except Exception as exc:  # pragma: no cover - malformed embedded image
            log.warning("image_decode_failed", page=page_number, error=str(exc)[:160])
    return out


def _save(image: Any, destination: Path) -> tuple[int, int]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    rgb = image.convert("RGB") if image.mode not in {"RGB", "L"} else image
    rgb.save(destination, format="PNG")
    width, height = rgb.size
    return int(width), int(height)


def parse_pdf(path: Path, settings: Settings) -> Document:
    """Parse one PDF with the configured backend."""
    backend = settings.ingest.parser
    if backend == "unstructured":
        return _parse_unstructured(path, settings)
    if backend == "linear":
        return parse_linear(path, settings)
    return parse_layout(path, settings)


# --------------------------------------------------------------------------- #
# the layout-aware parser
# --------------------------------------------------------------------------- #


def parse_layout(path: Path, settings: Settings) -> Document:
    import time  # noqa: PLC0415

    import pdfplumber  # noqa: PLC0415

    started = time.monotonic()
    doc_id = doc_id_for(path)
    cache = settings.resolved_path(settings.ingest.cache_dir) / doc_id
    blocks: list[Block] = []
    tables: list[Table] = []
    figures: list[Figure] = []
    notes: list[str] = []

    with pdfplumber.open(str(path)) as pdf:
        title = str((pdf.metadata or {}).get("Title", "") or path.stem)
        for page_number, page in enumerate(pdf.pages, start=1):
            words = to_words(page.extract_words(extra_attrs=["size", "fontname"]))
            page_height, page_width = float(page.height), float(page.width)

            # 1. Regions first. A table's rows are body-sized text spanning the
            #    gutter; leaving them in the column histogram merges the
            #    columns, which is the failure this whole module prevents.
            table_hits = extract_tables(page, doc_id, page_number)
            image_boxes = [
                BBox(x0=float(im["x0"]), top=float(im["top"]), x1=float(im["x1"]), bottom=float(im["bottom"]))
                for im in page.images
                if (float(im["x1"]) - float(im["x0"])) * (float(im["bottom"]) - float(im["top"]))
                >= settings.ingest.min_figure_area
            ]
            regions = [Region(box, "table") for _, box in table_hits] + [Region(box, "figure") for box in image_boxes]

            prose = [word for word in words if not inside(word, regions)]
            columns = find_columns(
                prose,
                page_width,
                min_gap=settings.ingest.min_column_gap,
                max_columns=settings.ingest.max_columns,
            )
            modal = body_size(prose)

            # 2. Lines, then blocks, per column.
            placed: list[Placed] = []
            column_buckets = assign_columns(prose, columns, min_gap=settings.ingest.min_column_gap)
            for column_index, column_words in sorted(column_buckets.items()):
                column_lines = sorted(group_lines(column_words), key=lambda line: line.bbox.top)
                for group in group_blocks(column_lines, settings.ingest.paragraph_gap):
                    text = block_text(group)
                    if not text:
                        continue
                    bbox = BBox(
                        x0=min(line.bbox.x0 for line in group),
                        top=min(line.bbox.top for line in group),
                        x1=max(line.bbox.x1 for line in group),
                        bottom=max(line.bbox.bottom for line in group),
                    )
                    kind = classify(group, modal, page_height, settings.ingest.heading_size_ratio)
                    placed.append(
                        Placed(
                            kind=kind,
                            bbox=bbox,
                            text=text,
                            column=column_index,
                            spans=spans_columns(bbox, columns),
                        )
                    )

            captions = [(item.bbox, item.text) for item in placed if item.kind is BlockKind.CAPTION]
            consumed: set[str] = set()

            # 3. Figures, with their captions.
            pil_images = _page_images(path, page_number)
            if len(pil_images) != len(image_boxes) and image_boxes:
                # Geometry and pixels come from two libraries and are matched by
                # position in content-stream order. A mismatch means that
                # assumption failed on this page; say so rather than pairing the
                # wrong caption with the wrong picture.
                notes.append(
                    f"page {page_number}: {len(image_boxes)} image regions but {len(pil_images)} decodable images; "
                    "figure/caption association on this page is unreliable"
                )
            for index, bbox in enumerate(image_boxes):
                caption, label = "", ""
                found = associate_caption(
                    bbox,
                    captions,
                    max_gap=settings.ingest.caption_max_gap,
                    min_overlap=settings.ingest.caption_min_overlap,
                )
                if found:
                    caption, label = found
                    consumed.add(caption)
                image_path = ""
                width = height = 0
                if index < len(pil_images) and settings.ingest.save_crops:
                    destination = cache / f"p{page_number}-fig{index + 1}.png"
                    width, height = _save(pil_images[index], destination)
                    image_path = str(destination)
                figures.append(
                    Figure(
                        figure_id=stable_id("f", doc_id, str(page_number), str(index)),
                        doc_id=doc_id,
                        page=page_number,
                        bbox=bbox,
                        image_path=image_path,
                        width=width,
                        height=height,
                        caption=caption,
                        label=label or f"Figure {len(figures) + 1}",
                    )
                )
                placed.append(
                    Placed(
                        kind=BlockKind.FIGURE,
                        bbox=bbox,
                        text=caption,
                        column=column_of(bbox, columns),
                        spans=spans_columns(bbox, columns),
                        payload=figures[-1].figure_id,
                    )
                )

            # 4. Tables, with their captions.
            for table, bbox in table_hits:
                found = associate_caption(
                    bbox,
                    captions,
                    max_gap=settings.ingest.caption_max_gap,
                    min_overlap=settings.ingest.caption_min_overlap,
                )
                caption = found[0] if found else ""
                if caption:
                    consumed.add(caption)
                tables.append(table.model_copy(update={"caption": caption}))
                placed.append(
                    Placed(
                        kind=BlockKind.TABLE,
                        bbox=bbox,
                        text=caption,
                        column=column_of(bbox, columns),
                        spans=spans_columns(bbox, columns),
                        payload=table.table_id,
                    )
                )

            # 5. Reading order, then sections.
            # A caption that has been attached to its figure or table is not
            # also a paragraph. Emitting both duplicates it in the extracted
            # text, and the duplicate is then chunked, embedded and retrieved
            # as if a second source had said the same thing.
            placed = [item for item in placed if not (item.kind is BlockKind.CAPTION and item.text in consumed)]

            section = ""
            for order, item in enumerate(reading_order(placed, columns)):
                if item.kind is BlockKind.HEADING:
                    section = item.text.strip()
                blocks.append(make_block(doc_id, page_number, item, order, section))

    for figure in figures:
        if not figure.caption:
            notes.append(f"{figure.label} on page {figure.page} has no associated caption")

    BLOCKS.labels(kind="total").inc(len(blocks))
    TABLES_FOUND.inc(len(tables))
    FIGURES_FOUND.inc(len(figures))
    INGEST_SECONDS.labels(parser="layout").observe(time.monotonic() - started)
    return Document(
        doc_id=doc_id,
        path=str(path),
        title=title,
        pages=page_number,
        blocks=tuple(blocks),
        tables=tuple(tables),
        figures=tuple(figures),
        parser="layout",
        notes=tuple(notes),
    )


# --------------------------------------------------------------------------- #
# the comparison backends
# --------------------------------------------------------------------------- #


def parse_linear(path: Path, settings: Settings) -> Document:
    """Naive extraction: one string per page, in content-stream order.

    Here so the damage can be measured rather than asserted. It finds no
    figures and no tables, and on a two-column page its text is interleaved.
    """
    import time  # noqa: PLC0415

    import pdfplumber  # noqa: PLC0415

    started = time.monotonic()
    doc_id = doc_id_for(path)
    blocks: list[Block] = []
    with pdfplumber.open(str(path)) as pdf:
        title = str((pdf.metadata or {}).get("Title", "") or path.stem)
        for page_number, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            if not text.strip():
                continue
            blocks.append(
                Block(
                    block_id=stable_id("b", doc_id, str(page_number), "linear"),
                    doc_id=doc_id,
                    page=page_number,
                    kind=BlockKind.BODY,
                    bbox=BBox(x0=0.0, top=0.0, x1=float(page.width), bottom=float(page.height)),
                    order=0,
                    text=text,
                )
            )
    INGEST_SECONDS.labels(parser="linear").observe(time.monotonic() - started)
    del settings
    return Document(
        doc_id=doc_id,
        path=str(path),
        title=title,
        pages=page_number,
        blocks=tuple(blocks),
        parser="linear",
        notes=("naive linear extraction: no figures, no tables, columns interleaved",),
    )


def _parse_unstructured(path: Path, settings: Settings) -> Document:
    """The `unstructured` layout model, when it is installed.

    Falls back to the built-in parser rather than failing: the library is a
    heavy optional dependency (a layout model and its weights), and a
    deployment that has not installed it should degrade to a working parser,
    not to an exception at startup.
    """
    try:
        from unstructured.partition.pdf import partition_pdf  # noqa: PLC0415
    except ImportError:
        log.warning("unstructured_unavailable", detail="falling back to the built-in layout parser")
        return parse_layout(path, settings)

    import time  # noqa: PLC0415

    started = time.monotonic()
    doc_id = doc_id_for(path)
    cache = settings.resolved_path(settings.ingest.cache_dir) / doc_id
    cache.mkdir(parents=True, exist_ok=True)
    elements = partition_pdf(
        filename=str(path),
        strategy="hi_res",
        infer_table_structure=True,
        extract_image_block_types=["Image", "Table"],
        extract_image_block_to_payload=False,
        extract_image_block_output_dir=str(cache),
    )

    kinds = {
        "Title": BlockKind.HEADING,
        "Header": BlockKind.HEADING,
        "NarrativeText": BlockKind.BODY,
        "UncategorizedText": BlockKind.BODY,
        "ListItem": BlockKind.BODY,
        "FigureCaption": BlockKind.CAPTION,
        "Footer": BlockKind.FOOTER,
        "Table": BlockKind.TABLE,
        "Image": BlockKind.FIGURE,
    }
    blocks: list[Block] = []
    tables: list[Table] = []
    figures: list[Figure] = []
    section = ""
    pages = 0
    for order, element in enumerate(elements):
        metadata = element.metadata
        page_number = int(getattr(metadata, "page_number", 1) or 1)
        pages = max(pages, page_number)
        coords = getattr(metadata, "coordinates", None)
        points = getattr(coords, "points", None) if coords else None
        if points:
            xs = [point[0] for point in points]
            ys = [point[1] for point in points]
            bbox = BBox(x0=min(xs), top=min(ys), x1=max(xs), bottom=max(ys))
        else:
            bbox = BBox(x0=0.0, top=0.0, x1=0.0, bottom=0.0)
        kind = kinds.get(type(element).__name__, BlockKind.BODY)
        text = str(element).strip()
        if kind is BlockKind.HEADING:
            section = text
        blocks.append(
            Block(
                block_id=stable_id("b", doc_id, str(page_number), str(order)),
                doc_id=doc_id,
                page=page_number,
                kind=kind,
                bbox=bbox,
                order=order,
                text=text,
                section=section,
            )
        )
        if kind is BlockKind.TABLE:
            html = getattr(metadata, "text_as_html", "") or ""
            table = _table_from_html(doc_id, page_number, bbox, html, text)
            if table is not None:
                tables.append(table)
        if kind is BlockKind.FIGURE:
            image_path = str(getattr(metadata, "image_path", "") or "")
            figures.append(
                Figure(
                    figure_id=stable_id("f", doc_id, str(page_number), str(order)),
                    doc_id=doc_id,
                    page=page_number,
                    bbox=bbox,
                    image_path=image_path,
                    caption=text,
                    label=caption_label(text) or f"Figure {len(figures) + 1}",
                )
            )
    INGEST_SECONDS.labels(parser="unstructured").observe(time.monotonic() - started)
    return Document(
        doc_id=doc_id,
        path=str(path),
        title=path.stem,
        pages=pages,
        blocks=tuple(blocks),
        tables=tuple(tables),
        figures=tuple(figures),
        parser="unstructured",
    )


def _table_from_html(doc_id: str, page: int, bbox: BBox, html: str, fallback: str) -> Table | None:
    """Rows out of `unstructured`'s HTML, without adding an HTML parser.

    `html.parser` from the standard library is enough for a table element, and
    a dependency added for one optional backend is a dependency every user
    installs.
    """
    from html.parser import HTMLParser  # noqa: PLC0415

    class Rows(HTMLParser):
        def __init__(self) -> None:
            super().__init__()
            self.rows: list[list[str]] = []
            self._cell: list[str] | None = None
            self._text: list[str] = []

        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            del attrs
            if tag == "tr":
                self._cell = []
            elif tag in {"td", "th"}:
                self._text = []

        def handle_endtag(self, tag: str) -> None:
            if tag in {"td", "th"} and self._cell is not None:
                self._cell.append(" ".join("".join(self._text).split()))
            elif tag == "tr" and self._cell is not None:
                self.rows.append(self._cell)
                self._cell = None

        def handle_data(self, data: str) -> None:
            self._text.append(data)

    if not html:
        return None
    parser = Rows()
    parser.feed(html)
    from multirag.ingest.tables import from_extraction  # noqa: PLC0415

    return from_extraction(
        doc_id, page, bbox, [list(row) for row in parser.rows], strategy="unstructured", caption=fallback[:200]
    )


def load_corpus(settings: Settings) -> list[Document]:
    directory = settings.resolved_path(settings.ingest.corpus_dir)
    if not directory.is_dir():
        raise FileNotFoundError(
            f"corpus not found at {directory}. Set MM_INGEST__CORPUS_DIR, or MM_REPO_ROOT if the "
            "package was installed without its data files."
        )
    paths = sorted(directory.glob("*.pdf"))
    if not paths:
        raise FileNotFoundError(f"no PDFs in {directory}; run `python scripts/make_corpus.py`")
    return [parse_pdf(path, settings) for path in paths]
