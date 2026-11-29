"""Financial-statement extraction: cell-addressed, not sentence-addressed.

A contract states its facts in prose, so the contract extractor reads clauses.
A set of accounts states its facts in a grid, so this one reads cells — and the
anchor it produces is the *cell's* rectangle. That is the difference between
asking a reviewer "is this figure right?" while pointing at one number, and
pointing at a twenty-row income statement.

Currency and units are read from the statement's own note rather than assumed.
"All figures GBP thousands" is a sentence on the page, and a pipeline that
defaults to units and is handed a set of accounts in thousands is wrong by a
factor of a thousand in a field a human will never check because it looks
plausible.
"""

from __future__ import annotations

import time
import uuid
from datetime import UTC, datetime

from docint.extract.confidence import Score
from docint.logging_setup import get_logger
from docint.models import (
    Anchor,
    BlockKind,
    Document,
    ExtractedField,
    Extraction,
    ExtractionStatus,
    FieldStatus,
    TableBlock,
    TextBlock,
)
from docint.parsing.tables import to_number
from docint.schemas.financial import (
    CURRENCY_PHRASES,
    LINE_ITEMS,
    SCHEMA_NAME,
    SCHEMA_VERSION,
    STATEMENT_TYPES,
    UNIT_PHRASES,
)
from docint.settings import Settings
from docint.telemetry import CONFIDENCE, EXTRACT_SECONDS, EXTRACTIONS, FIELDS

log = get_logger(__name__)

PERIOD_LIKE = ("20", "fy", "year", "period", "h1", "h2", "q1", "q2", "q3", "q4")


class FinancialExtractor:
    """Read the line items out of a statement's tables."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.model_name = (
            settings.extraction.model if settings.extraction.provider != "rules" else "deterministic-rules"
        )

    def extract(self, document: Document) -> Extraction:
        started = time.perf_counter()
        fields: list[ExtractedField] = []

        entity, statement_type, period_end = self._headers(document)
        currency, units, unit_confidence, unit_reason, note_block = self._currency_and_units(document)
        note_anchor = (
            Anchor(
                doc_id=document.doc_id,
                page=note_block.page,
                bbox=note_block.bbox,
                quote=" ".join(note_block.text.split())[:200],
                clause_label="units and currency note",
                block_ids=(note_block.block_id,),
            )
            if note_block is not None
            else None
        )

        fields.append(self._simple("entity_name", entity, document, 0.95))
        fields.append(self._simple("statement_type", statement_type, document, 0.9))
        fields.append(self._simple("period_end", period_end, document, 0.9))
        fields.append(
            ExtractedField(
                name="currency",
                value=currency,
                confidence=unit_confidence,
                anchor=note_anchor,
                reasons=[unit_reason] if unit_reason else [],
                method="rules:currency",
            )
        )
        fields.append(
            ExtractedField(
                name="units",
                value=units,
                confidence=unit_confidence,
                anchor=note_anchor,
                reasons=[unit_reason] if unit_reason else [],
                method="rules:units",
            )
        )

        table = self._income_statement(document)
        if table is None:
            fields.append(
                ExtractedField(
                    name="line_items",
                    value=[],
                    status=FieldStatus.NEEDS_REVIEW,
                    reasons=["no income-statement table was found in this document"],
                    method="rules:line_items",
                )
            )
            periods: list[str] = []
        else:
            periods = self._periods(table)
            fields.append(
                self._simple("periods", periods, document, 0.95 if periods else 0.4, anchor=self._table_anchor(table))
            )
            fields.extend(self._line_items(document, table, periods, currency, units))

        extraction = Extraction(
            extraction_id=f"ex_{uuid.uuid4().hex[:12]}",
            doc_id=document.doc_id,
            schema_name=SCHEMA_NAME,
            schema_version=SCHEMA_VERSION,
            extractor_version=self.settings.extraction.extractor_version,
            prompt_version=self.settings.extraction.prompt_version,
            model_name=self.model_name,
            fields=fields,
            document_hash=document.document_hash,
            created_at=datetime.now(tz=UTC),
            seconds=round(time.perf_counter() - started, 4),
        )
        for item in fields:
            FIELDS.labels(schema=SCHEMA_NAME, status=item.status.value).inc()
            if item.found:
                CONFIDENCE.observe(item.confidence)
        EXTRACT_SECONDS.observe(extraction.seconds)
        EXTRACTIONS.labels(schema=SCHEMA_NAME, status=extraction.status.value).inc()
        log.info(
            "extracted",
            doc_id=document.doc_id,
            schema=SCHEMA_NAME,
            line_items=sum(1 for item in fields if item.name.startswith("line_item:")),
            currency=currency,
            units=units,
        )
        return extraction

    # -- headers -------------------------------------------------------------- #

    def _headers(self, document: Document) -> tuple[str, str, str]:
        titles = [
            block
            for block in document.blocks
            if block.page == 1 and block.kind in {BlockKind.TITLE, BlockKind.HEADING, BlockKind.BODY}
        ]
        entity = ""
        statement_type = ""
        period_end = ""
        for block in titles[:8]:
            lowered = block.text.lower()
            if (
                not entity
                and block.kind is BlockKind.TITLE
                and any(token in lowered for token in ("limited", "ltd", "plc", "gmbh", "llp", "inc"))
            ):
                entity = " ".join(block.text.split())
            if not statement_type:
                for candidate in STATEMENT_TYPES:
                    if candidate in lowered:
                        statement_type = candidate.title()
                        break
            if not period_end and "year ended" in lowered:
                tail = block.text.lower().split("year ended", 1)[1]
                period_end = " ".join(tail.split()).strip(". ").split(".")[0][:40]
        return entity, statement_type, period_end

    def _currency_and_units(self, document: Document) -> tuple[str, str, float, str, TextBlock | None]:
        """Read the currency and units from the statement's own note.

        Returns a confidence and a reason as well, because "the note said so" and
        "nothing said so and this is the default" are different claims, and a
        figure that is wrong by a factor of a thousand is the most expensive
        silent error this schema can make.
        """
        units = ""
        currency = ""
        source: TextBlock | None = None
        for block in document.blocks[:12]:
            lowered = block.text.lower()
            for name, phrases in UNIT_PHRASES.items():
                if not units and any(phrase in lowered for phrase in phrases):
                    units = name
                    source = source or block
            for code, phrases in CURRENCY_PHRASES.items():
                if not currency and any(phrase in lowered for phrase in phrases):
                    currency = code
                    source = source or block
        if units and currency:
            return currency, units, 0.95, "", source
        if units or currency:
            return (
                currency or "GBP",
                units or "units",
                0.6,
                "only one of currency and units was stated; the other was assumed",
                source,
            )
        return "GBP", "units", 0.35, "neither currency nor units was stated in the document", None

    # -- the table ------------------------------------------------------------- #

    def _income_statement(self, document: Document) -> TableBlock | None:
        """The table that holds the line items.

        Chosen by how many known line-item labels its first column contains, not
        by position. A set of accounts leads with a segment table as often as
        with the income statement, and "the first table on page one" is a rule
        that works until it does not.
        """
        best: tuple[int, TableBlock] | None = None
        for table in document.tables:
            score = sum(1 for canonical in LINE_ITEMS if table.find_row(_first_alias(canonical)) >= 0)
            if score and (best is None or score > best[0]):
                best = (score, table)
        return best[1] if best else None

    def _periods(self, table: TableBlock) -> list[str]:
        return [name for name in table.header[1:] if any(token in name.lower() for token in PERIOD_LIKE)]

    def _line_items(
        self,
        document: Document,
        table: TableBlock,
        periods: list[str],
        currency: str,
        units: str,
    ) -> list[ExtractedField]:
        out: list[ExtractedField] = []
        for canonical, aliases in LINE_ITEMS.items():
            row = -1
            matched_alias = ""
            for alias in aliases:
                row = table.find_row(alias)
                if row >= 0:
                    matched_alias = alias
                    break
            if row < 0:
                continue
            for period in periods:
                column = table.column_for(period)
                if column < 1:
                    continue
                raw = table.cell(row, column)
                value = to_number(raw)
                if value is None:
                    continue
                score = Score(base=0.95)
                score.add("pattern_primary")
                # The alias that matched is evidence about how standard the
                # document's naming is. The canonical spelling is the one the
                # reconciliations are written against.
                if matched_alias != aliases[0]:
                    score.add("pattern_fallback")
                if units == "units":
                    score.add("unit_ambiguous")
                box = table.cell_box(row, column)
                if box is not None:
                    score.add("span_anchored")
                else:
                    score.add("block_anchored_only")
                anchor = Anchor(
                    doc_id=document.doc_id,
                    page=table.page,
                    bbox=box or table.bbox,
                    # The cell's own text, not "Revenue: 48,200". The anchor's
                    # rectangle IS the cell, so a quote carrying the row label
                    # too can never be found inside it -- and `di verify` then
                    # reports every financial anchor as drifted.
                    quote=raw,
                    clause_label=f"{matched_alias.title()} ({period})",
                )
                out.append(
                    ExtractedField(
                        name=f"line_item:{canonical}:{period}",
                        value=value,
                        raw=raw,
                        confidence=score.value,
                        anchor=anchor,
                        reasons=score.reasons,
                        method=f"rules:table:{matched_alias}",
                    )
                )
        return out

    # -- helpers ---------------------------------------------------------------- #

    def _simple(
        self,
        name: str,
        value: object,
        document: Document,
        confidence: float,
        anchor: Anchor | None = None,
    ) -> ExtractedField:
        if not value:
            return ExtractedField(
                name=name,
                value=None,
                status=FieldStatus.NOT_FOUND,
                reasons=[f"{name.replace('_', ' ')} was not stated where expected"],
                method=f"rules:{name}",
            )
        first = next((block for block in document.blocks if block.page == 1), None)
        return ExtractedField(
            name=name,
            value=value,
            raw=str(value)[:200],
            confidence=confidence,
            anchor=anchor
            or (
                Anchor(
                    doc_id=document.doc_id, page=1, bbox=first.bbox, quote=first.text[:200], block_ids=(first.block_id,)
                )
                if first
                else None
            ),
            method=f"rules:{name}",
        )

    def _table_anchor(self, table: TableBlock) -> Anchor:
        return Anchor(
            doc_id=table.doc_id,
            page=table.page,
            bbox=table.bbox,
            # The header as the page reads it, not " | "-joined. A quote has to
            # be findable inside its own rectangle, and no page contains pipes.
            quote=" ".join(table.header),
            clause_label="table header",
        )


def _first_alias(canonical: str) -> str:
    return LINE_ITEMS[canonical][0]


def statement_status(extraction: Extraction) -> ExtractionStatus:
    return ExtractionStatus.NEEDS_REVIEW if extraction.needs_review else ExtractionStatus.COMPLETE
