"""Generate the sample corpus: three contracts and two financial statements.

Every document here is **synthetic**. The parties, amounts and dates are
invented, every page carries a "SYNTHETIC SAMPLE" watermark, and nothing in
`data/corpus/` is derived from a real agreement or filing. That matters twice
over in this domain: a repository of legal and financial documents must not
carry anyone's actual contract, and a test corpus must be *changeable* — the
whole extraction suite depends on knowing exactly what is on each page.

The PDFs are committed so the suite needs no generation step, and they are
generated so they can be extended. CI regenerates them and diffs, which is what
stops the fixtures and this script from drifting apart.

What each document is *for* is as deliberate as its content:

* `msa-northwind.pdf` — a clean agreement. Every contract field is present and
  unambiguous, and it is the one the README walks through.
* `msa-brightline.pdf` — the awkward one. Its clauses are numbered
  "ARTICLE IV / 4.1" rather than "Section 4.1", its liability cap is written in
  words as well as figures, and its termination notice is buried in a sentence
  rather than stated as a period. It is why clause detection handles more than
  one numbering scheme.
* `sow-harbourgate.pdf` — a statement of work whose effective date is stated
  BEFORE the agreement it amends, which trips the cross-field validation that
  requires a termination date after an effective date. It is the document that
  must land in the review queue, and it is in the corpus for exactly that
  reason.
* `fs-northwind-2025.pdf` — a financial statement whose line items sum
  correctly.
* `fs-brightline-2025.pdf` — one whose subtotal does **not** reconcile, by 41
  units. A human has to look at that, and the point of the validation layer is
  that it says so rather than storing a number that does not add up.
"""

from __future__ import annotations

from pathlib import Path

from reportlab.lib.colors import Color, black, grey
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.pdfgen import canvas as pdfcanvas

PAGE_W, PAGE_H = A4
MARGIN = 2.2 * cm
BODY = 9.5
LEADING = 13.0

OUT = Path(__file__).resolve().parents[1] / "data" / "corpus"


# --------------------------------------------------------------------------- #
# page furniture
# --------------------------------------------------------------------------- #


def watermark(canvas: pdfcanvas.Canvas) -> None:
    """Every page says what it is.

    A synthetic contract that looks exactly like a real one is a liability in a
    repository, in a screenshot and in a court exhibit. The watermark is not
    decoration.
    """
    canvas.saveState()
    canvas.setFillColor(Color(0.85, 0.85, 0.88))
    canvas.setFont("Helvetica-Bold", 44)
    canvas.translate(PAGE_W / 2, PAGE_H / 2)
    canvas.rotate(38)
    canvas.drawCentredString(0, 0, "SYNTHETIC SAMPLE")
    canvas.restoreState()


def footer(canvas: pdfcanvas.Canvas, text: str, page: int) -> None:
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(grey)
    canvas.drawString(MARGIN, MARGIN - 0.9 * cm, text)
    canvas.drawRightString(PAGE_W - MARGIN, MARGIN - 0.9 * cm, f"Page {page}")
    canvas.setFillColor(black)


def new_page(canvas: pdfcanvas.Canvas, footer_text: str, page: int) -> float:
    watermark(canvas)
    footer(canvas, footer_text, page)
    return PAGE_H - MARGIN


def title(canvas: pdfcanvas.Canvas, text: str, y: float, size: float = 14.0) -> float:
    canvas.setFont("Helvetica-Bold", size)
    canvas.drawString(MARGIN, y, text)
    return y - size - 8


def subtitle(canvas: pdfcanvas.Canvas, text: str, y: float) -> float:
    canvas.setFont("Helvetica", 9.5)
    canvas.setFillColor(grey)
    canvas.drawString(MARGIN, y, text)
    canvas.setFillColor(black)
    return y - 16


def heading(canvas: pdfcanvas.Canvas, text: str, y: float) -> float:
    canvas.setFont("Helvetica-Bold", 10.5)
    canvas.drawString(MARGIN, y, text)
    return y - 15


def wrap(canvas: pdfcanvas.Canvas, text: str, width: float, font: str = "Helvetica", size: float = BODY) -> list[str]:
    canvas.setFont(font, size)
    lines: list[str] = []
    current = ""
    for word in text.split():
        candidate = f"{current} {word}".strip()
        if canvas.stringWidth(candidate, font, size) <= width:
            current = candidate
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def paragraph(
    canvas: pdfcanvas.Canvas,
    text: str,
    y: float,
    *,
    indent: float = 0.0,
    font: str = "Helvetica",
    size: float = BODY,
) -> float:
    width = PAGE_W - 2 * MARGIN - indent
    canvas.setFont(font, size)
    for line in wrap(canvas, text, width, font, size):
        canvas.drawString(MARGIN + indent, y, line)
        y -= LEADING
    return y - 4


def table(
    canvas: pdfcanvas.Canvas,
    rows: list[list[str]],
    y: float,
    widths: list[float],
    *,
    ruled: bool = True,
) -> float:
    """A ruled table, the way a financial statement prints one."""
    row_height = 15.0
    x0 = MARGIN
    canvas.setFont("Helvetica-Bold", 8.5)
    for index, row in enumerate(rows):
        x = x0
        canvas.setFont("Helvetica-Bold" if index == 0 else "Helvetica", 8.5)
        for cell, width in zip(row, widths, strict=True):
            # Numbers right-aligned, labels left: the alignment is a signal the
            # parser uses to tell a column of figures from a column of names.
            if index > 0 and _numeric(cell):
                canvas.drawRightString(x + width - 6, y - row_height + 4.5, cell)
            else:
                canvas.drawString(x + 3, y - row_height + 4.5, cell)
            x += width
        if ruled:
            canvas.setLineWidth(0.4)
            canvas.line(x0, y - row_height, x0 + sum(widths), y - row_height)
        y -= row_height
    if ruled:
        canvas.setLineWidth(0.4)
        canvas.line(x0, y + row_height, x0 + sum(widths), y + row_height)
        top = y + len(rows) * row_height
        canvas.line(x0, top, x0 + sum(widths), top)
        x = x0
        for width in widths:
            canvas.line(x, top, x, y)
            x += width
        canvas.line(x, top, x, y)
    return y - 10


def _numeric(cell: str) -> bool:
    stripped = cell.replace(",", "").replace("(", "-").replace(")", "").replace("$", "").replace("%", "").strip()
    try:
        float(stripped)
    except ValueError:
        return False
    return True


# --------------------------------------------------------------------------- #
# contract 1: the clean one
# --------------------------------------------------------------------------- #


def build_msa_northwind(path: Path) -> None:
    canvas = pdfcanvas.Canvas(str(path), pagesize=A4)
    canvas.setTitle("Master Services Agreement — Northwind Analytics")
    name = "SYNTHETIC SAMPLE — Master Services Agreement — Northwind Analytics / Calderdale Mutual"

    y = new_page(canvas, name, 1)
    y = title(canvas, "MASTER SERVICES AGREEMENT", y)
    y = subtitle(canvas, "Synthetic sample document. Not a real agreement.", y)
    y = paragraph(
        canvas,
        'This Master Services Agreement (this "Agreement") is entered into as of 14 March 2025 (the '
        '"Effective Date") by and between Northwind Analytics Limited, a company incorporated in England '
        'and Wales with registered number 08812234 ("Supplier"), and Calderdale Mutual Insurance plc, a '
        'company incorporated in England and Wales with registered number 02298117 ("Customer").',
        y,
    )
    y -= 6

    y = heading(canvas, "Section 1. Definitions", y)
    y = paragraph(
        canvas,
        '"Services" means the data platform engineering and analytics services described in each Statement '
        'of Work. "Confidential Information" means information disclosed by one party to the other that is '
        'marked confidential or would reasonably be understood to be confidential. "Deliverables" means the '
        "items identified as such in a Statement of Work.",
        y,
        indent=0.6 * cm,
    )

    y = heading(canvas, "Section 2. Term", y)
    y = paragraph(
        canvas,
        'This Agreement commences on the Effective Date and continues until 13 March 2028 (the "Initial '
        'Term"), unless terminated earlier in accordance with Section 3. Following the Initial Term this '
        "Agreement renews automatically for successive periods of twelve (12) months unless either party "
        "gives notice of non-renewal at least ninety (90) days before the end of the then-current term.",
        y,
        indent=0.6 * cm,
    )

    y = heading(canvas, "Section 3. Termination", y)
    y = paragraph(
        canvas,
        "3.1 Either party may terminate this Agreement for convenience by giving the other party not less "
        "than sixty (60) days written notice.",
        y,
        indent=0.6 * cm,
    )
    y = paragraph(
        canvas,
        "3.2 Either party may terminate this Agreement immediately on written notice if the other party "
        "commits a material breach which it fails to remedy within thirty (30) days of being notified of "
        "that breach.",
        y,
        indent=0.6 * cm,
    )
    y = paragraph(
        canvas,
        "3.3 On termination the Supplier shall return or destroy all Confidential Information of the "
        "Customer within fifteen (15) days and certify that it has done so.",
        y,
        indent=0.6 * cm,
    )

    canvas.showPage()
    y = new_page(canvas, name, 2)

    y = heading(canvas, "Section 4. Charges and Payment", y)
    y = paragraph(
        canvas,
        "4.1 The Customer shall pay the charges set out in each Statement of Work. Total charges under this "
        "Agreement shall not exceed GBP 2,400,000 in any twelve month period without a written amendment "
        "signed by both parties.",
        y,
        indent=0.6 * cm,
    )
    y = paragraph(
        canvas,
        "4.2 Invoices are payable within thirty (30) days of receipt. Interest accrues on overdue amounts at "
        "four per cent (4%) above the Bank of England base rate.",
        y,
        indent=0.6 * cm,
    )

    y = heading(canvas, "Section 5. Limitation of Liability", y)
    y = paragraph(
        canvas,
        "5.1 Subject to Section 5.3, the total aggregate liability of each party under this Agreement, "
        "whether in contract, tort (including negligence) or otherwise, shall not exceed GBP 1,200,000.",
        y,
        indent=0.6 * cm,
    )
    y = paragraph(
        canvas,
        "5.2 Neither party shall be liable for loss of profit, loss of anticipated savings, or indirect or "
        "consequential loss.",
        y,
        indent=0.6 * cm,
    )
    y = paragraph(
        canvas,
        "5.3 Nothing in this Agreement limits liability for death or personal injury caused by negligence, "
        "fraud, or any other liability that cannot lawfully be limited.",
        y,
        indent=0.6 * cm,
    )

    y = heading(canvas, "Section 6. Data Protection", y)
    y = paragraph(
        canvas,
        "6.1 Each party shall comply with applicable data protection law. The Supplier acts as processor in "
        "respect of Customer personal data and shall process it only on the Customer's documented "
        "instructions.",
        y,
        indent=0.6 * cm,
    )
    y = paragraph(
        canvas,
        "6.2 The Supplier shall notify the Customer without undue delay and in any event within seventy-two "
        "(72) hours of becoming aware of a personal data breach.",
        y,
        indent=0.6 * cm,
    )

    y = heading(canvas, "Section 7. Governing Law and Jurisdiction", y)
    y = paragraph(
        canvas,
        "7.1 This Agreement and any dispute arising out of it are governed by the laws of England and Wales. "
        "The parties submit to the exclusive jurisdiction of the courts of England and Wales.",
        y,
        indent=0.6 * cm,
    )

    y = heading(canvas, "Section 8. Key Obligations", y)
    y = paragraph(
        canvas,
        "8.1 The Supplier shall provide the Services with reasonable skill and care and in accordance with "
        "the service levels in Schedule 1. 8.2 The Supplier shall maintain professional indemnity insurance "
        "of not less than GBP 5,000,000 per claim. 8.3 The Customer shall provide timely access to the "
        "systems and data the Supplier reasonably requires.",
        y,
        indent=0.6 * cm,
    )

    y -= 10
    y = paragraph(canvas, "Signed for and on behalf of Northwind Analytics Limited", y, font="Helvetica-Oblique")
    y = paragraph(canvas, "Signed for and on behalf of Calderdale Mutual Insurance plc", y, font="Helvetica-Oblique")
    canvas.save()


# --------------------------------------------------------------------------- #
# contract 2: the awkward one
# --------------------------------------------------------------------------- #


def build_msa_brightline(path: Path) -> None:
    """Different numbering, cap written in words, notice period in prose.

    Every one of those is a real convention, and each defeats a parser tuned to
    the first document. That is why this one is in the corpus.
    """
    canvas = pdfcanvas.Canvas(str(path), pagesize=A4)
    canvas.setTitle("Services Agreement — Brightline Systems")
    name = "SYNTHETIC SAMPLE — Services Agreement — Brightline Systems / Pennine Water"

    y = new_page(canvas, name, 1)
    y = title(canvas, "SERVICES AGREEMENT", y)
    y = subtitle(canvas, "Synthetic sample document. Not a real agreement.", y)
    y = paragraph(
        canvas,
        "THIS AGREEMENT is made on 2 September 2025 BETWEEN Brightline Systems GmbH, registered in Munich "
        'under HRB 214887 (the "Contractor"), and Pennine Water Services Limited, registered in England '
        'under number 07741902 (the "Client").',
        y,
    )
    y -= 6

    y = heading(canvas, "ARTICLE I — INTERPRETATION", y)
    y = paragraph(
        canvas,
        '1.1 In this Agreement, "Work Product" means anything created by the Contractor in performing the '
        'Services, and "Acceptance" means the Client\'s written confirmation that a Deliverable meets the '
        "agreed acceptance criteria.",
        y,
        indent=0.6 * cm,
    )

    y = heading(canvas, "ARTICLE II — DURATION", y)
    y = paragraph(
        canvas,
        "2.1 This Agreement takes effect on 2 September 2025 and, unless ended sooner under Article IV, "
        "expires on 1 September 2027.",
        y,
        indent=0.6 * cm,
    )

    y = heading(canvas, "ARTICLE III — FEES", y)
    y = paragraph(
        canvas,
        "3.1 Fees are charged monthly in arrears at the rates in Annex A. The aggregate fees payable in any "
        "contract year shall not exceed EUR 1,750,000.",
        y,
        indent=0.6 * cm,
    )
    y = paragraph(
        canvas,
        "3.2 The Client shall settle each invoice within forty-five (45) days of the invoice date.",
        y,
        indent=0.6 * cm,
    )

    y = heading(canvas, "ARTICLE IV — ENDING THIS AGREEMENT", y)
    y = paragraph(
        canvas,
        "4.1 Either party may bring this Agreement to an end at any time, provided that it first gives the "
        "other party three months' notice in writing. The parties acknowledge that a shorter period would "
        "not give sufficient time for orderly transition of the Services.",
        y,
        indent=0.6 * cm,
    )
    y = paragraph(
        canvas,
        "4.2 The Client may end this Agreement with immediate effect if the Contractor becomes insolvent, "
        "enters administration, or ceases to carry on business.",
        y,
        indent=0.6 * cm,
    )

    canvas.showPage()
    y = new_page(canvas, name, 2)

    y = heading(canvas, "ARTICLE V — LIABILITY", y)
    y = paragraph(
        canvas,
        "5.1 Save as set out in Article 5.3, the maximum aggregate liability of either party arising under "
        "or in connection with this Agreement is limited to eight hundred and fifty thousand euros (EUR "
        "850,000).",
        y,
        indent=0.6 * cm,
    )
    y = paragraph(
        canvas,
        "5.2 Neither party is liable to the other for any loss of revenue, loss of goodwill, or any "
        "indirect loss however arising.",
        y,
        indent=0.6 * cm,
    )
    y = paragraph(
        canvas,
        "5.3 Article 5.1 does not apply to liability arising from wilful misconduct or from a breach of Article VII.",
        y,
        indent=0.6 * cm,
    )

    y = heading(canvas, "ARTICLE VI — APPLICABLE LAW", y)
    y = paragraph(
        canvas,
        "6.1 This Agreement is governed by and construed in accordance with the laws of Germany, and the "
        "courts of Munich have exclusive jurisdiction over any dispute.",
        y,
        indent=0.6 * cm,
    )

    y = heading(canvas, "ARTICLE VII — CONFIDENTIALITY AND DATA", y)
    y = paragraph(
        canvas,
        "7.1 Each party shall keep the other's Confidential Information secret and shall not disclose it "
        "except to those of its personnel who need it to perform this Agreement.",
        y,
        indent=0.6 * cm,
    )
    y = paragraph(
        canvas,
        "7.2 The Contractor shall notify the Client of any personal data breach within twenty-four (24) "
        "hours and shall cooperate fully with any resulting investigation.",
        y,
        indent=0.6 * cm,
    )

    y = heading(canvas, "ARTICLE VIII — OBLIGATIONS OF THE PARTIES", y)
    y = paragraph(
        canvas,
        "8.1 The Contractor shall perform the Services in a professional manner and shall assign a named "
        "engagement lead throughout the term. 8.2 The Contractor shall carry liability insurance of at "
        "least EUR 3,000,000. 8.3 The Client shall nominate a single point of contact for acceptance "
        "decisions.",
        y,
        indent=0.6 * cm,
    )

    y -= 10
    y = paragraph(canvas, "SIGNED for Brightline Systems GmbH", y, font="Helvetica-Oblique")
    y = paragraph(canvas, "SIGNED for Pennine Water Services Limited", y, font="Helvetica-Oblique")
    canvas.save()


# --------------------------------------------------------------------------- #
# contract 3: the one that must fail validation
# --------------------------------------------------------------------------- #


def build_sow_harbourgate(path: Path) -> None:
    """A statement of work whose dates do not make sense.

    The expiry (12 January 2026) is BEFORE the effective date (1 June 2026),
    because the document was drafted by amending a previous SOW and the expiry
    was never updated. This happens constantly in real document sets, and it is
    exactly the case where an extraction pipeline must refuse to store a
    confident answer: both dates are present, both are unambiguous, and their
    relationship is impossible.

    This document is the Definition of Done's "at least one field correctly
    routed to human review".
    """
    canvas = pdfcanvas.Canvas(str(path), pagesize=A4)
    canvas.setTitle("Statement of Work — Harbourgate Consulting")
    name = "SYNTHETIC SAMPLE — Statement of Work 7 — Harbourgate Consulting / Calderdale Mutual"

    y = new_page(canvas, name, 1)
    y = title(canvas, "STATEMENT OF WORK No. 7", y)
    y = subtitle(canvas, "Synthetic sample document. Not a real agreement.", y)
    y = paragraph(
        canvas,
        "This Statement of Work is issued under the Master Services Agreement dated 4 April 2024 between "
        "Harbourgate Consulting LLP, a limited liability partnership registered in England under number "
        'OC398221 ("Consultant"), and Calderdale Mutual Insurance plc ("Client"). It takes effect on 1 '
        'June 2026 (the "Effective Date").',
        y,
    )
    y -= 6

    y = heading(canvas, "Section 1. Scope", y)
    y = paragraph(
        canvas,
        "The Consultant shall deliver a regulatory reporting readiness assessment, a remediation plan, and "
        "two workshops for the Client's finance function.",
        y,
        indent=0.6 * cm,
    )

    y = heading(canvas, "Section 2. Term", y)
    y = paragraph(
        canvas,
        "This Statement of Work expires on 12 January 2026 unless extended by written agreement of both parties.",
        y,
        indent=0.6 * cm,
    )

    y = heading(canvas, "Section 3. Termination", y)
    y = paragraph(
        canvas,
        "3.1 Either party may terminate this Statement of Work on fourteen (14) days written notice.",
        y,
        indent=0.6 * cm,
    )

    y = heading(canvas, "Section 4. Fees", y)
    y = paragraph(
        canvas,
        "4.1 Fees are fixed at GBP 185,000 exclusive of value added tax, invoiced on completion of each "
        "milestone in Section 6.",
        y,
        indent=0.6 * cm,
    )

    y = heading(canvas, "Section 5. Limitation of Liability", y)
    y = paragraph(
        canvas,
        "5.1 The Consultant's total liability under this Statement of Work is limited to GBP 185,000, being "
        "the fees payable under it.",
        y,
        indent=0.6 * cm,
    )

    y = heading(canvas, "Section 6. Milestones", y)
    y = table(
        canvas,
        [
            ["Milestone", "Deliverable", "Due", "Fee (GBP)"],
            ["M1", "Readiness assessment", "2026-07-15", "65,000"],
            ["M2", "Remediation plan", "2026-08-28", "70,000"],
            ["M3", "Workshops delivered", "2026-09-30", "50,000"],
        ],
        y,
        [2.2 * cm, 6.4 * cm, 3.4 * cm, 3.4 * cm],
    )

    y = heading(canvas, "Section 7. Governing Law", y)
    y = paragraph(
        canvas,
        "7.1 This Statement of Work is governed by the laws of England and Wales.",
        y,
        indent=0.6 * cm,
    )
    canvas.save()


# --------------------------------------------------------------------------- #
# financial statements
# --------------------------------------------------------------------------- #


def build_fs_northwind(path: Path) -> None:
    """Line items that reconcile."""
    canvas = pdfcanvas.Canvas(str(path), pagesize=A4)
    canvas.setTitle("Annual Financial Statements 2025 — Northwind Analytics")
    name = "SYNTHETIC SAMPLE — Annual Financial Statements — Northwind Analytics Limited"

    y = new_page(canvas, name, 1)
    y = title(canvas, "NORTHWIND ANALYTICS LIMITED", y)
    y = title(canvas, "Annual Financial Statements", y, size=11.5)
    y = subtitle(canvas, "For the year ended 31 December 2025. Synthetic sample. All figures GBP thousands.", y)

    y = heading(canvas, "Statement of Comprehensive Income", y)
    y = table(
        canvas,
        [
            ["Line item", "2025", "2024"],
            ["Revenue", "48,200", "41,650"],
            ["Cost of sales", "(19,280)", "(17,090)"],
            ["Gross profit", "28,920", "24,560"],
            ["Operating expenses", "(21,340)", "(18,970)"],
            ["Operating profit", "7,580", "5,590"],
            ["Finance costs", "(1,120)", "(1,240)"],
            ["Profit before tax", "6,460", "4,350"],
            ["Tax", "(1,615)", "(1,088)"],
            ["Net income", "4,845", "3,262"],
        ],
        y,
        [8.0 * cm, 4.0 * cm, 4.0 * cm],
    )

    y = paragraph(
        canvas,
        "Gross profit is revenue less cost of sales. Operating profit is gross profit less operating "
        "expenses. Profit before tax is operating profit less finance costs. All figures are presented in "
        "thousands of pounds sterling and are stated on a continuing operations basis.",
        y,
    )

    y = heading(canvas, "Segment Revenue", y)
    y = table(
        canvas,
        [
            ["Segment", "2025", "2024"],
            ["Platform subscriptions", "31,400", "26,800"],
            ["Professional services", "13,900", "12,150"],
            ["Support and training", "2,900", "2,700"],
            ["Total revenue", "48,200", "41,650"],
        ],
        y,
        [8.0 * cm, 4.0 * cm, 4.0 * cm],
    )
    canvas.save()


def build_fs_brightline(path: Path) -> None:
    """Line items that do NOT reconcile, by 41 thousand.

    Gross profit is stated as 12,530 where revenue less cost of sales is
    12,571. That is the sort of discrepancy a human must look at: it could be a
    rounding convention, a restatement, or a transcription error, and an
    extraction pipeline is in no position to decide which. The validation layer's
    job is to say "these do not add up", not to pick a winner.
    """
    canvas = pdfcanvas.Canvas(str(path), pagesize=A4)
    canvas.setTitle("Annual Report 2025 — Brightline Systems")
    name = "SYNTHETIC SAMPLE — Annual Report — Brightline Systems GmbH"

    y = new_page(canvas, name, 1)
    y = title(canvas, "BRIGHTLINE SYSTEMS GMBH", y)
    y = title(canvas, "Annual Report and Accounts", y, size=11.5)
    y = subtitle(canvas, "For the year ended 31 December 2025. Synthetic sample. All figures EUR thousands.", y)

    y = heading(canvas, "Income Statement", y)
    y = table(
        canvas,
        [
            ["Line item", "2025", "2024"],
            ["Revenue", "29,840", "27,410"],
            ["Cost of sales", "(17,269)", "(16,020)"],
            ["Gross profit", "12,530", "11,390"],
            ["Operating expenses", "(9,880)", "(9,140)"],
            ["Operating profit", "2,650", "2,250"],
            ["Finance costs", "(410)", "(465)"],
            ["Profit before tax", "2,240", "1,785"],
            ["Tax", "(672)", "(536)"],
            ["Net income", "1,568", "1,249"],
        ],
        y,
        [8.0 * cm, 4.0 * cm, 4.0 * cm],
    )

    y = paragraph(
        canvas,
        "Comparative figures for 2024 have been restated to reflect the reclassification of hosting costs "
        "from operating expenses to cost of sales. The directors consider the restatement immaterial to the "
        "presentation of the results.",
        y,
    )

    y = heading(canvas, "Revenue by Region", y)
    y = table(
        canvas,
        [
            ["Region", "2025", "2024"],
            ["Germany", "16,100", "15,300"],
            ["Rest of Europe", "10,240", "9,110"],
            ["Other", "3,500", "3,000"],
            ["Total revenue", "29,840", "27,410"],
        ],
        y,
        [8.0 * cm, 4.0 * cm, 4.0 * cm],
    )
    canvas.save()


BUILDERS = {
    "msa-northwind.pdf": build_msa_northwind,
    "msa-brightline.pdf": build_msa_brightline,
    "sow-harbourgate.pdf": build_sow_harbourgate,
    "fs-northwind-2025.pdf": build_fs_northwind,
    "fs-brightline-2025.pdf": build_fs_brightline,
}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, builder in BUILDERS.items():
        path = OUT / name
        builder(path)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
