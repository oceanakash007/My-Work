"""Generate the sample PDF corpus.

The PDFs in `data/corpus/` are committed, so the quickstart, the tests and the
evaluation all work out of the box with no network. This script is what
produced them, kept in the repository for three reasons:

* the corpus is *designed evidence* — the charts carry facts that appear
  nowhere in the body text, which is what makes "answerable only from the
  image" a testable property rather than a claim;
* a reviewer can see exactly what is in each figure and check the golden
  answers against it;
* regenerating is how you add a document type (a new layout, a new chart kind)
  without hand-building a PDF.

Determinism matters here. Matplotlib is pinned to the Agg backend with a fixed
font and no random data, so re-running this produces byte-comparable charts and
the committed PDFs do not churn in every diff.

Run: `python scripts/make_corpus.py` (writes into data/corpus/).
"""

from __future__ import annotations

import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.pdfgen import canvas as pdfcanvas  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data" / "corpus"

PAGE_W, PAGE_H = A4
MARGIN = 2.0 * cm
GUTTER = 0.8 * cm
COLUMN_W = (PAGE_W - 2 * MARGIN - GUTTER) / 2

# One font, one size, no styling flourishes: the layout parser is being
# exercised on column geometry and figure placement, not on typography.
BODY_FONT = "Helvetica"
BODY_SIZE = 9.5
LEADING = 12.5

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.grid": False,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
    }
)


# --------------------------------------------------------------------------- #
# charts
# --------------------------------------------------------------------------- #


def _png(figure: plt.Figure) -> bytes:
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", facecolor="white")
    plt.close(figure)
    return buffer.getvalue()


def line_chart_rising() -> bytes:
    """Peak demand by year. The *trend* is the fact; no number is in the text."""
    figure, axes = plt.subplots(figsize=(3.6, 2.2))
    years = [2019, 2020, 2021, 2022, 2023, 2024]
    demand = [41.0, 43.5, 47.0, 52.5, 58.0, 64.5]
    axes.plot(years, demand, color="#1a4fa0", linewidth=2.4, marker="o", markersize=4)
    axes.set_xlabel("year")
    axes.set_ylabel("peak demand (GW)")
    axes.set_ylim(35, 70)
    for spine in ("top", "right"):
        axes.spines[spine].set_visible(False)
    return _png(figure)


def bar_chart_costs() -> bytes:
    """Cost per kWh by storage technology. The cheapest bar is the answer."""
    figure, axes = plt.subplots(figsize=(3.6, 2.2))
    labels = ["Li-ion", "Flow", "Thermal", "Pumped", "Hydrogen"]
    values = [132.0, 148.0, 96.0, 71.0, 205.0]
    axes.bar(labels, values, color="#8c1f2f", width=0.6)
    axes.set_ylabel("levelised cost ($/MWh)")
    axes.set_ylim(0, 230)
    for spine in ("top", "right"):
        axes.spines[spine].set_visible(False)
    return _png(figure)


def bar_chart_outages() -> bytes:
    """Outage causes. Deliberately a bar chart, not a pie: the reader below
    parses bars from pixels, and claiming to read a pie it cannot parse would
    be the kind of quiet overreach this repository is written against."""
    figure, axes = plt.subplots(figsize=(3.6, 2.2))
    labels = ["Weather", "Equipment", "Vegetation", "Animal", "Human"]
    values = [214.0, 138.0, 96.0, 44.0, 21.0]
    axes.bar(labels, values, color="#2f6d3a", width=0.6)
    axes.set_ylabel("incidents (2024)")
    axes.set_ylim(0, 240)
    for spine in ("top", "right"):
        axes.spines[spine].set_visible(False)
    return _png(figure)


def line_chart_falling() -> bytes:
    """Reserve margin, declining. Pairs with the rising chart so a query about
    a *direction* cannot be satisfied by matching the word "chart"."""
    figure, axes = plt.subplots(figsize=(3.6, 2.2))
    years = [2024, 2025, 2026, 2027, 2028, 2029, 2030]
    margin = [19.5, 17.8, 15.9, 13.6, 11.8, 9.9, 7.5]
    axes.plot(years, margin, color="#a8540a", linewidth=2.4, marker="s", markersize=4)
    axes.set_xlabel("year")
    axes.set_ylabel("reserve margin (%)")
    axes.set_ylim(5, 22)
    for spine in ("top", "right"):
        axes.spines[spine].set_visible(False)
    return _png(figure)


def diagram_substation() -> bytes:
    """A schematic: boxes and connectors, no plotted series.

    Included so the chart reader has something it must *decline* to read as a
    chart — graceful degradation is only demonstrated if something genuinely
    falls outside what the reader handles.
    """
    figure, axes = plt.subplots(figsize=(3.8, 2.2))
    axes.set_xlim(0, 10)
    axes.set_ylim(0, 5)
    axes.axis("off")
    boxes = [
        (0.4, 2.0, "132 kV\nincomer"),
        (3.4, 2.0, "Transformer\nT1"),
        (6.6, 3.0, "Feeder A"),
        (6.6, 0.8, "Feeder B"),
    ]
    for x, y, label in boxes:
        axes.add_patch(plt.Rectangle((x, y), 2.4, 1.4, fill=False, edgecolor="#222222", linewidth=1.6))
        axes.text(x + 1.2, y + 0.7, label, ha="center", va="center", fontsize=8)
    axes.annotate("", xy=(3.4, 2.7), xytext=(2.8, 2.7), arrowprops={"arrowstyle": "->", "linewidth": 1.4})
    axes.annotate("", xy=(6.6, 3.7), xytext=(5.8, 2.9), arrowprops={"arrowstyle": "->", "linewidth": 1.4})
    axes.annotate("", xy=(6.6, 1.5), xytext=(5.8, 2.5), arrowprops={"arrowstyle": "->", "linewidth": 1.4})
    return _png(figure)


# --------------------------------------------------------------------------- #
# page construction
# --------------------------------------------------------------------------- #


def _wrap(text: str, width: float, size: float, canvas: pdfcanvas.Canvas) -> list[str]:
    words = text.split()
    lines: list[str] = []
    current: list[str] = []
    for word in words:
        trial = " ".join([*current, word])
        if canvas.stringWidth(trial, BODY_FONT, size) <= width and current:
            current.append(word)
        elif not current:
            current = [word]
        else:
            lines.append(" ".join(current))
            current = [word]
    if current:
        lines.append(" ".join(current))
    return lines


def draw_columns(canvas: pdfcanvas.Canvas, paragraphs: list[str], top: float, bottom: float) -> None:
    """Two columns, filled left then right.

    This is the layout that naive linear extraction scrambles: a text extractor
    that walks the page in reading order by y-coordinate interleaves the two
    columns line by line and produces prose that is half of one sentence
    followed by half of another. `docs/ARCHITECTURE.md` shows the before/after.
    """
    canvas.setFont(BODY_FONT, BODY_SIZE)
    column = 0
    y = top
    for paragraph in paragraphs:
        x = MARGIN + column * (COLUMN_W + GUTTER)
        for line in _wrap(paragraph, COLUMN_W, BODY_SIZE, canvas):
            if y < bottom:
                column += 1
                if column > 1:
                    return
                x = MARGIN + column * (COLUMN_W + GUTTER)
                y = top
            canvas.drawString(x, y, line)
            y -= LEADING
        y -= LEADING * 0.5


def draw_heading(canvas: pdfcanvas.Canvas, text: str, y: float, size: float = 15.0) -> float:
    canvas.setFont("Helvetica-Bold", size)
    canvas.drawString(MARGIN, y, text)
    canvas.setFont(BODY_FONT, BODY_SIZE)
    return y - size - 6


def draw_figure(canvas: pdfcanvas.Canvas, png: bytes, caption: str, y: float, width: float = 9.0 * cm) -> float:
    """Place an image with its caption directly beneath it.

    Caption *below* the figure, always: the parser associates captions by
    proximity and by the "Figure N" prefix, and a corpus where every caption is
    in the same place would not exercise the prefix rule. `field-survey.pdf`
    puts one caption above its image for exactly that reason.
    """
    from reportlab.lib.utils import ImageReader  # noqa: PLC0415

    image = ImageReader(io.BytesIO(png))
    iw, ih = image.getSize()
    height = width * ih / iw
    canvas.drawImage(image, MARGIN, y - height, width=width, height=height, mask=None)
    canvas.setFont("Helvetica-Oblique", 8.5)
    canvas.drawString(MARGIN, y - height - 12, caption)
    canvas.setFont(BODY_FONT, BODY_SIZE)
    return y - height - 28


def draw_table(canvas: pdfcanvas.Canvas, rows: list[list[str]], y: float, widths: list[float]) -> float:
    """A ruled table.

    Ruled rather than whitespace-aligned because the extractor uses ruling
    lines as its primary signal and word-column alignment as its fallback, and
    both paths need a fixture. `outage-review.pdf` carries the unruled one.
    """
    x0 = MARGIN
    height = 15.0
    canvas.setLineWidth(0.6)
    top = y
    for index, row in enumerate(rows):
        canvas.setFont("Helvetica-Bold" if index == 0 else BODY_FONT, 8.5)
        x = x0
        for cell, width in zip(row, widths, strict=True):
            canvas.drawString(x + 3, y - 10.5, cell)
            x += width
        canvas.line(x0, y - height, x0 + sum(widths), y - height)
        y -= height
    canvas.line(x0, top, x0 + sum(widths), top)
    x = x0
    for width in [*widths, 0.0]:
        canvas.line(x, top, x, y)
        x += width
    canvas.setFont(BODY_FONT, BODY_SIZE)
    return y - 14


def draw_unruled_table(canvas: pdfcanvas.Canvas, rows: list[list[str]], y: float, widths: list[float]) -> float:
    for index, row in enumerate(rows):
        canvas.setFont("Helvetica-Bold" if index == 0 else BODY_FONT, 8.5)
        x = MARGIN
        for cell, width in zip(row, widths, strict=True):
            canvas.drawString(x, y, cell)
            x += width
        y -= 14.0
    canvas.setFont(BODY_FONT, BODY_SIZE)
    return y - 10


def footer(canvas: pdfcanvas.Canvas, text: str) -> None:
    canvas.setFont("Helvetica-Oblique", 7.5)
    canvas.drawString(MARGIN, 1.2 * cm, text)
    canvas.setFont(BODY_FONT, BODY_SIZE)


# --------------------------------------------------------------------------- #
# the documents
# --------------------------------------------------------------------------- #

LOAD_TEXT = [
    "Peak system demand is the single figure around which the whole capital plan is built. It is "
    "measured at the transmission interface in half-hour settlement periods, and the annual peak is "
    "the highest such period in the calendar year. Reporting it as a single number hides more than "
    "it reveals, which is why this report presents the series rather than the latest value.",
    "The measurement methodology changed in 2021 when the settlement interface moved from the "
    "distribution boundary to the grid supply point. Figures before and after that change are not "
    "strictly comparable at the third significant figure, although the direction of travel is "
    "unaffected. Figure 1 presents the series on the revised basis throughout.",
    "Regional demand is reported separately because network constraints bind regionally and not "
    "system-wide. A region at ninety per cent of its firm capacity constrains new connections even "
    "when the system as a whole has ample headroom, and this has been the binding constraint on "
    "three of the last five connection queues.",
    "Weather normalisation is applied to the regional series but not to the system peak. The peak "
    "is an operational fact — the network either carried it or it did not — and normalising it "
    "would produce a number that no engineer could reconcile with the day it happened.",
    "Forecast demand is outside the scope of this report and is covered in the capacity forecast "
    "published separately. Readers comparing the two should note that the forecast is stated on a "
    "weather-normalised basis throughout and will therefore differ from the figures here.",
    "Data quality remains the principal caveat. Two substations reported estimated rather than "
    "metered values for part of the year following a telemetry fault, and those estimates are "
    "flagged in the regional table below.",
]

STORAGE_TEXT = [
    "Levelised cost of storage is the metric used throughout this review. It divides the whole-life "
    "cost of a system by the energy it is expected to deliver over that life, which makes "
    "technologies with very different capital and cycling profiles comparable on one axis.",
    "The comparison in Figure 2 assumes a ten-year horizon, an eight per cent discount rate and a "
    "duty cycle of one full cycle per day. Changing the duty cycle changes the ordering: "
    "technologies with high capital cost and low marginal cost improve as cycling increases, and "
    "the reverse holds for those with significant round-trip losses.",
    "Round-trip efficiency is reported separately from cost because the two do not move together. "
    "A technology can be cheap per delivered megawatt-hour and still be unattractive where the "
    "losses fall on a constrained part of the network.",
    "Hydrogen is included for completeness rather than because it is currently competitive at this "
    "duty cycle. Its position in the comparison is dominated by round-trip losses, and it improves "
    "substantially at seasonal storage durations that this review does not cover.",
    "Siting constraints are not priced in this comparison and are frequently decisive in practice. "
    "The table that follows records the constraint class for each technology alongside its "
    "efficiency.",
]

OUTAGE_TEXT = [
    "This review covers unplanned distribution outages for the 2024 calendar year. Planned outages "
    "for maintenance are excluded, as are outages on the transmission system, which are reported "
    "under a separate licence condition.",
    "Cause codes are assigned by the field crew at the point of restoration and reviewed monthly. "
    "The coding is deliberately coarse: a finer taxonomy was trialled in 2022 and abandoned when "
    "inter-coder agreement fell below a level that made the series usable.",
    "Figure 3 shows the distribution of incidents by cause. The ordering has been stable for three "
    "years, but the absolute counts are sensitive to storm frequency and should not be read as a "
    "measure of network condition without weather adjustment.",
    "Restoration time rather than incident count is the measure customers experience. The table "
    "below reports restoration time, crew usage and repeat rate by district. District performance "
    "does not track the cause mix in the chart, which is a point worth holding on to.",
]

SUBSTATION_TEXT = [
    "Grangemoor substation was re-energised in March following the transformer replacement. The "
    "single-line arrangement is unchanged from the original 1974 design, with one incomer, one "
    "transformer and two outgoing feeders.",
    "The replacement transformer is rated identically to the unit it replaced. A larger unit was "
    "considered and rejected: the busbar rating, not the transformer, is the binding constraint at "
    "this site, and uprating the busbar would have required an outage window the network could not "
    "absorb.",
    "Protection settings were re-verified against the revised impedance and are recorded in the "
    "commissioning file. No change to the feeder protection was required.",
    "Figure 4 shows the arrangement. Note that the two feeders are not interchangeable: Feeder A "
    "carries the hospital supply and is subject to a restoration priority that Feeder B is not.",
]

FORECAST_TEXT = [
    "The reserve margin is the ratio of firm capacity above forecast peak demand to that demand. "
    "It is the headline adequacy measure and, on its own, a poor one — it says nothing about when "
    "in the year the margin is thin or about correlated outage risk.",
    "Figure 5 presents the margin over the forecast horizon on a central-case basis. The central "
    "case assumes no further plant closures beyond those already notified and no acceleration of "
    "the connection queue.",
    "Sensitivities are published alongside this report. The margin is most sensitive to closure "
    "timing and least sensitive to demand growth, which is counter-intuitive until one notes that "
    "demand growth is smooth while closures are lumpy.",
    "A margin below ten per cent triggers a formal adequacy review under the licence. The central "
    "case reaches that threshold within the horizon, which is the reason this report exists.",
]

SURVEY_TEXT = [
    "Field survey of pole-mounted plant in the northern district was completed in August. The "
    "survey covered 1,840 poles and recorded condition against the standard five-point scale.",
    "The condition photograph reproduced here is typical of the Class 3 assessments, which account "
    "for the largest share of the survey and are the class where assessor disagreement is highest.",
    "Handwritten field notes were transcribed centrally. Approximately four per cent of notes could "
    "not be transcribed with confidence and were referred back to the surveyor.",
]


def build_load_report(path: Path) -> None:
    canvas = pdfcanvas.Canvas(str(path), pagesize=A4)
    canvas.setTitle("Annual Load Report 2024")
    y = draw_heading(canvas, "Annual Load Report 2024", PAGE_H - MARGIN)
    y = draw_heading(canvas, "Northwind Grid — System Planning", y, size=10.5)
    y = draw_figure(
        canvas, line_chart_rising(), "Figure 1: System peak demand by year (2019-2024), revised basis.", y - 6
    )
    draw_columns(canvas, LOAD_TEXT, y, MARGIN + 2.0 * cm)
    footer(canvas, "Northwind Grid — Annual Load Report 2024 — page 1")
    canvas.showPage()

    y = draw_heading(canvas, "Regional demand", PAGE_H - MARGIN, size=12.5)
    rows = [
        ["Region", "Peak (MW)", "Firm capacity (MW)", "Utilisation", "Data quality"],
        ["Northern", "9,420", "11,000", "86%", "metered"],
        ["Eastern", "12,880", "13,400", "96%", "metered"],
        ["Central", "18,110", "22,500", "80%", "estimated (Q3)"],
        ["Western", "7,640", "10,200", "75%", "metered"],
        ["Southern", "16,450", "18,000", "91%", "estimated (Q1)"],
    ]
    y = draw_table(canvas, rows, y, [3.2 * cm, 2.6 * cm, 3.8 * cm, 2.4 * cm, 3.6 * cm])
    draw_columns(
        canvas,
        [
            "Utilisation is computed against firm capacity rather than nameplate, which is why the "
            "Eastern figure appears high relative to the installed plant on that region's system.",
            "Two regions carry estimated values for part of the year following the telemetry fault "
            "described above. The estimates are conservative in the sense that they were produced by "
            "carrying forward the highest metered value in the preceding period.",
        ],
        y,
        MARGIN + 2.0 * cm,
    )
    footer(canvas, "Northwind Grid — Annual Load Report 2024 — page 2")
    canvas.save()


def build_storage_review(path: Path) -> None:
    canvas = pdfcanvas.Canvas(str(path), pagesize=A4)
    canvas.setTitle("Storage Economics Review")
    y = draw_heading(canvas, "Storage Economics Review", PAGE_H - MARGIN)
    y = draw_figure(
        canvas,
        bar_chart_costs(),
        "Figure 2: Levelised cost by storage technology (Li-ion, Flow, Thermal, Pumped, Hydrogen).",
        y - 6,
    )
    draw_columns(canvas, STORAGE_TEXT, y, MARGIN + 3.6 * cm)
    rows = [
        ["Technology", "Round-trip efficiency", "Siting constraint"],
        ["Li-ion", "89%", "low"],
        ["Flow", "72%", "low"],
        ["Thermal", "58%", "moderate"],
        ["Pumped", "79%", "severe (geographic)"],
        ["Hydrogen", "41%", "moderate"],
    ]
    draw_table(canvas, rows, MARGIN + 3.2 * cm, [4.0 * cm, 5.2 * cm, 5.4 * cm])
    footer(canvas, "Northwind Grid — Storage Economics Review — page 1")
    canvas.save()


def build_outage_review(path: Path) -> None:
    canvas = pdfcanvas.Canvas(str(path), pagesize=A4)
    canvas.setTitle("Distribution Outage Review 2024")
    y = draw_heading(canvas, "Distribution Outage Review 2024", PAGE_H - MARGIN)
    y = draw_figure(
        canvas,
        bar_chart_outages(),
        "Figure 3: Unplanned outages by cause, 2024 (Weather, Equipment, Vegetation, Animal, Human).",
        y - 6,
    )
    y = draw_columns(canvas, OUTAGE_TEXT, y, MARGIN + 5.0 * cm) or (MARGIN + 4.6 * cm)
    # Broken down by DISTRICT, not by cause -- and that is not a stylistic
    # choice. The cause breakdown is plotted in Figure 3 and appears nowhere in
    # any text block, which is what makes "which cause produced the most
    # outages" answerable only by looking at the picture.
    #
    # An earlier version of this table was keyed by cause, with restoration
    # times rather than incident counts, on the theory that different *numbers*
    # meant no leak. It leaked anyway: linearising the table emits every cause
    # name, so an answer that merely recited the rows contained the string
    # "Weather", and the figure-ablation check in `tests/unit/test_eval.py`
    # read that as the question surviving without the image. The lesson is that
    # a leak is a leak at the level of the *label*, not the value -- an
    # enumeration of every candidate is indistinguishable, to a substring test,
    # from having chosen one.
    rows = [
        ["District", "Mean restoration (min)", "Crews dispatched", "Repeat rate"],
        ["Northern", "142", "38", "0.11"],
        ["Central", "96", "21", "0.24"],
        ["Western", "118", "17", "0.19"],
        ["Coastal", "61", "6", "0.07"],
        ["Moorside", "203", "9", "0.05"],
    ]
    draw_unruled_table(canvas, rows, MARGIN + 4.2 * cm, [3.6 * cm, 5.2 * cm, 4.4 * cm, 3.2 * cm])
    footer(canvas, "Northwind Grid — Distribution Outage Review 2024 — page 1")
    canvas.save()


def build_substation_note(path: Path) -> None:
    canvas = pdfcanvas.Canvas(str(path), pagesize=A4)
    canvas.setTitle("Grangemoor Substation Commissioning Note")
    y = draw_heading(canvas, "Grangemoor Substation — Commissioning Note", PAGE_H - MARGIN, size=13.5)
    y = draw_figure(
        canvas, diagram_substation(), "Figure 4: Grangemoor single-line arrangement.", y - 6, width=10.0 * cm
    )
    draw_columns(canvas, SUBSTATION_TEXT, y, MARGIN + 2.0 * cm)
    footer(canvas, "Northwind Grid — Grangemoor Commissioning Note — page 1")
    canvas.save()


def build_capacity_forecast(path: Path) -> None:
    canvas = pdfcanvas.Canvas(str(path), pagesize=A4)
    canvas.setTitle("Capacity Adequacy Forecast")
    y = draw_heading(canvas, "Capacity Adequacy Forecast", PAGE_H - MARGIN)
    y = draw_figure(canvas, line_chart_falling(), "Figure 5: Central-case reserve margin, 2024-2030.", y - 6)
    draw_columns(canvas, FORECAST_TEXT, y, MARGIN + 4.0 * cm)
    rows = [
        ["Year", "Firm capacity (GW)", "Forecast peak (GW)", "Margin", "Notified closures (GW)"],
        ["2024", "77.1", "64.5", "19.5%", "0.0"],
        ["2026", "76.0", "65.6", "15.9%", "1.1"],
        ["2028", "74.2", "66.4", "11.8%", "2.9"],
        ["2030", "72.4", "67.3", "7.5%", "4.7"],
    ]
    draw_table(canvas, rows, MARGIN + 3.6 * cm, [2.2 * cm, 3.8 * cm, 3.8 * cm, 2.0 * cm, 4.4 * cm])
    footer(canvas, "Northwind Grid — Capacity Adequacy Forecast — page 1")
    canvas.save()


def build_field_survey(path: Path) -> None:
    """The awkward one: a caption *above* its image, and a photograph rather
    than a chart. It is here so the parser's caption rule and the chart
    reader's refusal path both have a fixture."""
    canvas = pdfcanvas.Canvas(str(path), pagesize=A4)
    canvas.setTitle("Northern District Field Survey")
    y = draw_heading(canvas, "Northern District Field Survey", PAGE_H - MARGIN)
    canvas.setFont("Helvetica-Oblique", 8.5)
    canvas.drawString(MARGIN, y, "Figure 6: Class 3 pole condition, typical.")
    canvas.setFont(BODY_FONT, BODY_SIZE)
    y = draw_figure(canvas, _photo_like(), "", y - 8, width=6.0 * cm)
    draw_columns(canvas, SURVEY_TEXT, y + 14, MARGIN + 2.0 * cm)
    footer(canvas, "Northwind Grid — Northern District Field Survey — page 1")
    canvas.save()


def _photo_like() -> bytes:
    """A photograph-like image: textured, no axes, no plotted series.

    Generated rather than shipped as a real photo so the corpus carries no
    third-party image, and deterministic so the committed PDF does not churn.
    """
    import numpy as np  # noqa: PLC0415

    grid = np.zeros((160, 120, 3), dtype=float)
    ys, xs = np.mgrid[0:160, 0:120]
    grid[..., 0] = 0.45 + 0.12 * np.sin(xs / 7.0) + 0.05 * np.cos(ys / 11.0)
    grid[..., 1] = 0.42 + 0.10 * np.cos(ys / 9.0)
    grid[..., 2] = 0.38 + 0.08 * np.sin((xs + ys) / 13.0)
    grid[:, 52:66, :] *= 0.55  # a darker vertical band: the pole
    figure, axes = plt.subplots(figsize=(1.8, 2.4))
    axes.imshow(grid.clip(0, 1))
    axes.axis("off")
    return _png(figure)


DOCUMENTS = {
    "annual-load-report.pdf": build_load_report,
    "storage-economics.pdf": build_storage_review,
    "outage-review.pdf": build_outage_review,
    "substation-note.pdf": build_substation_note,
    "capacity-forecast.pdf": build_capacity_forecast,
    "field-survey.pdf": build_field_survey,
}


def main() -> None:
    CORPUS.mkdir(parents=True, exist_ok=True)
    for name, builder in DOCUMENTS.items():
        builder(CORPUS / name)
        print(f"wrote {CORPUS / name}")


if __name__ == "__main__":
    main()
