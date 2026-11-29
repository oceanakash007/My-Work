"""One figure style for every paper.

Figures are saved as vector PDF (for LaTeX) and PNG (for Markdown). Colours
come from a fixed categorical order validated for colour-vision deficiency;
series keep their colour across figures because colour follows the entity.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SURFACE, INK, MUTED, GRID = "#ffffff", "#0b0b0b", "#52514e", "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
NEUTRAL = "#8a8983"
SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight", "pdf.fonttype": 42,
})


def figure(width: float = 6.0, height: float = 3.6, ncols: int = 1, nrows: int = 1, **kw):
    """Create a figure sized for a single journal column-pair (6 in wide)."""
    fig, ax = plt.subplots(nrows, ncols, figsize=(width, height), **kw)
    return fig, ax


def save(fig, path: str | Path) -> list[Path]:
    """Save ``path`` as .pdf and .png; returns both paths."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    outs = []
    for ext in (".pdf", ".png"):
        p = path.with_suffix(ext)
        fig.savefig(p, dpi=200 if ext == ".png" else None)
        outs.append(p)
    plt.close(fig)
    return outs


def bar_ci(ax, labels: Sequence[str], est, lo, hi, color: str = SERIES[0], fmt: str = "{:.3f}",
           horizontal: bool = True, sort: bool = True):
    """Bars with 95% intervals and value labels; single series, so no legend."""
    est, lo, hi = map(np.asarray, (est, lo, hi))
    order = np.argsort(est) if sort else np.arange(len(est))
    labels = [labels[i] for i in order]
    est, lo, hi = est[order], lo[order], hi[order]
    err = np.vstack([est - lo, hi - est])
    if horizontal:
        ax.barh(labels, est, color=color, height=0.62, xerr=err,
                error_kw={"ecolor": INK, "elinewidth": 0.8, "capsize": 2.5})
        for i, (e, h) in enumerate(zip(est, hi)):
            ax.text(h, i, "  " + fmt.format(e), va="center", fontsize=7.5, color=INK)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(right=max(hi) * 1.18 if max(hi) > 0 else None)
    else:
        ax.bar(labels, est, color=color, width=0.62, yerr=err,
               error_kw={"ecolor": INK, "elinewidth": 0.8, "capsize": 2.5})
        ax.grid(axis="x", visible=False)
    return ax


def forest(ax, labels: Sequence[str], est, lo, hi, ref: float = 0.0, log: bool = False,
           xlabel: str = "Estimate (95% CI)"):
    """Forest plot of effect estimates with a reference line."""
    y = np.arange(len(labels))[::-1]
    ax.errorbar(est, y, xerr=[np.asarray(est) - np.asarray(lo), np.asarray(hi) - np.asarray(est)],
                fmt="o", color=SERIES[0], ecolor=INK, elinewidth=0.9, capsize=2.5, markersize=4.5)
    ax.axvline(ref, color=MUTED, linewidth=0.9, linestyle=":")
    ax.set_yticks(y, labels)
    ax.tick_params(axis="y", colors=INK)
    ax.grid(axis="y", visible=False)
    if log:
        log_axis(ax, "x")
    ax.set_xlabel(xlabel)
    return ax


def log_axis(ax, which: str = "x", base: float = 10):
    """Log scale with plain-number tick labels (0.5, 1, 2, 4 rather than 2^0 or 10^0)."""
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    fmt = FuncFormatter(lambda v, _: f"{v:g}")
    axis = ax.xaxis if which == "x" else ax.yaxis
    (ax.set_xscale if which == "x" else ax.set_yscale)("log", base=base)
    axis.set_major_locator(LogLocator(base=base, subs=(1.0, 2.0, 5.0) if base == 10 else (1.0,)))
    axis.set_major_formatter(fmt)
    axis.set_minor_formatter(NullFormatter())
    return ax


def calibration_plot(ax, table, label: str | None = None, color: str = SERIES[0]):
    """Reliability diagram from ``stats.reliability_table`` output."""
    lim = max(table["predicted"].max(), table["obs_high"].max()) * 1.05
    ax.plot([0, lim], [0, lim], color=MUTED, linewidth=0.9, linestyle=":")
    ax.errorbar(table["predicted"], table["observed"],
                yerr=[table["observed"] - table["obs_low"], table["obs_high"] - table["observed"]],
                fmt="o", color=color, ecolor=color, elinewidth=0.8, capsize=2, markersize=4, label=label)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Observed proportion")
    return ax


def lines(ax, x, series: dict, ylabel: str = "", xlabel: str = "", legend_loc: str = "best"):
    """Several series against x, fixed colour order, legend when more than one."""
    for (name, y), color in zip(series.items(), SERIES):
        ax.plot(x, y, color=color, linewidth=1.6, label=name)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if len(series) > 1:
        ax.legend(loc=legend_loc)
    return ax
