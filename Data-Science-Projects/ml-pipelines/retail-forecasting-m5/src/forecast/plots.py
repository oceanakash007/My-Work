"""Report figures. Static PNGs, one message per chart."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # fixed order, never cycled
NEUTRAL = "#8a8983"


def _axes(title: str, xlabel: str, ylabel: str):
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=150, facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", color=INK, fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    return fig, ax


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def accuracy_by_model(wrmsse: dict[str, float], path: Path, note: str = "") -> None:
    """Mean weighted RMSSE per method, best at the top (single series, no legend)."""
    names = sorted(wrmsse, key=wrmsse.get, reverse=True)
    vals = [wrmsse[n] for n in names]
    fig, ax = _axes(f"Forecast error by method, lower is better{note}",
                    "Revenue-weighted RMSSE, mean over backtest folds", "")
    bars = ax.barh(names, vals, color=SERIES[0], height=0.62)
    ax.bar_label(bars, fmt="%.3f", padding=4, color=INK, fontsize=8)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", colors=INK)
    ax.set_xlim(0, max(vals) * 1.12)
    _save(fig, path)


def total_sales(dates_hist, hist, dates_fc, actual, forecasts: dict[str, np.ndarray],
                path: Path, note: str = "") -> None:
    """Total daily units: recent history, the held-out actuals, and forecasts."""
    fig, ax = _axes(f"Total daily units in the last backtest fold{note}", "", "Units sold, all series")
    ax.plot(dates_hist, hist, color=NEUTRAL, linewidth=1.5, label="Actual")
    ax.plot(dates_fc, actual, color=NEUTRAL, linewidth=1.5)
    for (name, f), color in zip(forecasts.items(), SERIES):
        ax.plot(dates_fc, f, color=color, linewidth=2, label=name)
    ax.axvline(dates_fc[0], color=MUTED, linewidth=1, linestyle=":")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
    ax.text(dates_fc[0], ax.get_ylim()[1], " forecast starts", color=MUTED, fontsize=8, va="top")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="lower left")
    fig.autofmt_xdate(rotation=0, ha="center")
    _save(fig, path)


def error_by_horizon(mae: dict[str, np.ndarray], path: Path, note: str = "") -> None:
    """Does accuracy decay across the 28 days? Mean absolute error per horizon day."""
    fig, ax = _axes(f"Error by days ahead{note}", "Days ahead",
                    "Mean absolute error, units per series-day")
    for (name, v), color in zip(mae.items(), SERIES):
        ax.plot(np.arange(1, len(v) + 1), v, color=color, linewidth=2, label=name)
    ax.set_ylim(bottom=0)
    ax.set_xlim(1, len(next(iter(mae.values()))))
    ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="lower left")
    _save(fig, path)


def feature_importance(names, gains, path: Path, top: int = 15, note: str = "") -> None:
    gains = np.asarray(gains, dtype=float)
    share = gains / max(gains.sum(), 1e-12)
    order = np.argsort(share)[-top:]
    fig, ax = _axes(f"What the model relies on: share of split gain{note}", "Share of total gain", "")
    ax.barh([names[i] for i in order], share[order], color=SERIES[0], height=0.62)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", colors=INK)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    _save(fig, path)
