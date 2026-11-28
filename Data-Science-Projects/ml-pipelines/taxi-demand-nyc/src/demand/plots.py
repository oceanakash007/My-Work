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


def accuracy_by_model(wape: dict[str, float], path: Path, note: str = "") -> None:
    """Mean WAPE per method, best at the top (single series, no legend)."""
    names = sorted(wape, key=wape.get, reverse=True)
    vals = [wape[n] for n in names]
    fig, ax = _axes(f"Forecast error by method, lower is better{note}",
                    "WAPE (absolute error as a share of pickups), mean over backtest folds", "")
    bars = ax.barh(names, vals, color=SERIES[0], height=0.62)
    ax.bar_label(bars, labels=[f"{v:.1%}" for v in vals], padding=4, color=INK, fontsize=8)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", colors=INK)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlim(0, max(vals) * 1.15)
    _save(fig, path)


def total_demand(hours, actual, forecasts: dict[str, np.ndarray], path: Path, note: str = "") -> None:
    """City-wide hourly pickups over the last days of the final test block."""
    fig, ax = _axes(f"City-wide hourly pickups, end of the last test block{note}", "", "Pickups per hour, all zones")
    ax.plot(hours, actual, color=NEUTRAL, linewidth=1.5, label="Actual")
    for (name, f), color in zip(forecasts.items(), SERIES):
        ax.plot(hours, f, color=color, linewidth=2, label=name)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.15)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="upper left", ncols=3)
    fig.autofmt_xdate(rotation=0, ha="center")
    _save(fig, path)


def error_by_hour(wape: dict[str, list[float]], path: Path, note: str = "") -> None:
    """Where in the day is the forecast weakest? WAPE by hour of day."""
    fig, ax = _axes(f"Error by hour of day{note}", "Hour of day", "WAPE")
    for (name, v), color in zip(wape.items(), SERIES):
        ax.plot(np.arange(24), v, color=color, linewidth=2, label=name)
    ax.set_ylim(0, max(max(v) for v in wape.values()) * 1.2)
    ax.set_xlim(0, 23)
    ax.set_xticks(range(0, 24, 3))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="upper left", ncols=2)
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
