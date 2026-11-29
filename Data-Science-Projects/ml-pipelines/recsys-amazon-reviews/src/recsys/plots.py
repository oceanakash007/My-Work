"""Report figures. Static PNGs, one message per chart."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # fixed order, never cycled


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


def ndcg_by_model(rows: dict[str, tuple[float, float, float]], path: Path, note: str = "") -> None:
    """NDCG@10 per model with its 95% interval, best at the top (single series, no legend)."""
    names = sorted(rows, key=lambda n: rows[n][0])
    mean = np.array([rows[n][0] for n in names])
    err = np.array([[rows[n][0] - rows[n][1] for n in names], [rows[n][2] - rows[n][0] for n in names]])
    fig, ax = _axes(f"Ranking quality on the test period{note}", "NDCG@10, higher is better (bars: 95% interval)", "")
    ax.barh(names, mean, color=SERIES[0], height=0.62, xerr=err,
            error_kw={"ecolor": INK, "elinewidth": 1, "capsize": 3})
    for y, (m, hi) in enumerate(zip(mean, [rows[n][2] for n in names])):
        ax.text(hi, y, f"  {m:.3f}", va="center", color=INK, fontsize=8)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", colors=INK)
    ax.set_xlim(0, max(rows[n][2] for n in names) * 1.15)
    _save(fig, path)


def accuracy_vs_coverage(points: dict[str, tuple[float, float]], path: Path, note: str = "") -> None:
    """Each model as a point: share of the catalogue it ever recommends vs NDCG@10."""
    fig, ax = _axes(f"Accuracy against catalogue coverage{note}",
                    "Share of catalogue appearing in at least one top-10", "NDCG@10")
    # Labels alternate above and below so near neighbours do not collide.
    for i, (name, (cov, ndcg)) in enumerate(sorted(points.items(), key=lambda kv: kv[1])):
        ax.scatter([cov], [ndcg], s=70, color=SERIES[0], edgecolor=SURFACE, linewidth=2, zorder=3)
        ax.annotate(name, (cov, ndcg), xytext=(8, 7 if i % 2 == 0 else -13),
                    textcoords="offset points", color=INK, fontsize=8)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    top_x = max(c for c, _ in points.values())
    ax.set_xlim(-0.04 * top_x, top_x * 1.3)
    ax.set_ylim(0, max(n for _, n in points.values()) * 1.15)
    _save(fig, path)


def recall_by_history(labels: list[str], series: dict[str, list[float]], path: Path,
                      note: str = "") -> None:
    """Recall@10 by how much history the user has: who benefits from personalisation?"""
    fig, ax = _axes(f"Recall@10 by length of purchase history{note}",
                    "Items in the user's history", "Recall@10")
    x = np.arange(len(labels))
    width = 0.8 / len(series)
    for i, ((name, vals), color) in enumerate(zip(series.items(), SERIES)):
        ax.bar(x + (i - (len(series) - 1) / 2) * width, vals, width * 0.92, color=color, label=name)
    ax.set_xticks(x, labels)
    ax.tick_params(axis="x", colors=INK)
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, max(max(v) for v in series.values()) * 1.25)       # headroom for the legend
    ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="upper left", ncols=len(series))
    _save(fig, path)
