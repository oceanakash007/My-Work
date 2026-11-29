"""Report figures. Static PNGs, one message per chart."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve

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


def pr_curves(y, scores: dict[str, np.ndarray], path: Path, note: str = "") -> None:
    """Precision-recall curves for up to four learned models."""
    fig, ax = _axes(f"Precision-recall on the test period{note}", "Recall", "Precision")
    for (name, p), color in zip(scores.items(), SERIES):
        prec, rec, _ = precision_recall_curve(y, p)
        ax.plot(rec, prec, color=color, linewidth=2, label=name)
    ax.axhline(y.mean(), color=MUTED, linewidth=1, linestyle=":")
    ax.text(0.99, y.mean() + 0.015, f"no-skill = prevalence ({y.mean():.2%})",
            color=MUTED, fontsize=8, ha="right")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="lower left")
    _save(fig, path)


def cost_vs_threshold(thresholds, costs, chosen: float, baseline: float, path: Path,
                      note: str = "") -> None:
    """Validation cost as the alert threshold moves; marks the chosen point."""
    fig, ax = _axes(f"Validation cost by alert threshold{note}",
                    "Score threshold (alert when score is at or above)", "Total cost")
    finite = np.isfinite(thresholds)
    ax.plot(thresholds[finite], costs[finite], color=SERIES[0], linewidth=2)
    ax.axhline(baseline, color=MUTED, linewidth=1, linestyle=":")
    ax.text(0.99, baseline, "no model: every fraud is lost ", color=MUTED, fontsize=8,
            ha="right", va="bottom", transform=ax.get_yaxis_transform())
    best = float(costs[np.argmin(np.abs(thresholds - chosen))])
    ax.scatter([chosen], [best], s=60, color=SERIES[0], edgecolor=SURFACE, linewidth=2, zorder=3)
    ax.annotate(f"chosen threshold {chosen:.3f}", (chosen, best), xytext=(10, 14),
                textcoords="offset points", color=INK, fontsize=8)
    ax.set_xscale("log")
    ax.set_ylim(bottom=0)
    _save(fig, path)


def feature_importance(names, gains, path: Path, top: int = 15, note: str = "") -> None:
    """Share of total split gain per feature (single series, so no legend)."""
    gains = np.asarray(gains, dtype=float)
    share = gains / max(gains.sum(), 1e-12)
    order = np.argsort(share)[-top:]
    fig, ax = _axes(f"What the model relies on: share of split gain{note}", "Share of total gain", "")
    ax.barh([names[i] for i in order], share[order], color=SERIES[0], height=0.62)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", colors=INK)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    _save(fig, path)
