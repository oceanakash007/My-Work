"""Competing-risks analysis of conservatively managed localised prostate cancer.

    python -m p003.pipeline --config config.yaml
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from dsr import env, plots, report
from dsr.fetch import read_rd
from . import competing as C

COVS = ["grade_poor", "stage_T1c", "stage_T2", "age_70_74", "age_75_79", "age_80"]
LABELS = {"grade_poor": "Poorly differentiated (vs moderate)", "stage_T1c": "Stage T1c (vs T1a/b)",
          "stage_T2": "Stage T2 (vs T1a/b)", "age_70_74": "Age 70-74 (vs 66-69)", "age_75_79": "Age 75-79 (vs 66-69)",
          "age_80": "Age 80+ (vs 66-69)"}
AGES = ["66-69", "70-74", "75-79", "80+"]


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Dummy-code covariates; follow-up of 0 months is set to 0.5 (events cannot occur at time 0)."""
    d = pd.DataFrame({
        "time": df["survTime"].where(df["survTime"] > 0, 0.5).astype(float), "status": df["status"].astype(int),
        "grade": df["grade"], "stage": df["stage"], "age_group": df["ageGroup"],
        "grade_poor": (df["grade"] == "poor").astype(int), "stage_T1c": (df["stage"] == "T1c").astype(int),
        "stage_T2": (df["stage"] == "T2").astype(int), "age_70_74": (df["ageGroup"] == "70-74").astype(int),
        "age_75_79": (df["ageGroup"] == "75-79").astype(int), "age_80": (df["ageGroup"] == "80+").astype(int)})
    if not set(d["status"].unique()) <= {0, 1, 2}:
        raise ValueError("status must be 0 (censored), 1 (prostate cancer death) or 2 (other death)")
    return d


def run(config_path="config.yaml", project_dir="."):
    cfg = yaml.safe_load(Path(config_path).read_text())
    a, seed = cfg["analysis"], cfg["seed"]
    env.seed_everything(seed)
    t0, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)
    h5, h9 = a["horizons_months"]

    d = prepare(read_rd(cfg["data"]["source"], root / "data"))
    R.scalar("n", len(d), "{:,}")
    R.scalar("n_pc_deaths", int((d.status == 1).sum()), "{:,}")
    R.scalar("n_other_deaths", int((d.status == 2).sum()), "{:,}")
    R.scalar("n_zero_time", int((d.time == 0.5).sum()), "{:,}")
    R.scalar("median_fu", d.time.median(), "{:.0f}")
    R.scalar("ratio_other_pc", (d.status == 2).sum() / (d.status == 1).sum(), "{:.1f}")

    # ---- table 1: counts by covariate
    rows = []
    for var, levels in [("grade", ["mode", "poor"]), ("stage", ["T1ab", "T1c", "T2"]), ("age_group", AGES)]:
        for lv in levels:
            m = d[var] == lv
            rows.append({"Variable": {"grade": "Grade", "stage": "Stage", "age_group": "Age"}[var],
                         "Level": {"mode": "Moderately differentiated", "poor": "Poorly differentiated"}.get(lv, lv),
                         "Men": int(m.sum()), "Prostate cancer deaths": int(((d.status == 1) & m).sum()),
                         "Other deaths": int(((d.status == 2) & m).sum())})
    R.table("table1", pd.DataFrame(rows), "Men in the cohort and deaths by cause, by grade, stage and age group")

    # ---- overall CIFs and naive estimates, with bootstrap intervals
    def est(dd, t):
        aj = C.aalen_johansen(dd.time, dd.status, 1, [t])[0]
        km = C.naive_km_risk(dd.time, dd.status, 1, [t])[0]
        return aj, km

    rng = np.random.default_rng(seed)
    boot = []
    with env.timer(timing, "bootstrap_overall_seconds"):
        for _ in range(a["n_boot"]):
            dd = d.iloc[rng.integers(0, len(d), len(d))]
            aj9, km9 = est(dd, h9)
            ajo9 = C.aalen_johansen(dd.time, dd.status, 2, [h9])[0]
            boot.append({"aj9": aj9, "km9": km9, "rel9": km9 / aj9 - 1, "ajo9": ajo9})
    B = pd.DataFrame(boot)
    for t, tag in [(h5, "5"), (h9, "9")]:
        aj, km = est(d, t)
        R.scalar(f"cif_pc_{tag}", 100 * aj, "{:.1f}")
        R.scalar(f"naive_pc_{tag}", 100 * km, "{:.1f}")
        R.scalar(f"cif_other_{tag}", 100 * C.aalen_johansen(d.time, d.status, 2, [t])[0], "{:.1f}")
    aj9, km9 = est(d, h9)
    R.estimate("cif_pc_9_pct", {"estimate": 100 * aj9, "ci_low": 100 * B.aj9.quantile(.025), "ci_high": 100 * B.aj9.quantile(.975)}, "{:.1f}")
    R.estimate("naive_pc_9_pct", {"estimate": 100 * km9, "ci_low": 100 * B.km9.quantile(.025), "ci_high": 100 * B.km9.quantile(.975)}, "{:.1f}")
    R.estimate("rel_overstatement_9", {"estimate": 100 * (km9 / aj9 - 1), "ci_low": 100 * B.rel9.quantile(.025),
                                       "ci_high": 100 * B.rel9.quantile(.975)}, "{:.1f}")

    # ---- 24 covariate cells: Aalen-Johansen vs naive
    cells = []
    for (g, s, ag), dd in d.groupby(["grade", "stage", "age_group"]):
        aj, km = est(dd, h9)
        cells.append({"grade": g, "stage": s, "age": ag, "n": len(dd), "aj": aj, "naive": km,
                      "other": C.aalen_johansen(dd.time, dd.status, 2, [h9])[0]})
    cells = pd.DataFrame(cells)
    cells["relative"] = cells.naive / cells.aj - 1
    cells["absolute"] = cells.naive - cells.aj
    ok = cells.aj >= 0.01                     # relative bias is undefined or unstable when the true CIF is ~0
    R.scalar("n_cells_rel", int(ok.sum()), "{:d}")
    R.scalar("cell_rel_min", 100 * cells.relative[ok].min(), "{:.0f}")
    R.scalar("cell_rel_max", 100 * cells.relative[ok].max(), "{:.0f}")
    R.scalar("cell_abs_max", 100 * cells.absolute.max(), "{:.1f}")
    from scipy.stats import spearmanr
    rho = spearmanr(cells.other[ok], cells.relative[ok])
    R.scalar("corr_other_relbias", rho.statistic, "{:.2f}")
    R.scalar("corr_other_relbias_p", rho.pvalue, "{:.3f}")
    worst = cells.sort_values("absolute").iloc[-1]
    R.scalar("worst_cell", f"{'poorly' if worst.grade == 'poor' else 'moderately'} differentiated, stage {worst.stage}, age {worst.age}", "{}")
    R.scalar("worst_aj", 100 * worst.aj, "{:.1f}")
    R.scalar("worst_naive", 100 * worst.naive, "{:.1f}")

    # ---- regression: cause-specific Cox (both causes) and Fine-Gray (prostate cancer death)
    with env.timer(timing, "models_seconds"):
        cs1 = C.cause_specific(d, 1, COVS)
        cs2 = C.cause_specific(d, 2, COVS)
        fg = C.fine_gray(d, 1, COVS)
    fg_boot = []
    with env.timer(timing, "fg_bootstrap_seconds"):
        for b in range(a["n_boot_fg"]):
            dd = d.iloc[rng.integers(0, len(d), len(d))].reset_index(drop=True)
            fg_boot.append(C.fine_gray(dd, 1, COVS).params_.to_numpy())
    fgB = np.array(fg_boot)
    tab = []
    for i, c in enumerate(COVS):
        tab.append({"Covariate": LABELS[c],
                    "CS HR, cancer death": f"{np.exp(cs1.params_[c]):.2f} ({np.exp(cs1.confidence_intervals_.loc[c].iloc[0]):.2f}-{np.exp(cs1.confidence_intervals_.loc[c].iloc[1]):.2f})",
                    "CS HR, other death": f"{np.exp(cs2.params_[c]):.2f} ({np.exp(cs2.confidence_intervals_.loc[c].iloc[0]):.2f}-{np.exp(cs2.confidence_intervals_.loc[c].iloc[1]):.2f})",
                    "Subdistribution HR, cancer death": f"{np.exp(fg.params_[c]):.2f} ({np.exp(np.percentile(fgB[:, i], 2.5)):.2f}-{np.exp(np.percentile(fgB[:, i], 97.5)):.2f})"})
        R.estimate(f"cs1_{c}", {"estimate": np.exp(cs1.params_[c]), "ci_low": np.exp(cs1.confidence_intervals_.loc[c].iloc[0]),
                                "ci_high": np.exp(cs1.confidence_intervals_.loc[c].iloc[1])}, "{:.2f}")
        R.estimate(f"cs2_{c}", {"estimate": np.exp(cs2.params_[c]), "ci_low": np.exp(cs2.confidence_intervals_.loc[c].iloc[0]),
                                "ci_high": np.exp(cs2.confidence_intervals_.loc[c].iloc[1])}, "{:.2f}")
        R.estimate(f"fg_{c}", {"estimate": np.exp(fg.params_[c]), "ci_low": np.exp(np.percentile(fgB[:, i], 2.5)),
                               "ci_high": np.exp(np.percentile(fgB[:, i], 97.5))}, "{:.2f}")
    R.table("regression", pd.DataFrame(tab),
            "Cause-specific hazard ratios (CS HR) and Fine-Gray subdistribution hazard ratios (95% CI)",
            note=f"Cause-specific intervals are model-based; subdistribution intervals are percentile bootstrap "
                 f"({a['n_boot_fg']} resamples of men).")
    R.scalar("n_boot_fg", a["n_boot_fg"], "{:d}")

    # ---- calibration of Fine-Gray predicted 9-year CIF against cell-wise Aalen-Johansen
    X = cells.assign(grade_poor=(cells.grade == "poor").astype(int), stage_T1c=(cells.stage == "T1c").astype(int),
                     stage_T2=(cells.stage == "T2").astype(int), age_70_74=(cells.age == "70-74").astype(int),
                     age_75_79=(cells.age == "75-79").astype(int), age_80=(cells.age == "80+").astype(int))
    cells["fg_pred"] = C.fine_gray_cif(fg, X[COVS], [h9])[:, 0]
    w = cells.n / cells.n.sum()
    R.scalar("fg_cell_mae", 100 * np.sum(w * np.abs(cells.fg_pred - cells.aj)), "{:.2f}")
    R.scalar("fg_cell_maxdev", 100 * np.max(np.abs(cells.fg_pred - cells.aj)), "{:.1f}")
    show = cells.assign(Grade=cells.grade.map({"mode": "Moderate", "poor": "Poor"}))[
        ["Grade", "stage", "age", "n", "aj", "naive", "fg_pred", "other"]]
    show.columns = ["Grade", "Stage", "Age", "Men", "Cancer death, AJ", "Cancer death, naive 1-KM",
                    "Cancer death, Fine-Gray", "Other death, AJ"]
    pct = lambda v: f"{100 * v:.1f}%"
    R.table("cells", show, "Nine-year cumulative incidence by grade, stage and age group",
            {c: pct for c in show.columns[4:]},
            note="AJ: Aalen-Johansen estimate. Naive 1-KM treats deaths from other causes as censoring.")

    # ---- figures
    fig, axes = plots.figure(6.6, 3.0, ncols=4, sharey=True)
    tt = np.arange(0, 120)
    for ax, ag in zip(axes, AGES):
        dd = d[d.age_group == ag]
        c1 = C.aalen_johansen(dd.time, dd.status, 1, tt)
        c2 = C.aalen_johansen(dd.time, dd.status, 2, tt)
        ax.stackplot(tt / 12, c1, c2, colors=[plots.SERIES[1], plots.SERIES[0]], alpha=0.85,
                     labels=["Prostate cancer death", "Other-cause death"])
        ax.set_title(f"Age {ag}", loc="left")
        ax.set_xlabel("Years")
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("Cumulative incidence")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncols=2, bbox_to_anchor=(0.5, -0.06))
    R.figure("stacked_cif", plots.save(fig, root / "reports/figures/stacked_cif"))

    fig, ax = plots.figure(4.6, 4.0)
    for g, col in zip(["mode", "poor"], plots.SERIES[:2]):
        m = cells.grade == g
        ax.scatter(100 * cells.aj[m], 100 * cells.naive[m], s=18 + cells.n[m] / 40, color=col, alpha=0.85,
                   edgecolor="white", linewidth=0.8, label={"mode": "Moderate grade", "poor": "Poor grade"}[g])
    lim = 100 * cells.naive.max() * 1.08
    ax.plot([0, lim], [0, lim], color=plots.MUTED, linestyle=":", linewidth=0.9)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("9-year cancer death, Aalen-Johansen (%)")
    ax.set_ylabel("9-year cancer death, naive 1-KM (%)")
    ax.legend(loc="upper left")
    R.figure("naive_vs_aj", plots.save(fig, root / "reports/figures/naive_vs_aj"))

    fig, ax = plots.figure(4.6, 4.0)
    ax.scatter(100 * cells.aj, 100 * cells.fg_pred, s=18 + cells.n / 40, color=plots.SERIES[0], edgecolor="white", linewidth=0.8)
    lim = 100 * max(cells.aj.max(), cells.fg_pred.max()) * 1.08
    ax.plot([0, lim], [0, lim], color=plots.MUTED, linestyle=":", linewidth=0.9)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("9-year cancer death, Aalen-Johansen (%)")
    ax.set_ylabel("9-year cancer death, Fine-Gray model (%)")
    R.figure("fg_calibration", plots.save(fig, root / "reports/figures/fg_calibration"))

    timing["total_seconds"] = round(time.time() - t0, 1)
    R.scalar("runtime_min", timing["total_seconds"] / 60, "{:.1f}")
    R.meta.update({"config": cfg, "versions": env.versions(), "timing": timing})
    R.write()
    print((root / "reports/results.md").read_text())
    print(json.dumps(timing))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    run(ap.parse_args().config)


if __name__ == "__main__":
    main()
