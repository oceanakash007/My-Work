"""Portal rodent experiment: kangaroo rat exclosures vs controls, 1977-2002.

    python -m p079.pipeline --config config.yaml
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
import yaml

from dsr import env, plots, report
from dsr.fetch import read_rd
from .community import plot_year


def run(config_path="config.yaml", project_dir="."):
    warnings.simplefilter("ignore")
    cfg = yaml.safe_load(Path(config_path).read_text())
    a, seed = cfg["analysis"], cfg["seed"]
    env.seed_everything(seed)
    t0, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)

    s = read_rd(cfg["data"]["surveys"], root / "data")
    p = read_rd(cfg["data"]["plots"], root / "data")
    sp = read_rd(cfg["data"]["species"], root / "data")
    rodents = sp[sp.taxa == "Rodent"].species_id
    s = s[s.species_id.isin(rodents)]
    R.scalar("n_captures", len(s), "{:,d}")
    R.scalar("n_species", s.species_id.nunique(), "{:d}")
    R.scalar("pct_krat", 100 * s.species_id.isin(a["krats"]).mean(), "{:.0f}")
    py = plot_year(s, a["krats"]).merge(p, on="plot_id")
    full = pd.MultiIndex.from_product([p.plot_id, sorted(s.year.unique())], names=["plot_id", "year"]).to_frame(index=False).merge(p, on="plot_id")
    py = full.merge(py.drop(columns="plot_type"), on=["plot_id", "year"], how="left").fillna({"total": 0, "krat": 0, "other": 0, "shannon": 0, "richness": 0})
    cmp = py[py.plot_type.isin(["Control", "Long-term Krat Exclosure"])].copy()
    cmp["excl"] = (cmp.plot_type != "Control").astype(int)
    cmp["period"] = pd.cut(cmp.year, [a["periods"][0][0] - 1] + [q[1] for q in a["periods"]], labels=[f"{q[0]}-{q[1]}" for q in a["periods"]]).astype(str)
    rows = []
    for out, lab in [("krat", "Kangaroo rats (manipulation check)"), ("other", "Other rodents (compensation)"), ("total", "All rodents")]:
        for per in [f"{q[0]}-{q[1]}" for q in a["periods"]]:
            dd = cmp[cmp.period == per]
            fit = smf.glm(f"{out} ~ excl + C(year)", dd, family=sm.families.Poisson()).fit(scale="X2", cov_type="cluster", cov_kwds={"groups": dd.plot_id})
            ci = fit.conf_int().loc["excl"]
            rows.append({"Outcome": lab, "Period": per, "Control mean per plot-year": dd[dd.excl == 0][out].mean(),
                         "Exclosure mean": dd[dd.excl == 1][out].mean(), "Rate ratio": np.exp(fit.params["excl"]),
                         "95% CI": f"{np.exp(ci[0]):.2f}-{np.exp(ci[1]):.2f}"})
            R.scalar(f"rr_{out}_{per[:4]}", np.exp(fit.params["excl"]), "{:.2f}")
            R.scalar(f"rrci_{out}_{per[:4]}", f"{np.exp(ci[0]):.2f}-{np.exp(ci[1]):.2f}", "{}")
    T = pd.DataFrame(rows)
    R.table("effects", T, "Captures on long-term kangaroo rat exclosures relative to control plots", {"Control mean per plot-year": "{:.1f}", "Exclosure mean": "{:.1f}", "Rate ratio": "{:.2f}"},
            note="Quasi-Poisson regression with year fixed effects; standard errors clustered by plot (4 exclosure and 8 control plots).")
    # energetic compensation: other rodents on exclosures relative to krats lost
    late = cmp[cmp.year >= a["periods"][2][0]]
    lost = late[late.excl == 0].krat.mean() - late[late.excl == 1].krat.mean()
    gained = late[late.excl == 1].other.mean() - late[late.excl == 0].other.mean()
    R.scalar("comp_late", 100 * gained / lost, "{:.0f}")
    early = cmp[cmp.year <= a["periods"][0][1]]
    R.scalar("comp_early", 100 * (early[early.excl == 1].other.mean() - early[early.excl == 0].other.mean()) / (early[early.excl == 0].krat.mean() - early[early.excl == 1].krat.mean()), "{:.0f}")
    # dominant compensators in the late period
    sl = s[s.year >= a["periods"][2][0]].merge(p, on="plot_id")
    comp_sp = (sl[sl.plot_type == "Long-term Krat Exclosure"].species_id.value_counts() / 4 - sl[sl.plot_type == "Control"].species_id.value_counts() / 8).dropna().sort_values(ascending=False)
    R.scalar("top_comp", comp_sp.index[0], "{}")
    R.scalar("pb_first_year", int(s[s.species_id == "PB"].year.min()), "{:d}")
    sh = cmp.groupby(["excl"]).shannon.mean()
    R.scalar("shannon_ctrl", sh.loc[0], "{:.2f}")
    R.scalar("shannon_excl", sh.loc[1], "{:.2f}")

    fig, axs = plots.figure(6.6, 3.0, ncols=2)
    m = cmp.groupby(["year", "excl"])[["krat", "other"]].mean().unstack()
    axs[0].plot(m.index, m[("krat", 0)], color=plots.SERIES[0], label="Control")
    axs[0].plot(m.index, m[("krat", 1)], color=plots.SERIES[1], label="Krat exclosure")
    axs[0].set_ylabel("Kangaroo rat captures per plot")
    axs[0].legend(fontsize=7, frameon=False)
    axs[1].plot(m.index, m[("other", 0)], color=plots.SERIES[0], label="Control")
    axs[1].plot(m.index, m[("other", 1)], color=plots.SERIES[1], label="Krat exclosure")
    axs[1].axvline(int(s[s.species_id == "PB"].year.min()), color=plots.MUTED, linestyle="--", linewidth=0.8)
    axs[1].set_ylabel("Other rodent captures per plot")
    for ax in axs:
        ax.set_xlabel("Year")
    fig.tight_layout()
    R.figure("portal", plots.save(fig, root / "reports/figures/portal"))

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
