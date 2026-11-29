"""Texas maize hybrid trials (2000-2010): variance components, heritability and Finlay-Wilkinson stability.

    python -m p080.pipeline --config config.yaml
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import yaml

from dsr import env, plots, report
from dsr.fetch import read_rd
from .fw import env_index, fw


def run(config_path="config.yaml", project_dir="."):
    warnings.simplefilter("ignore")
    cfg = yaml.safe_load(Path(config_path).read_text())
    a, seed = cfg["analysis"], cfg["seed"]
    env.seed_everything(seed)
    t0, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)

    d = read_rd(cfg["data"]["source"], root / "data").dropna(subset=["yield"])
    R.scalar("n_plots", len(d), "{:,d}")
    R.scalar("n_gen", d.gen.nunique(), "{:d}")
    R.scalar("n_env", d.env.nunique(), "{:d}")
    R.scalar("n_loc", d["loc"].nunique(), "{:d}")
    R.scalar("year_min", int(d.year.min()), "{:d}")
    R.scalar("year_max", int(d.year.max()), "{:d}")
    ge = d.groupby("gen").env.nunique()
    R.scalar("pct_gen_one_env", 100 * (ge == 1).mean(), "{:.0f}")
    R.scalar("median_env_per_gen", float(ge.median()), "{:.0f}")
    R.scalar("mean_yield", d["yield"].mean(), "{:.2f}")

    # residual variance from replicates within gen x env
    cellv = d.groupby(["gen", "env"])["yield"].agg(["var", "size", "mean"]).dropna()
    s2e = float(np.average(cellv["var"], weights=cellv["size"] - 1))
    rbar = float(d.groupby(["gen", "env"]).size().mean())
    cell = d.groupby(["gen", "env", "loc", "year"])["yield"].mean().rename("y").reset_index()
    # mixed model on cell means: env fixed, gen random; residual = GxE + error/r
    m = smf.mixedlm("y ~ C(env)", cell, groups=cell.gen).fit(reml=True)
    s2g = float(m.cov_re.iloc[0, 0])
    s2res = float(m.scale)
    s2ge = max(s2res - s2e / rbar, 0.0)
    R.scalar("s2g", s2g, "{:.3f}")
    R.scalar("s2ge", s2ge, "{:.3f}")
    R.scalar("s2e", s2e, "{:.3f}")
    R.scalar("ratio_ge_g", s2ge / s2g, "{:.1f}")
    rows = []
    for ne in a["n_envs_h2"]:
        h2 = s2g / (s2g + s2ge / ne + s2e / (ne * rbar))
        rows.append({"Environments": ne, "Replicates per environment": rbar, "Entry-mean heritability": h2})
        R.scalar(f"h2_{ne}", h2, "{:.2f}")
    # environment effects: location vs year
    # environment index from the mixed model's fixed environment effects (adjusts for which hybrids were tested;
    # a simple mean of genotype-centred values is attenuated because 40% of hybrids appear in only one environment)
    fe = m.fe_params
    envs = sorted(cell.env.unique())
    eff = np.array([0.0 if e_ == envs[0] else fe.get(f"C(env)[T.{e_}]", 0.0) for e_ in envs])
    idx = pd.Series(eff - eff.mean(), index=pd.Index(envs, name="env"))
    naive = env_index(cell)
    R.scalar("naive_idx_sd_ratio", float(naive.std() / idx.std()), "{:.2f}")
    ei = idx.rename("e").reset_index().merge(cell.drop_duplicates("env")[["env", "loc", "year"]], on="env")
    fit_e = smf.ols("e ~ C(loc) + C(year)", ei).fit()
    an = __import__("statsmodels.api", fromlist=["stats"]).stats.anova_lm(fit_e, typ=2)
    ss = an["sum_sq"]
    R.scalar("pct_env_loc", 100 * ss["C(loc)"] / ss.sum(), "{:.0f}")
    R.scalar("pct_env_year", 100 * ss["C(year)"] / ss.sum(), "{:.0f}")
    R.scalar("env_range", float(idx.max() - idx.min()), "{:.1f}")
    V = pd.DataFrame([{"Component": "Genotype", "Variance": s2g}, {"Component": "Genotype x environment", "Variance": s2ge},
                      {"Component": "Plot error", "Variance": s2e}])
    V["Share (%)"] = 100 * V.Variance / V.Variance.sum()
    V = pd.concat([V, pd.DataFrame(rows).rename(columns={"Environments": "Component"}).assign(Component=lambda x: "h2 with " + x.Component.astype(str) + " env.").rename(columns={"Entry-mean heritability": "Variance"})[["Component", "Variance"]]])
    R.table("components", V, "Variance components of hybrid grain yield (Mg/ha) and entry-mean heritability", {"Variance": "{:.3f}", "Share (%)": "{:.0f}"},
            note="Genotype variance from a REML mixed model on genotype-environment means with environment fixed effects; plot error from replicate variation; heritability rows report h2.")

    # Finlay-Wilkinson for well-tested hybrids
    gens = ge[ge >= a["min_envs_fw"]].index
    F = pd.DataFrame([{"Hybrid": g} | fw(cell, idx, g) for g in gens]).sort_values("mean", ascending=False)
    F["Slope 95% CI"] = [f"{s - 1.96 * se:.2f}-{s + 1.96 * se:.2f}" for s, se in zip(F.slope, F.slope_se)]
    R.table("fw", F[["Hybrid", "n_env", "mean", "slope", "Slope 95% CI", "s2d"]].rename(columns={"n_env": "Environments", "mean": "Mean yield", "slope": "FW slope", "s2d": "Deviation variance"}),
            f"Finlay-Wilkinson stability of hybrids tested in at least {a['min_envs_fw']} environments", {"Environments": "{:d}", "Mean yield": "{:.2f}", "FW slope": "{:.2f}", "Deviation variance": "{:.2f}"})
    R.scalar("n_fw", len(F), "{:d}")
    R.scalar("fw_min", F.slope.min(), "{:.2f}")
    R.scalar("fw_max", F.slope.max(), "{:.2f}")
    R.scalar("rho_mean_slope", float(F[["mean", "slope"]].corr(method="spearman").iloc[0, 1]), "{:.2f}")

    fig, axs = plots.figure(6.6, 3.0, ncols=2)
    xs = np.linspace(idx.min(), idx.max(), 10)
    for i, (_, r) in enumerate(F.head(6).iterrows()):
        g = cell[cell.gen == r.Hybrid]
        b0 = r["mean"] - r.slope * idx.reindex(g.env).mean()
        axs[0].plot(xs, b0 + r.slope * xs, color=plots.SERIES[i % 8], label=str(r.Hybrid), linewidth=1.2)
    axs[0].plot(xs, d["yield"].mean() + xs, color="black", linestyle="--", linewidth=0.8, label="Slope 1")
    axs[0].set_xlabel("Environment index (Mg/ha)")
    axs[0].set_ylabel("Predicted yield (Mg/ha)")
    axs[0].legend(fontsize=5.5, frameon=False, ncols=2)
    ns = np.arange(1, 21)
    axs[1].plot(ns, [s2g / (s2g + s2ge / n + s2e / (n * rbar)) for n in ns], color=plots.SERIES[0])
    axs[1].set_xlabel("Number of environments")
    axs[1].set_ylabel("Entry-mean heritability")
    axs[1].set_ylim(0, 1)
    fig.tight_layout()
    R.figure("fw", plots.save(fig, root / "reports/figures/fw"))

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
