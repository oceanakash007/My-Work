"""Daily rainfall extremes (SW England, 1914-1962): GPD peaks-over-threshold vs GEV annual maxima.

    python -m p074.pipeline --config config.yaml
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats

from dsr import env, plots, report
from dsr.fetch import read_rd
from . import evt as E


def run(config_path="config.yaml", project_dir="."):
    warnings.simplefilter("ignore")
    cfg = yaml.safe_load(Path(config_path).read_text())
    a, seed = cfg["analysis"], cfg["seed"]
    env.seed_everything(seed)
    rng = np.random.default_rng(seed)
    t0, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)

    x = read_rd(cfg["data"]["source"], root / "data").dat.to_numpy(float)
    n_years = len(x) / a["days_per_year"]
    R.scalar("n_days", len(x), "{:,d}")
    R.scalar("n_years", n_years, "{:.0f}")
    R.scalar("pct_wet", 100 * (x > 0).mean(), "{:.0f}")
    R.scalar("max_rain", x.max(), "{:.1f}")

    # threshold stability
    rows = []
    for u in a["thresholds"]:
        exc = x[x > u] - u
        xi, s = E.fit_gpd(exc)
        rows.append({"Threshold (mm)": u, "Exceedances": len(exc), "Shape xi": xi, "Modified scale": s - xi * u, "Mean excess": exc.mean()})
    TS = pd.DataFrame(rows)
    R.table("thresholds", TS, "GPD fits across thresholds (stability of shape and modified scale indicates an adequate threshold)",
            {"Threshold (mm)": "{:d}", "Exceedances": "{:d}", "Shape xi": "{:+.3f}", "Modified scale": "{:.2f}", "Mean excess": "{:.2f}"})

    u = a["u"]
    exc = x[x > u] - u
    xi, s = E.fit_gpd(exc)
    rate = len(exc) / n_years
    peaks = E.decluster_runs(x, u, a["run_length"])
    xi_d, s_d = E.fit_gpd(peaks - u)
    rate_d = len(peaks) / n_years
    R.scalar("u", u, "{:d}")
    R.scalar("n_exc", len(exc), "{:d}")
    R.scalar("n_clusters", len(peaks), "{:d}")
    R.scalar("xi", xi, "{:+.3f}")
    R.scalar("sigma", s, "{:.2f}")
    R.scalar("xi_d", xi_d, "{:+.3f}")
    # likelihood-ratio test xi = 0 (exponential)
    ll_gpd = stats.genpareto.logpdf(exc, xi, scale=s).sum()
    s0 = exc.mean()
    ll_exp = stats.expon.logpdf(exc, scale=s0).sum()
    R.scalar("lr_p", stats.chi2.sf(2 * (ll_gpd - ll_exp), 1), "{:.3f}")

    # annual maxima / GEV
    yrs = np.floor(np.arange(len(x)) / a["days_per_year"]).astype(int)
    am = pd.Series(x).groupby(yrs).max()
    am = am[pd.Series(yrs).value_counts().sort_index() > 300]
    c, loc, scale = stats.genextreme.fit(am.to_numpy())
    R.scalar("gev_xi", -c, "{:+.3f}")
    R.scalar("n_blocks", len(am), "{:d}")

    out = []
    for T in a["return_periods"]:
        z_gpd = E.gpd_return_level(u, s, xi, rate, T)
        z_d = E.gpd_return_level(u, s_d, xi_d, rate_d, T)
        z_gev = E.gev_return_level(c, loc, scale, T)
        bs_g, bs_v = [], []
        for _ in range(a["n_boot"]):
            yb = rng.choice(np.unique(yrs), len(np.unique(yrs)))
            xb = np.concatenate([x[yrs == k] for k in yb])
            eb = xb[xb > u] - u
            xib, sb = E.fit_gpd(eb)
            bs_g.append(E.gpd_return_level(u, sb, xib, len(eb) / (len(xb) / a["days_per_year"]), T))
            ab = rng.choice(am.to_numpy(), len(am))
            cb, lb, scb = stats.genextreme.fit(ab)
            bs_v.append(E.gev_return_level(cb, lb, scb, T))
        out.append({"Return period (years)": T, "GPD (all exceedances)": z_gpd, "GPD 95% CI": f"{np.percentile(bs_g, 2.5):.0f}-{np.percentile(bs_g, 97.5):.0f}",
                    "GPD (declustered)": z_d, "GEV (annual maxima)": z_gev, "GEV 95% CI": f"{np.percentile(bs_v, 2.5):.0f}-{np.percentile(bs_v, 97.5):.0f}",
                    "Empirical": np.quantile(am, 1 - 1 / T) if T <= len(am) else np.nan})
        R.scalar(f"rl_gpd_{T}", z_gpd, "{:.0f}")
        R.scalar(f"rl_gev_{T}", z_gev, "{:.0f}")
        R.scalar(f"rlci_gpd_{T}", out[-1]["GPD 95% CI"], "{}")
        R.scalar(f"rlci_gev_{T}", out[-1]["GEV 95% CI"], "{}")
    RL = pd.DataFrame(out)
    R.table("returns", RL, f"Daily rainfall return levels (mm); GPD threshold {u} mm, {n_years:.0f} years", {"Return period (years)": "{:d}", "GPD (all exceedances)": "{:.0f}",
            "GPD (declustered)": "{:.0f}", "GEV (annual maxima)": "{:.0f}", "Empirical": "{:.0f}"},
            note="Bootstrap intervals resample years (GPD) or annual maxima (GEV), 1,000 replicates. Empirical: quantile of annual maxima.")
    w100 = [float(v) for v in RL.iloc[-1]["GPD 95% CI"].split("-")]
    v100 = [float(v) for v in RL.iloc[-1]["GEV 95% CI"].split("-")]
    R.scalar("width_ratio", (v100[1] - v100[0]) / (w100[1] - w100[0]), "{:.1f}")

    fig, axs = plots.figure(6.6, 3.0, ncols=2)
    th = np.arange(5, 60)
    axs[0].plot(th, E.mean_excess(x, th), color=plots.SERIES[0])
    axs[0].axvline(u, color=plots.MUTED, linestyle="--", linewidth=0.8)
    axs[0].set_xlabel("Threshold (mm)")
    axs[0].set_ylabel("Mean excess (mm)")
    Ts = np.logspace(0.05, 2.5, 50)
    axs[1].plot(Ts, [E.gpd_return_level(u, s, xi, rate, T) for T in Ts], color=plots.SERIES[0], label="GPD")
    axs[1].plot(Ts, [E.gev_return_level(c, loc, scale, T) for T in Ts], color=plots.SERIES[1], label="GEV")
    srt = np.sort(am.to_numpy())
    emp_T = 1 / (1 - (np.arange(1, len(srt) + 1) - 0.44) / (len(srt) + 0.12))
    axs[1].scatter(emp_T, srt, s=8, color="black", label="Annual maxima")
    axs[1].set_xscale("log")
    axs[1].set_xlabel("Return period (years)")
    axs[1].set_ylabel("Daily rainfall (mm)")
    axs[1].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    R.figure("evt", plots.save(fig, root / "reports/figures/evt"))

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
