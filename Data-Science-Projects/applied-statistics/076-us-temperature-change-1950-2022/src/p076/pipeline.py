"""Daily temperatures at 26 US stations in 1950 and 2022.

    python -m p076.pipeline --config config.yaml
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
from scipy import stats

from dsr import env, plots, report
from dsr.fetch import read_rd
from .compare import station_changes


def run(config_path="config.yaml", project_dir="."):
    warnings.simplefilter("ignore")
    cfg = yaml.safe_load(Path(config_path).read_text())
    a, seed = cfg["analysis"], cfg["seed"]
    env.seed_everything(seed)
    rng = np.random.default_rng(seed)
    t0, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)

    d = read_rd(cfg["data"]["source"], root / "data")
    for v in ["tmax", "tmin"]:
        d[v] = (d[v] - 32) * 5 / 9
    s = station_changes(d, 1950, 2022, a["hot_q"])
    s = s[(s.n0 >= a["min_days"]) & (s.n1 >= a["min_days"])]
    R.scalar("n_stations", len(s), "{:d}")
    R.scalar("n_days", len(d), "{:,d}")
    for v, k in [("d_tmax", "tmax"), ("d_tmin", "tmin")]:
        x = s[v].to_numpy()
        bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(a["n_boot"])]
        R.estimate(f"chg_{k}", {"estimate": x.mean(), "ci_low": np.percentile(bs, 2.5), "ci_high": np.percentile(bs, 97.5)}, "{:+.2f}")
        R.scalar(f"n_warm_{k}", int((x > 0).sum()), "{:d}")
        R.scalar(f"sign_p_{k}", stats.binomtest(int((x > 0).sum()), len(x)).pvalue, "{:.3f}")
        R.scalar(f"sd_{k}", x.std(ddof=1), "{:.2f}")
    R.scalar("hot_share", 100 * s.hot_share.mean(), "{:.0f}")
    R.scalar("cold_share", 100 * s.cold_share.mean(), "{:.0f}")
    fit = smf.ols("d_tmin ~ lat + I(lon/10) + I(elev/1000)", s).fit()
    R.scalar("r2_geo", fit.rsquared, "{:.2f}")
    R.scalar("p_geo", fit.f_pvalue, "{:.2f}")
    # same-year spatial benchmark: typical year-to-year SD of annual mean temperature at a US station is ~0.8-1 C;
    # here we estimate within-pair noise by month-level variation of differences
    d["month"] = pd.to_datetime(d.date).dt.month
    mm = d.groupby(["station", "year", "month"])[["tmax", "tmin"]].mean().unstack("year")
    md = (mm[("tmin", 2022)] - mm[("tmin", 1950)]).groupby(level=0).std()
    R.scalar("month_sd_tmin", md.median(), "{:.1f}")
    tab = s.assign(location=s.station.map(d.drop_duplicates("station").set_index("station").location)).sort_values("d_tmin")
    tab = tab[["location", "elev", "d_tmax", "d_tmin", "hot_share"]].rename(columns={"location": "Station", "elev": "Elevation (m)",
        "d_tmax": "Change in mean Tmax (C)", "d_tmin": "Change in mean Tmin (C)", "hot_share": "2022 days above 1950 Tmax p90 (%)"})
    tab["2022 days above 1950 Tmax p90 (%)"] *= 100
    R.table("stations", tab, "Change in annual mean daily maximum and minimum temperature, 2022 minus 1950",
            {"Elevation (m)": "{:.0f}", "Change in mean Tmax (C)": "{:+.2f}", "Change in mean Tmin (C)": "{:+.2f}", "2022 days above 1950 Tmax p90 (%)": "{:.0f}"},
            note="Station p90: 90th percentile of 1950 daily maxima at the same station (10% expected with no change).")

    fig, axs = plots.figure(6.6, 3.0, ncols=2)
    axs[0].scatter(s.d_tmax, s.d_tmin, color=plots.SERIES[0], s=18)
    axs[0].axhline(0, color=plots.MUTED, linewidth=0.8); axs[0].axvline(0, color=plots.MUTED, linewidth=0.8)
    axs[0].set_xlabel("Change in mean Tmax (C)")
    axs[0].set_ylabel("Change in mean Tmin (C)")
    sc = axs[1].scatter(s.lon, s.lat, c=s.d_tmin, cmap="RdBu_r", vmin=-3, vmax=3, s=40, edgecolor="black", linewidth=0.3)
    fig.colorbar(sc, ax=axs[1], label="Change in mean Tmin (C)")
    axs[1].set_xlabel("Longitude"); axs[1].set_ylabel("Latitude")
    fig.tight_layout()
    R.figure("stations", plots.save(fig, root / "reports/figures/stations"))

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
