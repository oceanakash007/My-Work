"""Kaya/LMDI decomposition of CO2 change and decoupling from GDP, 1990-2022.

    python -m p070.pipeline --config config.yaml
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

from dsr import env, plots, report
from dsr.fetch import fetch
from .lmdi import factors, kaya_lmdi

LAB = ["Population", "Affluence (GDP per person)", "Energy intensity (energy per GDP)", "Carbon intensity (CO2 per energy)"]


def decompose(r0, r1):
    f0 = factors(r0.population, r0.gdp, r0.primary_energy_consumption, r0.co2)
    f1 = factors(r1.population, r1.gdp, r1.primary_energy_consumption, r1.co2)
    return kaya_lmdi(r0.co2, r1.co2, f0, f1)


def run(config_path="config.yaml", project_dir="."):
    warnings.simplefilter("ignore")
    cfg = yaml.safe_load(Path(config_path).read_text())
    a, seed = cfg["analysis"], cfg["seed"]
    env.seed_everything(seed)
    t0, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)

    d = pd.read_csv(fetch(cfg["data"]["source"], root / "data"))
    s0, s1, e = a["start"], a["decouple_start"], a["end"]
    need = ["population", "gdp", "primary_energy_consumption", "co2"]
    w = d[d.country == "World"].set_index("year")
    R.scalar("world_co2_start", w.loc[s0, "co2"] / 1000, "{:.1f}")
    R.scalar("world_co2_end", w.loc[e, "co2"] / 1000, "{:.1f}")
    rows = []
    for (y0, y1) in [(s0, 2000), (2000, 2010), (2010, e), (s0, e)]:
        parts = decompose(w.loc[y0], w.loc[y1])
        rows.append({"Period": f"{y0}-{y1}", "CO2 change (Gt)": (w.loc[y1, "co2"] - w.loc[y0, "co2"]) / 1000} | {k: v / 1000 for k, v in parts.items()})
    W = pd.DataFrame(rows)
    R.table("world", W, "LMDI decomposition of the change in world fossil and industry CO2 emissions (Gt CO2)", {c: "{:+.2f}" for c in W.columns if c != "Period"},
            note="Additive LMDI-I; the four factor contributions sum exactly to the change.")
    full = W.iloc[-1]
    for k, lab in zip(["pop", "aff", "ei", "ci"], LAB):
        R.scalar(f"world_{k}", full[lab], "{:+.1f}")
    R.scalar("world_chg", full["CO2 change (Gt)"], "{:+.1f}")

    # countries
    c = d[d.iso_code.notna() & (d.iso_code.str.len() == 3)]
    g = c[c.year.isin([s1, e])].dropna(subset=need + ["consumption_co2"]).pivot(index="country", columns="year")
    g = g[[(col, y) for col in need + ["consumption_co2"] for y in (s1, e)]].dropna()
    g = g[g[("population", e)] >= a["min_pop"]]
    out = pd.DataFrame({"gdp_g": 100 * (g[("gdp", e)] / g[("gdp", s1)] - 1), "co2_g": 100 * (g[("co2", e)] / g[("co2", s1)] - 1),
                        "cons_g": 100 * (g[("consumption_co2", e)] / g[("consumption_co2", s1)] - 1), "co2_end": g[("co2", e)]})
    out["abs_terr"] = (out.gdp_g > 0) & (out.co2_g < 0)
    out["abs_cons"] = (out.gdp_g > 0) & (out.cons_g < 0)
    R.scalar("n_countries", len(out), "{:d}")
    R.scalar("n_abs_terr", int(out.abs_terr.sum()), "{:d}")
    R.scalar("n_abs_cons", int(out.abs_cons.sum()), "{:d}")
    R.scalar("n_both", int((out.abs_terr & out.abs_cons).sum()), "{:d}")
    R.scalar("share_co2_decoupled", 100 * out[out.abs_terr].co2_end.sum() / out.co2_end.sum(), "{:.0f}")
    big = out.sort_values("co2_end", ascending=False).head(12).copy()
    rows = []
    for ctry in big.index:
        dd = c[c.country == ctry].set_index("year")
        parts = decompose(dd.loc[s1], dd.loc[e])
        tot = dd.loc[e, "co2"] - dd.loc[s1, "co2"]
        rows.append({"Country": ctry, "GDP growth (%)": big.loc[ctry, "gdp_g"], "Territorial CO2 (%)": big.loc[ctry, "co2_g"],
                     "Consumption CO2 (%)": big.loc[ctry, "cons_g"], "Driver of largest reduction": min(parts, key=parts.get).split(" (")[0],
                     "Absolute decoupling": "yes" if big.loc[ctry, "abs_cons"] and big.loc[ctry, "abs_terr"] else ("territorial only" if big.loc[ctry, "abs_terr"] else "no")})
    B = pd.DataFrame(rows)
    R.table("countries", B, f"GDP and CO2 change for the twelve largest emitters, {s1}-{e}", {"GDP growth (%)": "{:+.0f}", "Territorial CO2 (%)": "{:+.0f}", "Consumption CO2 (%)": "{:+.0f}"})

    fig, axs = plots.figure(6.6, 3.0, ncols=2)
    cols = [plots.SERIES[3], plots.SERIES[2], plots.SERIES[0], plots.SERIES[1]]
    x = np.arange(len(W))
    pos, neg = np.zeros(len(W)), np.zeros(len(W))
    for lab, col in zip(LAB, cols):
        v = W[lab].to_numpy()
        base = np.where(v >= 0, pos, neg)
        axs[0].bar(x, v, bottom=base, color=col, width=0.6, label=lab.split(" (")[0], edgecolor="white", linewidth=0.5)
        pos, neg = pos + np.clip(v, 0, None), neg + np.clip(v, None, 0)
    axs[0].scatter(x, W["CO2 change (Gt)"], color="black", zorder=3, s=12, label="Net change")
    axs[0].axhline(0, color="black", linewidth=0.6)
    axs[0].set_xticks(x, W.Period, fontsize=7)
    axs[0].set_ylabel("Contribution (Gt CO2)")
    axs[0].legend(fontsize=6, frameon=False, loc="upper left")
    axs[0].set_ylim(top=axs[0].get_ylim()[1] * 1.45)
    clr = np.where(out.abs_terr, plots.SERIES[0], plots.NEUTRAL)
    axs[1].scatter(out.gdp_g, out.co2_g, s=np.clip(out.co2_end / 20, 4, 80), c=clr, alpha=0.7)
    axs[1].axhline(0, color=plots.MUTED, linewidth=0.8)
    axs[1].axvline(0, color=plots.MUTED, linewidth=0.8)
    axs[1].set_xlim(-60, 320)
    axs[1].set_xlabel(f"GDP growth {s1}-{e} (%)")
    axs[1].set_ylabel("Territorial CO2 change (%)")
    axs[1].set_ylim(-80, 300)
    fig.tight_layout()
    R.figure("decoupling", plots.save(fig, root / "reports/figures/decoupling"))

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
