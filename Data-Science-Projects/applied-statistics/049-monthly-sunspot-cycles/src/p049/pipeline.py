"""Forecasting annual sunspot numbers: how far ahead is the solar cycle predictable?

    python -m p049.pipeline --config config.yaml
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
from . import models as M

METHODS = ["Climatology", "Naive", "Cycle naive (11 years earlier)", "AR (AIC)", "Harmonic + AR(2)", "NNAR", "Analog (nearest neighbours)", "Combination (AR, harmonic, NNAR)"]
SHORT = dict(zip(METHODS, ["clim", "naive", "cyc", "ar", "harm", "nnar", "analog", "comb"]))


def block_boot_mean(v, block, n_boot, rng):
    n = len(v)
    nb = int(np.ceil(n / block))
    out = []
    for _ in range(n_boot):
        starts = rng.integers(0, n - block + 1, nb)
        idx = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
        out.append(np.nanmean(v[idx]))
    return np.percentile(out, [2.5, 97.5])


def run(config_path="config.yaml", project_dir="."):
    warnings.simplefilter("ignore")
    cfg = yaml.safe_load(Path(config_path).read_text())
    a, seed = cfg["analysis"], cfg["seed"]
    env.seed_everything(seed)
    rng = np.random.default_rng(seed)
    t0, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)
    H = a["max_h"]

    m = pd.read_csv(fetch(cfg["data"]["source"], root / "data"))
    m["year"] = m.Month.str[:4].astype(int)
    R.scalar("n_months", len(m), "{:,d}")
    ann = m.groupby("year").Sunspots.mean()
    years = ann.index.to_numpy()
    y = ann.to_numpy()
    z = np.sqrt(y)
    R.scalar("first_year", int(years[0]), "{:d}")
    R.scalar("last_year", int(years[-1]), "{:d}")
    R.scalar("mean_annual", y.mean(), "{:.1f}")
    R.scalar("max_annual", y.max(), "{:.1f}")
    R.scalar("max_year", int(years[np.argmax(y)]), "{:d}")
    # spectral peak period
    zz = z - z.mean()
    freqs = np.fft.rfftfreq(len(zz))
    spec = np.abs(np.fft.rfft(zz)) ** 2
    R.scalar("spec_period", 1 / freqs[1:][np.argmax(spec[1:])], "{:.1f}")

    rows = []
    ar_orders = []
    with env.timer(timing, "fit_seconds"):
        for o in range(a["origins_from"], a["origins_to"] + 1):
            i = int(np.flatnonzero(years == o)[0]) + 1
            tr, te = z[:i], y[i: i + H]
            hh = len(te)
            f_ar, p = M.ar_aic(tr, hh, a["max_ar"])
            ar_orders.append(p)
            fc = {"Climatology": M.climatology(tr, hh), "Naive": M.naive(tr, hh), "Cycle naive (11 years earlier)": tr[len(tr) - 11: len(tr) - 11 + hh], "AR (AIC)": f_ar,
                  "Harmonic + AR(2)": M.harmonic(tr, hh, a["period"]),
                  "NNAR": M.nnar(tr, hh, a["nnar_lags"], a["nnar_size"], a["nnar_reps"], seed),
                  "Analog (nearest neighbours)": M.analog(tr, hh, a["analog_window"], a["analog_k"])}
            fc["Combination (AR, harmonic, NNAR)"] = (fc["AR (AIC)"] + fc["Harmonic + AR(2)"] + fc["NNAR"]) / 3
            for mth, f in fc.items():
                fy = M.back(f)
                for h in range(hh):
                    rows.append({"origin": o, "h": h + 1, "method": mth, "fc": fy[h], "y": te[h], "ae": abs(fy[h] - te[h])})
    E = pd.DataFrame(rows)
    E.to_csv(root / "reports/errors.csv", index=False)
    R.scalar("n_origins", E.origin.nunique(), "{:d}")
    R.scalar("ar_order_median", float(np.median(ar_orders)), "{:.0f}")

    hz = E.groupby(["method", "h"]).ae.mean().unstack(0)
    tab = []
    for mth in METHODS:
        s = E[E.method == mth]
        tab.append({"Method": mth, "MAE h=1": hz.loc[1, mth], "MAE h=3": hz.loc[3, mth], "MAE h=6": hz.loc[6, mth], "MAE h=11": hz.loc[11, mth],
                    "MAE (all h)": s.ae.mean(), "Skill vs climatology (%)": 100 * (1 - s.ae.mean() / E[E.method == "Climatology"].ae.mean())})
    T = pd.DataFrame(tab)
    R.table("accuracy", T, f"Mean absolute error of annual sunspot-number forecasts ({E.origin.nunique()} origins, {a['origins_from']}-{a['origins_to']})",
            {c: "{:.1f}" for c in T.columns if c.startswith("MAE")} | {"Skill vs climatology (%)": "{:+.0f}"},
            note="Models fitted to square-root annual means and back-transformed. Skill: percentage reduction in MAE relative to the training-period mean.")
    t = T.set_index("Method")
    for mth, s in SHORT.items():
        R.scalar(f"mae_{s}", t.loc[mth, "MAE (all h)"], "{:.1f}")
        R.scalar(f"maeone_{s}", t.loc[mth, "MAE h=1"], "{:.1f}")
        R.scalar(f"maesix_{s}", t.loc[mth, "MAE h=6"], "{:.1f}")
        R.scalar(f"maeeleven_{s}", t.loc[mth, "MAE h=11"], "{:.1f}")
        R.scalar(f"skill_{s}", t.loc[mth, "Skill vs climatology (%)"], "{:+.0f}")
    R.scalar("best", t["MAE (all h)"].idxmin(), "{}")

    # skill by horizon with moving-block bootstrap over origins (block = 11 years)
    P = E.pivot_table(index=["origin", "h"], columns="method", values="ae")
    sk = []
    for h in range(1, H + 1):
        Ph = P.xs(h, level="h")
        row = {"h": h}
        for mth in ["AR (AIC)", "Harmonic + AR(2)", "NNAR", "Combination (AR, harmonic, NNAR)"]:
            v = (Ph["Climatology"] - Ph[mth]).to_numpy()
            lo, hi = block_boot_mean(v, 11, a["n_boot"], rng)
            c = Ph["Climatology"].mean()
            row[mth] = 100 * v.mean() / c
            row[mth + "_lo"], row[mth + "_hi"] = 100 * lo / c, 100 * hi / c
        sk.append(row)
    SK = pd.DataFrame(sk)
    best_m = "Combination (AR, harmonic, NNAR)"
    useful = SK[SK[best_m + "_lo"] > 0].h
    R.scalar("useful_h", int(useful.max()) if len(useful) else 0, "{:d}")
    # first horizon where combination skill CI includes 0
    nz = SK[SK[best_m + "_lo"] <= 0].h
    R.scalar("first_nonsig_h", int(nz.min()) if len(nz) else H + 1, "{:d}")
    for h in [1, 3, 5, 8, 11]:
        r = SK[SK.h == h].iloc[0]
        R.estimate(f"skill_comb_h{h}", {"estimate": r[best_m], "ci_low": r[best_m + "_lo"], "ci_high": r[best_m + "_hi"]}, "{:+.0f}")
    v = (P["Combination (AR, harmonic, NNAR)"] - P["AR (AIC)"]).to_numpy()
    lo, hi = block_boot_mean(v, 11, a["n_boot"], rng)
    R.estimate("d_comb_ar", {"estimate": v.mean(), "ci_low": lo, "ci_high": hi}, "{:+.1f}")
    for h in [1, 5, 11]:
        Ph = P.xs(h, level="h")
        v = (Ph["Cycle naive (11 years earlier)"] - Ph["Combination (AR, harmonic, NNAR)"]).to_numpy()
        lo, hi = block_boot_mean(v, 11, a["n_boot"], rng)
        c = Ph["Cycle naive (11 years earlier)"].mean()
        R.estimate(f"skillcyc_comb_h{h}", {"estimate": 100 * v.mean() / c, "ci_low": 100 * lo / c, "ci_high": 100 * hi / c}, "{:+.0f}")
    v = (P["NNAR"] - P["AR (AIC)"]).to_numpy()
    lo, hi = block_boot_mean(v, 11, a["n_boot"], rng)
    R.estimate("d_nnar_ar", {"estimate": v.mean(), "ci_low": lo, "ci_high": hi}, "{:+.1f}")

    # ---- figure: (a) skill by horizon; (b) example forecasts from 1950
    fig, axs = plots.figure(6.6, 3.0, ncols=2)
    for mth, c, mk in [("Climatology", plots.MUTED, "x"), ("Cycle naive (11 years earlier)", plots.NEUTRAL, "s"), ("AR (AIC)", plots.SERIES[2], "^"),
                       ("NNAR", plots.SERIES[1], "D"), ("Combination (AR, harmonic, NNAR)", plots.SERIES[0], "o")]:
        axs[0].plot(hz.index, hz[mth], marker=mk, markersize=3, color=c, linewidth=1, label=mth.replace(" (AR, harmonic, NNAR)", ""))
    axs[0].set_xlabel("Forecast horizon (years)")
    axs[0].set_ylabel("MAE (sunspot number)")
    axs[0].set_ylim(0, hz[["Climatology"]].to_numpy().max() * 1.35)
    axs[0].legend(fontsize=6.2, frameon=False, loc="upper left", ncols=2)
    ex = 1950
    sel = E[E.origin == ex]
    win = (years >= ex - 25) & (years <= ex + H)
    axs[1].plot(years[win], y[win], color="black", linewidth=1.1, label="Observed")
    for mth, c in [("AR (AIC)", plots.SERIES[2]), ("NNAR", plots.SERIES[1]), ("Combination (AR, harmonic, NNAR)", plots.SERIES[0])]:
        s = sel[sel.method == mth]
        axs[1].plot(ex + s.h, s.fc, color=c, linewidth=1, label=mth.replace(" (AR, harmonic, NNAR)", ""))
    axs[1].axvline(ex + 0.5, color=plots.MUTED, linewidth=0.8, linestyle="--")
    axs[1].set_xlabel("Year")
    axs[1].set_ylabel("Annual mean sunspot number")
    axs[1].legend(fontsize=6.5, frameon=False, loc="upper left")
    axs[1].set_ylim(top=axs[1].get_ylim()[1] * 1.25)
    fig.tight_layout()
    R.figure("skill_example", plots.save(fig, root / "reports/figures/skill_example"))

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
