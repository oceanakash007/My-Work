"""Measles vaccine introduction (1963) as an interrupted time series across US states,
with polio (1955) as a positive control and pertussis at 1963 as a negative control.

    python -m p011.pipeline --config config.yaml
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
from dsr.fetch import read_rd
from . import its


def run(config_path="config.yaml", project_dir="."):
    warnings.simplefilter("ignore")
    cfg = yaml.safe_load(Path(config_path).read_text())
    a, seed = cfg["analysis"], cfg["seed"]
    rng = env.seed_everything(seed)
    t0_, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)
    raw = read_rd(cfg["data"]["source"], root / "data")

    # ---- specification search judged by the negative control (pertussis at 1963)
    specs = {"Full period, linear trend": (1, None), "Full period, quadratic trend": (2, None),
             f"+/-{a['window_years']} years, linear trend": (1, a["window_years"]),
             f"+/-{a['window_years']} years, quadratic trend": (2, a["window_years"])}
    srows = []
    for spec, (deg, win) in specs.items():
        for dis in ("measles", "polio", "pertussis"):
            s = a[dis]
            d = its.prepare(raw, dis, s["start"], s["end"], a["min_weeks_reporting"])
            try:
                res, _ = its.fit(d, s["intervention"], s["phase_in_years"], deg, win)
                rr, lo, hi = its.effect_at(res, 5)
            except Exception:
                rr = lo = hi = np.nan
            srows.append({"Specification": spec, "Disease": dis.capitalize(), "Rate ratio at 5 years": rr,
                          "Lower 95%": lo, "Upper 95%": hi})
    sens = pd.DataFrame(srows)
    R.table("specifications", sens, "Rate ratio five years after the intervention year under four model specifications",
            {"Rate ratio at 5 years": "{:.3f}", "Lower 95%": "{:.3f}", "Upper 95%": "{:.3f}"},
            note="A specification passes the negative control if the pertussis interval includes 1.")
    neg = sens[sens.Disease == "Pertussis"].set_index("Specification")
    passing = [sp for sp in specs if neg.loc[sp, "Lower 95%"] <= 1 <= neg.loc[sp, "Upper 95%"]]
    # primary: the simplest passing specification (fewest parameters, then the longest data window)
    order = [f"+/-{a['window_years']} years, linear trend", "Full period, quadratic trend",
             f"+/-{a['window_years']} years, quadratic trend", "Full period, linear trend"]
    primary = next((sp for sp in order if sp in passing), order[0])
    DEG, WIN = specs[primary]
    R.scalar("primary_spec", primary.replace("+/-", "plus or minus "), "{}")
    R.scalar("n_passing", len(passing), "{:d}")
    for sp in specs:
        tag = {"Full period, linear trend": "fl", "Full period, quadratic trend": "fq"}.get(sp, "wl" if "linear" in sp else "wq")
        r = neg.loc[sp]
        R.estimate(f"neg_{tag}", {"estimate": r["Rate ratio at 5 years"], "ci_low": r["Lower 95%"], "ci_high": r["Upper 95%"]}, "{:.2f}")
    R.scalar("window_years", a["window_years"], "{:d}")

    rows, fits, data = [], {}, {}
    for dis in ("measles", "polio", "pertussis"):
        s = a[dis]
        d = its.prepare(raw, dis, s["start"], s["end"], a["min_weeks_reporting"])
        res, df = its.fit(d, s["intervention"], s["phase_in_years"], DEG, WIN)
        fits[dis], data[dis] = res, d
        for yrs in (2, 5, 10):
            rr, lo, hi = its.effect_at(res, yrs)
            rows.append({"Disease": dis.capitalize(), "Intervention year": s["intervention"], "Years after": yrs,
                         "Rate ratio": rr, "Lower 95%": lo, "Upper 95%": hi})
            R.estimate(f"rr_{dis}_{yrs}", {"estimate": rr, "ci_low": lo, "ci_high": hi}, "{:.2f}")
        R.scalar(f"n_{dis}", len(d), "{:,}")
        R.scalar(f"states_{dis}", d.state.nunique(), "{:d}")
        R.scalar(f"alpha_{dis}", float(res.params["alpha"]), "{:.2f}")
        R.scalar(f"pre_trend_{dis}", float(np.exp(res.params["time"])), "{:.2f}")
    R.table("effects", pd.DataFrame(rows),
            f"Rate ratios (observed vs projected without the intervention), primary specification: {primary}",
            {"Rate ratio": "{:.3f}", "Lower 95%": "{:.3f}", "Upper 95%": "{:.3f}"},
            note="Negative binomial models with state fixed effects, exposure = population x weeks reported / 52, "
                 "two-year phase-in excluded, standard errors clustered by state. Polio is a positive control "
                 "(vaccine licensed 1955); pertussis at 1963 is a negative control.")

    # ---- measles: national observed vs counterfactual, cases averted 1965-1980
    s = a["measles"]
    d = data["measles"]
    T0, ph = s["intervention"], s["phase_in_years"]
    # Counterfactual projections are credible only over a short horizon (the negative control fails at 10 years),
    # so cases averted are summed over the first five post-phase-in years.
    hi_year = T0 + ph + 4
    post = d[d.year.between(T0 + ph, hi_year)].reset_index(drop=True)
    res = fits["measles"]
    cf = its.predict(res, post, T0, ph, counterfactual=True, degree=DEG)
    averted = cf.sum() - post["count"].sum()
    states = d.state.unique()
    boot = []
    with env.timer(timing, "bootstrap_seconds"):
        for _ in range(a["n_boot"]):
            pick = rng.choice(states, len(states))
            db = pd.concat([d[d.state == st].assign(state=f"{st}_{i}") for i, st in enumerate(pick)], ignore_index=True)
            try:
                rb, _ = its.fit(db, T0, ph, DEG, WIN)
            except Exception:
                continue
            pb = db[db.year.between(T0 + ph, hi_year)].reset_index(drop=True)
            boot.append(its.predict(rb, pb, T0, ph, True, degree=DEG).sum() - pb["count"].sum())
    boot = np.array(boot)
    R.estimate("averted_millions", {"estimate": averted / 1e6, "ci_low": np.percentile(boot, 2.5) / 1e6,
                                    "ci_high": np.percentile(boot, 97.5) / 1e6}, "{:.1f}")
    R.scalar("observed_post_thousands", post["count"].sum() / 1e3, "{:,.0f}")
    R.scalar("cf_post_millions", cf.sum() / 1e6, "{:.1f}")
    R.scalar("averted_from", T0 + ph, "{:d}")
    R.scalar("averted_to", hi_year, "{:d}")
    R.scalar("n_boot", len(boot), "{:d}")
    pre = d[d.year.between(1950, T0 - 1)]
    R.scalar("pre_rate_mean", (pre["count"].sum() / pre["exposure"].sum()) * 1e5, "{:.0f}")
    late = d[d.year.between(1975, 1980)]
    R.scalar("late_rate_mean", (late["count"].sum() / late["exposure"].sum()) * 1e5, "{:.1f}")

    # ---- figures
    nat = d.groupby("year").agg(count=("count", "sum"), exposure=("exposure", "sum"))
    nat["rate"] = nat["count"] / nat["exposure"] * 1e5
    cf_nat = post.assign(cf=cf).groupby("year").cf.sum() / post.groupby("year").exposure.sum() * 1e5
    fig, ax = plots.figure(6.2, 3.4)
    ax.plot(nat.index, nat.rate, color=plots.SERIES[0], linewidth=1.6, label="Observed")
    ax.plot(cf_nat.index, cf_nat.values, color=plots.SERIES[1], linewidth=1.6, linestyle="--", label="Projected without vaccine")
    ax.axvline(T0, color=plots.MUTED, linestyle=":", linewidth=0.9)
    ax.text(T0 + 0.5, nat.rate.max() * 0.9, "vaccine licensed", color=plots.MUTED, fontsize=8)
    plots.log_axis(ax, "y")
    ax.set_ylabel("Reported measles per 100,000 (log scale)")
    ax.set_xlabel("Year")
    ax.legend(loc="lower left")
    R.figure("national", plots.save(fig, root / "reports/figures/national"))

    piv = d.pivot_table(index="state", columns="year", values="rate")
    piv = piv.loc[piv.mean(axis=1).sort_values().index]
    fig, ax = plots.figure(6.8, 6.4)
    from matplotlib.colors import LinearSegmentedColormap, LogNorm
    cmap = LinearSegmentedColormap.from_list("seq", ["#ffffff"] + plots.SEQ)
    im = ax.imshow(piv.clip(lower=0.1).to_numpy(), aspect="auto", cmap=cmap, norm=LogNorm(vmin=0.1, vmax=piv.max().max()),
                   interpolation="nearest")
    ax.set_yticks(range(len(piv)), piv.index, fontsize=5.5)
    cols = list(piv.columns)
    ticks = [i for i, y in enumerate(cols) if y % 10 == 0]
    ax.set_xticks(ticks, [cols[i] for i in ticks])
    ax.axvline(cols.index(T0) - 0.5 if T0 in cols else 0, color=plots.INK, linewidth=1.2)
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("Cases per 100,000 (log scale); white = not reported")
    R.figure("heatmap", plots.save(fig, root / "reports/figures/heatmap"))

    fig, ax = plots.figure(5.8, 2.8)
    eff = pd.DataFrame(rows)
    e5 = eff[eff["Years after"] == 5]
    plots.forest(ax, [f"{r.Disease} ({r[2]})" for r in e5.itertuples()], e5["Rate ratio"], e5["Lower 95%"], e5["Upper 95%"],
                 ref=1.0, log=True, xlabel="Rate ratio five years after the intervention year (95% CI), log scale")
    R.figure("controls", plots.save(fig, root / "reports/figures/controls"))

    timing["total_seconds"] = round(time.time() - t0_, 1)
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
