"""Brand choice for canned tuna: conditional and nested logit with brand loyalty (Kim, Blattberg and Rossi 1995 data).

    python -m p026.pipeline --config config.yaml
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats

from dsr import env, plots, report
from dsr.fetch import read_rd
from . import logit as Lg

NAMES = {"skw": "StarKist water", "cosw": "Chicken of the Sea water", "pw": "Private label water", "sko": "StarKist oil", "coso": "Chicken of the Sea oil"}


def run(config_path="config.yaml", project_dir="."):
    cfg = yaml.safe_load(Path(config_path).read_text())
    a, seed = cfg["analysis"], cfg["seed"]
    env.seed_everything(seed)
    t0, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)
    alts = a["alternatives"]
    J = len(alts)
    nest_of = np.array([0 if x in a["nests"]["water"] else 1 for x in alts])

    d = read_rd(cfg["data"]["source"], root / "data")
    d.columns = [c.replace("Tuna.", "") for c in d.columns]
    d = d.sort_values(["hid", "id"]).reset_index(drop=True)
    d["y"] = d.choice.map({x: i for i, x in enumerate(alts)})
    d["prev"] = d.groupby("hid").y.shift(1)
    d["seq"] = d.groupby("hid").cumcount()
    d["n_hh"] = d.groupby("hid").y.transform("size")
    R.scalar("n", len(d), "{:,}")
    R.scalar("n_hh", d.hid.nunique(), "{:,}")
    for x in alts:
        R.scalar(f"share_{x}", 100 * (d.choice == x).mean(), "{:.1f}")
        R.scalar(f"price_{x}", 100 * d[f"price.{x}"].mean(), "{:.0f}")
    R.scalar("pct_repeat", 100 * (d.y == d.prev)[d.prev.notna()].mean(), "{:.0f}")

    # estimation sample: purchases with a previous purchase; holdout = last purchase of households with >= 3
    e = d[d.prev.notna()].copy()
    test_mask = (e.seq == e.n_hh - 1) & (e.n_hh >= 3)
    tr, te = e[~test_mask], e[test_mask]
    R.scalar("n_train", len(tr), "{:,}")
    R.scalar("n_test", len(te), "{:,}")

    def mats(s):
        P = s[[f"price.{x}" for x in alts]].to_numpy()
        L = np.zeros((len(s), J))
        L[np.arange(len(s)), s.prev.astype(int).to_numpy()] = 1
        return P, L, s.y.to_numpy().astype(int)

    P, L, y = mats(tr)
    Pt, Lt, yt = mats(te)
    cl = tr.hid.to_numpy()
    models = {}
    with env.timer(timing, "fit_seconds"):
        models["MNL: price only"] = ("mnl", False, Lg.fit(Lg.mnl_negll, np.zeros(J), (P, L, y, False), cluster=cl))
        models["MNL: price + loyalty"] = ("mnl", True, Lg.fit(Lg.mnl_negll, np.zeros(J + 1), (P, L, y, True), cluster=cl))
        x0 = np.r_[models["MNL: price + loyalty"][2]["theta"], 1.0, 1.0]
        models["Nested logit (water/oil): price + loyalty"] = ("nl", True, Lg.fit(Lg.nl_negll, x0, (P, L, y, nest_of, True), cluster=cl))

    def probs(kind, loy, th, Pm, Lm):
        return Lg.mnl_probs(th, Pm, Lm, loy) if kind == "mnl" else Lg.nested_probs(th, Pm, Lm, nest_of, loy)[0]

    rows = []
    for name, (kind, loy, f) in models.items():
        th, se = f["theta"], f["se"]
        k = len(th)
        pt = probs(kind, loy, th, Pt, Lt)
        row = {"Model": name, "Parameters": k, "Log-likelihood": f["ll"], "AIC": 2 * k - 2 * f["ll"],
               "Price coefficient": th[J - 1], "Price SE": se[J - 1],
               "Loyalty coefficient": th[J] if loy else np.nan,
               "Holdout log score": np.mean(np.log(pt[np.arange(len(yt)), yt])), "Holdout hit rate": np.mean(pt.argmax(1) == yt), "Notes": ""}
        if kind == "nl":
            lam = Lg.nested_probs(th, P[:2], L[:2], nest_of, loy)[1]
            row["Notes"] = f"lambda water = {lam[0]:.2f}, oil = {lam[1]:.2f}"
            R.scalar("lam_water", lam[0], "{:.2f}")
            R.scalar("lam_oil", lam[1], "{:.2f}")
        rows.append(row)
    M = pd.DataFrame(rows)
    R.table("models", M, "Brand choice models (household-clustered standard errors)",
            {"Parameters": "{:d}", "Log-likelihood": "{:,.0f}", "AIC": "{:,.0f}", "Price coefficient": "{:.2f}", "Price SE": "{:.2f}",
             "Loyalty coefficient": lambda v: "" if pd.isna(v) else f"{v:.2f}", "Holdout log score": "{:.3f}", "Holdout hit rate": lambda v: f"{100 * v:.1f}%"},
            note="Price in dollars per can. Holdout: last purchase of households with at least three purchases. Constants for each brand are included (reference: StarKist water).")
    for (nm, r), key in zip(M.iterrows(), ["p", "pl", "nl"]):
        R.scalar(f"beta_{key}", r["Price coefficient"], "{:.2f}")
        R.scalar(f"beta_se_{key}", r["Price SE"], "{:.2f}")
        R.scalar(f"ll_{key}", r["Log-likelihood"], "{:,.0f}")
        R.scalar(f"hit_{key}", 100 * r["Holdout hit rate"], "{:.1f}")
        R.scalar(f"score_{key}", r["Holdout log score"], "{:.3f}")
    R.scalar("loyalty", M.iloc[1]["Loyalty coefficient"], "{:.2f}")
    R.scalar("loyalty_or", np.exp(M.iloc[1]["Loyalty coefficient"]), "{:.1f}")
    lr = 2 * (M.iloc[2]["Log-likelihood"] - M.iloc[1]["Log-likelihood"])
    R.scalar("lr_nl", lr, "{:.1f}")
    R.scalar("lr_nl_p", stats.chi2.sf(lr, 2), "{:.3f}" if stats.chi2.sf(lr, 2) >= 0.001 else "{:.1e}")
    base_hit = np.mean(yt == 0)
    R.scalar("hit_base", 100 * base_hit, "{:.1f}")

    # ---- IIA test (Hausman-McFadden): drop private label
    kind, loy, full = models["MNL: price + loyalty"]
    keep_alt = [i for i, x in enumerate(alts) if x != "pw"]
    m = np.isin(y, keep_alt)
    remap = {old: new for new, old in enumerate(keep_alt)}
    Pr, Lr, yr = P[m][:, keep_alt], L[m][:, keep_alt], np.array([remap[v] for v in y[m]])
    rest = Lg.fit(Lg.mnl_negll, np.zeros(len(keep_alt) + 1), (Pr, Lr, yr, True))
    # compare price and loyalty coefficients (common, identified in both)
    jf, jr = [J - 1, J], [len(keep_alt) - 1, len(keep_alt)]
    full_nc = Lg.fit(Lg.mnl_negll, full["theta"], (P[m] if False else P, L, y, True))  # non-clustered covariance for the test
    bd = rest["theta"][jr] - full_nc["theta"][jf]
    Vd = rest["cov"][np.ix_(jr, jr)] - full_nc["cov"][np.ix_(jf, jf)]
    try:
        hm = float(bd @ np.linalg.pinv(Vd) @ bd)
    except np.linalg.LinAlgError:
        hm = np.nan
    R.scalar("hm_stat", hm, "{:.1f}")
    R.scalar("hm_p", stats.chi2.sf(abs(hm), 2), "{:.3f}" if stats.chi2.sf(abs(hm), 2) >= 0.001 else "{:.1e}")
    R.scalar("beta_restricted", rest["theta"][len(keep_alt) - 1], "{:.2f}")

    # ---- elasticities
    for key, (kind, loy, f) in [("mnl", models["MNL: price + loyalty"]), ("nl", models["Nested logit (water/oil): price + loyalty"])]:
        E = Lg.elasticities(lambda Q: probs(kind, loy, f["theta"], Q, L), P)
        df = pd.DataFrame(E, index=[NAMES[x] for x in alts], columns=[NAMES[x] for x in alts])
        if key == "nl":
            R.table("elasticities", df.reset_index().rename(columns={"index": "Share of / price of"}),
                    "Average price elasticities of choice shares from the nested logit model (row: share; column: price)",
                    {c: "{:.2f}" for c in df.columns})
            En = df
        for i, x in enumerate(alts):
            R.scalar(f"own_{key}_{x}", E[i, i], "{:.2f}")
    R.scalar("cross_nl_cosw_skw", En.loc[NAMES["cosw"], NAMES["skw"]], "{:.2f}")
    R.scalar("cross_nl_sko_skw", En.loc[NAMES["sko"], NAMES["skw"]], "{:.2f}")
    R.scalar("cross_nl_pw_skw", En.loc[NAMES["pw"], NAMES["skw"]], "{:.2f}")

    # ---- figure: heatmap of NL elasticities
    fig, ax = plots.figure(5.6, 4.0)
    vals = En.to_numpy()
    lim = np.abs(vals).max()
    im = ax.imshow(vals, cmap="RdBu", vmin=-lim, vmax=lim)
    short = ["SK water", "CoS water", "Private water", "SK oil", "CoS oil"]
    ax.set_xticks(range(J), short, rotation=30, ha="right", fontsize=8)
    ax.set_yticks(range(J), short, fontsize=8)
    for i in range(J):
        for j in range(J):
            ax.text(j, i, f"{vals[i, j]:.2f}", ha="center", va="center", fontsize=8, color="white" if abs(vals[i, j]) > lim * 0.6 else plots.INK)
    ax.set_xlabel("Price of")
    ax.set_ylabel("Choice share of")
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8, label="Elasticity")
    R.figure("elasticities", plots.save(fig, root / "reports/figures/elasticities"))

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
