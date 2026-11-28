"""Pop, soda or coke? State-level variation, partial pooling and regional clustering.

    python -m p059.pipeline --config config.yaml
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
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

from dsr import env, plots, report
from dsr.fetch import read_rd
from . import eb as E

TERMS = ["pop", "soda", "coke", "other"]


def run(config_path="config.yaml", project_dir="."):
    warnings.simplefilter("ignore")
    cfg = yaml.safe_load(Path(config_path).read_text())
    a, seed = cfg["analysis"], cfg["seed"]
    env.seed_everything(seed)
    t0, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)

    d = read_rd(cfg["data"]["source"], root / "data")
    R.scalar("n", len(d), "{:,d}")
    R.scalar("n_states", d.state.nunique(), "{:d}")
    for t in TERMS:
        R.scalar(f"pct_{t}", 100 * (d.word_for_cola == t).mean(), "{:.0f}")
    C = pd.crosstab(d.state, d.word_for_cola)[TERMS]
    n = C.sum(1)
    S = C.div(n, axis=0)
    region = d.drop_duplicates("state").set_index("state").region.reindex(C.index)
    R.scalar("n_min", int(n.min()), "{:,d}")
    R.scalar("n_max", int(n.max()), "{:,d}")
    R.scalar("state_min", n.idxmin().title(), "{}")
    R.scalar("state_max", n.idxmax().title(), "{}")

    # ---- dominant term by region
    reg = pd.crosstab(d.region, d.word_for_cola, normalize="index")[TERMS] * 100
    reg.insert(0, "Region", reg.index.str.title())
    reg["Respondents"] = d.region.value_counts().reindex(reg.index).to_numpy()
    R.table("regions", reg.reset_index(drop=True), "Word for a fizzy cola drink by Census region (%)",
            {t: "{:.0f}" for t in TERMS} | {"Respondents": "{:,d}"})
    for r_ in reg.index:
        for t in ["pop", "soda", "coke"]:
            R.scalar(f"{t}_{r_.replace(' ', '')}", reg.loc[r_, t], "{:.0f}")

    # ---- variance decomposition of state 'pop' share on the logit scale: share explained by region
    y = C["pop"].to_numpy()
    nn = n.to_numpy()
    aa, bb = E.beta_binomial_mom(y, nn)
    shr = E.shrink(y, nn, aa, bb)
    lp = np.log(shr / (1 - shr))
    tot = np.var(lp)
    within = sum(np.sum((lp[region.to_numpy() == r_] - lp[region.to_numpy() == r_].mean()) ** 2) for r_ in region.unique()) / len(lp)
    R.scalar("pct_region_pop", 100 * (1 - within / tot), "{:.0f}")
    R.scalar("prior_strength", aa + bb, "{:.0f}")
    R.scalar("max_shrink", 100 * float(np.max(np.abs(shr - y / nn))), "{:.1f}")
    R.scalar("max_shrink_state", n.index[int(np.argmax(np.abs(shr - y / nn)))].title(), "{}")

    # ---- clustering states by term profile vs Census regions
    X = S[["pop", "soda", "coke"]].to_numpy()
    km = KMeans(n_clusters=a["k_clusters"], n_init=20, random_state=seed).fit(X)
    lab = km.labels_
    R.scalar("ari", adjusted_rand_score(region.to_numpy(), lab), "{:.2f}")
    cl = pd.DataFrame({"state": S.index, "cluster": lab, "region": region.to_numpy()})
    prof = S.groupby(lab)[["pop", "soda", "coke", "other"]].mean() * 100
    prof["States"] = pd.Series(lab).value_counts().sort_index().to_numpy()
    prof["Dominant term"] = prof[["pop", "soda", "coke"]].idxmax(axis=1)
    prof["Example states"] = [", ".join(s.title() for s in cl[cl.cluster == k].state.head(4)) for k in prof.index]
    prof = prof.sort_values("pop", ascending=False).reset_index(drop=True)
    prof.insert(0, "Cluster", range(1, len(prof) + 1))
    R.table("clusters", prof, f"K-means clusters of states by term shares (k = {a['k_clusters']})", {t: "{:.0f}" for t in TERMS} | {"States": "{:d}"})
    # states whose cluster majority region differs (border states)
    maj = cl.groupby("cluster").region.agg(lambda s: s.value_counts().index[0])
    cl["mismatch"] = cl.region != cl.cluster.map(maj)
    R.scalar("n_mismatch", int(cl.mismatch.sum()), "{:d}")

    # ---- figure: ternary-like scatter (pop vs soda share), coloured by region
    fig, axs = plots.figure(6.6, 3.0, ncols=2)
    regs = sorted(region.unique())
    for i, r_ in enumerate(regs):
        m = region.to_numpy() == r_
        axs[0].scatter(100 * S.soda[m], 100 * S["pop"][m], s=np.clip(nn[m] / 400, 6, 60), color=plots.SERIES[i], label=r_.title(), alpha=0.85)
    axs[0].set_xlabel("Soda (%)")
    axs[0].set_ylabel("Pop (%)")
    axs[0].legend(fontsize=6.5, frameon=False, loc="upper right")
    for i, r_ in enumerate(regs):
        m = region.to_numpy() == r_
        axs[1].scatter(100 * S.coke[m], 100 * S["pop"][m], s=np.clip(nn[m] / 400, 6, 60), color=plots.SERIES[i], alpha=0.85)
    axs[1].set_xlabel("Coke (%)")
    axs[1].set_ylabel("Pop (%)")
    fig.tight_layout()
    R.figure("states", plots.save(fig, root / "reports/figures/states"))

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
