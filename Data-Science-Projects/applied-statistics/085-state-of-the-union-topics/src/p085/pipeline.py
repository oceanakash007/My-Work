"""Topic dynamics in State of the Union addresses, 1945-2006 (NLTK state_union), with NMF.

    python -m p085.pipeline --config config.yaml
"""
from __future__ import annotations

import argparse
import json
import re
import time
import warnings
from pathlib import Path

import nltk
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import yaml
from matplotlib.colors import LinearSegmentedColormap
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

from dsr import env, plots, report
from dsr.fetch import nltk_corpus
from .topics import bh, fit_nmf, match, shares, stability, top_terms

PARTY = {"Truman": "D", "Eisenhower": "R", "Kennedy": "D", "Johnson": "D", "Nixon": "R", "Ford": "R",
         "Carter": "D", "Reagan": "R", "Bush": "R", "Clinton": "D", "GWBush": "R"}


def run(config_path="config.yaml", project_dir="."):
    warnings.simplefilter("ignore")
    cfg = yaml.safe_load(Path(config_path).read_text())
    a, seed = cfg["analysis"], cfg["seed"]
    env.seed_everything(seed)
    t0, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)

    nltk.data.path.append(str(nltk_corpus("state_union", root / "data")))
    from nltk.corpus import state_union
    addr, paras = [], []
    for i, f in enumerate(state_union.fileids()):
        yr, pres = f[:-4].split("-")[:2]
        addr.append({"id": f[:-4], "year": int(yr), "president": pres, "party": PARTY[pres],
                     "words": len(state_union.words(f))})
        for line in state_union.raw(f).split("\n"):
            if len(line.split()) >= a["min_para_words"]:
                paras.append({"addr": i, "text": line})
    A = pd.DataFrame(addr)
    P = pd.DataFrame(paras)
    R.scalar("n_addr", len(A), "{:d}")
    R.scalar("n_para", len(P), "{:,d}")
    R.scalar("n_pres", A.president.nunique(), "{:d}")
    R.scalar("n_words", int(A.words.sum()), "{:,d}")
    R.scalar("year_min", int(A.year.min()), "{:d}")
    R.scalar("year_max", int(A.year.max()), "{:d}")

    stop = list(ENGLISH_STOP_WORDS | set(a["extra_stop"]))
    vec = TfidfVectorizer(sublinear_tf=True, min_df=a["min_df"], max_df=a["max_df"], stop_words=stop,
                          token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b")
    X = vec.fit_transform(P.text)
    vocab = vec.get_feature_names_out()
    R.scalar("n_terms", len(vocab), "{:,d}")

    # stability across seeds for a grid of k
    rows, fits = [], {}
    with env.timer(timing, "grid_seconds"):
        for k in a["k_grid"]:
            runs = [fit_nmf(X, k, seed + s) for s in range(a["n_seeds"])]
            st = stability([H for _, H in runs])
            fits[k] = (runs, st)
            rows.append({"Topics (k)": k, "Mean stability": st.mean(), "Min stability": st.min(),
                         "Topics with stability of 0.9 or more": int((st >= 0.9).sum())})
    G = pd.DataFrame(rows)
    R.table("grid", G, f"Topic stability across {a['n_seeds']} NMF initialisations",
            {"Topics (k)": "{:d}", "Mean stability": "{:.3f}", "Min stability": "{:.3f}", "Topics with stability of 0.9 or more": "{:d}"},
            note="Stability: cosine similarity of each topic's term vector to its optimally matched topic in the reference run, averaged over runs.")
    ok = G[G["Mean stability"] >= a["stab_target"]]
    k = int(ok["Topics (k)"].max()) if len(ok) else int(G.loc[G["Mean stability"].idxmax(), "Topics (k)"])
    R.scalar("k", k, "{:d}")
    runs, st = fits[k]
    W, H = runs[0]
    terms = top_terms(H, vocab, 8)
    label = [", ".join(t[:4]) for t in terms]

    # address-level prevalence
    S = shares(W)
    Sh = pd.DataFrame(S).assign(addr=P.addr.values).groupby("addr").mean()
    Sh = Sh.reindex(range(len(A))).fillna(0)
    D = pd.concat([A, Sh], axis=1)
    res = []
    for j in range(k):
        d = D.assign(y=100 * D[j], dec=(D.year - 1975) / 10)
        grp = {"groups": pd.factorize(d.president)[0]}
        m = smf.ols("y ~ dec", d).fit(cov_type="cluster", cov_kwds=grp)
        m2 = smf.ols("y ~ dec + C(party)", d).fit(cov_type="cluster", cov_kwds=grp)
        peak = int(d.groupby(d.year // 10 * 10).y.mean().idxmax())
        res.append({"Topic (top terms)": label[j], "Stability": st[j], "Share (%)": d.y.mean(),
                    "Trend (pp/decade)": m.params["dec"], "p_trend": m.pvalues["dec"],
                    "R minus D (pp)": m2.params["C(party)[T.R]"], "p_party": m2.pvalues["C(party)[T.R]"],
                    "Peak decade": f"{peak}s"})
    T = pd.DataFrame(res)
    T["q (trend)"] = bh(T.p_trend.to_numpy())
    T["q (party)"] = bh(T.p_party.to_numpy())
    T = T.sort_values("Trend (pp/decade)").reset_index(drop=True)
    out = T[["Topic (top terms)", "Stability", "Share (%)", "Trend (pp/decade)", "q (trend)", "R minus D (pp)", "q (party)", "Peak decade"]]
    R.table("topics", out, f"The {k} NMF topics: stability, average share of an address, linear trend and party difference",
            {"Stability": "{:.2f}", "Share (%)": "{:.1f}", "Trend (pp/decade)": "{:+.2f}", "q (trend)": "{:.3f}",
             "R minus D (pp)": "{:+.2f}", "q (party)": "{:.3f}"},
            note="Trend: OLS slope of address-level topic share on year (per decade); party: Republican minus Democratic share adjusted for linear year. Standard errors clustered by president (11 clusters); q: Benjamini-Hochberg across topics.")
    R.scalar("n_trend_sig", int((T["q (trend)"] < 0.05).sum()), "{:d}")
    R.scalar("n_party_sig", int((T["q (party)"] < 0.05).sum()), "{:d}")
    R.scalar("n_stable", int((st >= 0.9).sum()), "{:d}")
    R.scalar("stab_mean", float(st.mean()), "{:.2f}")
    up, down = T.iloc[-1], T.iloc[0]
    R.scalar("up_slope", up["Trend (pp/decade)"], "{:+.1f}")
    R.scalar("down_slope", down["Trend (pp/decade)"], "{:+.1f}")
    R.meta.update({"up_topic": up["Topic (top terms)"], "down_topic": down["Topic (top terms)"],
                   "top_terms": {label[j]: terms[j] for j in range(k)}})

    # seed-robustness of trends: re-estimate slopes in other runs after matching
    slopes = []
    for Wr, Hr in runs[1:]:
        perm, _ = match(H, Hr)
        Sr = pd.DataFrame(shares(Wr)[:, perm]).assign(addr=P.addr.values).groupby("addr").mean().reindex(range(len(A))).fillna(0)
        x = (A.year - 1975) / 10
        slopes.append([np.polyfit(x, 100 * Sr[j], 1)[0] for j in range(k)])
    base = [np.polyfit((A.year - 1975) / 10, 100 * Sh[j], 1)[0] for j in range(k)]
    sl = np.array(slopes)
    agree = (np.sign(sl) == np.sign(base)).mean()
    R.scalar("sign_agree", 100 * agree, "{:.0f}")
    R.scalar("slope_corr", float(np.mean([np.corrcoef(base, s)[0, 1] for s in sl])), "{:.2f}")

    # heatmap figure (topics ordered by trend)
    order = [label.index(t) for t in T["Topic (top terms)"]]
    M = 100 * Sh[order].to_numpy().T
    fig, ax = plots.figure(6.4, 0.28 * k + 1.0)
    cmap = LinearSegmentedColormap.from_list("seq", ["#ffffff"] + plots.SEQ)
    im = ax.imshow(M, aspect="auto", cmap=cmap, interpolation="nearest")
    ax.set_yticks(range(k))
    ax.set_yticklabels([T["Topic (top terms)"][i] for i in range(k)], fontsize=6)
    xt = [i for i, y in enumerate(A.year) if y % 10 == 0 and (i == 0 or A.year[i - 1] != y)]
    ax.set_xticks(xt)
    ax.set_xticklabels(A.year[xt], fontsize=7)
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("Share of address (%)", fontsize=7)
    cb.ax.tick_params(labelsize=6)
    R.figure("heat", plots.save(fig, root / "reports/figures/heat"))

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
