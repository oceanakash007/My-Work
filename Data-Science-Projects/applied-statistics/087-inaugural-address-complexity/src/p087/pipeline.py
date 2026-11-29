"""Linguistic complexity of US inaugural addresses (NLTK inaugural), with change-point analysis.

    python -m p087.pipeline --config config.yaml
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import nltk
import numpy as np
import pandas as pd
import yaml
from scipy import stats

from dsr import env, plots, report
from dsr.fetch import nltk_corpus
from .readability import broken_line, flesch_kincaid, mattr, sentences, syllables, words


def run(config_path="config.yaml", project_dir="."):
    warnings.simplefilter("ignore")
    cfg = yaml.safe_load(Path(config_path).read_text())
    a, seed = cfg["analysis"], cfg["seed"]
    env.seed_everything(seed)
    t0, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)

    for c in ["inaugural", "cmudict"]:
        nltk.data.path.append(str(nltk_corpus(c, root / "data")))
    from nltk.corpus import cmudict, inaugural

    # validate the syllable heuristic against CMUdict on the corpus vocabulary
    cmu = cmudict.dict()
    vocab = {}
    rows = []
    for f in inaugural.fileids():
        yr, pres = int(f[:4]), f[5:-4]
        txt = inaugural.raw(f)
        S = sentences(txt)
        Sc = sentences(txt, clauses=True)
        W = words(txt)
        syl = [syllables(w) for w in W]
        for w in W:
            vocab[w.lower()] = vocab.get(w.lower(), 0) + 1
        low = [w.lower() for w in W]
        rows.append({"year": yr, "president": pres, "words": len(W), "sents": len(S),
                     "msl": len(W) / len(S), "msl_clause": len(W) / len(Sc),
                     "fk": flesch_kincaid(len(W), len(S), sum(syl)),
                     "poly": 100 * np.mean(np.array(syl) >= 3),
                     "mattr": mattr(W, a["window"]) if len(W) >= a["window"] else np.nan,
                     "we": 1000 * np.mean([w in ("we", "us", "our", "ours", "ourselves") for w in low]),
                     "i": 1000 * np.mean([w in ("i", "me", "my", "mine", "myself") for w in low])})
    D = pd.DataFrame(rows).sort_values("year", kind="mergesort").reset_index(drop=True)
    R.scalar("n_addr", len(D), "{:d}")
    R.scalar("year_min", int(D.year.min()), "{:d}")
    R.scalar("year_max", int(D.year.max()), "{:d}")
    R.scalar("n_words", int(D.words.sum()), "{:,d}")

    inv = [(w, n) for w, n in vocab.items() if w in cmu]
    agree = [n * (syllables(w) == min(sum(ch[-1].isdigit() for ch in p) for p in cmu[w])) for w, n in inv]
    agree_any = [n * (syllables(w) in {sum(ch[-1].isdigit() for ch in p) for p in cmu[w]}) for w, n in inv]
    tot = sum(n for _, n in inv)
    R.scalar("syl_cov", 100 * tot / sum(vocab.values()), "{:.1f}")
    R.scalar("syl_agree", 100 * sum(agree_any) / tot, "{:.1f}")
    # CMU-based FK for robustness
    def cmu_syl(w):
        p = cmu.get(w.lower())
        return min(sum(ch[-1].isdigit() for ch in q) for q in p) if p else syllables(w)
    D["fk_cmu"] = [flesch_kincaid(r.words, r.sents, sum(cmu_syl(w) for w in words(inaugural.raw(f))))
                   for r, f in zip(D.itertuples(), sorted(inaugural.fileids(), key=lambda s: int(s[:4])))]
    R.scalar("fk_corr", float(np.corrcoef(D.fk, D.fk_cmu)[0, 1]), "{:.3f}")

    # era table
    bins = [1788, 1849, 1899, 1949, 1999, 2030]
    labels = ["1789--1849", "1850--1899", "1900--1949", "1950--1999", "2000--2025"]
    D["era"] = pd.cut(D.year, bins, labels=labels)
    E = D.groupby("era", observed=True).agg(n=("year", "size"), words=("words", "median"), msl=("msl", "mean"),
                                             mslc=("msl_clause", "mean"), fk=("fk", "mean"), poly=("poly", "mean"),
                                             mattr=("mattr", "mean"), we=("we", "mean")).reset_index()
    E.columns = ["Era", "Addresses", "Median words", "Words per sentence", "Words per clause",
                 "Flesch-Kincaid grade", "Words with 3+ syllables (%)", "MATTR", "We/us/our per 1,000 words"]
    R.table("eras", E, "Inaugural addresses by era: length and complexity",
            {"Addresses": "{:d}", "Median words": "{:,.0f}", "Words per sentence": "{:.1f}", "Words per clause": "{:.1f}",
             "Flesch-Kincaid grade": "{:.1f}", "Words with 3+ syllables (%)": "{:.1f}", "MATTR": "{:.3f}",
             "We/us/our per 1,000 words": "{:.1f}"},
            note=f"Clauses split additionally at semicolons and colons. MATTR: moving-average type-token ratio, window {a['window']} words; addresses shorter than the window are excluded from MATTR.")
    for i, k in [(0, "first"), (len(E) - 1, "last")]:
        R.scalar(f"msl_{k}", E.iloc[i]["Words per sentence"], "{:.0f}")
        R.scalar(f"fk_{k}", E.iloc[i]["Flesch-Kincaid grade"], "{:.0f}")
        R.scalar(f"we_{k}", E.iloc[i]["We/us/our per 1,000 words"], "{:.0f}")
        R.scalar(f"mslc_{k}", E.iloc[i]["Words per clause"], "{:.0f}")

    # trends and change points
    grid = np.arange(a["tau_min"], a["tau_max"] + 1, 1.0)
    names = {"msl": "Words per sentence", "msl_clause": "Words per clause", "fk": "Flesch-Kincaid grade",
             "poly": "Words with 3+ syllables (%)", "mattr": "MATTR", "we": "We/us/our per 1,000 words"}
    tr, fits = [], {}
    R.scalar("rho_len", stats.spearmanr(D.year, D.words)[0], "{:+.2f}")
    R.scalar("n_short", int((D.words < a["window"]).sum()), "{:d}")
    for k, nm in names.items():
        d = D[D[k].notna()]
        rho, p = stats.spearmanr(d.year, d[k])
        b = broken_line(d.year.to_numpy(), d[k].to_numpy(), grid)
        fits[k] = b
        tr.append({"Measure": nm, "Spearman rho": rho, "p": p, "Break year": int(b["tau"]),
                   "Approx. 95% set": f"{int(b['tau_lo'])}--{int(b['tau_hi'])}",
                   "Slope before (per century)": 100 * b["slope_before"], "Slope after (per century)": 100 * b["slope_after"],
                   "R2 linear": 1 - b["sse_lin"] / np.sum((d[k] - d[k].mean()) ** 2),
                   "R2 broken": 1 - b["sse_min"] / np.sum((d[k] - d[k].mean()) ** 2)})
    T = pd.DataFrame(tr)
    R.table("trends", T.drop(columns="p"), "Trends in complexity measures over 1789--2025: rank correlation with year and a continuous broken-line fit",
            {"Spearman rho": "{:+.2f}", "Break year": "{:d}", "Slope before (per century)": "{:+.2f}",
             "Slope after (per century)": "{:+.2f}", "R2 linear": "{:.2f}", "R2 broken": "{:.2f}"},
            note="Break year estimated by profile least squares; the approximate 95% set contains years whose likelihood-ratio statistic is below 3.84 (indicative only, as standard asymptotics do not hold for change points).")
    for k, tag in [("msl", "msl"), ("fk", "fk"), ("msl_clause", "mslc"), ("mattr", "mattr"), ("we", "we"), ("poly", "poly")]:
        r = T[T.Measure == names[k]].iloc[0]
        R.scalar(f"rho_{tag}", r["Spearman rho"], "{:+.2f}")
        R.scalar(f"tau_{tag}", r["Break year"], "{:d}")
        R.scalar(f"taulo_{tag}", fits[k]["tau_lo"], "{:.0f}")
        R.scalar(f"tauhi_{tag}", fits[k]["tau_hi"], "{:.0f}")
        R.scalar(f"before_{tag}", r["Slope before (per century)"], "{:+.1f}")
        R.scalar(f"after_{tag}", r["Slope after (per century)"], "{:+.1f}")
    R.scalar("p_mattr", float(T[T.Measure == "MATTR"].p.iloc[0]), "{:.2f}")
    mx = D.loc[D.msl.idxmax()]
    mn = D.loc[D.msl.idxmin()]
    R.scalar("msl_max", mx.msl, "{:.0f}")
    R.scalar("msl_min", mn.msl, "{:.0f}")
    R.meta.update({"msl_max_addr": f"{mx.year} {mx.president}", "msl_min_addr": f"{mn.year} {mn.president}"})
    R.scalar("msl_max_year", int(mx.year), "{:d}")
    R.scalar("msl_min_year", int(mn.year), "{:d}")

    fig, axes = plots.figure(6.4, 4.4, ncols=2, nrows=2)
    for ax, k in zip(np.ravel(axes), ["msl", "fk", "poly", "we"]):
        b = fits[k]
        ax.scatter(D.year, D[k], s=10, color=plots.SERIES[0])
        xs = np.linspace(D.year.min(), D.year.max(), 200)
        ys = b["coef"][0] + b["coef"][1] * xs + b["coef"][2] * np.maximum(xs - b["tau"], 0)
        ax.plot(xs, ys, color=plots.SERIES[1], lw=1.5)
        ax.axvline(b["tau"], color=plots.NEUTRAL, lw=0.8, ls=":")
        ax.set_title(names[k], fontsize=8)
        ax.tick_params(labelsize=7)
    fig.tight_layout(h_pad=1.5)
    R.figure("trends", plots.save(fig, root / "reports/figures/trends"))

    D.drop(columns="era").to_csv(root / "reports/addresses.csv", index=False)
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
