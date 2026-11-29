"""Who wrote the tweet? Android vs iPhone attribution from text and timing, with temporal validation.

    python -m p088.pipeline --config config.yaml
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
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from dsr import env, plots, report
from dsr.fetch import read_rd
from .feats import auc_boot, clean, metadata


class Model:
    def __init__(self, kind, C, text_col="clean"):
        self.kind, self.C, self.col = kind, C, text_col

    def _X(self, d, fit):
        parts = []
        if self.kind in ("text", "both"):
            if fit:
                self.w = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, token_pattern=r"(?u)[#@]?\b\w[\w']*\b|[!?\"“”]")
                self.c = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=3, sublinear_tf=True, lowercase=False)
                parts += [self.w.fit_transform(d[self.col]), self.c.fit_transform(d[self.col])]
            else:
                parts += [self.w.transform(d[self.col]), self.c.transform(d[self.col])]
        if self.kind in ("meta", "both"):
            M = d[self.meta_cols].to_numpy(float)
            if fit:
                self.sc = StandardScaler().fit(M)
            parts.append(csr_matrix(self.sc.transform(M)))
        return hstack(parts).tocsr()

    def fit(self, d, y, meta_cols):
        self.meta_cols = meta_cols
        self.m = LogisticRegression(C=self.C, max_iter=3000).fit(self._X(d, True), y)
        return self

    def score(self, d):
        return self.m.predict_proba(self._X(d, False))[:, 1]


def run(config_path="config.yaml", project_dir="."):
    warnings.simplefilter("ignore")
    cfg = yaml.safe_load(Path(config_path).read_text())
    a, seed = cfg["analysis"], cfg["seed"]
    env.seed_everything(seed)
    t0, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)

    raw = read_rd(cfg["data"]["source"], root / "data")
    raw["t"] = pd.to_datetime(raw.created_at, utc=True)
    dev = raw[raw.source.isin(["Twitter for Android", "Twitter for iPhone"]) & ~raw.is_retweet
              & ~raw.text.str.startswith("RT @")].copy()
    dev["y"] = (dev.source == "Twitter for Android").astype(int)
    last_android = dev.loc[dev.y == 1, "t"].max()
    R.scalar("n_raw", len(raw), "{:,d}")
    R.meta["last_android"] = str(last_android.date())
    start = pd.Timestamp(a["start"], tz="UTC")
    split = pd.Timestamp(a["split"], tz="UTC")
    D = dev[(dev.t >= start) & (dev.t <= last_android)].copy()
    post = dev[dev.t > last_android].copy()
    D["clean"] = D.text.map(clean)
    post["clean"] = post.text.map(clean)
    M = metadata(D)
    meta_cols = list(M.columns)
    D = pd.concat([D, M], axis=1)
    post = pd.concat([post, metadata(post)], axis=1)
    tr, te = D[D.t < split], D[D.t >= split]
    R.scalar("n_tr", len(tr), "{:,d}")
    R.scalar("n_te", len(te), "{:,d}")
    R.scalar("n_post", len(post), "{:,d}")
    R.scalar("andr_tr", 100 * tr.y.mean(), "{:.0f}")
    R.scalar("andr_te", 100 * te.y.mean(), "{:.0f}")

    # descriptive contrasts
    desc = []
    for nm, col, f in [("Contains a link", "has_url", 100), ("Starts with @ (reply or quoted user)", "at_start", 100),
                       ("Has a hashtag", "n_hashtag", None), ("Exclamation marks per tweet", "n_excl", 1),
                       ("Word in capitals (4+ letters)", "caps_word", 100)]:
        v = D[col] if f != None or col != "n_hashtag" else (D[col] > 0)
        if col == "n_hashtag":
            v = (D[col] > 0).astype(int)
            f = 100
        desc.append({"Feature": nm, "Android": f * v[D.y == 1].mean(), "iPhone": f * v[D.y == 0].mean()})
    hr = D.assign(h=D.t.dt.tz_convert("America/New_York").dt.hour)
    desc.append({"Feature": "Posted 05:00--09:59 Eastern (%)", "Android": 100 * hr[hr.y == 1].h.between(5, 9).mean(),
                 "iPhone": 100 * hr[hr.y == 0].h.between(5, 9).mean()})
    Ds = pd.DataFrame(desc)
    R.table("desc", Ds, f"Tweet characteristics by device, {a['start'][:7]} to {last_android:%Y-%m}",
            {"Android": "{:.1f}", "iPhone": "{:.1f}"}, note="Percent of tweets except for exclamation marks (mean count).")
    R.scalar("url_and", Ds.iloc[0, 1], "{:.0f}")
    R.scalar("url_iph", Ds.iloc[0, 2], "{:.0f}")
    R.scalar("at_and", Ds.iloc[1, 1], "{:.0f}")
    R.scalar("at_iph", Ds.iloc[1, 2], "{:.0f}")
    R.scalar("hash_and", Ds.iloc[2, 1], "{:.0f}")
    R.scalar("hash_iph", Ds.iloc[2, 2], "{:.0f}")
    R.scalar("morn_and", Ds.iloc[-1, 1], "{:.0f}")
    R.scalar("morn_iph", Ds.iloc[-1, 2], "{:.0f}")

    rows, scores = [], {}
    with env.timer(timing, "fit_seconds"):
        for kind, nm in [("meta", "Metadata only"), ("text", "Text only (links removed)"), ("both", "Text + metadata")]:
            # random CV within training period
            cvs = np.zeros(len(tr))
            for i_tr, i_te in StratifiedKFold(5, shuffle=True, random_state=seed).split(tr, tr.y):
                cvs[i_te] = Model(kind, a["C"]).fit(tr.iloc[i_tr], tr.y.iloc[i_tr], meta_cols).score(tr.iloc[i_te])
            m = Model(kind, a["C"]).fit(tr, tr.y, meta_cols)
            s = m.score(te)
            scores[kind] = (m, s)
            e_cv = auc_boot(tr.y, cvs, seed=seed)
            e_te = auc_boot(te.y, s, seed=seed)
            rows.append({"Features": nm, "Random 5-fold CV (training period)": e_cv["estimate"],
                         "Later period (temporal test)": e_te["estimate"],
                         "Temporal 95% CI": f"{e_te['ci_low']:.3f}--{e_te['ci_high']:.3f}"})
            R.estimate(f"auc_{kind}", e_te, "{:.3f}")
            R.scalar(f"cv_{kind}", e_cv["estimate"], "{:.3f}")
    # text model that is allowed to see the raw text including URLs
    mu = Model("text", a["C"], text_col="text").fit(tr, tr.y, meta_cols)
    e_url = auc_boot(te.y, mu.score(te), seed=seed)
    rows.append({"Features": "Text only (links kept)", "Random 5-fold CV (training period)": np.nan,
                 "Later period (temporal test)": e_url["estimate"], "Temporal 95% CI": f"{e_url['ci_low']:.3f}--{e_url['ci_high']:.3f}"})
    R.estimate("auc_url", e_url, "{:.3f}")
    T = pd.DataFrame(rows)
    R.table("auc", T, f"Discrimination (AUC) of Android versus iPhone tweets: random cross-validation within {a['start'][:4]}--{a['split'][:7]} versus training on that period and testing on {a['split'][:7]} to {last_android:%Y-%m}",
            {"Random 5-fold CV (training period)": "{:.3f}", "Later period (temporal test)": "{:.3f}"},
            note="Logistic regression on word (1-2) and character (2-4) n-grams and/or metadata (local time, link, leading @, hashtags, mentions, exclamation marks, capitals, length). Bootstrap CI resamples test tweets.")

    # monthly AUC in test period
    _, s_both = scores["both"]
    te2 = te.assign(s=s_both, mon=te.t.dt.tz_convert(None).dt.to_period("Q").astype(str))
    mon = te2.groupby("mon").apply(lambda g: pd.Series({"n": len(g), "auc": roc_auc_score(g.y, g.s) if g.y.nunique() == 2 else np.nan,
                                                         "android": 100 * g.y.mean()})).reset_index()
    mon.columns = ["Quarter", "Tweets", "AUC (text + metadata)", "Android (%)"]
    R.table("quarters", mon, "Temporal test period by quarter", {"Tweets": "{:.0f}", "AUC (text + metadata)": "{:.3f}", "Android (%)": "{:.0f}"})
    R.scalar("auc_q_min", mon["AUC (text + metadata)"].min(), "{:.2f}")
    R.scalar("auc_q_max", mon["AUC (text + metadata)"].max(), "{:.2f}")

    # top coefficients of the text model
    mt, _ = scores["text"]
    names = np.r_[mt.w.get_feature_names_out(), ["c:" + x for x in mt.c.get_feature_names_out()]]
    co = mt.m.coef_[0]
    wmask = np.array([not n.startswith("c:") for n in names])
    o = np.argsort(co[wmask])
    wn = names[wmask]
    R.meta.update({"top_android": list(wn[o[::-1][:15]]), "top_iphone": list(wn[o[:15]])})

    # after the switch: all tweets are iPhone; how many look 'Android-like'?
    m_both, _ = scores["both"]
    thr = np.quantile(s_both[te.y.to_numpy() == 0], 1 - a["fpr"])
    tpr = (s_both[te.y.to_numpy() == 1] > thr).mean()
    sp = m_both.score(post)
    R.scalar("thr_tpr", 100 * tpr, "{:.0f}")
    R.scalar("fpr", 100 * a["fpr"], "{:.0f}")
    R.scalar("post_flag", 100 * (sp > thr).mean(), "{:.0f}")
    R.scalar("post_url", 100 * post.has_url.mean(), "{:.0f}")
    R.scalar("te_iph_url", 100 * te[te.y == 0].has_url.mean(), "{:.0f}")
    R.scalar("te_and_url", 100 * te[te.y == 1].has_url.mean(), "{:.0f}")

    fig, ax = plots.figure(5.4, 2.8)
    pm = post.assign(s=sp, mon=post.t.dt.tz_convert(None).dt.to_period("M").dt.to_timestamp())
    tm = te.assign(s=s_both, mon=te.t.dt.tz_convert(None).dt.to_period("M").dt.to_timestamp())
    for lab, g, c in [("Android (test period)", tm[tm.y == 1], plots.SERIES[1]), ("iPhone (test period)", tm[tm.y == 0], plots.SERIES[0]),
                      ("iPhone (after switch)", pm, plots.SERIES[2])]:
        f = g.groupby("mon").s.apply(lambda v: 100 * (v > thr).mean() if len(v) >= 20 else np.nan).dropna()
        ax.plot(f.index, f.values, marker="o", ms=3, lw=1.3, color=c, label=lab)
    ax.axvline(last_android.tz_convert(None), color=plots.NEUTRAL, ls=":", lw=1)
    ax.set_ylabel("Flagged 'Android-like' (%)")
    ax.set_ylim(0, 100)
    ax.legend(fontsize=7, frameon=False, loc="upper right")
    ax.tick_params(labelsize=7)
    import matplotlib.dates as mdates
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    R.figure("drift", plots.save(fig, root / "reports/figures/drift"))

    timing["total_seconds"] = round(time.time() - t0, 1)
    R.scalar("runtime_min", timing["total_seconds"] / 60, "{:.1f}")
    R.meta.update({"config": cfg, "versions": env.versions(), "timing": timing})
    R.write()
    print((root / "reports/results.md").read_text())
    print(R.meta["top_android"], R.meta["top_iphone"], R.meta["last_android"])
    print(json.dumps(timing))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    run(ap.parse_args().config)


if __name__ == "__main__":
    main()
