"""Feature-based NER for Spanish and Dutch (CoNLL-2002) with CRFs: feature ablation and unseen entities.

    python -m p089.pipeline --config config.yaml
"""
from __future__ import annotations

import argparse
import json
import tempfile
import time
import warnings
from pathlib import Path

import nltk
import numpy as np
import pandas as pd
import pycrfsuite
import yaml

from dsr import env, plots, report
from dsr.fetch import nltk_corpus
from .ner import boot_f1, most_frequent_tagger, prf, sent2features, spans

LANG = {"esp": "Spanish", "ned": "Dutch"}
SETS = [("Word identity", ("word",)), ("+ shape and affixes", ("word", "shape")),
        ("+ context window", ("word", "shape", "context")), ("+ part of speech", ("word", "shape", "context", "pos"))]


def train_crf(sents, groups, a, path):
    tr = pycrfsuite.Trainer(verbose=False)
    for s in sents:
        tr.append(sent2features(s, groups), [t[-1] for t in s])
    tr.set_params({"c1": a["c1"], "c2": a["c2"], "max_iterations": a["max_iter"], "feature.possible_transitions": True})
    tr.train(path)
    tg = pycrfsuite.Tagger()
    tg.open(path)
    return lambda s: tg.tag(sent2features(s, groups))


def run(config_path="config.yaml", project_dir="."):
    warnings.simplefilter("ignore")
    cfg = yaml.safe_load(Path(config_path).read_text())
    a, seed = cfg["analysis"], cfg["seed"]
    env.seed_everything(seed)
    t0, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)
    nltk.data.path.append(str(nltk_corpus("conll2002", root / "data")))
    from nltk.corpus import conll2002

    def load(f):
        return [s for s in conll2002.iob_sents(f) if s and s[0][0] != "-DOCSTART-"]

    rows, data_rows, type_rows, seen_rows = [], [], [], []
    tmp = Path(tempfile.mkdtemp())
    for lg, name in LANG.items():
        tr, te = load(f"{lg}.train"), load(f"{lg}.testb")
        gold = [[t[-1] for t in s] for s in te]
        n_ent_tr = sum(len(spans([t[-1] for t in s])) for s in tr)
        n_ent_te = sum(len(spans(g)) for g in gold)
        data_rows.append({"Language": name, "Training sentences": len(tr), "Training tokens": sum(map(len, tr)),
                          "Training entities": n_ent_tr, "Test sentences": len(te), "Test entities": n_ent_te})
        R.scalar(f"{lg}_ent_te", n_ent_te, "{:,d}")
        mf = most_frequent_tagger(tr)
        pb = [mf(s) for s in te]
        e = boot_f1(gold, pb, B=a["boot"], seed=seed)
        rows.append({"Language": name, "Features": "Most frequent tag per word", "F1": 100 * e["estimate"],
                     "95% CI": f"{100*e['ci_low']:.1f}--{100*e['ci_high']:.1f}"})
        R.scalar(f"{lg}_base", 100 * e["estimate"], "{:.1f}")
        with env.timer(timing, f"{lg}_seconds"):
            for k, (nm, groups) in enumerate(SETS):
                tag = train_crf(tr, groups, a, str(tmp / f"{lg}{k}.crf"))
                pred = [tag(s) for s in te]
                e = boot_f1(gold, pred, B=a["boot"], seed=seed)
                r = prf(gold, pred)
                rows.append({"Language": name, "Features": nm, "F1": 100 * e["estimate"],
                             "95% CI": f"{100*e['ci_low']:.1f}--{100*e['ci_high']:.1f}"})
                R.estimate(f"{lg}_f{k}", {kk: 100 * v for kk, v in e.items()}, "{:.1f}")
        R.scalar(f"{lg}_p", 100 * r["p"], "{:.1f}")
        R.scalar(f"{lg}_r", 100 * r["r"], "{:.1f}")
        for t, f in sorted(r["per_type"].items()):
            type_rows.append({"Language": name, "Type": t, "F1": 100 * f})
        # seen vs unseen entity strings (full model)
        tr_ents = set()
        for s in tr:
            for (ty, i, j) in spans([t[-1] for t in s]):
                tr_ents.add(" ".join(t[0] for t in s[i:j]))
        hit = {True: [0, 0], False: [0, 0]}
        for s, g, p in zip(te, gold, pred):
            P = spans(p)
            for ent in spans(g):
                seen = " ".join(t[0] for t in s[ent[1]:ent[2]]) in tr_ents
                hit[seen][0] += ent in P
                hit[seen][1] += 1
        for seen in (True, False):
            seen_rows.append({"Language": name, "Entity string in training data": "Yes" if seen else "No",
                              "Test entities": hit[seen][1], "Share (%)": 100 * hit[seen][1] / n_ent_te,
                              "Recall (%)": 100 * hit[seen][0] / hit[seen][1]})
        R.scalar(f"{lg}_unseen_share", 100 * hit[False][1] / n_ent_te, "{:.0f}")
        R.scalar(f"{lg}_rec_seen", 100 * hit[True][0] / hit[True][1], "{:.0f}")
        R.scalar(f"{lg}_rec_unseen", 100 * hit[False][0] / hit[False][1], "{:.0f}")
        R.scalar(f"{lg}_mf_p", 100 * prf(gold, pb)["p"], "{:.0f}")

    R.table("data", pd.DataFrame(data_rows), "CoNLL-2002 data used (training and final test sets)",
            {k: "{:,d}" for k in ["Training sentences", "Training tokens", "Training entities", "Test sentences", "Test entities"]},
            note="Document-start markers removed. The development sets were not used.")
    T = pd.DataFrame(rows)
    R.table("ablation", T, "Entity-level F1 (percent) on the CoNLL-2002 test sets as feature groups are added",
            {"F1": "{:.1f}"}, note="Linear-chain CRF (L1 = L2 = 0.1). Exact span and type match required. CI: sentence bootstrap.")
    TT = pd.DataFrame(type_rows).pivot(index="Type", columns="Language", values="F1").reset_index()
    TT.columns.name = None
    R.table("types", TT, "Entity-level F1 (percent) by type, full feature set", {"Spanish": "{:.1f}", "Dutch": "{:.1f}"})
    for _, r in TT.iterrows():
        R.scalar(f"esp_{r.Type.lower()}", r.Spanish, "{:.0f}")
        R.scalar(f"ned_{r.Type.lower()}", r.Dutch, "{:.0f}")
    R.table("seen", pd.DataFrame(seen_rows), "Recall of test entities whose exact string did or did not occur as an entity in training (full model)",
            {"Test entities": "{:,d}", "Share (%)": "{:.0f}", "Recall (%)": "{:.0f}"})

    fig, ax = plots.figure(5.4, 2.8)
    labs = ["Most\nfrequent"] + [s[0].replace("+ ", "+").replace(" and ", "/\n").replace(" window", "") for s in SETS]
    x = np.arange(len(labs))
    for i, (lg, name) in enumerate(LANG.items()):
        v = T[T.Language == name].F1.to_numpy()
        ax.bar(x + (i - 0.5) * 0.36, v, width=0.36, color=plots.SERIES[i], label=name)
        for xx, vv in zip(x, v):
            ax.text(xx + (i - 0.5) * 0.36, vv + 1, f"{vv:.0f}", ha="center", fontsize=6)
    ax.set_xticks(x)
    ax.set_xticklabels(labs, fontsize=7)
    ax.set_ylabel("Entity F1 (%)")
    ax.set_ylim(0, 100)
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    R.figure("ablation", plots.save(fig, root / "reports/figures/ablation"))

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
