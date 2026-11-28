"""Audit of a text-mined gene-disease network and link prediction before and after removing extraction templates.

    python -m p015.pipeline --config config.yaml
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from dsr import env, plots, report, stats as S
from dsr.fetch import read_rd
from . import net

MODELS = {
    "Gene popularity": lambda T, c: net.scores_popularity(T),
    "Disease kNN (cosine)": lambda T, c: net.scores_disease_knn(T, c["models"]["knn_neighbours"]),
    "Gene cosine": lambda T, c: net.scores_gene_cosine(T),
    "Resource allocation": lambda T, c: net.scores_resource_allocation(T),
    "Truncated SVD": lambda T, c: net.scores_svd(T, c["models"]["svd_rank"], c["seed"]),
}
KEYS = dict(zip(MODELS, ["pop", "knn", "genecos", "ra", "svd"]))


def run_scenario(edges, diseases, genes, cfg, rng, timing, label):
    A = net.matrix(edges, diseases, genes)
    e = cfg["evaluation"]
    T, test = net.split(A, e["holdout_fraction"], e["min_degree"], rng)
    res = {}
    for name, f in MODELS.items():
        with env.timer(timing, f"{label}_{KEYS[name]}_seconds"):
            sc = np.asarray(f(T, cfg))
            r = net.evaluate(sc, T, test, e["top_k"])
            del sc
        r["Disease"] = np.asarray(diseases)[r.row]
        r["degree"] = np.asarray(A.sum(1)).ravel()[r.row]
        res[name] = r
        print(label, name, f"recall@{e['top_k']}={r.recall.mean():.3f} auc={r.auc.mean():.3f}", flush=True)
    return res, len(test)


def run(config_path="config.yaml", project_dir="."):
    cfg = yaml.safe_load(Path(config_path).read_text())
    seed = cfg["seed"]
    env.seed_everything(seed)
    t0, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)
    k = cfg["evaluation"]["top_k"]
    nb = cfg["evaluation"]["n_boot"]

    raw = read_rd(cfg["data"]["source"], root / "data")
    edges = raw.drop_duplicates(["Gene", "Disease"])
    R.scalar("n_rows", len(raw), "{:,}")
    R.scalar("n_edges", len(edges), "{:,}")
    R.scalar("n_dup", len(raw) - len(edges), "{:,}")
    R.scalar("n_genes", edges.Gene.nunique(), "{:,}")
    R.scalar("n_diseases", edges.Disease.nunique(), "{:,}")
    deg = edges.groupby("Disease").size()
    R.scalar("deg_median", deg.median(), "{:.0f}")
    R.scalar("n_dis_over_thousand", int((deg > 1000).sum()), "{:d}")
    R.scalar("max_dis_degree", int(deg.max()), "{:,}")
    R.scalar("max_dis_name", deg.idxmax().title(), "{}")
    R.scalar("pct_genes_max", 100 * deg.max() / edges.Gene.nunique(), "{:.0f}")

    # ---- audit
    a = cfg["audit"]
    tp = net.find_templates(edges, a["template_min_diseases"], a["template_min_genes"])
    templated = set(tp.Disease)
    R.scalar("n_templates", tp.template.nunique(), "{:d}")
    R.scalar("n_templated", len(templated), "{:,}")
    R.scalar("pct_templated", 100 * len(templated) / edges.Disease.nunique(), "{:.1f}")
    n_te = int(edges.Disease.isin(templated).sum())
    R.scalar("pct_edges_templated", 100 * n_te / len(edges), "{:.1f}")
    R.scalar("median_deg_templated", deg[deg.index.isin(templated)].median(), "{:.0f}")
    R.scalar("median_deg_other", deg[~deg.index.isin(templated)].median(), "{:.0f}")
    summ = tp.drop_duplicates("template").head(12)
    examples = tp.groupby("template").Disease.apply(lambda s: "; ".join(x.title() for x in sorted(s)[:2]))
    summ = summ.assign(Examples=summ.template.map(examples))
    R.table("templates", summ[["word", "word_share", "n_diseases", "n_genes", "Examples"]].rename(columns={
        "word": "Shared word", "word_share": "Share of names with word", "n_diseases": "Diseases", "n_genes": "Genes (identical set)"}),
        f"The twelve largest extraction templates: groups of diseases with identical gene sets ({tp.template.nunique()} templates in total)",
        {"Share of names with word": lambda v: f"{100 * v:.0f}%", "Diseases": "{:,}", "Genes (identical set)": "{:,}"})
    big = summ.iloc[0]
    R.scalar("top_template_word", big.word, "{}")
    R.scalar("top_template_n", int(big.n_diseases), "{:,}")
    R.scalar("top_template_genes", int(big.n_genes), "{:,}")
    syn = tp[tp.word == "SYNDROME"]
    R.scalar("syndrome_n", int(syn.Disease.nunique()), "{:,}")
    R.scalar("syndrome_genes", int(syn.n_genes.max()) if len(syn) else 0, "{:,}")
    # identical gene sets of any size
    dc = net.duplicate_clusters(edges)
    elig = dc[dc.n_genes >= cfg["evaluation"]["min_degree"]]
    R.scalar("n_unique_sets", dc.cluster.nunique(), "{:,}")
    R.scalar("pct_in_dup", 100 * (dc.cluster_size > 1).mean(), "{:.1f}")
    R.scalar("pct_elig_in_dup", 100 * (elig.cluster_size > 1).mean(), "{:.1f}")
    R.scalar("n_elig", len(elig), "{:,}")
    genes_all = sorted(edges.Gene.unique())
    Aall = net.matrix(edges, list(elig.Disease), genes_all)
    nj = net.nearest_jaccard(Aall)
    R.scalar("pct_twin_exact", 100 * np.mean(nj >= 0.9999), "{:.1f}")
    R.scalar("pct_twin_08", 100 * np.mean(nj >= 0.8), "{:.1f}")
    dedup_names = set(dc.representative)
    dd_edges = edges[edges.Disease.isin(dedup_names)]
    dd_elig = dc[(dc.Disease.isin(dedup_names)) & (dc.n_genes >= cfg["evaluation"]["min_degree"])]
    njd = net.nearest_jaccard(net.matrix(dd_edges, list(dd_elig.Disease), genes_all))
    R.scalar("dedup_median_nn_jaccard", float(np.median(njd)), "{:.2f}")
    R.scalar("dedup_pct_nn_08", 100 * np.mean(njd >= 0.8), "{:.1f}")

    # face validity: canonical monogenic disease-gene pairs
    canon = [("PULMONARY CYSTIC FIBROSIS", "CFTR"), ("HUNTINGTON DISEASE", "HTT"), ("MARFAN SYNDROME", "FBN1"),
             ("MUSCULAR DYSTROPHY, DUCHENNE", "DMD"), ("ANEMIA, SICKLE CELL", "HBB"), ("CLASSICAL PHENYLKETONURIA", "PAH"),
             ("HEMOPHILIA A", "F8"), ("FAMILIAL RETINOBLASTOMA", "RB1"), ("HYPERCHOLESTEROLEMIA, FAMILIAL", "LDLR"),
             ("TAY-SACHS DISEASE", "HEXA")]
    crow = []
    for dis, gene in canon:
        present = dis in deg.index
        crow.append({"Disease": dis.title(), "Expected gene": gene, "In dataset": "yes" if present else "no",
                     "Genes linked": int(deg[dis]) if present else np.nan,
                     "Expected gene linked": ("yes" if ((edges.Disease == dis) & (edges.Gene == gene)).any() else "no") if present else "",
                     "Identical twins": int(dc.set_index("Disease").cluster_size.get(dis, 1) - 1) if present else np.nan})
    CN = pd.DataFrame(crow)
    R.table("canonical", CN, "Face validity: canonical single-gene disorders in the network",
            {"Genes linked": lambda v: "" if pd.isna(v) else f"{int(v):,}", "Identical twins": lambda v: "" if pd.isna(v) else f"{int(v):,}"},
            note="Identical twins: other diseases with exactly the same gene set.")
    pres = CN[CN["In dataset"] == "yes"]
    R.scalar("canon_present", len(pres), "{:d}")
    R.scalar("canon_total", len(CN), "{:d}")
    R.scalar("canon_gene_linked", int((pres["Expected gene linked"] == "yes").sum()), "{:d}")
    R.scalar("canon_median_genes", pres["Genes linked"].median(), "{:.0f}")

    # ---- link prediction: raw network and cleaned network
    rng = np.random.default_rng(seed)
    genes = sorted(edges.Gene.unique())
    diseases_raw = sorted(edges.Disease.unique())
    res_raw, n_test_raw = run_scenario(edges, diseases_raw, genes, cfg, rng, timing, "raw")
    clean = edges[~edges.Disease.isin(templated)]
    diseases_clean = sorted(clean.Disease.unique())
    res_clean, n_test_clean = run_scenario(clean, diseases_clean, genes, cfg, rng, timing, "clean")
    res_dd, n_test_dd = run_scenario(dd_edges, sorted(dd_edges.Disease.unique()), genes, cfg, rng, timing, "dedup")
    R.scalar("n_test_dd", n_test_dd, "{:,}")
    R.scalar("n_diseases_dd", dd_edges.Disease.nunique(), "{:,}")
    R.scalar("n_edges_dd", len(dd_edges), "{:,}")
    R.scalar("n_test_raw", n_test_raw, "{:,}")
    R.scalar("n_test_clean", n_test_clean, "{:,}")
    R.scalar("n_edges_clean", len(clean), "{:,}")
    R.scalar("n_diseases_clean", len(diseases_clean), "{:,}")

    def ci(x):
        return S.bootstrap(np.mean, np.asarray(x, float), n_boot=nb, seed=seed)

    rows = []
    for name in MODELS:
        r = res_raw[name]
        tm = r.Disease.isin(templated).to_numpy()
        c = res_clean[name]
        dd = res_dd[name]
        out = {"Model": name}
        for col, sub in [("Raw: all", r), ("Raw: templated", r[tm]), ("Raw: not templated", r[~tm]), ("Templates removed", c),
                         ("Deduplicated", dd)]:
            out[col] = sub.recall.mean()
        rows.append(out)
        kk = KEYS[name]
        R.estimate(f"rec_raw_{kk}", ci(r.recall), "{:.3f}")
        R.estimate(f"rec_rawt_{kk}", ci(r.recall[tm]), "{:.3f}")
        R.estimate(f"rec_rawn_{kk}", ci(r.recall[~tm]), "{:.3f}")
        R.estimate(f"rec_clean_{kk}", ci(c.recall), "{:.3f}")
        R.estimate(f"rec_dd_{kk}", ci(dd.recall), "{:.3f}")
        R.scalar(f"auc_dd_{kk}", dd.auc.mean(), "{:.3f}")
        R.scalar(f"ap_dd_{kk}", dd.ap.mean(), "{:.3f}")
        R.scalar(f"auc_raw_{kk}", r.auc.mean(), "{:.3f}")
        R.scalar(f"auc_rawt_{kk}", r.auc[tm].mean(), "{:.3f}")
        R.scalar(f"auc_clean_{kk}", c.auc.mean(), "{:.3f}")
        R.scalar(f"ap_clean_{kk}", c.ap.mean(), "{:.3f}")
        R.scalar(f"mrr_clean_{kk}", c.rr.mean(), "{:.3f}")
    RT = pd.DataFrame(rows)
    R.table("recall", RT, f"Mean recall@{k} of held-out disease genes, raw versus cleaned network",
            {c: "{:.3f}" for c in RT.columns[1:]},
            note=f"Evaluated diseases: raw {n_test_raw:,} (templated and other subsets shown separately); templates removed {n_test_clean:,}; deduplicated (one disease per identical gene set) {n_test_dd:,}. Bootstrap CIs over diseases in the text.")
    arow = []
    for name in MODELS:
        r, c, dd = res_raw[name], res_clean[name], res_dd[name]
        arow.append({"Model": name, "AUC raw": r.auc.mean(), "AUC deduplicated": dd.auc.mean(), "AP raw": r.ap.mean(),
                     "AP deduplicated": dd.ap.mean(), "MRR raw": r.rr.mean(), "MRR deduplicated": dd.rr.mean()})
    AR = pd.DataFrame(arow)
    R.table("ranking", AR, "Ranking metrics for held-out genes on the raw and deduplicated networks", {c: "{:.3f}" for c in AR.columns[1:]},
            note="AP: average precision; MRR: mean reciprocal rank of the first held-out gene.")

    best_dd = max(MODELS, key=lambda m: res_dd[m].recall.mean())
    R.scalar("best_dd", best_dd, "{}")
    d2 = res_dd[best_dd].recall.to_numpy() - res_dd["Gene popularity"].recall.to_numpy()
    R.estimate("diff_best_pop_dd", ci(d2), "{:+.3f}")
    best_clean = max(MODELS, key=lambda m: res_clean[m].recall.mean())
    R.scalar("best_clean", best_clean, "{}")
    # paired comparison best vs popularity on cleaned
    d = res_clean[best_clean].recall.to_numpy() - res_clean["Gene popularity"].recall.to_numpy()
    R.estimate("diff_best_pop_clean", ci(d), "{:+.3f}")
    # inflation: share of raw-all performance due to templates (best raw model)
    best_raw = max(MODELS, key=lambda m: res_raw[m].recall.mean())
    R.scalar("best_raw", best_raw, "{}")
    R.scalar("pct_test_templated", 100 * res_raw[best_raw].Disease.isin(templated).mean(), "{:.0f}")

    # by degree, deduplicated network, best model
    best_clean_saved = best_clean
    best_clean = best_dd
    res_clean_saved = res_clean
    res_clean = res_dd
    c = res_clean[best_clean]
    bins = pd.cut(c.degree, [4, 10, 30, 100, 300, np.inf], labels=["5-10", "11-30", "31-100", "101-300", ">300"])
    D = pd.DataFrame({"Genes per disease": bins.cat.categories})
    D["Diseases"] = [int((bins == b).sum()) for b in bins.cat.categories]
    for name in [best_clean, "Gene popularity"]:
        D[name] = [res_clean[name].recall[(bins == b).to_numpy()].mean() for b in bins.cat.categories]
    R.table("by_degree", D, f"Recall@{k} by number of known genes per disease (deduplicated network)",
            {"Diseases": "{:,}", best_clean: "{:.3f}", "Gene popularity": "{:.3f}"})
    R.scalar("rec_small_best", D.iloc[0][best_clean], "{:.3f}")
    R.scalar("rec_large_best", D.iloc[-1][best_clean], "{:.3f}")

    best_clean, res_clean = best_clean_saved, res_clean_saved
    # ---- figures
    fig, ax = plots.figure(5.8, 3.0)
    bins_ = np.logspace(0, np.log10(deg.max() + 1), 40)
    ax.hist(deg[~deg.index.isin(templated)], bins=bins_, color=plots.SERIES[0], label="Other diseases", zorder=2)
    ax.hist(deg[deg.index.isin(templated)], bins=bins_, color=plots.SERIES[1], label="Templated diseases", zorder=3)
    ax.set_xscale("log")
    plots.log_axis(ax, "x")
    ax.set_xlabel("Genes linked to the disease")
    ax.set_ylabel("Diseases")
    ax.legend(fontsize=7, frameon=False)
    R.figure("degree", plots.save(fig, root / "reports/figures/degree"))

    fig, ax = plots.figure(6.2, 3.0)
    cols = ["Raw: all", "Templates removed", "Deduplicated"]
    xs = np.arange(len(RT))
    wdt = 0.26
    for j, col in enumerate(cols):
        ax.bar(xs + (j - 1) * wdt, RT[col], wdt * 0.92, color=plots.SERIES[[1, 2, 0][j]], label=col)
    ax.set_xticks(xs, [m.replace(" (cosine)", "\n(cosine)").replace("Resource allocation", "Resource\nallocation").replace("Truncated SVD", "Truncated\nSVD").replace("Gene popularity", "Gene\npopularity").replace("Gene cosine", "Gene\ncosine") for m in RT.Model], fontsize=7)
    ax.set_ylabel(f"Recall@{k}")
    ax.set_ylim(0, 1.08)
    ax.legend(fontsize=7, frameon=False, ncol=3, loc="upper center")
    R.figure("recall", plots.save(fig, root / "reports/figures/recall"))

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
