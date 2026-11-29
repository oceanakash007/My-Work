import json

import numpy as np
import pandas as pd
import pytest

from dsr import fetch, report, stats


def test_resolve_specs():
    assert fetch.resolve("rd:AER/Fertility")[1] == "AER__Fertility.csv"
    assert fetch.resolve("nltk:reuters")[0].endswith("/corpora/reuters.zip")
    assert fetch.resolve("https://x.org/a/b.csv?raw=1")[1] == "b.csv"
    with pytest.raises(ValueError):
        fetch.resolve("ftp://x")


def test_manifest_detects_modified_file(tmp_path, monkeypatch):
    src = tmp_path / "src.csv"
    src.write_text("a,b\n1,2\n")
    monkeypatch.setattr(fetch, "resolve", lambda spec: (src.as_uri(), "src.csv"))
    p = fetch.fetch("x", tmp_path / "data")
    man = json.loads((tmp_path / "data" / "MANIFEST.json").read_text())
    assert man["x"]["sha256"] == fetch.sha256(p) and man["x"]["bytes"] == 8
    assert fetch.fetch("x", tmp_path / "data") == p            # cached
    p.write_text("tampered")
    with pytest.raises(RuntimeError, match="SHA-256"):
        fetch.fetch("x", tmp_path / "data")


def test_bootstrap_mean_and_cluster():
    rng = np.random.default_rng(0)
    x = rng.normal(5, 1, 400)
    r = stats.bootstrap(np.mean, x, n_boot=500)
    assert r["ci_low"] < 5 < r["ci_high"] and abs(r["estimate"] - x.mean()) < 1e-12
    groups = np.repeat(np.arange(20), 20)
    xg = np.repeat(rng.normal(0, 1, 20), 20) + rng.normal(0, 0.1, 400)
    naive = stats.bootstrap(np.mean, xg, n_boot=400)
    clus = stats.bootstrap(np.mean, xg, n_boot=400, groups=groups)
    assert (clus["ci_high"] - clus["ci_low"]) > 2 * (naive["ci_high"] - naive["ci_low"])


def test_wilson_and_multiplicity():
    lo, hi = stats.wilson(0, 10)
    assert lo == pytest.approx(0, abs=1e-12) and 0.2 < hi < 0.35
    assert stats.holm([0.01, 0.04, 0.03]).tolist() == pytest.approx([0.03, 0.06, 0.06])
    assert stats.benjamini_hochberg([0.01, 0.04, 0.03]).tolist() == pytest.approx([0.03, 0.04, 0.04])


def test_classification_metrics():
    rng = np.random.default_rng(1)
    p = rng.uniform(0.05, 0.95, 5000)
    y = rng.random(5000) < p
    cal = stats.calibration(y, p)
    assert abs(cal["intercept"]) < 0.15 and abs(cal["slope"] - 1) < 0.15
    assert stats.expected_calibration_error(y, p) < 0.03
    assert stats.brier([0, 1], [0.0, 1.0]) == 0
    nb = stats.net_benefit(np.array([1, 0, 1, 0]), np.array([0.9, 0.8, 0.2, 0.1]), [0.5])
    assert nb[0] == pytest.approx(1 / 4 - 1 / 4 * 1)


def test_forecast_metrics_and_dm():
    y = np.array([1.0, 2, 3, 4])
    assert stats.wape(y, y + 1) == pytest.approx(4 / 10)
    assert stats.mase(y, y + 1, insample=np.array([0.0, 1, 2, 3])) == pytest.approx(1.0)
    assert stats.pinball([10], [8], 0.9) == pytest.approx(1.8)
    assert stats.interval_score([5], [6], [8], 0.2) == pytest.approx(2 + 10)
    rng = np.random.default_rng(2)
    e1, e2 = rng.normal(0, 1, 500), rng.normal(0, 2, 500)
    assert stats.diebold_mariano(e1, e2)["p_value"] < 0.001
    assert stats.split_conformal(np.arange(1, 20), 0.1) == 18


def test_results_write(tmp_path):
    r = report.Results(tmp_path)
    r.scalar("auc_test", 0.81234)
    r.estimate("effect", {"estimate": 1.5, "ci_low": 1.0, "ci_high": 2.0}, fmt="{:.2f}")
    r.table("main", pd.DataFrame({"Model": ["A_1"], "AUC": [0.8]}), "Main & results", {"AUC": "{:.2f}"})
    r.write()
    macros = (tmp_path / "paper/generated/macros.tex").read_text()
    assert "\\newcommand{\\RAucTest}{0.812}" in macros
    assert "\\newcommand{\\REffectCi}{1.50 (95\\% CI 1.00 to 2.00)}" in macros
    tex = (tmp_path / "paper/generated/main.tex").read_text()
    assert "A\\_1" in tex and "Main \\& results" in tex
    assert json.loads((tmp_path / "reports/metrics.json").read_text())["scalars"]["auc_test"]["value"] == 0.81234


def test_macro_names_are_letters_only():
    assert report._macro_name("auc_5y") == "RAucFivey"
    assert report._macro_name("x2") == "RXTwo"
    assert report._macro_name("nb_20") != report._macro_name("nb_30")
