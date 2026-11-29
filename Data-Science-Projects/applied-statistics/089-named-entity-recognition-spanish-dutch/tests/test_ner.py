from p089.ner import boot_f1, most_frequent_tagger, prf, sent2features, shape, spans


def test_spans_iob_and_iob2():
    assert spans(["B-PER", "I-PER", "O", "B-LOC"]) == {("PER", 0, 2), ("LOC", 3, 4)}
    # IOB1-style: I- after O starts a span; type change splits
    assert spans(["I-ORG", "I-ORG", "I-LOC"]) == {("ORG", 0, 2), ("LOC", 2, 3)}
    assert spans(["B-PER", "B-PER"]) == {("PER", 0, 1), ("PER", 1, 2)}


def test_prf_partial_match_counts_as_error():
    g = [["B-PER", "I-PER", "O"]]
    p = [["B-PER", "O", "O"]]
    r = prf(g, p)
    assert r["p"] == 0 and r["r"] == 0 and r["f1"] == 0
    r2 = prf(g + [["B-LOC"]], p + [["B-LOC"]])
    assert abs(r2["f1"] - 0.5) < 1e-12


def test_features_and_shape():
    assert shape("Madrid-2002") == "Xx-d"
    f = sent2features([("El", "DA"), ("Real", "NP"), ("Madrid", "NP")])
    assert f[1]["w"] == "real" and f[1]["-1:w"] == "el" and f[1]["+1:pos"] == "NP" and f[0]["BOS"]
    g = sent2features([("El", "DA"), ("Real", "NP")], groups=("word",))
    assert "shape" not in g[0] and "-1:w" not in g[1]


def test_baseline_and_boot():
    tag = most_frequent_tagger([[("Madrid", "NP", "B-LOC"), ("es", "V", "O")]])
    assert tag([("Madrid", "NP"), ("Lima", "NP")]) == ["B-LOC", "O"]
    r = boot_f1([["B-LOC"], ["O"]], [["B-LOC"], ["O"]], B=50)
    assert r["estimate"] == 1.0
