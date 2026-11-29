import numpy as np

from p084.stylo import Delta, chunks, cluster_boot_mean, mfw, rel_freq, tokens


def test_tokens_and_chunks():
    t = tokens("It's the END. the end, 42 times!")
    assert t == ["it's", "the", "end", "the", "end", "times"]
    c = chunks(list("abcdefg"), 3)
    assert c == [list("abc"), list("def")]
    assert len(chunks(list(range(100)), 1, max_n=10)) == 10


def test_mfw_and_freq():
    ch = [["a", "b", "a"], ["a", "c"]]
    assert mfw(ch, 2) == ["a", "b"]
    X = rel_freq(ch, ["a", "b"])
    np.testing.assert_allclose(X, [[2 / 3, 1 / 3], [0.5, 0]])


def test_delta_recovers_synthetic_authors():
    rng = np.random.default_rng(1)
    vocab = [f"w{i}" for i in range(30)]
    p = {a: rng.dirichlet(np.ones(30)) for a in "ABC"}
    def draw(a, n):
        return [list(rng.choice(vocab, size=400, p=p[a])) for _ in range(n)]
    tr = {a: draw(a, 10) for a in "ABC"}
    te = {a: draw(a, 5) for a in "ABC"}
    Xtr = rel_freq(sum(tr.values(), []), vocab)
    ytr = np.repeat(list("ABC"), 10)
    Xte = rel_freq(sum(te.values(), []), vocab)
    yte = np.repeat(list("ABC"), 5)
    for kind in ("burrows", "cosine"):
        assert (Delta(kind).fit(Xtr, ytr).predict(Xte) == yte).mean() == 1.0


def test_cluster_boot():
    v = np.r_[np.ones(10), np.zeros(30)]
    g = np.r_[np.zeros(10), np.ones(30)]
    r = cluster_boot_mean(v, g, B=200)
    assert r["estimate"] == 0.5 and r["ci_low"] <= 0.5 <= r["ci_high"]
