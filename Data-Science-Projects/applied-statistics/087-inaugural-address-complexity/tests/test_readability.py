import numpy as np

from p087.readability import broken_line, flesch_kincaid, mattr, sentences, syllables, words


def test_sentences():
    t = "Mr. Smith went to Washington. He spoke; they listened! Did the U.S. agree? Yes."
    s = sentences(t)
    assert s == ["Mr. Smith went to Washington.", "He spoke; they listened!", "Did the U.S. agree?", "Yes."]
    assert len(sentences(t, clauses=True)) == 5


def test_syllables_reasonable():
    cases = {"the": 1, "nation": 2, "government": 3, "liberty": 3, "people": 2, "constitution": 4, "made": 1, "united": 3}
    hits = sum(syllables(w) == k for w, k in cases.items())
    assert hits >= 7
    assert words("It's a free-born nation") == ["It's", "a", "free", "born", "nation"]


def test_fk_and_mattr():
    assert abs(flesch_kincaid(100, 5, 150) - (0.39 * 20 + 11.8 * 1.5 - 15.59)) < 1e-12
    assert mattr(list("abab"), 10) == 0.5
    assert mattr(["a", "b"] * 600, 500) == 2 / 500


def test_broken_line_recovers_hinge():
    x = np.arange(1800, 2001, 4.0)
    y = np.where(x < 1900, 40 - 0.0 * (x - 1800), 40 - 0.15 * (x - 1900)) + np.random.default_rng(0).normal(0, 0.5, len(x))
    r = broken_line(x, y, np.arange(1820, 1981, 2.0))
    assert abs(r["tau"] - 1900) <= 8
    assert abs(r["slope_after"] + 0.15) < 0.03
    assert r["tau_lo"] <= 1900 <= r["tau_hi"]
