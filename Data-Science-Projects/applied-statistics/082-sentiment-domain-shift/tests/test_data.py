from p082.data import lexicon_score


def test_lexicon_score():
    assert lexicon_score("a great camera but poor battery", {"great"}, {"poor"}) == 0
    assert lexicon_score("excellent excellent", {"excellent"}, set()) == 2
