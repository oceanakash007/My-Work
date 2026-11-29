import numpy as np

from p086.emo import has_neg, has_pos, normalise, rule, strip, wilson


def test_detection():
    assert has_pos("thanks:)") and has_pos("great :)") and has_pos("yay :-D") and has_pos("love <3") and has_pos("ok :)))")
    assert has_neg("sad :(") and has_neg("ugh :'(") and has_neg("meh :((")
    assert not has_pos("time 10:30") and not has_neg("see http://t.co/ab:(x")
    assert not has_neg("ratio 3:2")


def test_strip_keeps_words_and_urls():
    assert strip("so happy :) :-D today") == "so happy today"
    assert strip("bad day :( :(") == "bad day"
    assert strip("look http://x.co/a:/b :)") == "look http://x.co/a:/b"


def test_rule_and_normalise():
    np.testing.assert_array_equal(rule(["a :)", "b :(", "c :) :(", "d"]), [1, 0, -1, -1])
    assert normalise("@bob see https://t.co/x  now") == "USER see URL now"


def test_wilson():
    w = wilson(50, 100)
    assert abs(w["estimate"] - 0.5) < 1e-12 and 0.40 < w["ci_low"] < 0.41 and 0.59 < w["ci_high"] < 0.60
