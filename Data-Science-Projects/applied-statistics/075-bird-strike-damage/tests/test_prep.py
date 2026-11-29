import pandas as pd

from p075.prep import bird_size


def test_bird_size():
    s = bird_size(pd.Series(["CANADA GOOSE", "HERRING GULL", "SPARROWS", None]))
    assert s.tolist() == ["large", "medium", "small/other", "unknown"]
