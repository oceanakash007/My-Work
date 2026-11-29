import numpy as np
import pandas as pd

from p088.feats import auc_boot, clean, metadata


def test_clean_removes_urls():
    assert clean("Great rally! https://t.co/abc &amp; more") == "Great rally! & more"


def test_metadata_local_hour_and_flags():
    df = pd.DataFrame({"created_at": ["2016-07-01T10:30:00Z", "2016-01-02T23:00:00Z"],
                       "text": ['"@bob: you will win!" https://t.co/x', "CROOKED media #MAGA @cnn!!"]})
    m = metadata(df)
    # 10:30 UTC in July = 06:30 EDT; 23:00 UTC in January = 18:00 EST
    assert m.loc[0, "h06"] == 1 and m.loc[1, "h18"] == 1
    assert list(m.has_url) == [1, 0]
    assert list(m.quote_start) == [1, 0]
    assert list(m.at_start) == [0, 0]
    assert metadata(pd.DataFrame({"created_at": ["2016-01-01T00:00:00Z"], "text": [".@cnn is fake"]})).at_start[0] == 1
    assert list(m.n_hashtag) == [0, 1] and list(m.n_excl) == [1, 2]
    assert list(m.caps_word) == [0, 1]
    assert m.loc[1, "weekend"] == 1


def test_auc_boot():
    y = np.r_[np.zeros(50), np.ones(50)]
    r = auc_boot(y, y + 0.0, B=100)
    assert r["estimate"] == 1.0 and r["ci_low"] == 1.0
