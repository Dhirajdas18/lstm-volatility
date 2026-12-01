import numpy as np

from lv import site
from lv.reportkit import LABELS, pct, r4


def test_pct_r4_labels():
    assert pct([0.1234]) == [12.34]
    assert r4(np.nan) is None
    assert r4(None) is None
    assert r4(0.123456) == 0.1235
    assert LABELS["lstm_a"] == "LSTM A"
    assert site.NAMES is LABELS
