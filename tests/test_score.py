import numpy as np
import pandas as pd

from lv.score import nw_t, qlike, scoreboard


def test_qlike_zero_at_truth():
    y = np.array([0.01, 0.04, 0.09])
    assert np.allclose(qlike(y, y), 0)
    assert (qlike(y, 2 * y) > 0).all() and (qlike(y, y / 2) > 0).all()


def test_nw_t_matches_iv():
    # Expected values computed once by running implied-vol-surface's own nw_t on this input.
    x = np.sin(np.arange(60) * 0.7) + 0.1 * np.arange(60) % 3 - 0.5
    assert np.isclose(nw_t(x, 5), 3.908842683652306)
    assert np.isclose(nw_t(x, 21), 4.068009194673394)


def _fc(n=40):
    idx = pd.bdate_range("2017-01-02", periods=n)
    rng = np.random.default_rng(1)
    y = pd.Series(0.15 * np.exp(rng.normal(0, 0.2, n)), idx)
    fc = pd.DataFrame({c: y * np.exp(rng.normal(0, s, n)) for c, s in
                       [("rv20", 0.4), ("har", 0.3), ("gjr", 0.3), ("vix", 0.2), ("iv30", 0.1)]})
    return fc, y


def test_common_sample():
    fc, y = _fc()
    fc.iloc[5, fc.columns.get_loc("vix")] = np.nan  # one rival missing on day d
    full = scoreboard(fc.fillna(1.0), y, "2017-01-01", "2020-12-31")["n"].iloc[0]
    sb = scoreboard(fc, y, "2017-01-01", "2020-12-31")
    assert (sb["n"] == full - 1).all()
    fc2 = fc.drop(fc.index[5])
    assert np.allclose(sb["qlike"], scoreboard(fc2, y, "2017-01-01", "2020-12-31")["qlike"])


def test_scoreboard_columns_and_dm():
    fc, y = _fc()
    sb = scoreboard(fc, y, "2017-01-01", "2020-12-31")
    assert list(sb.columns) == ["n", "qlike", "rel_to_rv20", "dm_t_vs_iv30"]
    assert sb.loc["rv20", "rel_to_rv20"] == 1
    assert sb.loc["rv20", "dm_t_vs_iv30"] > 0 > -1  # worse than iv30 -> positive t
    assert np.isnan(sb.loc["iv30", "dm_t_vs_iv30"])


def test_window_end_respected():
    fc, y = _fc()
    sb = scoreboard(fc, y, "2017-01-01", fc.index[30])  # target ends 21 days on: t <= 9
    assert (sb["n"] == 10).all()


def test_scoreboard_vs_other_baseline():
    fc, y = _fc()
    sb = scoreboard(fc, y, "2017-01-01", "2020-12-31", vs="gjr")
    assert list(sb.columns) == ["n", "qlike", "rel_to_rv20", "dm_t_vs_gjr"]
    assert np.isnan(sb.loc["gjr", "dm_t_vs_gjr"]) and sb.loc["iv30", "dm_t_vs_gjr"] < 0
