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


def test_copy_test_slope_t():
    """Slope equals OLS; with 0 lags the Newey-West t equals the White (HC0) t of the slope."""
    import numpy as np

    from lv.reports import _copy_test

    rng = np.random.default_rng(0)
    iv = np.exp(rng.normal(-1.8, 0.2, 500))
    f = iv * np.exp(rng.normal(0, 0.1, 500))
    y = iv * np.exp(0.5 * np.log(f / iv) + rng.normal(0, 0.1 + 0.2 * np.abs(np.log(f / iv)), 500))
    c = _copy_test(y, f, iv, lags=0)
    X, Y = np.log(f / iv), np.log(y / iv)
    b, a = np.polyfit(X, Y, 1)
    xc, e = X - X.mean(), Y - a - b * X
    se = np.sqrt((xc**2 * e**2).sum()) / (xc @ xc)
    assert np.isclose(c["b"], b) and np.isclose(c["a"], a)
    assert np.isclose(c["b_nw_t"], b / se)
    assert np.isclose(c["corr_log"], np.corrcoef(np.log(f), np.log(iv))[0, 1])
