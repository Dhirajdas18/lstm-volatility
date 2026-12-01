import numpy as np
import pandas as pd
import pytest

from lv import trade


def _ratio(vals):
    return pd.Series(vals, index=pd.bdate_range("2016-01-04", periods=len(vals)), dtype=float)


def test_median_strictly_earlier():
    r = _ratio([1, 1, 3])
    assert trade.median_signal(r, [r.index[2]], r.index[0]).iloc[0] == 1  # median [1, 1] = 1 < 3
    # look-ahead case: strict pool [1, 1, 10, 10] has median 5.5, so 2 is below -> buy.
    # Including d0 the pool's median is 2 -> equal -> out; the two differ.
    r = _ratio([1, 1, 10, 10, 2])
    assert trade.median_signal(r, [r.index[4]], r.index[0]).iloc[0] == -1
    assert np.median(r) == 2


def test_pool_start_and_nan():
    r = _ratio([100, 1, 1, 3])
    d0 = r.index[3]
    # pool_start skips the first (huge) day: [1, 1] -> median 1, 3 > 1 -> sell
    assert trade.median_signal(r, [d0], r.index[1]).iloc[0] == 1
    r.iloc[1] = np.nan
    assert trade.median_signal(r, [d0], r.index[1]).iloc[0] == 1


def test_equal_is_out():
    r = _ratio([1, 3, 2])
    assert trade.median_signal(r, [r.index[2]], r.index[0]).iloc[0] == 0


def test_apply_zeros():
    idx = pd.to_datetime(["2017-01-31", "2017-02-28", "2017-03-31"])
    net = pd.Series([1.0, -2.0, 3.0], index=idx)
    sig = pd.Series([1, 0, -1], index=net.index)
    out = trade.apply(net, sig, 1)
    assert out.tolist() == [1.0, 0.0, 0.0]
    assert out.index.equals(net.index)
    assert trade.apply(net, sig, -1).tolist() == [0.0, 0.0, 3.0]


def test_block_boot():
    rng = np.random.default_rng(1)
    d = pd.Series(rng.standard_normal(48))
    d = d - d.mean()
    p = trade.block_boot_p(d)
    assert p == trade.block_boot_p(d)
    assert 0.2 < p < 0.8
    assert trade.block_boot_p(pd.Series(0.5 + 0.1 * rng.standard_normal(48))) < 0.01


def test_summary_and_paired():
    x = pd.Series([1.0, -2.0, 0.0, 3.0])
    s = trade.summary(x)
    assert s["n"] == 4 and s["traded"] == 3
    assert s["mean"] == 0.5 and s["worst"] == -2.0 and s["fall"] == -2.0
    assert s["pos"] == 0.5
    assert s["worst_date"] == "1"
    dated = trade.summary(x.set_axis(pd.to_datetime(["2020-01-31", "2020-02-28", "2020-03-31",
                                                     "2020-04-30"])))
    assert dated["worst_date"] == "2020-02-28"
    p = trade.paired(x, pd.Series([0.0, 0.0, 0.0, 0.0]))
    assert (p["better"], p["worse"], p["same"]) == (2, 1, 1)
    assert p["mean"] == 0.5 and p["better"] == 2


def test_rehearsal_fall_rule():
    # mean 0.1 over 10 months, worst running fall -2.5 -> 2.5 > 24 * 0.1 = 2.4 -> rule 3 fails
    x = pd.Series([1.0, -2.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.0, 0.0, 0.0])
    assert abs(x.mean() - 0.1) < 1e-12
    r = trade.rehearsal(x, pd.Series(np.zeros(10)))
    assert r["fall_pass"] is False
    assert trade.rehearsal(x * -1, x * 0)["fall_pass"] is False  # mean <= 0 fails
    ok = pd.Series([1.0, -1.0, 1.0, 1.0])
    assert trade.rehearsal(ok, ok * 0)["fall_pass"] is True


def test_median_returned():
    r = pd.Series([1.0, 1.0, 3.0, 2.0], index=pd.date_range("2020-01-01", periods=4))
    sig, med = trade.median_signal(r, [r.index[2], r.index[0]], r.index[0], with_median=True)
    assert sig.tolist() == [1, 0] and med.iloc[0] == 1.0 and np.isnan(med.iloc[1])


def test_guards():
    with pytest.raises(ValueError, match="at least 3"):
        trade.block_boot_p(np.ones(2), block=3)
    with pytest.raises(AssertionError):
        trade.rehearsal(pd.Series([1.0, 2.0]), pd.Series([1.0, 2.0], index=[5, 6]))
    s = trade.summary(pd.Series([0.0, 0.0, 0.0]))
    assert s["t"] is None and "t_note" in s
    assert "t_note" not in trade.summary(pd.Series([1.0, -1.0, 2.0]))
