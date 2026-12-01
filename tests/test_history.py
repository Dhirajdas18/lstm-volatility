import numpy as np
import pandas as pd

from lv import history

SPLIT = pd.Timestamp("2013-01-01")


def _frames(n=100):
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2012-10-01", periods=n)
    close = pd.Series(5000 * np.exp(np.cumsum(rng.normal(0, 0.01, n))), idx)
    op = close.shift(1) * (1 + rng.normal(0, 0.003, n))
    op.iloc[0] = close.iloc[0]
    df = pd.DataFrame({"open": op, "high": close * 1.01, "low": close * 0.99, "close": close})
    return df, df[df.index >= SPLIT].copy()


def test_overlap_check():
    y, lake = _frames()
    assert history.overlap_check(y, lake)["ok"]
    y2 = y.copy()
    y2["close"] *= 1.01
    r = history.overlap_check(y2, lake)
    assert not r["ok"] and r["median_diff"] > 0.005
    y3 = y.copy()
    k = np.flatnonzero(y3.index < SPLIT)[:: 10]  # opens equal previous close on ~10%
    prev = y3["close"].shift(1)
    y3.iloc[k, y3.columns.get_loc("open")] = prev.iloc[k]
    assert history.overlap_check(y3, lake)["open_eq_prev_share"] > 0.05
    assert not history.overlap_check(y3, lake)["ok"]


def test_no_fake_zero_returns():
    df = pd.DataFrame(
        {"open": 1.0, "high": 2.0, "low": 0.5, "close": [100.0, 110.0, 121.0]},
        index=pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-06"]),
    )
    out = history.add_returns(df.drop(pd.Timestamp("2020-01-02")))
    assert len(out) == 2 and np.isnan(out["r"].iloc[0])
    assert out["r"].iloc[1] == np.log(121 / 100) and (out["r"].dropna() != 0).all()


def test_history_lake_wins(monkeypatch):
    y, lake = _frames()
    y.loc[y.index >= SPLIT, "close"] *= 1.0001  # overlap rows differ slightly
    monkeypatch.setattr(history, "yahoo_nifty", lambda *a, **k: y)
    monkeypatch.setattr(history.data, "lake_ohlc", lambda: lake)
    h = history.history()
    assert h.attrs["yahoo_ok"] and h.index.is_unique
    assert h.index.min() < SPLIT
    assert (h.loc[h.index >= SPLIT, "close"] == lake["close"]).all()
    assert not (h.index[h.index < SPLIT] >= SPLIT).any()
    assert {"r", "gap"} <= set(h.columns)


def test_history_falls_back(monkeypatch):
    y, lake = _frames()
    y["close"] *= 1.01
    monkeypatch.setattr(history, "yahoo_nifty", lambda *a, **k: y)
    monkeypatch.setattr(history.data, "lake_ohlc", lambda: lake)
    h = history.history()
    assert not h.attrs["yahoo_ok"] and h.index.min() == lake.index.min()
