import urllib.error

import numpy as np
import pandas as pd
import pytest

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


def _nse(y):
    return y[(y.index >= "2012-03-01") & (y.index < SPLIT)].copy()


def test_official_check():
    y, _ = _frames()
    nse = _nse(y)
    r = history.official_check(y, nse)
    assert r["ok"] and r["common_days"] == len(nse)
    bad = nse.copy()
    bad.iloc[5, bad.columns.get_loc("high")] *= 1.01
    r = history.official_check(y, bad)
    assert not r["ok"] and r["high_max"] > 0.005
    assert not r["ok_high"] and r["ok_open"] and r["ok_close"] and r["ok_low"]


def test_nse_404_is_holiday(monkeypatch, tmp_path):
    monkeypatch.setattr(history, "DATA", tmp_path)
    head = ("Index Name,Index Date,Open Index Value,High Index Value,Low Index Value,"
            "Closing Index Value\n")
    calls = []

    def get(url):
        calls.append(url)
        if "02032012" in url:
            return None  # 404
        return (head + "CNX Nifty Junior,x,1,1,1,1\n" + "S&P CNX Nifty,x,10,12,9,11\n").encode()

    monkeypatch.setattr(history, "_get", get)
    days = pd.bdate_range("2012-03-01", "2012-03-09")
    out = history.nse_index(days, pause=0)
    assert pd.Timestamp("2012-03-02") not in out.index and pd.Timestamp("2012-03-01") in out.index
    assert out["close"].eq(11).all() and len(out) == len(calls) - 1
    calls.clear()
    history.nse_index(days, pause=0)
    assert calls == []  # holidays are cached too


def test_history_lake_wins(monkeypatch):
    y, lake = _frames()
    y.loc[y.index >= SPLIT, "close"] *= 1.0001  # overlap rows differ slightly
    monkeypatch.setattr(history, "yahoo_nifty", lambda *a, **k: y)
    monkeypatch.setattr(history, "nse_2012", lambda: _nse(y))
    monkeypatch.setattr(history.data, "lake_ohlc", lambda guard=None: lake)
    monkeypatch.setattr(history, "calendar", lambda guard=None: y.index.union(lake.index))
    h = history.history()
    assert h.attrs["yahoo_ok"] and h.index.is_unique
    assert h.index.min() < SPLIT
    assert (h.loc[h.index >= SPLIT, "close"] == lake["close"]).all()
    assert not (h.index[h.index < SPLIT] >= SPLIT).any()
    assert list(h.columns) == ["open", "close", "r", "gap"] and not h.attrs["yahoo_hl_ok"]


def test_history_falls_back(monkeypatch):
    y, lake = _frames()
    y["close"] *= 1.01
    monkeypatch.setattr(history, "yahoo_nifty", lambda *a, **k: y)
    monkeypatch.setattr(history, "nse_2012", lambda: _nse(y))
    monkeypatch.setattr(history.data, "lake_ohlc", lambda guard=None: lake)
    monkeypatch.setattr(history, "calendar", lambda guard=None: y.index.union(lake.index))
    h = history.history()
    assert not h.attrs["yahoo_ok"] and h.index.min() == lake.index.min()


def test_history_keeps_yahoo_when_only_high_is_off(monkeypatch):
    y, lake = _frames()
    nse = _nse(y)
    nse["high"] *= 1.01
    monkeypatch.setattr(history, "yahoo_nifty", lambda *a, **k: y)
    monkeypatch.setattr(history, "nse_2012", lambda: nse)
    monkeypatch.setattr(history.data, "lake_ohlc", lambda guard=None: lake)
    monkeypatch.setattr(history, "calendar", lambda guard=None: y.index.union(lake.index))
    h = history.history()
    assert h.attrs["check"]["ok"] and not h.attrs["official"]["ok"]
    assert h.attrs["official"]["ok_open"] and h.attrs["official"]["ok_close"]
    assert h.attrs["yahoo_ok"] and h.index.min() < SPLIT  # a bad high alone no longer rejects Yahoo


def test_history_falls_back_on_bad_close(monkeypatch):
    y, lake = _frames()
    nse = _nse(y)
    nse["close"] *= 1.01
    monkeypatch.setattr(history, "yahoo_nifty", lambda *a, **k: y)
    monkeypatch.setattr(history, "nse_2012", lambda: nse)
    monkeypatch.setattr(history.data, "lake_ohlc", lambda guard=None: lake)
    monkeypatch.setattr(history, "calendar", lambda guard=None: y.index.union(lake.index))
    h = history.history()
    assert not h.attrs["yahoo_ok"] and h.index.min() == lake.index.min()


def test_align_calendar_drops_muhurat_fills_and_lists():
    cal = pd.bdate_range("2011-12-26", "2012-03-09")
    close = pd.Series(np.linspace(100, 150, len(cal)), cal)
    df = pd.DataFrame({"open": close, "close": close})
    muh = pd.Timestamp("2012-01-04")  # pretend Muhurat
    gone_old, gone_new = pd.Timestamp("2012-02-01"), pd.Timestamp("2012-03-05")
    nse_asked = []

    def nse(days):
        nse_asked.append(list(days))
        return pd.DataFrame({"open": 7.0, "close": 9.0}, index=pd.DatetimeIndex(days))

    out, info = history.align_calendar(df.drop([gone_old, gone_new]), cal, nse, muhurat=[muh])
    assert muh not in out.index and info["muhurat_dropped"] == ["2012-01-04"]
    assert nse_asked == [[gone_new]]  # NSE index files exist from 2012-03 only
    assert info["filled"] == ["2012-03-05"] and out.loc[gone_new, "close"] == 9.0
    assert info["unfilled"] == ["2012-02-01"] and gone_old not in out.index
    assert info["extra"] == []
    days = info["days"]
    assert days.loc[2012, "calendar"] == days.loc[2012, "history"] + 1  # the unfilled day
    assert days.loc[2011, "calendar"] == days.loc[2011, "history"] == 5


def test_align_calendar_starts_at_history():
    cal = pd.bdate_range("2012-12-24", "2013-01-11")
    df = pd.DataFrame({"open": 1.0, "close": 1.0}, index=cal[cal >= SPLIT])
    out, info = history.align_calendar(df, cal, lambda d: None, muhurat=[])
    assert info["unfilled"] == [] and list(info["days"].index) == [2013]


def test_bhav_days_cache(monkeypatch, tmp_path):
    monkeypatch.setattr(history, "DATA", tmp_path)
    calls = []

    def fetch(d):
        calls.append(d)
        return None if d.day == 2 else [5.0]

    days = pd.bdate_range("2008-01-01", "2008-01-04")
    v = history.bhav_value(days, fetch=fetch, pause=0)
    assert v.isna().sum() == 1 and v.loc["2008-01-03"] == 5.0
    history.bhav_value(days, fetch=fetch, pause=0)
    assert len(calls) == len(days)  # no session days are cached too


def test_get_retries_five_times_then_raises(monkeypatch):
    waits, tries = [], []
    monkeypatch.setattr(history.time, "sleep", waits.append)

    def down(req, timeout):
        tries.append(1)
        raise urllib.error.URLError("down")
    monkeypatch.setattr(history.urllib.request, "urlopen", down)
    with pytest.raises(RuntimeError, match="failed 5 times"):
        history._get("https://example.invalid/x")
    assert waits == [0, 5, 15, 60, 180] and len(tries) == 5

    def gone(req, timeout):
        raise urllib.error.HTTPError("u", 404, "nf", {}, None)
    monkeypatch.setattr(history.urllib.request, "urlopen", gone)
    assert history._get("https://example.invalid/x") is None
