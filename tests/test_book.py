import numpy as np
import pandas as pd
import pytest

from lv import book, data


def test_costs_match_dh():
    # numbers printed by dh/costs.py on these inputs
    assert book.trade_cost(0.5, 20000.0) == pytest.approx(0.4640476923076923)
    assert book.trade_cost(-0.5, 20000.0) == pytest.approx(5.264047692307693)
    assert book.trade_cost(0.4, 100.0) == pytest.approx(0.0380186523076923)
    assert book.option_cost(-1.0, 100.0) == pytest.approx(0.7283510923076923)
    assert book.option_cost(1.0, 100.0) == pytest.approx(0.5813510923076923)
    assert book.option_cost(-1.0, 100.0, 0.0005) == pytest.approx(0.6283510923076923)


def _path():
    F = np.full(30, 100.0)
    t = np.arange(30) / 365
    return F, t


def test_bought_is_negative_of_sold(monkeypatch):
    F, t = _path()
    args = (F, t, 100.0, 40 / 365, 0.065, 0.2, "call", 100.0, 0.03)
    for name in ("RATE_BUY", "RATE_SELL", "ORDER"):
        monkeypatch.setattr(book, name, 0.0)
    sold, _, _ = book.band_hedge(*args, side=-1)
    bought, _, _ = book.band_hedge(*args, side=1)
    assert bought == pytest.approx(-sold, abs=1e-12)
    monkeypatch.undo()
    s, _, _ = book.band_hedge(*args, side=-1)
    b, _, _ = book.band_hedge(*args, side=1)
    assert s + b < 0


def _svi(exp, d0="2020-12-01"):
    days = pd.bdate_range(d0, exp)
    base = {"expiry": pd.Timestamp(exp), "F": 100.0, "T": 0.1, "monthly": True,
            "converged": True, "a": 0.004, "b": 0.01, "rho": 0.0, "m": 0.0, "sigma": 0.1}
    return pd.DataFrame([{**base, "date": d, "days": (pd.Timestamp(exp) - d).days} for d in days])


def test_month_cases_zone():
    svi = _svi("2021-01-28", "2020-12-01")
    svi = svi[svi["date"] < data.CHECK_START]
    close = pd.Series(100.0, index=pd.bdate_range("2020-11-01", "2020-12-31"))
    assert book.month_cases(svi, close, "2020-12-01", "2020-12-31") == []
    with pytest.raises(ValueError):
        book.month_cases(svi, close, "2020-12-01", "2021-01-01")


def test_month_cases_refuses_check_period_expiry(monkeypatch):
    svi = _svi("2020-12-28", "2020-11-02")
    close = pd.Series(100.0, index=pd.bdate_range("2020-10-01", "2020-12-31"))
    # control: with the real CHECK_START this fixture gives full-path cases
    assert len(book.month_cases(svi, close, "2020-11-01", "2020-11-30")) == 2
    # expiry 2020-12-28 now falls in the check period although d0 has >= 8 days of path before it
    monkeypatch.setattr(data, "CHECK_START", pd.Timestamp("2020-12-15"))
    assert book.month_cases(svi, close, "2020-11-01", "2020-11-30") == []


def test_settle_before_holiday():
    idx = pd.bdate_range("2020-12-01", "2020-12-31").drop(pd.Timestamp("2020-12-25"))
    close = pd.Series(np.arange(len(idx), dtype=float) + 100, index=idx)
    d0 = idx[0]
    rows = pd.DataFrame({"date": idx, "F": close.to_numpy() + 1})
    days, F, sd, settle, filled = book.forward_path(rows, close, d0, pd.Timestamp("2020-12-25"))
    assert sd == pd.Timestamp("2020-12-24") and settle == close[sd] and days[-1] < sd


def test_dated_futures_stt_per_day():
    # rising then falling path, band 0: a sold-side hedge sells futures on several days
    F = np.r_[np.linspace(100, 110, 15), np.linspace(110, 95, 15)]
    t = np.arange(30) / 365
    args = (F, t, 100.0, 40 / 365, 0.065, 0.2, "call", 100.0, 0.0)
    kw = dict(side=1)
    zero = book.band_hedge(*args, **kw, fut_stt=[0.0] * 29)[1]
    full = book.band_hedge(*args, **kw, fut_stt=[0.0005] * 29)[1]
    late = book.band_hedge(*args, **kw, fut_stt=[0.0] * 15 + [0.0005] * 14)[1]
    assert zero < late < full == pytest.approx(book.band_hedge(*args, **kw)[1])


def _cases(settle):
    F = np.full(30, 100.0)
    t = np.r_[np.arange(29) / 365, 40 / 365]
    return [{"date": pd.Timestamp("2020-01-31"), "expiry": pd.Timestamp("2020-03-05"),
             "kind": k, "moneyness": m, "F": np.r_[F, settle], "t": np.r_[t, 40 / 365],
             "T": 40 / 365, "K": 100.0 * m, "vol": 0.2, "settle": settle, "filled": 0}
            for k, m in (("call", 1.0), ("put", 0.95))]


def test_bought_option_cost_below_sold_and_exercise_stt():
    otm = _cases(97.0)  # call OTM, put OTM
    itm = _cases(110.0)  # call ITM by 10, put OTM
    sold, bought = book.book(otm, side=-1), book.book(otm, side=1)
    assert (bought["opt_cost"] < sold["opt_cost"]).all()
    assert book.book(itm, side=-1)["opt_cost"].iloc[0] == sold["opt_cost"].iloc[0]  # sellers: none
    ex = book.book(itm, side=1)["opt_cost"].iloc[0] - bought["opt_cost"].iloc[0]
    assert ex == pytest.approx(100 * 10 * book.OPT_STT_EX / 100.0)  # only the ITM call pays
