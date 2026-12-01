import math

import numpy as np
import pandas as pd
import pytest

from lv import pricing


def test_black76_parity():
    F, K, T, s = 100.0, 95.0, 0.08, 0.2
    c, p = pricing.black76(F, K, T, 0.065, s, "call"), pricing.black76(F, K, T, 0.065, s, "put")
    assert c - p == pytest.approx(math.exp(-0.065 * T) * (F - K))
    atm = pricing.black76(100.0, 100.0, 1 / 12, 0.0, 0.15, "call")
    assert atm == pytest.approx(0.4 * 0.15 * math.sqrt(1 / 12) * 100, rel=0.01)


def test_black76_rejects():
    with pytest.raises(ValueError):
        pricing.black76(100, 100, 0, 0.0, 0.2, "call")
    with pytest.raises(ValueError):
        pricing.black76(100, 100, 0.1, 0.0, 0, "call")
    with pytest.raises(ValueError):
        pricing.black76(100, 100, 0.1, 0.0, 0.2, "straddle")


def _r(days, vals):
    return pd.Series(vals, index=pd.DatetimeIndex(days))


def test_fair_vol_exact():
    d0 = pd.Timestamp("2020-01-01")
    days = pd.bdate_range(d0, periods=11)
    r = _r(days, [0.5] + [0.01] * 10)
    assert pricing.fair_vol(r, d0, days[-1], 0.1) == pytest.approx(math.sqrt(10 * 1e-4 / 0.1))


def test_settle_before_holiday_expiry():
    d0 = pd.Timestamp("2020-01-01")
    days = pd.bdate_range(d0, "2020-01-20").drop(pd.Timestamp("2020-01-15"))  # Wed 15th: holiday
    close = pd.Series(100.0, index=days)
    svi = _svi([(d0, "2020-01-15", 25, True, True)])
    opts = pricing.book_options(svi, close, d0, d0)
    assert (opts["settle_day"] == pd.Timestamp("2020-01-14")).all()
    r = pd.Series(0.01, index=days)
    r[pd.Timestamp("2020-01-16")] = 9.0  # after settlement: must not count
    T = float(opts["T"].iloc[0])
    assert pricing.fair_vol(r, d0, opts["settle_day"].iloc[0], T) == pytest.approx(
        math.sqrt(9e-4 / T))  # 9 trading days after d0 up to the 14th
    g = pricing.price_gaps(opts, pd.DataFrame(index=[d0]), r).set_index(["kind", "source"])
    o = opts.iloc[0]
    want = pricing.black76(o.F0, o.K, T, pricing.R, math.sqrt(9e-4 / T), "call") / o.F0 * 100
    assert g.loc[("call", "fair"), "price"] == pytest.approx(want)


def test_book_options_unsettled_expiry_dropped():
    d0 = pd.Timestamp("2020-01-01")
    close = pd.Series(100.0, index=pd.bdate_range(d0, "2020-01-14"))  # data ends before expiry
    svi = _svi([(d0, "2020-01-15", 25, True, True)])
    assert pricing.book_options(svi, close, d0, d0).empty


def test_fair_vol_rejects_missing_return():
    days = pd.bdate_range("2020-01-01", periods=5)
    r = pd.Series([0.0, 0.01, np.nan, 0.01, 0.01], index=days)
    with pytest.raises(ValueError):
        pricing.fair_vol(r, days[0], days[-1], 0.1)


def _svi(specs):
    return pd.DataFrame([{
        "date": pd.Timestamp(d), "expiry": pd.Timestamp(e), "days": n, "T": n / 365, "F": 100.0,
        "monthly": True, "converged": c, "a": 0.01, "b": 0.1, "rho": 0.0, "m": 0.0, "sigma": 0.1,
    } for d, e, n, c, _ in specs])


def test_book_options_select():
    d0 = "2019-03-29"
    close = pd.Series(1.0, index=pd.bdate_range("2019-03-01", "2019-06-01"))

    def run(specs):
        return pricing.book_options(_svi(specs), close, "2019-03-01", "2019-03-31")

    o = run([(d0, "2019-04-08", 10, True, 0), (d0, "2019-04-28", 30, True, 0),
             (d0, "2019-05-08", 40, True, 0)])
    assert set(o["expiry"]) == {pd.Timestamp("2019-04-28")} and list(o["kind"]) == ["call", "put"]
    assert list(o["K"]) == [pytest.approx(100.0), pytest.approx(95.0)]
    o = run([(d0, "2019-04-28", 30, False, 0), (d0, "2019-05-08", 40, True, 0)])
    assert set(o["expiry"]) == {pd.Timestamp("2019-05-08")}
    assert run([(d0, "2019-04-08", 10, True, 0)]).empty


def test_book_options_zone():
    close = pd.Series(1.0, index=pd.bdate_range("2020-12-01", "2021-02-01"))
    svi = _svi([("2020-12-31", "2021-01-28", 28, True, 0)])
    assert pricing.book_options(svi, close, "2020-12-01", "2020-12-31").empty
    with pytest.raises(ValueError):
        pricing.book_options(svi, close, "2020-12-01", "2021-01-31")


def test_price_gaps_exact_date():
    d0 = pd.Timestamp("2019-03-29")
    days = pd.bdate_range("2019-03-25", "2019-05-01")
    close = pd.Series(1.0, index=days)
    opts = pricing.book_options(_svi([(d0, "2019-04-28", 30, True, 0)]), close, d0, d0)
    r = pd.Series(0.01, index=days)
    fc = pd.DataFrame({"m": [0.15]}, index=[d0 - pd.Timedelta(days=1)])
    g = pricing.price_gaps(opts, fc, r).set_index(["kind", "source"])
    assert np.isnan(g.loc[("call", "m"), "price"]) and np.isnan(g.loc[("call", "m"), "gap_mkt"])
    assert g.loc[("call", "market"), "price"] > 0 and g.loc[("call", "fair"), "price"] > 0
    assert g.loc[("call", "fair"), "gap_fair"] == 0
    fc2 = pd.DataFrame({"m": [0.15]}, index=[d0])
    g2 = pricing.price_gaps(opts, fc2, r).set_index(["kind", "source"])
    assert g2.loc[("put", "m"), "price"] > 0


def test_book_error_pairing():
    m1, m2, m3 = (pd.Timestamp(d) for d in ("2020-01-31", "2020-02-28", "2020-03-31"))
    rows = []
    for d, kind, fair, mkt, f in [(m1, "call", 1.0, 1.5, 0.5), (m1, "put", 0.4, 0.3, 0.9),
                                  (m2, "call", 2.0, 2.0, 2.5), (m2, "put", 1.0, 0.2, 1.0),
                                  (m3, "call", 1.0, 1.2, 1.1), (m3, "put", 1.0, 1.2, np.nan)]:
        for src, v in (("fair", fair), ("market", mkt), ("gjr", f)):
            rows.append({"date": d, "kind": kind, "source": src, "price": v,
                         "gap_mkt": v - mkt, "gap_fair": v - fair})
    e = pricing.book_errors(pd.DataFrame(rows), "gjr")
    assert list(e.columns) == ["e_src", "e_mkt", "diff"]
    assert list(e.index) == [m1, m2]  # m3 lacks the put for gjr: dropped
    assert e["e_src"].tolist() == pytest.approx([0.5 + 0.5, 0.5 + 0.0])
    assert e["e_mkt"].tolist() == pytest.approx([0.5 + 0.1, 0.0 + 0.8])
    assert e["diff"].tolist() == pytest.approx([0.4, -0.3])


def test_leg_errors_hand_computed():
    d1, d2 = pd.Timestamp("2020-01-31"), pd.Timestamp("2020-02-28")
    rows = [(d, k, s, g) for d, k, vals in
            ((d1, "call", (-0.5, 0.2, 9.0)), (d1, "put", (1.0, 0.1, 9.0)),
             (d2, "call", (0.3, -0.4, 9.0)), (d2, "put", (-2.0, 1.0, 9.0)))
            for s, g in zip(("market", "x", "y"), vals, strict=True)]
    gaps = pd.DataFrame(rows, columns=["date", "kind", "source", "gap_fair"])
    # call: |0.2|-|-0.5| = -0.3, |-0.4|-|0.3| = +0.1; put: 0.1-1.0 = -0.9, 1.0-2.0 = -1.0
    assert pricing.leg_errors(gaps, "x", "call").tolist() == pytest.approx([-0.3, 0.1])
    assert pricing.leg_errors(gaps, "x", "put").tolist() == pytest.approx([-0.9, -1.0])
    gaps.loc[(gaps["source"] == "x") & (gaps["date"] == d2) & (gaps["kind"] == "put"),
             "gap_fair"] = np.nan  # a missing leg drops the month
    assert pricing.leg_errors(gaps, "x", "put").tolist() == pytest.approx([-0.9])
