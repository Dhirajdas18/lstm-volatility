import numpy as np
import pandas as pd
import pytest

from lv import rivals as rv
from lv.targets import rv21
from lv.testing import assert_causal

YEARS = range(2013, 2016)


def _hist(seed=0, start="2010-01-01", end="2015-12-31"):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, end)
    n = len(idx)
    s = np.empty(n)  # a slowly moving vol so HAR and GJR have something to fit
    s[0] = 0.01
    for i in range(1, n):
        s[i] = np.exp(0.98 * np.log(s[i - 1]) + 0.02 * np.log(0.01) + rng.normal(0, 0.1))
    r = pd.Series(rng.standard_t(6, n) * s / np.sqrt(1.5), idx)
    r.iloc[0] = np.nan
    vix = pd.Series(100 * np.sqrt(252) * s * 1.1, idx)
    iv = pd.Series(np.sqrt(252) * s * 0.9, idx)
    iv[iv.index < "2012-01-01"] = np.nan
    return pd.DataFrame({"r": r}), vix, iv


def test_rv21():
    idx = pd.bdate_range("2020-01-01", periods=60)
    r = pd.Series(np.where(np.arange(60) % 2, 0.01, -0.01), idx)
    out = rv21(r)
    assert np.allclose(out.iloc[:-21], 0.01 * np.sqrt(252))
    assert out.iloc[-21:].isna().all()  # fewer than 21 later returns
    assert out.notna().sum() == 60 - 21


def test_rv21_uses_next_21_only():
    idx = pd.bdate_range("2020-01-01", periods=50)
    r = pd.Series(0.01, idx)
    r.iloc[10] = 0.05  # in the windows of t = 0..9 only
    out = rv21(r)
    assert out.iloc[10] == pytest.approx(0.01 * np.sqrt(252))
    assert out.iloc[9] > out.iloc[10] and out.iloc[0] > out.iloc[10]


def test_iv30_brackets():
    d = pd.Timestamp("2020-01-02")

    def svi(days, vols):
        return pd.DataFrame({"date": d, "T": np.array(days) / 365, "atm_vol": vols,
                             "monthly": True, "converged": True})

    out = rv.iv30(svi([20, 40], [0.10, 0.20]))
    w = np.interp(30 / 365, [20 / 365, 40 / 365], [0.01 * 20 / 365, 0.04 * 40 / 365])
    assert out[d] == pytest.approx(np.sqrt(w / (30 / 365)))
    assert np.isnan(rv.iv30(svi([35, 60], [0.10, 0.20]))[d])
    assert np.isnan(rv.iv30(svi([10, 20], [0.10, 0.20]))[d])


def test_k_scale():
    h, _, _ = _hist()
    y = rv21(h["r"])
    k, n = rv.scale_k(y, 1.1 * y, 2014)  # x as vix/100
    assert k == pytest.approx(1 / 1.1, abs=1e-9) and n > 500


def _target_end(idx: pd.DatetimeIndex, last: pd.Timestamp) -> pd.Timestamp:
    """The date of the 21st trading day after `last`: the end of its target window."""
    return idx[idx.get_loc(last) + 21]


def test_purge(monkeypatch):
    h, vix, iv = _hist()
    idx = h.index
    seen = {"ols": [], "scale": [], "gjr": []}
    ols, gjr = rv._ols, rv._gjr_fit

    def rec_ols(X, y, year):
        seen["ols"].append((year, X.index.max(), y.index.max()))
        return ols(X, y, year)

    def rec_gjr(r_pct, year):
        seen["gjr"].append((year, r_pct.index.max()))
        return gjr(r_pct, year)

    # record what the fits actually receive (after the caller's selection)
    monkeypatch.setattr(rv, "_ols", rec_ols)
    monkeypatch.setattr(rv, "_gjr_fit", rec_gjr)
    real_select = rv.fit_rows

    def rec_select(y, x, cutoff):
        yy, xx = real_select(y, x, cutoff)
        seen["scale"].append((cutoff.year, yy.index.max()))
        return yy, xx

    monkeypatch.setattr(rv, "fit_rows", rec_select)
    rv.rivals(YEARS, hist=h, vix=vix, iv=iv)
    assert {y for y, *_ in seen["ols"]} == set(YEARS)
    assert {y for y, _ in seen["gjr"]} == set(YEARS)
    assert len(seen["scale"]) >= 2 * len(YEARS)
    for year, xmax, ymax in seen["ols"]:
        start = pd.Timestamp(year, 1, 1)
        assert xmax == ymax and _target_end(idx, xmax) < start
    for year, last in seen["scale"]:
        assert _target_end(idx, last) < pd.Timestamp(year, 1, 1)
    for year, last in seen["gjr"]:
        assert last < pd.Timestamp(year, 1, 1)


def test_no_leak_end_to_end():
    h, vix, iv = _hist()
    base = rv.rivals(YEARS, hist=h, vix=vix, iv=iv)
    h2, vix2, iv2 = h.copy(), vix.copy(), iv.copy()
    in_y = h.index.year == 2014
    h2.loc[in_y, "r"] *= 3  # a different 2014 ...
    vix2[in_y] *= 2
    iv2[in_y] *= 2
    alt = rv.rivals(YEARS, hist=h2, vix=vix2, iv=iv2)
    f, f2 = base.attrs["fits"], alt.attrs["fits"]
    for y in (2013, 2014):  # ... leaves every fit for 2013 and 2014 unchanged
        assert f[y] == f2[y]
    assert f[2015] != f2[2015]
    before = base.index < "2014-01-01"
    pd.testing.assert_frame_equal(base[before], alt[before])
    first = base.index[base.index.year == 2014][0]  # day one of 2014 knows only its own return
    assert np.isclose(alt.loc[first, "vix"], 2 * base.loc[first, "vix"])


def test_rivals_shape():
    h, vix, iv = _hist()
    out = rv.rivals(YEARS, hist=h, vix=vix, iv=iv)
    assert list(out.columns) == ["rv20", "har", "gjr", "vix", "iv30"]
    assert out.index.year.min() == 2013 and out.index.year.max() == 2015
    assert out.notna().all().all() and (out > 0).all().all()
    assert set(out.attrs["fits"]) == set(YEARS)
    # each rival lands near the realised level on this synthetic market (vix 1.1x, iv 0.9x raw)
    y = rv21(h["r"]).reindex(out.index)
    for c in out:
        assert 0.7 < out[c].mean() / y.mean() < 1.3, c


def test_fit_rows_boundary():
    idx = pd.bdate_range("2020-01-01", periods=60)
    y = pd.Series(1.0, idx)
    cutoff = idx[40]
    yy, _ = rv.fit_rows(y, y, cutoff)
    # row i's target window ends on idx[i + 21]: idx[18] ends the day before cutoff, idx[19] on it
    assert yy.index.max() == idx[18] and idx[19] not in yy.index
    yy, _ = rv.fit_rows(y, y, cutoff + pd.Timedelta(hours=1))  # cutoff inside a day: same day ends
    assert yy.index.max() == idx[19]
    x = y.copy()
    x.iloc[3] = np.nan
    assert idx[3] not in rv.fit_rows(y, x, cutoff)[0].index


def test_rivals_causal_within_year():
    h, vix, iv = _hist()
    assert_causal(lambda hist, vix, iv: rv.rivals(YEARS, hist=hist, vix=vix, iv=iv),
                  {"hist": h, "vix": vix, "iv": iv}, "2014-06-13")


def test_assert_causal_catches_a_peek():
    idx = pd.bdate_range("2020-01-01", periods=30)
    x = pd.Series(np.arange(30.0), idx)
    with pytest.raises(AssertionError):
        assert_causal(lambda x: x.shift(-1).to_frame("f"), {"x": x}, idx[10])


def test_iv30_prefers_monthly_on_duplicate_t():
    d = pd.Timestamp("2020-01-02")
    svi = pd.DataFrame({"date": d, "T": np.array([20, 40, 40]) / 365,
                        "atm_vol": [0.10, 0.30, 0.20], "monthly": [True, False, True],
                        "converged": True})
    w = np.interp(30 / 365, [20 / 365, 40 / 365], [0.01 * 20 / 365, 0.04 * 40 / 365])
    assert rv.iv30(svi)[d] == pytest.approx(np.sqrt(w / (30 / 365)))
    assert rv.duplicate_t(svi) == 1


def test_gjr_params_in_model_order(monkeypatch):
    h, _, _ = _hist()
    r_pct = 100 * h["r"].dropna()
    prm = rv._gjr_fit(r_pct[r_pct.index < "2013-01-01"], 2013)
    days = r_pct.index[r_pct.index.year == 2013]
    shuffled = dict(reversed(list(prm.items())))
    pd.testing.assert_series_equal(rv._gjr_path(r_pct, prm, days),
                                   rv._gjr_path(r_pct, shuffled, days))


P2016 = {"omega": 0.029033602578128082, "alpha[1]": 0.010301711207717428,  # rivals' 2016 GJR fit
         "gamma[1]": 0.1387053118315245, "beta[1]": 0.9070370457532095, "nu": 8.558959762675045}


def test_simulate_gjr():
    r = rv.simulate_gjr(P2016, 20_000, 20261201)
    assert len(r) == 20_000 and r.index[0] == pd.Timestamp("2005-01-03") and r.notna().all()
    assert (r.index == pd.bdate_range("2005-01-03", periods=20_000)).all()
    # The 2016 params have E[((a + g I) z^2 + b)^2] = 1.015 > 1 (no finite 4th moment), so the
    # sample variance of r converges too slowly for a 5% check at n = 20,000 (seed 20261201
    # gives 0.73 x the unconditional variance; 1,000,000 draws give 0.93-1.02 over 5 seeds).
    # Check instead that the returns standardised by the true GJR filter have unit variance.
    from arch import arch_model

    res = arch_model(100 * r, **rv.GJR).fix([P2016[k] for k in rv.GJR_NAMES])
    assert abs(res.std_resid.var() - 1) < 0.05
    pd.testing.assert_series_equal(r, rv.simulate_gjr(P2016, 20_000, 20261201))
    assert not r.equals(rv.simulate_gjr(P2016, 20_000, 1))


def test_skew30_interp():
    d = pd.Timestamp("2020-01-02")

    def svi(days, skews):
        return pd.DataFrame({"date": d, "T": np.array(days) / 365, "skew10": skews,
                             "monthly": True, "converged": True})

    assert rv.skew30(svi([20, 40], [0.02, 0.04]))[d] == pytest.approx(0.03)
    assert np.isnan(rv.skew30(svi([35, 60], [0.02, 0.04]))[d])
    assert np.isnan(rv.skew30(svi([10, 20], [0.02, 0.04]))[d])
    dup = pd.DataFrame({"date": d, "T": np.array([20, 40, 40]) / 365, "skew10": [0.02, 0.04, 0.9],
                        "monthly": [True, True, False], "converged": True})
    assert rv.skew30(dup)[d] == pytest.approx(0.03)  # monthly kept on a shared expiry


def test_skew10_reproduced():
    from lv import data

    try:
        s = data.svi()
    except FileNotFoundError as e:
        pytest.skip(f"implied-vol-surface svi_daily.parquet not available: {e}")
    row = s[s["converged"]].iloc[1000]

    def iv(k):  # SVI total variance at log-moneyness k = log(K/F), as implied vol
        x = k - row["m"]
        w = row["a"] + row["b"] * (row["rho"] * x + np.sqrt(x * x + row["sigma"] ** 2))
        return np.sqrt(w / row["T"])

    assert row["skew10"] == pytest.approx(iv(-0.1) - iv(0.1), rel=1e-9, abs=1e-12)
