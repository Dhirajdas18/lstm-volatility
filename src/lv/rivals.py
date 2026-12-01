"""Classic forecasts of the 21-day volatility target, refitted every January (walk-forward).

For year Y every fitted quantity (HAR coefficients, GJR parameters, the VIX and implied scale
factors) uses data dated up to the last trading day of Y-1 only, and anything fitted against the
target uses only target windows that end before Y-01-01 (a 21-day purge). Forecasts for a day of Y
then use those fixed fits and data up to that day. Every output is annualised volatility.
"""

import numpy as np
import pandas as pd

from lv.targets import H, rv21, target_end

COLS = ["rv20", "har", "gjr", "vix", "iv30"]
GJR = dict(mean="Zero", vol="GARCH", p=1, o=1, q=1, dist="t", rescale=False)
GJR_NAMES = ["omega", "alpha[1]", "gamma[1]", "beta[1]", "nu"]  # arch's parameter order


def implied_at(day: pd.DataFrame, days: float, col: str) -> float | None:
    """Total variance `col` (per slice) interpolated linearly in T to `days`, as an annual
    variance; None if no slices lie on both sides."""
    # Adapted from implied-vol-surface iv/forecast.py implied_at
    v = _at(day, days, col)
    return None if v is None else v / (days / 365)


def _at(day: pd.DataFrame, days: float, col: str) -> float | None:
    """`col` (per slice) interpolated linearly in T to `days` calendar days; None if no slices
    lie on both sides (no extrapolation)."""
    d = day.sort_values("T")
    t = days / 365
    if d["T"].min() > t or d["T"].max() < t:
        return None
    return float(np.interp(t, d["T"], d[col]))


def _slices(svi: pd.DataFrame) -> pd.DataFrame:
    """Converged slices, the monthly one kept where a weekly shares its date and T."""
    return (svi[svi["converged"]].sort_values("monthly", ascending=False)
            .drop_duplicates(["date", "T"]))


def duplicate_t(svi: pd.DataFrame) -> int:
    """Converged slices sharing a date and T with another (a weekly and a monthly on one expiry)."""
    return int(svi[svi["converged"]].duplicated(["date", "T"]).sum())


def _per_date(s: pd.DataFrame, col: str, f) -> pd.Series:
    v = {d: f(day, 30, col) for d, day in s.groupby("date")}
    out = pd.Series({d: np.nan if x is None else x for d, x in v.items()}, dtype=float)
    out.index.name = "date"
    return out


def iv30(svi: pd.DataFrame) -> pd.Series:
    """30-calendar-day at-the-money implied vol per date (monthly and weekly slices, converged
    fits; the monthly one kept where two share an expiry); NaN when no slice lies on each side of
    30 days (no extrapolation)."""
    s = _slices(svi).assign(w=lambda d: d["atm_vol"] ** 2 * d["T"])
    return np.sqrt(_per_date(s, "w", implied_at))


def skew30(svi: pd.DataFrame) -> pd.Series:
    """30-calendar-day skew per date: each slice's `skew10` interpolated linearly in T to 30 days,
    on the same slices as iv30 (converged, monthly kept on a shared expiry, NaN without a slice on
    each side). skew10 = SVI implied vol at log-moneyness k = log(K/F) = -0.1 minus at k = +0.1
    (implied-vol-surface src/iv/surface.py:330 `skew`, stored by build.py:55): positive when
    strikes 10% below the forward (puts) are dearer than 10% above, the usual downward skew."""
    return _per_date(_slices(svi), "skew10", _at)


def har_features(daily_var: pd.Series) -> pd.DataFrame:
    """The day's variance and its 5- and 22-day means, each ending at day t."""
    # Adapted from garch-volatility gv/models.py har_features
    v = pd.Series(daily_var, dtype=float)
    return pd.DataFrame(
        {"daily": v, "weekly": v.rolling(5).mean(), "monthly": v.rolling(22).mean()}
    )


def fit_rows(y: pd.Series, x, cutoff: pd.Timestamp):
    """Rows usable for a fit that must not see `cutoff` or later: target and inputs present, and
    the 21-day target window ending before cutoff (so the day itself is also before it)."""
    ok = (target_end(y.index) < cutoff) & y.notna()
    ok &= x.notna().all(axis=1) if isinstance(x, pd.DataFrame) else x.notna()
    return y[ok], x[ok]


def _ols(X: pd.DataFrame, y: pd.Series, year: int) -> np.ndarray:
    A = np.column_stack([np.ones(len(X)), X.to_numpy()])
    b, *_ = np.linalg.lstsq(A, y.to_numpy(), rcond=None)
    return b


def scale_k(y: pd.Series, x: pd.Series, year: int) -> tuple[float, int]:
    """k = sqrt(mean y^2 / mean x^2) on the rows allowed for year `year`, and their count."""
    yy, xx = fit_rows(y, x, pd.Timestamp(year, 1, 1))
    if not len(yy):
        return float("nan"), 0
    return float(np.sqrt((yy**2).mean() / (xx**2).mean())), len(yy)


def _gjr_fit(r_pct: pd.Series, year: int) -> dict:
    from arch import arch_model

    res = arch_model(r_pct, **GJR).fit(disp="off", show_warning=False,
                                       options={"maxiter": 1000})
    assert list(res.params.index) == GJR_NAMES, res.params.index
    return {k: float(res.params[k]) for k in GJR_NAMES}


def _gjr_path(r_pct: pd.Series, params: dict, days: pd.DatetimeIndex) -> pd.Series:
    """From each day's close in `days`: the 21-step variance path summed, with fixed params and
    returns up to that day, as annualised vol."""
    # Adapted from implied-vol-surface iv/forecast.py garch_paths (single horizon, fixed params)
    from arch import arch_model

    res = arch_model(r_pct.loc[: days[-1]], **GJR).fix([params[k] for k in GJR_NAMES])
    v = res.forecast(horizon=H, start=days[0], reindex=False).variance
    return np.sqrt(252 * v.sum(axis=1) / H / 1e4).reindex(days)


def simulate_gjr(params: dict, n: int, seed: int, start="2005-01-03") -> pd.Series:
    """n daily log returns (fractions) from arch's zero-mean GJR-t(1,1) simulator with `params`
    (arch's percent units), seeded, on business days from `start`."""
    from arch import arch_model
    from arch.univariate import StudentsT

    m = arch_model(None, **GJR)
    m.distribution = StudentsT(seed=np.random.default_rng(seed))
    sim = m.simulate([params[k] for k in GJR_NAMES], n)
    return pd.Series(sim["data"].to_numpy() / 100, pd.bdate_range(start, periods=n), name="r")


def rivals(years=range(2016, 2021), hist=None, vix=None, iv=None) -> pd.DataFrame:
    """Date x {rv20, har, gjr, vix, iv30} for every trading day of `years`; per-year fits in
    attrs["fits"]. hist/vix/iv default to the loaders (vix in points, iv as iv30())."""
    from lv import data, history

    if hist is None:
        hist = history.history()
    if vix is None:
        vix = data.market()["vix"]
    if iv is None:
        iv = iv30(data.svi())
    r = hist["r"]
    idx = r.index
    vix = vix.reindex(idx) / 100
    iv = iv.reindex(idx)
    r2 = r**2
    y = rv21(r)
    X = har_features(r2)
    r_pct = 100 * r.dropna()
    rv20 = np.sqrt(252 * r2.rolling(20).mean())

    out, fits = [], {}
    for year in years:
        days = idx[idx.year == year]
        yh, Xh = fit_rows(y**2 / 252, X, pd.Timestamp(year, 1, 1))  # mean r^2 over t+1..t+21
        b = _ols(Xh, yh, year)
        floor = 0.1 * float(yh.median())  # as gv: a tenth of the median target variance
        har = np.sqrt(252 * np.maximum(X.loc[days].to_numpy() @ b[1:] + b[0], floor))
        prm = _gjr_fit(r_pct[r_pct.index < pd.Timestamp(year, 1, 1)], year)
        k_vix, n_vix = scale_k(y, vix, year)
        k_iv, n_iv = scale_k(y, iv, year)
        fits[year] = {"har": [float(v) for v in b], "har_n": len(yh), "har_floor": floor,
                      "gjr": prm, "k_vix": k_vix, "n_vix": n_vix, "k_iv": k_iv, "n_iv": n_iv}
        out.append(pd.DataFrame({
            "rv20": rv20.loc[days], "har": har, "gjr": _gjr_path(r_pct, prm, days),
            "vix": vix.loc[days] * k_vix, "iv30": iv.loc[days] * k_iv}, index=days))
    df = pd.concat(out)[COLS]
    df.attrs["fits"] = fits
    return df
