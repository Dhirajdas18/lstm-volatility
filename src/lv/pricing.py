"""Price each sold option with any volatility: the market's, a forecast's, or the one that followed.

black76 is copied from deep-hedging's dh/bs.py; svi_vol and the option selection (dh._cases) from
dh/data.py. Black-76 runs on the sale day's SVI forward F0 and the SVI slice's T (calendar days /
365).
"""

import math

import numpy as np
import pandas as pd
from scipy.stats import norm

from lv import data

R = 0.065


def black76(F, K, T, r, sigma, kind="call"):
    """Black-76 price of a European option on a forward F."""
    if kind not in ("call", "put"):
        raise ValueError(f"kind must be 'call' or 'put', got {kind!r}")
    if np.any(np.asarray(T) <= 0) or np.any(np.asarray(sigma) <= 0):
        raise ValueError("T and sigma must be positive")
    d1 = (np.log(F / K) + 0.5 * sigma**2 * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    df = np.exp(-r * T)
    if kind == "call":
        return df * (F * norm.cdf(d1) - K * norm.cdf(d2))
    return df * (K * norm.cdf(-d2) - F * norm.cdf(-d1))


def svi_vol(row, k):
    w = row["a"] + row["b"] * (row["rho"] * (k - row["m"]) + math.sqrt((k - row["m"]) ** 2
                                                                         + row["sigma"] ** 2))
    return math.sqrt(max(w, 1e-12) / row["T"])


def book_options(svi: pd.DataFrame, close: pd.Series, start, end) -> pd.DataFrame:
    """Each month-end's sold options: the nearest converged monthly expiry 20-45 days out, an
    at-the-money call (K = F0) and a 95% put, at their SVI implied vols."""
    if pd.Timestamp(end) >= data.CHECK_START:
        raise ValueError(f"end must be before {data.CHECK_START.date()}")
    dates = pd.DatetimeIndex(sorted(svi["date"].unique()))
    dates = dates[(dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))]
    month_ends = pd.Series(dates, index=dates).groupby([dates.year, dates.month]).max()
    rows = []
    for d0 in month_ends:
        g = svi[(svi["date"] == d0) & svi["converged"] & svi["monthly"]
                & svi["days"].between(20, 45)]
        if g.empty:
            continue
        s0 = g.sort_values("days").iloc[0]
        exp = pd.Timestamp(s0["expiry"])
        if exp >= data.CHECK_START:
            continue
        settle = close.index[close.index <= exp]
        if len(settle) == 0 or close.index[-1] < exp:  # can't confirm settlement
            continue
        F0 = float(s0["F"])
        for kind, m in (("call", 1.0), ("put", 0.95)):
            K = F0 * m
            rows.append({"date": d0, "expiry": exp, "settle_day": settle[-1], "kind": kind, "K": K,
                         "F0": F0, "T": float(s0["T"]), "vol_mkt": svi_vol(s0, math.log(K / F0))})
    cols = ["date", "expiry", "settle_day", "kind", "K", "F0", "T", "vol_mkt"]
    return pd.DataFrame(rows, columns=cols)


def fair_vol(r: pd.Series, d0, settle_day, T) -> float:
    """Volatility a year that actually followed: sqrt(sum of squared daily log returns after d0, up
    to settle_day, / T). No 252 factor: T is calendar years."""
    w = r[(r.index > d0) & (r.index <= settle_day)]
    if w.isna().any():
        raise ValueError(f"missing daily return between {d0.date()} and {settle_day.date()}")
    return math.sqrt(float((w**2).sum()) / T)


def _price(o, vol, rate) -> float:
    """Black-76 price of option row `o` at `vol`, in % of F0; NaN if vol is NaN."""
    if np.isnan(vol):
        return np.nan
    return float(black76(o.F0, o.K, o.T, rate, vol, o.kind)) / o.F0 * 100


def price_gaps(opts: pd.DataFrame, fc: pd.DataFrame, r: pd.Series, rate: float = R) -> pd.DataFrame:
    """One row per (date, kind, source): Black-76 price in % of F0, and its gap to the market price
    and to the fair price (same units). Forecasts are read on d0 exactly; absent or NaN gives NaN.
    """
    out = []
    for o in opts.itertuples():
        p = {"market": _price(o, o.vol_mkt, rate),
             "fair": _price(o, fair_vol(r, o.date, o.settle_day, o.T), rate)}
        for col in fc.columns:
            p[col] = _price(o, fc.at[o.date, col] if o.date in fc.index else np.nan, rate)
        for src, v in p.items():
            out.append({"date": o.date, "kind": o.kind, "source": src, "price": v,
                        "gap_mkt": v - p["market"], "gap_fair": v - p["fair"]})
    return pd.DataFrame(out, columns=["date", "kind", "source", "price", "gap_mkt", "gap_fair"])


def book_errors(gaps: pd.DataFrame, src: str) -> pd.DataFrame:
    """Per sale month, the book's error against the fair price, call plus put, in % of F0: e_src
    for `src`, e_mkt for the market, and diff = e_src - e_mkt. A month where `src` lacks a leg is
    dropped from all three."""
    e = gaps.assign(e=gaps["gap_fair"].abs())
    e = e[e["source"].isin([src, "market"])].groupby(["date", "source"])["e"].sum(min_count=2)
    out = pd.DataFrame({"e_src": e.xs(src, level="source"),
                        "e_mkt": e.xs("market", level="source")})
    out = out.dropna()
    out["diff"] = out["e_src"] - out["e_mkt"]
    return out


def leg_errors(gaps: pd.DataFrame, src: str, kind: str) -> pd.Series:
    """Per sale month, one leg's |gap to fair| for `src` minus the market's, in % of F0. A month
    where `src` lacks that leg is dropped."""
    e = gaps[(gaps["kind"] == kind) & gaps["source"].isin([src, "market"])]
    e = e.assign(e=e["gap_fair"].abs()).pivot(index="date", columns="source", values="e")
    return (e[src] - e["market"]).dropna()
