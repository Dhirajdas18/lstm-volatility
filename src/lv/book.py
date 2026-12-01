"""Month-by-month sell-and-hedge NIFTY option book with Indian costs. Costs, STT schedules and the
band hedge are copied from deep-hedging's dh/costs.py, forward_path and the case builder from
dh/data.py (delta from dh/bs.py); side=-1 sold, +1 bought. Nothing from CHECK_START on is read."""

import math

import numpy as np
import pandas as pd
from scipy.stats import norm

from lv import data
from lv.pricing import R, black76, svi_vol

UNITS = 650  # 10 lots of 65
NSE, SEBI, STAMP, STT, BROKER, GST = 0.0000183, 0.000001, 0.00002, 0.0005, 20.0, 0.18
RATE_BUY = NSE * (1 + GST) + SEBI * (1 + GST) + STAMP
RATE_SELL = NSE * (1 + GST) + SEBI * (1 + GST) + STT
ORDER = BROKER * (1 + GST) / UNITS  # Rs per unit of NIFTY per order
OPT_NSE, OPT_SEBI, OPT_STAMP, OPT_STT, HALF_SPREAD = 0.0003553, 0.000001, 0.00003, 0.0015, 0.5
BANDS = {"call": 0.03, "put": 0.01}
FUT_STT_DATES = (("2023-04-01", 0.0001), ("2024-10-01", 0.000125), ("2026-04-01", 0.0002))
OPT_STT_DATES = (("2023-04-01", 0.0005), ("2024-10-01", 0.000625), ("2026-04-01", 0.001))
# STT the buyer pays on an index option exercised in the money, on its intrinsic value (Zerodha:
# "0.15% of the option's intrinsic value" today, 0.125% from 2019-09-01 to 2026-03-31).
# shortcut: before 2019-09-01 the base was the full contract value; not modelled, dated only.
OPT_STT_EX, EX_STT_DATES = 0.0015, (("2026-04-01", 0.00125),)


def _dated(d, schedule, now: float) -> float:
    for until, rate in schedule:
        if d < np.datetime64(until):
            return rate
    return now


def fut_stt(d) -> float:
    """Futures STT on sales in force on day d."""
    return _dated(np.datetime64(d), FUT_STT_DATES, STT)


def opt_stt(d) -> float:
    """Options STT on the premium of sales in force on day d."""
    return _dated(np.datetime64(d), OPT_STT_DATES, OPT_STT)


def ex_stt(d) -> float:
    """STT rate on the intrinsic value of an in-the-money option exercised on day d."""
    return _dated(np.datetime64(d), EX_STT_DATES, OPT_STT_EX)


def trade_cost(units, F, stt=None):
    """Cost (Rs per unit of NIFTY hedged) of buying (units > 0) or selling futures at F; `stt`
    replaces today's futures STT on sales (the dated column, one rate per trade day)."""
    if units == 0:
        return 0.0
    sell = RATE_SELL if stt is None else RATE_SELL - STT + stt
    return abs(units) * F * (RATE_BUY if units > 0 else sell) + ORDER


def option_cost(units, premium, stt: float = OPT_STT):
    """Cost (Rs per unit of NIFTY in the book) of buying (units > 0) or selling options."""
    if units == 0:
        return 0.0
    v = abs(units) * premium
    side = OPT_STAMP if units > 0 else stt
    return (v * (side + (OPT_NSE + OPT_SEBI) * (1 + GST)) + BROKER * (1 + GST) / UNITS
            + abs(units) * HALF_SPREAD)


def delta(F, K, T, r, sigma, kind="call"):
    """dPrice/dF (negative for a put); copied from dh/bs.py."""
    d1 = (np.log(F / K) + 0.5 * sigma**2 * T) / (sigma * np.sqrt(T))
    return np.exp(-r * T) * (norm.cdf(d1) - (kind == "put"))


def band_hedge(F, t, K, T, r, sigma, kind, settle, band, side=-1, fut_stt=None):
    """Hedged P&L after futures costs of an option sold (side=-1) or bought (+1) at `sigma` on one
    path, holding -side x the Black-76 delta, rebalanced when it has moved more than `band` from
    the held amount (the first day always trades). `fut_stt` is one futures STT rate per trade day
    (len(F) - 1), or None for today's. Premium, payoff and hedge gains flip sign with
    side; costs are always paid. Returns (pnl, futures cost, trades), cash moved to expiry at r."""
    F, t = np.asarray(F, float), np.asarray(t, float)
    prem = float(black76(F[0], K, T, r, sigma, kind))
    held, hedge, cost, trades = 0.0, 0.0, 0.0, 0
    for i in range(len(F) - 1):
        target = -side * float(delta(F[i], K, T - t[i], r, sigma, kind))
        new = target if (i == 0 or abs(target - held) > band) else held
        if new != held:
            stt = None if fut_stt is None else fut_stt[i]
            cost += trade_cost(new - held, F[i], stt) * math.exp(r * (T - t[i]))
            trades += 1
            held = new
        hedge += held * (F[i + 1] - F[i]) * math.exp(r * (T - t[i + 1]))
    pay = max(settle - K, 0.0) if kind == "call" else max(K - settle, 0.0)
    return -side * (prem * math.exp(r * T) - pay) + hedge - cost, cost, trades


def forward_path(rows: pd.DataFrame, close: pd.Series, d0, expiry):
    """The expiry's forward on every NIFTY trading day from d0 to the day before settlement:
    the SVI slice's forward where it exists, else NIFTY's close times the forward/close ratio of
    the last day that had both. Settlement is NIFTY's close on the last trading day on or before
    the listed expiry. Returns (dates, F, settle date, settle price, days filled) or None."""
    settle_day = close.index[close.index <= expiry]
    if len(settle_day) == 0 or d0 not in close.index:
        return None
    sd = settle_day[-1]
    days = close.index[(close.index >= d0) & (close.index < sd)]
    f = rows.set_index("date")["F"]
    if len(days) < 8 or d0 not in f.index:
        return None
    F, filled, ratio = [], 0, f.loc[d0] / close.loc[d0]
    for d in days:
        if d in f.index:
            F.append(float(f.loc[d]))
            ratio = f.loc[d] / close.loc[d]
        else:
            F.append(float(close.loc[d] * ratio))
            filled += 1
    return days, np.array(F), sd, float(close.loc[sd]), filled


def month_cases(svi: pd.DataFrame, close: pd.Series, start, end,
                strikes=(("call", 1.0), ("put", 0.95)), guard: dict | None = None) -> list[dict]:
    """Each month-end's options in [start, end]: the nearest converged monthly expiry 20-45 days
    out, an ATM call and a 95% put at their SVI vols, with the forward path to settlement."""
    w = data.wall(guard)
    if w is not None and pd.Timestamp(end) >= w:
        raise ValueError(f"end must be before {w.date()}")
    svi = svi[svi["converged"] & (True if w is None else svi["date"] < w)]
    close = close if w is None else close[close.index < w]
    dates = pd.DatetimeIndex(sorted(svi["date"].unique()))
    dates = dates[(dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))]
    out = []
    for d0 in pd.Series(dates, index=dates).groupby([dates.year, dates.month]).max():
        g = svi[(svi["date"] == d0) & svi["monthly"] & svi["days"].between(20, 45)]
        if g.empty:
            continue
        s0 = g.sort_values("days").iloc[0]
        exp = s0["expiry"]
        if w is not None and exp >= w:
            continue
        fp = forward_path(svi[(svi["expiry"] == exp) & (svi["date"] >= d0)], close, d0, exp)
        if fp is None:
            continue
        days, F, sd, settle, filled = fp
        T = float(s0["T"])
        t = ((days - d0).days / 365).to_numpy()
        for kind, m in strikes:
            K = float(s0["F"]) * m
            out.append({"date": d0, "expiry": exp, "kind": kind, "moneyness": m,
                        "F": np.r_[F, settle], "t": np.r_[t, T], "T": T, "K": K,
                        "vol": svi_vol(s0, math.log(K / s0["F"])), "settle": settle,
                        "filled": filled})
    return out


def book(cases: list[dict], side: int = -1, rate: float = R) -> pd.DataFrame:
    """Monthly P&L in % of F0, call + put summed, months with both legs only. `net` at today's
    costs, `net_dated` at the STT in force on the trade date, `gross` before all costs.
    A bought leg settling in the money also pays exercise STT."""
    rows = []
    for c in cases:
        F0 = c["F"][0]
        d0 = c["date"]
        args = (c["F"], c["t"], c["K"], c["T"], rate, c["vol"], c["kind"], c["settle"],
                BANDS[c["kind"]], side)
        pnl, fut_cost, _ = band_hedge(*args)
        days = d0 + pd.to_timedelta(np.round(c["t"][:-1] * 365), "D")
        pnl_d, fut_cost_d, _ = band_hedge(*args, fut_stt=[fut_stt(x) for x in days])
        prem = float(black76(F0, c["K"], c["T"], rate, c["vol"], c["kind"]))
        grow = math.exp(rate * c["T"])
        sign = 1 if c["kind"] == "call" else -1
        pay = max(sign * (c["settle"] - c["K"]), 0.0)
        ex = (pay * OPT_STT_EX, pay * ex_stt(c["expiry"])) if side == 1 else (0.0, 0.0)  # buyer
        opt_cost = option_cost(side, prem) * grow + ex[0]
        opt_cost_d = option_cost(side, prem, opt_stt(d0)) * grow + ex[1]
        rows.append({"date": d0, "kind": c["kind"], "gross": 100 * (pnl + fut_cost) / F0,
                     "net": 100 * (pnl - opt_cost) / F0,
                     "net_dated": 100 * (pnl_d - opt_cost_d) / F0,
                     "fut_cost": 100 * fut_cost / F0, "opt_cost": 100 * opt_cost / F0,
                     "vol": c["vol"]})
    d = pd.DataFrame(rows)
    if d.empty:
        return pd.DataFrame(columns=["net", "net_dated", "gross", "fut_cost", "opt_cost",
                                     "call_vol"])
    m = d.groupby("date").agg(gross=("gross", "sum"), net=("net", "sum"),
                              net_dated=("net_dated", "sum"), fut_cost=("fut_cost", "sum"),
                              opt_cost=("opt_cost", "sum"), n=("kind", "size"))
    m["call_vol"] = d[d["kind"] == "call"].set_index("date")["vol"]
    m.index.name = "month"
    return m[m["n"] == 2].drop(columns="n")[["net", "net_dated", "gross", "fut_cost", "opt_cost",
                                             "call_vol"]]
