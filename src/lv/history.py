"""NIFTY daily history: the lake from 2013, Yahoo ^NSEI before it if it passes the overlap check."""

import time
from pathlib import Path

import numpy as np
import pandas as pd

from lv import data

SPLIT = pd.Timestamp("2013-01-01")
CACHE = Path(__file__).resolve().parents[2] / "data" / "yahoo_nsei.parquet"
OHLC = ["open", "high", "low", "close"]


def yahoo_nifty(start="2008-01-01", end="2014-01-01") -> pd.DataFrame:
    """Yahoo ^NSEI daily OHLC, cached under data/. The end date is exclusive."""
    if CACHE.exists():
        return pd.read_parquet(CACHE)
    import yfinance as yf

    df = pd.DataFrame()
    for wait in (0, 5, 15):
        time.sleep(wait)
        df = yf.download("^NSEI", start=start, end=end, threads=False, auto_adjust=False,
                         progress=False)
        if len(df):
            break
    if df.empty:
        raise RuntimeError("Yahoo returned no rows for ^NSEI after 3 tries")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns=str.lower)[OHLC].dropna()
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.index.name = "date"
    CACHE.parent.mkdir(exist_ok=True)
    tmp = CACHE.with_suffix(".tmp")
    df.to_parquet(tmp)
    tmp.rename(CACHE)
    return df


def overlap_check(yahoo: pd.DataFrame, lake: pd.DataFrame) -> dict:
    """Closes on common dates must agree (median < 0.05%, max < 0.5%); the Yahoo rows before
    2013 must look like real OHLC (open == previous close on <= 5%, high > low on >= 99%)."""
    both = yahoo["close"].index.intersection(lake.index)
    diff = (yahoo.loc[both, "close"] / lake.loc[both, "close"] - 1).abs()
    old = yahoo[yahoo.index < SPLIT]
    eq = np.isclose(old["open"], old["close"].shift(1))[1:].mean()
    rng = (old["high"] > old["low"]).mean()
    out = {"median_diff": float(diff.median()), "max_diff": float(diff.max()),
           "open_eq_prev_share": float(eq), "range_ok_share": float(rng)}
    out["ok"] = bool(len(both) > 0 and out["median_diff"] < 0.0005 and out["max_diff"] < 0.005
                     and eq <= 0.05 and rng >= 0.99)
    return out


def add_returns(df: pd.DataFrame) -> pd.DataFrame:
    """r = log close return, gap = log open / previous close. No fill: a missing day is one
    longer return."""
    df = df.copy()
    prev = df["close"].shift(1)
    df["r"] = np.log(df["close"] / prev)
    df["gap"] = np.log(df["open"] / prev)
    return df


def history() -> pd.DataFrame:
    lake = data.lake_ohlc()
    lake = lake[lake.index >= SPLIT]
    yahoo = yahoo_nifty()
    chk = overlap_check(yahoo, lake)
    df = lake
    if chk["ok"]:
        df = pd.concat([yahoo[yahoo.index < SPLIT][OHLC], lake])
    df = add_returns(df[OHLC].sort_index())
    df.attrs["yahoo_ok"] = chk["ok"]
    df.attrs["check"] = chk
    return df
