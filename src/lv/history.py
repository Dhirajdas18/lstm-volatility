"""NIFTY daily history: the lake from 2013, Yahoo ^NSEI before it if it passes the overlap check."""

import io
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from lv import data

SPLIT = pd.Timestamp("2013-01-01")
DATA = Path(__file__).resolve().parents[2] / "data"
NSE_URL = "https://archives.nseindia.com/content/indices/ind_close_all_{d:%d%m%Y}.csv"
NSE_NAMES = {"s&p cnx nifty", "cnx nifty", "nifty 50"}  # the index was renamed over time
OHLC = ["open", "high", "low", "close"]


def yahoo_nifty(start="2008-01-01", end="2014-01-01") -> pd.DataFrame:
    """Yahoo ^NSEI daily OHLC, cached under data/. The end date is exclusive."""
    cache = DATA / f"yahoo_nsei_{start}_{end}.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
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
    _save(df, cache)
    return df


def _save(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_suffix(".tmp")
    df.to_parquet(tmp)
    tmp.rename(path)


def _fetch_day(d: pd.Timestamp) -> str | None:
    """One NSE index-close file as text; None on 404 (holiday). Retries other errors 3 times."""
    req = urllib.request.Request(NSE_URL.format(d=d), headers={"User-Agent": "Mozilla/5.0"})
    for wait in (0, 5, 15):
        time.sleep(wait)
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return resp.read().decode("latin-1")
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            err = e
        except OSError as e:
            err = e
    raise RuntimeError(f"NSE file for {d.date()} failed 3 times") from err


def nse_2012(fetch=_fetch_day, pause=0.4) -> pd.DataFrame:
    """NIFTY OHLC from NSE's own daily files, every weekday 2012-03-01 to 2012-12-31 (earlier
    files do not exist). Holidays are cached as empty rows so a re-run asks only for new days."""
    cache = DATA / "nse_2012.parquet"
    got = pd.read_parquet(cache) if cache.exists() else pd.DataFrame(columns=OHLC, dtype=float)
    got.index = pd.DatetimeIndex(got.index, name="date")
    todo = [d for d in pd.bdate_range("2012-03-01", "2012-12-31") if d not in got.index]
    rows = {}
    for i, d in enumerate(todo):
        txt = fetch(d)
        rows[d] = [np.nan] * 4
        if txt is not None:
            f = pd.read_csv(io.StringIO(txt))
            f = f[f["Index Name"].str.strip().str.lower().isin(NSE_NAMES)]
            if len(f) != 1:
                raise ValueError(f"expected one NIFTY row on {d.date()}, got {len(f)}")
            rows[d] = f[["Open Index Value", "High Index Value", "Low Index Value",
                         "Closing Index Value"]].iloc[0].astype(float).tolist()
        time.sleep(pause)
        if (i + 1) % 50 == 0 or i == len(todo) - 1:
            got = pd.concat([got, pd.DataFrame.from_dict(rows, orient="index", columns=OHLC)])
            got.index.name = "date"
            _save(got.sort_index(), cache)
            rows = {}
    return got.sort_index().dropna()


def official_check(yahoo: pd.DataFrame, nse: pd.DataFrame) -> dict:
    """Yahoo OHLC against NSE's own files: per column the median |relative diff| must be
    < 0.05% and the max < 0.5%."""
    both = yahoo.index.intersection(nse.index)
    out = {"common_days": len(both),
           "only_yahoo": [str(d.date()) for d in yahoo.index[
               (yahoo.index >= nse.index.min()) & (yahoo.index <= nse.index.max())
           ].difference(nse.index)],
           "only_nse": [str(d.date()) for d in nse.index.difference(yahoo.index)]}
    ok = len(both) > 0
    for c in OHLC:
        diff = (yahoo.loc[both, c] / nse.loc[both, c] - 1).abs()
        out[f"{c}_median"], out[f"{c}_max"] = float(diff.median()), float(diff.max())
        ok = ok and out[f"{c}_median"] < 0.0005 and out[f"{c}_max"] < 0.005
    out["ok"] = bool(ok)
    return out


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
    off = official_check(yahoo, nse_2012())
    ok = chk["ok"] and off["ok"]
    df = lake
    if ok:
        df = pd.concat([yahoo[yahoo.index < SPLIT][OHLC], lake])
    df = add_returns(df[OHLC].sort_index())
    df.attrs.update(yahoo_ok=ok, check=chk, official=off)
    return df
