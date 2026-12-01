"""NIFTY daily history: the lake from 2013, Yahoo ^NSEI before it if it passes the overlap check."""

import io
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from lv import data

SPLIT = pd.Timestamp("2013-01-01")
DATA = Path(__file__).resolve().parents[2] / "data"
NSE_URL = "https://archives.nseindia.com/content/indices/ind_close_all_{d:%d%m%Y}.csv"
NSE_START = pd.Timestamp("2012-03-01")  # NSE's daily index files start here
BHAV_URL = ("https://nsearchives.nseindia.com/content/historical/EQUITIES/{d:%Y}/{mon}/"
            "cm{d:%d}{mon}{d:%Y}bhav.csv.zip")
NSE_NAMES = {"s&p cnx nifty", "cnx nifty", "nifty 50"}  # the index was renamed over time
OHLC = ["open", "high", "low", "close"]
RETRY_WAITS = (0, 5, 15, 60, 180)  # seconds before each try of an NSE fetch
# Muhurat trading: the special one-hour Diwali (Laxmi Pujan) session, dropped from the history.
# Dates: NSE circulars for 2017-2019 (nsearchives.nseindia.com/content/circulars), the Calcutta
# Stock Exchange notice of 2008-10-15 for 2008; every date is checked against NSE's own equity
# bhavcopy archive by muhurat_check() (a session that trades a small fraction of its neighbours).
# 2021-2026: NSE session circulars CMTR/50050, COM/54026, CMTR/59124, CMTR/76941, COM/70362 and
# the 2024 holiday list COM/59728 (nsearchives.nseindia.com/content/circulars); muhurat_check()
# checks only dates before CHECK_START.
MUHURAT = pd.DatetimeIndex([
    "2008-10-28", "2009-10-17", "2010-11-05", "2011-10-26", "2012-11-13", "2013-11-03",
    "2014-10-23", "2015-11-11", "2016-10-30", "2017-10-19", "2018-11-07", "2019-10-27",
    "2020-11-14", "2021-11-04", "2022-10-24", "2023-11-12", "2024-11-01", "2025-10-21",
    "2026-11-08"])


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


def _get(url: str) -> bytes | None:
    """One NSE archive file; None on 404 (no such day). Any other error is tried 5 times in all,
    waiting up to 3 minutes (a fetch after the once-only claim cannot be rerun), then raises."""
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    for wait in RETRY_WAITS:
        time.sleep(wait)
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return resp.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            err = e
        except OSError as e:
            err = e
    raise RuntimeError(f"{url} failed {len(RETRY_WAITS)} times") from err


def _fetch_day(d: pd.Timestamp) -> list[float] | None:
    """NIFTY open/high/low/close from NSE's index-close file for day d; None if there is none."""
    raw = _get(NSE_URL.format(d=d))
    if raw is None:
        return None
    f = pd.read_csv(io.StringIO(raw.decode("latin-1")))
    f = f[f["Index Name"].str.strip().str.lower().isin(NSE_NAMES)]
    if len(f) != 1:
        raise ValueError(f"expected one NIFTY row on {d.date()}, got {len(f)}")
    return f[["Open Index Value", "High Index Value", "Low Index Value",
              "Closing Index Value"]].iloc[0].astype(float).tolist()


def _fetch_bhav(d: pd.Timestamp) -> list[float] | None:
    """Total traded value in NSE's equity bhavcopy for day d; None if there is none (no session)."""
    mon = f"{d:%b}".upper()
    raw = _get(BHAV_URL.format(d=d, mon=mon))
    if raw is None:
        return None
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        f = pd.read_csv(z.open(z.namelist()[0]))
    return [float(f["TOTTRDVAL"].sum())]


def _cached(name: str, days, fetch, cols: list[str], pause: float) -> pd.DataFrame:
    """fetch(d) for each day not yet in data/<name>, saved every 50 days (a re-run resumes).
    Days with no file are cached as NaN rows. Returns the cached rows for `days`."""
    cache = DATA / name
    got = pd.read_parquet(cache) if cache.exists() else pd.DataFrame(columns=cols, dtype=float)
    got.index = pd.DatetimeIndex(got.index, name="date")
    days = pd.DatetimeIndex(days)
    todo = days.difference(got.index)
    rows = {}
    for i, d in enumerate(todo):
        rows[d] = fetch(d) or [np.nan] * len(cols)
        time.sleep(pause)
        if (i + 1) % 50 == 0 or i == len(todo) - 1:
            got = pd.concat([got, pd.DataFrame.from_dict(rows, orient="index", columns=cols)])
            got.index.name = "date"
            got = got.sort_index()
            _save(got, cache)
            rows = {}
    return got.loc[days]


def nse_index(days, fetch=_fetch_day, pause=0.4) -> pd.DataFrame:
    """NIFTY OHLC from NSE's own daily index files (they exist from 2012-03) on `days` that have
    one."""
    return _cached("nse_index.parquet", days, fetch, OHLC, pause).dropna()


def nse_2012() -> pd.DataFrame:
    """NSE's NIFTY OHLC on every 2012 session from 2012-03-01 (earlier files do not exist)."""
    return nse_index(pd.bdate_range(NSE_START, "2012-12-31"))


def bhav_value(days, fetch=_fetch_bhav, pause=0.4) -> pd.Series:
    """Total traded value of NSE's equity bhavcopy per day; NaN where NSE has no file (no
    session)."""
    return _cached("bhav_value.parquet", days, fetch, ["value"], pause)["value"]


def calendar(guard: dict | None = None) -> pd.DatetimeIndex:
    """NSE trading days 2008-2020, Muhurat sessions left out: weekdays 2008-2012 with an equity
    bhavcopy in NSE's archive (Yahoo has no weekend day then), and the lake's daily files from
    2013."""
    old = bhav_value(pd.bdate_range("2008-01-01", "2012-12-31"))
    new = data.lake_days(guard)
    days = old.index[old.notna()].union(new[new >= SPLIT])
    return days.difference(MUHURAT)


def muhurat_check() -> pd.DataFrame:
    """Per Muhurat date: whether NSE's archive has a session, and its traded value over the
    median of the 10 weekday sessions on either side (a one-hour session trades far less)."""
    rows = {}
    for d in MUHURAT[MUHURAT < data.CHECK_START]:  # never fetch held-back days
        near = pd.bdate_range(d - pd.offsets.BDay(10), d + pd.offsets.BDay(10)).difference([d])
        v = bhav_value(near.union([d]))
        rows[d] = {"session": bool(pd.notna(v[d])),
                   "value_vs_nearby": float(v[d] / v[near].median())}
    return pd.DataFrame.from_dict(rows, orient="index")


def align_calendar(df: pd.DataFrame, cal: pd.DatetimeIndex, nse, muhurat=None):
    """Drop Muhurat sessions from `df`, then compare it with the trading calendar `cal` from df's
    first day. Missing days from 2012-03 on are filled from NSE's index files (`nse(days)`); the
    rest stay missing (their next return spans two days). Returns the frame and a summary."""
    muhurat = MUHURAT if muhurat is None else pd.DatetimeIndex(muhurat)
    dropped = df.index.intersection(muhurat)
    df = df.drop(dropped)
    cal = cal.difference(muhurat)
    cal = cal[cal >= df.index.min()]
    todo = cal.difference(df.index)
    todo = todo[todo >= NSE_START]
    got = nse(todo)[["open", "close"]] if len(todo) else df.iloc[:0]
    df = pd.concat([df, got]).sort_index()
    per_year = pd.DataFrame({"history": df.index.year.value_counts(),
                             "calendar": cal.year.value_counts()}).fillna(0).astype(int)
    per_year.index.name = "year"
    fmt = lambda ix: [str(d.date()) for d in ix]  # noqa: E731
    return df, {"days": per_year.sort_index(), "filled": fmt(got.index),
                "unfilled": fmt(cal.difference(df.index)), "extra": fmt(df.index.difference(cal)),
                "muhurat_dropped": fmt(dropped)}


def _field_diffs(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    """Per field: median and max |relative diff| on common dates, and a verdict (median < 0.05%,
    max < 0.5%)."""
    both = a.index.intersection(b.index)
    out = {"common_days": len(both)}
    for c in OHLC:
        diff = (a.loc[both, c] / b.loc[both, c] - 1).abs()
        out[f"{c}_median"], out[f"{c}_max"] = float(diff.median()), float(diff.max())
        out[f"ok_{c}"] = bool(len(both) > 0 and out[f"{c}_median"] < 0.0005
                              and out[f"{c}_max"] < 0.005)
    return out


def overlap_check(yahoo: pd.DataFrame, lake: pd.DataFrame) -> dict:
    """Yahoo against the lake on common dates (2013), per field. Opens must also look real:
    open == previous close on <= 5% of the Yahoo rows before 2013. The high > low share is
    reported, not a gate."""
    out = _field_diffs(yahoo, lake)
    out["median_diff"], out["max_diff"] = out["close_median"], out["close_max"]
    old = yahoo[yahoo.index < SPLIT]
    out["open_eq_prev_share"] = float(np.isclose(old["open"], old["close"].shift(1))[1:].mean())
    out["range_ok_share"] = float((old["high"] > old["low"]).mean())
    out["ok_open"] = out["ok_open"] and out["open_eq_prev_share"] <= 0.05
    out["ok"] = out["ok_open"] and out["ok_close"]
    return out


def official_check(yahoo: pd.DataFrame, nse: pd.DataFrame) -> dict:
    """Yahoo OHLC against NSE's own files, per field (median < 0.05%, max < 0.5%); `ok` needs all
    four. Also lists dates present in only one source."""
    out = _field_diffs(yahoo, nse)
    inside = yahoo.index[(yahoo.index >= nse.index.min()) & (yahoo.index <= nse.index.max())]
    out["only_yahoo"] = [str(d.date()) for d in inside.difference(nse.index)]
    out["only_nse"] = [str(d.date()) for d in nse.index.difference(yahoo.index)]
    out["ok"] = all(out[f"ok_{c}"] for c in OHLC)
    return out


def add_returns(df: pd.DataFrame) -> pd.DataFrame:
    """r = log close return, gap = log open / previous close. No fill: a missing day is one
    longer return."""
    df = df.copy()
    prev = df["close"].shift(1)
    df["r"] = np.log(df["close"] / prev)
    df["gap"] = np.log(df["open"] / prev)
    return df


def history(guard: dict | None = None) -> pd.DataFrame:
    """open, close, r, gap. Yahoo rows before 2013 are used only if its opens and closes pass both
    checks; Yahoo highs and lows never are (one day off in 2012), so high/low are dropped for all
    years. Muhurat sessions are dropped and the days are checked against NSE's calendar
    (attrs["calendar"]); missing days from 2012-03 are filled from NSE's index files."""
    lake = data.lake_ohlc(guard)
    lake = lake[lake.index >= SPLIT]
    yahoo = yahoo_nifty()
    chk = overlap_check(yahoo, lake)
    nse = nse_2012()
    off = official_check(yahoo, nse.drop(nse.index.intersection(MUHURAT)))
    ok = all(v[f"ok_{c}"] for v in (chk, off) for c in ("open", "close"))
    df = pd.concat([yahoo[yahoo.index < SPLIT], lake]) if ok else lake
    df, cal = align_calendar(df[["open", "close"]].sort_index(), calendar(guard), nse_index)
    df = add_returns(df)
    df.attrs.update(yahoo_ok=ok, yahoo_hl_ok=False, check=chk, official=off, calendar=cal)
    return df
