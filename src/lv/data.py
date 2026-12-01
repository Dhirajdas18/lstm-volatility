"""Local data loaders with a zone guard: nothing dated on or after CHECK_START is ever read.

Set LV_LAKE_DIR to the local NSE lake (index/<date>.parquet daily OHLC, market.parquet with NIFTY
close and India VIX) and LV_IV_DIR to implied-vol-surface (default
~/quant-learn/implied-vol-surface; reads data/derived/svi_daily.parquet). Dates from CHECK_START
on are held back for the final check.
"""

import os
from pathlib import Path

import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds

CHECK_START = pd.Timestamp("2021-01-01")
NIFTY_NAMES = ["Nifty 50", "S&P CNX Nifty"]  # same index, renamed on 2013-02-08


def iv_dir() -> Path:
    return Path(os.environ.get("LV_IV_DIR", Path.home() / "quant-learn" / "implied-vol-surface"))


def lake_dir() -> Path:
    d = os.environ.get("LV_LAKE_DIR")
    if not d:
        raise RuntimeError("set LV_LAKE_DIR to the folder holding market.parquet and index/")
    return Path(d)


def svi() -> pd.DataFrame:
    df = pd.read_parquet(
        iv_dir() / "data" / "derived" / "svi_daily.parquet", filters=[("date", "<", CHECK_START)]
    )
    df["date"] = pd.to_datetime(df["date"])
    return df.reset_index(drop=True)


def market() -> pd.DataFrame:
    df = pd.read_parquet(
        lake_dir() / "market.parquet",
        columns=["date", "nifty", "vix"],
        filters=[("date", "<", CHECK_START)],
    )
    df["date"] = pd.to_datetime(df["date"])
    return df.set_index("date").sort_index()


def lake_ohlc() -> pd.DataFrame:
    """NIFTY 50 daily open/high/low/close. Files are chosen by their name date, so a file from the
    held-back period is never opened."""
    files = [
        str(f) for f in sorted((lake_dir() / "index").glob("*.parquet"))
        if pd.Timestamp(f.stem) < CHECK_START
    ]
    tbl = ds.dataset(files, format="parquet").to_table(
        columns=["date", "open", "high", "low", "close"], filter=pc.field("index").isin(NIFTY_NAMES)
    )
    df = tbl.to_pandas()
    df["date"] = pd.to_datetime(df["date"])
    df = df[df["date"] < CHECK_START]  # belt and braces: file name and row date must agree
    dup = df["date"][df["date"].duplicated()]
    if len(dup):
        raise ValueError(f"NIFTY appears twice on {dup.iloc[0].date()}")
    return df.set_index("date").sort_index()


def lake_days() -> pd.DatetimeIndex:
    """NSE trading days from 2013, read from the names of the lake's daily equity files (cm/)."""
    files = (lake_dir() / "cm").glob("*.parquet")
    days = pd.DatetimeIndex(sorted(pd.Timestamp(f.stem) for f in files))
    return days[days < CHECK_START]
