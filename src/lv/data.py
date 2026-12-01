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


def iv_dir() -> Path:
    return Path(os.environ.get("LV_IV_DIR", Path.home() / "quant-learn" / "implied-vol-surface"))


def lake_dir() -> Path:
    d = os.environ.get("LV_LAKE_DIR")
    if not d:
        raise RuntimeError("set LV_LAKE_DIR to the folder holding market.parquet and index/")
    return Path(d)


def svi() -> pd.DataFrame:
    df = pd.read_parquet(iv_dir() / "data" / "derived" / "svi_daily.parquet")
    df["date"] = pd.to_datetime(df["date"])
    return df[df["date"] < CHECK_START].reset_index(drop=True)


def market() -> pd.DataFrame:
    df = pd.read_parquet(lake_dir() / "market.parquet", columns=["date", "nifty", "vix"])
    df["date"] = pd.to_datetime(df["date"])
    return df[df["date"] < CHECK_START].set_index("date").sort_index()


def lake_ohlc() -> pd.DataFrame:
    """NIFTY 50 daily open/high/low/close. Files are chosen by their name date, so a file from the
    held-back period is never opened."""
    files = [
        str(f) for f in sorted((lake_dir() / "index").glob("*.parquet"))
        if pd.Timestamp(f.stem) < CHECK_START
    ]
    tbl = ds.dataset(files, format="parquet").to_table(
        columns=["date", "open", "high", "low", "close"], filter=pc.field("index") == "Nifty 50"
    )
    df = tbl.to_pandas()
    df["date"] = pd.to_datetime(df["date"])
    df = df[df["date"] < CHECK_START]  # belt and braces: file name and row date must agree
    return df.set_index("date").sort_index()
