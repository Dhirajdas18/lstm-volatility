import pandas as pd
import pytest

from lv import data, reports
from lv.site import build_html


def _tmp_lake(tmp_path):
    lake, iv = tmp_path / "lake", tmp_path / "iv"
    (lake / "index").mkdir(parents=True)
    (iv / "data" / "derived").mkdir(parents=True)
    days = pd.bdate_range("2020-12-28", "2021-03-31")
    for d in days:
        pd.DataFrame(
            {"date": [d, d], "index": ["Nifty 50", "Nifty Next 50"], "open": [1.0, 9.0],
             "high": [2.0, 9.0], "low": [0.5, 9.0], "close": [1.5, 9.0]}
        ).to_parquet(lake / "index" / f"{d:%Y-%m-%d}.parquet")
    pd.DataFrame({"date": days, "nifty": 1.0, "vix": 15.0}).to_parquet(lake / "market.parquet")
    svi = iv / "data" / "derived" / "svi_daily.parquet"
    pd.DataFrame({"date": days, "a": 0.01}).to_parquet(svi)
    return lake, iv


def test_zone_guard(tmp_path, monkeypatch):
    lake, iv = _tmp_lake(tmp_path)
    monkeypatch.setenv("LV_LAKE_DIR", str(lake))
    monkeypatch.setenv("LV_IV_DIR", str(iv))
    ohlc, mkt, svi = data.lake_ohlc(), data.market(), data.svi()
    assert len(ohlc) and len(mkt) and len(svi)
    assert ohlc.index.max() < data.CHECK_START
    assert mkt.index.max() < data.CHECK_START
    assert svi["date"].max() < data.CHECK_START
    assert (ohlc["close"] == 1.5).all()  # only the "Nifty 50" rows


def test_lake_env(monkeypatch):
    monkeypatch.delenv("LV_LAKE_DIR", raising=False)
    with pytest.raises(RuntimeError, match="LV_LAKE_DIR"):
        data.lake_dir()


def test_page_builds_and_reports_empty():
    assert "LSTM volatility lab" in build_html()
    assert reports.REPORTS == {}
