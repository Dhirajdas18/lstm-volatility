import pandas as pd
import pytest

from lv import data, reports
from lv.site import build_html


def _tmp_lake(tmp_path):
    lake, iv = tmp_path / "lake", tmp_path / "iv"
    (lake / "index").mkdir(parents=True)
    (lake / "cm").mkdir()
    (iv / "data" / "derived").mkdir(parents=True)
    days = pd.bdate_range("2020-12-28", "2021-03-31")
    for d in days:
        pd.DataFrame(
            {"date": [d, d], "index": ["Nifty 50", "Nifty Next 50"], "open": [1.0, 9.0],
             "high": [2.0, 9.0], "low": [0.5, 9.0], "close": [1.5, 9.0]}
        ).to_parquet(lake / "index" / f"{d:%Y-%m-%d}.parquet")
        (lake / "cm" / f"{d:%Y-%m-%d}.parquet").touch()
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
    cal = data.lake_days()
    assert len(cal) and cal.max() < data.CHECK_START
    assert (ohlc["close"] == 1.5).all()  # only the "Nifty 50" rows


def test_lake_env(monkeypatch):
    monkeypatch.delenv("LV_LAKE_DIR", raising=False)
    with pytest.raises(RuntimeError, match="LV_LAKE_DIR"):
        data.lake_dir()


def test_page_builds_and_registers_rivals():
    html = build_html()
    assert "LSTM volatility lab" in html
    assert 'id="c-lstm-a"' in html  # committed docs/data/lstm_a.json renders the section
    assert 'id="c-lstm-b"' in html  # committed docs/data/lstm_b.json renders the section
    assert {"rivals", "lstm-sim", "lstm-a", "lstm-debug", "lstm-b"} <= set(reports.REPORTS)


def test_lake_ohlc_joins_renamed_index(tmp_path, monkeypatch):
    (tmp_path / "index").mkdir()
    for d, name in [("2013-01-02", "S&P CNX Nifty"), ("2013-02-08", "Nifty 50")]:
        pd.DataFrame(
            {"date": [pd.Timestamp(d)] * 2, "index": [name, "Nifty Next 50"], "open": [1.0, 9.0],
             "high": [2.0, 9.0], "low": [0.5, 9.0], "close": [1.5, 9.0]}
        ).to_parquet(tmp_path / "index" / f"{d}.parquet")
    monkeypatch.setenv("LV_LAKE_DIR", str(tmp_path))
    ohlc = data.lake_ohlc()
    assert list(ohlc.index) == [pd.Timestamp("2013-01-02"), pd.Timestamp("2013-02-08")]
    assert (ohlc["close"] == 1.5).all()


def test_svi_and_market_filter_at_read(tmp_path, monkeypatch):
    lake, iv = _tmp_lake(tmp_path)
    monkeypatch.setenv("LV_LAKE_DIR", str(lake))
    monkeypatch.setenv("LV_IV_DIR", str(iv))
    seen = []
    real = pd.read_parquet

    def spy(*a, **kw):
        seen.append(kw.get("filters"))
        return real(*a, **kw)

    monkeypatch.setattr(pd, "read_parquet", spy)
    data.svi(), data.market()
    assert seen == [[("date", "<", data.CHECK_START)]] * 2


def test_lake_ohlc_duplicate_date_names_it(tmp_path, monkeypatch):
    (tmp_path / "index").mkdir()
    pd.DataFrame(
        {"date": [pd.Timestamp("2013-01-02")] * 2, "index": ["S&P CNX Nifty", "Nifty 50"],
         "open": 1.0, "high": 2.0, "low": 0.5, "close": 1.5}
    ).to_parquet(tmp_path / "index" / "2013-01-02.parquet")
    monkeypatch.setenv("LV_LAKE_DIR", str(tmp_path))
    with pytest.raises(ValueError, match="2013-01-02"):
        data.lake_ohlc()
