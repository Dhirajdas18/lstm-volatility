import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lv import check, data, history, pipeline, reports


def _setup(gap_days: int):
    days = pd.bdate_range("2016-01-04", periods=120)
    rng = np.random.default_rng(0)
    fc = pd.DataFrame({"lstm_a": 0.15 + 0.01 * rng.random(120),
                       "rv20": 0.15 + 0.01 * rng.random(120),
                       "iv30_raw": 0.16 + 0.02 * rng.random(120)}, index=days)
    fc.iloc[60:60 + gap_days, fc.columns.get_loc("iv30_raw")] = np.nan
    months = days[[30, 50, 60 + gap_days - 1, 90, 119]]
    bk = pd.DataFrame({"net": [0.1, -0.2, 0.3, 0.4, -0.1], "net_dated": [0.1, -0.2, 0.3, 0.4, -0.1],
                       "call_vol": 0.2}, index=months)
    return fc, months, bk


def test_gap_cap_and_no_ratio_month_is_out():
    fc, months, bk = _setup(7)  # 5 days carried forward, 2 left out; month 3 lands on the last
    r = pipeline.run_book(bk, bk, fc, months, "2016-01-04", "lstm_a")
    assert r["longest"] == 7 and len(r["filled"]) == 5 and len(r["left_out"]) == 2
    d = f"{months[2]:%Y-%m-%d}"
    assert r["no_ratio"] == {"lstm_a": [d], "rv20": [d]}
    assert r["signal"]["lstm_a"][months[2]] == 0
    assert r["rules"]["med_lstm_a"][months[2]] == 0 and r["rules"]["every"][months[2]] == 0.3
    assert list(r["rules"]) == ["every", "med_lstm_a", "med_rv20", "simple_lstm_a"]
    assert "a_minus_b" not in r["paired"] and list(r["side_b"]) == ["buy_lstm_a"]
    assert r["months"].equals(months)


def test_short_gap_fills_all_and_extra_rule_last():
    fc, months, bk = _setup(5)
    r = pipeline.run_book(bk, bk, fc, months, "2016-01-04", "lstm_a",
                          extra={"x": pd.Series(1, index=months)})
    assert len(r["filled"]) == 5 and not len(r["left_out"])
    assert not any(r["no_ratio"].values())
    assert list(r["rules"])[-1] == "x" and r["rules"]["x"].equals(r["rules"]["every"])


@pytest.fixture
def no_reads(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("data read before the claim")
    for f in ("svi", "market", "lake_ohlc", "lake_days"):
        monkeypatch.setattr(data, f, boom)
    monkeypatch.setattr(history, "history", boom)


def _pins():
    return {k: check.sha(Path(k)) for k in reports.CHECK_PINS}


def test_check_refuses_missing_rule(tmp_path, no_reads):
    with pytest.raises(FileNotFoundError):
        reports.report_check(tmp_path, rule_path=tmp_path / "check.json")


@pytest.mark.parametrize("status", ["running", "done"])
def test_check_refuses_unless_pending(tmp_path, no_reads, status):
    p = tmp_path / "check.json"
    p.write_text(json.dumps({"status": status, "pins": _pins()}))
    with pytest.raises(RuntimeError, match="runs once only"):
        reports.report_check(tmp_path, rule_path=p)
    assert json.loads(p.read_text())["status"] == status


def test_check_refuses_pin_mismatch(tmp_path, no_reads):
    p = tmp_path / "check.json"
    pins = _pins()
    pins["src/lv/pipeline.py"] = "0" * 64
    p.write_text(json.dumps({"status": "pending", "pins": pins}))
    with pytest.raises(RuntimeError, match="pinned"):
        reports.report_check(tmp_path, rule_path=p)
    assert json.loads(p.read_text())["status"] == "pending"


def test_muhurat_check_stays_walled(monkeypatch):
    asked = []

    def value(days):
        asked.extend(days)
        return pd.Series(1.0, index=days)
    monkeypatch.setattr(history, "bhav_value", value)
    out = history.muhurat_check()
    assert out.index.max() < data.CHECK_START and max(asked) < data.CHECK_START
    assert history.MUHURAT.is_monotonic_increasing and history.MUHURAT.year.is_unique
    assert history.MUHURAT[-1] == pd.Timestamp("2026-11-08")


def test_check_real_mode_end_to_end(tmp_path, monkeypatch):
    """The once-only path on synthetic data (2016 to mid-2022, made up here; no loader is
    called): claim, new-year LSTM call, run_book, strict JSON written atomically, status done."""
    from lv import book, lstm, rivals

    days = pd.bdate_range("2016-01-01", "2022-06-30")
    rng = np.random.default_rng(1)
    r = pd.Series(0.01 * rng.standard_normal(len(days)), days)
    h = pd.DataFrame({"r": r, "gap": 0.0, "close": 10000 * np.exp(r.cumsum())})
    mkt = pd.DataFrame({"nifty": h["close"], "vix": 15.0})
    iv = pd.Series(0.16 + 0.02 * rng.random(len(days)), days)
    last_jun21 = days[(days.year == 2021) & (days.month == 6)][-1]
    iv[(iv.index > last_jun21 - pd.Timedelta(days=12)) & (iv.index <= last_jun21)] = np.nan
    seen, calls = [], []

    def loader(value):
        def f(guard=None):
            seen.append(guard["status"])
            return value
        return f

    def walk_forward(x, y, years):
        calls.append(list(years))
        idx = x.index[x.index.year.isin(list(years))]
        s = pd.Series(0.15 + 0.01 * rng.random(len(idx)), idx)
        run = {"epochs": [10, 12], "best_epoch": [5, 6]}
        s.attrs["fits"] = {y: {"config": (8, 20), **run, "all_runs": {"(8, 20)": run}}
                           for y in years}
        return s

    def fake_rivals(years, hist, vix, iv):
        idx = hist.index[hist.index.year.isin(list(years))]
        return pd.DataFrame({"rv20": 0.15 + 0.01 * rng.random(len(idx)),
                             "gjr": 0.15 + 0.01 * rng.random(len(idx)), "iv30": iv.reindex(idx)},
                            index=idx)

    def month_cases(svi, close, start, end, guard=None):
        seen.append(guard["status"])
        d = close.index[(close.index >= pd.Timestamp(start)) & (close.index <= pd.Timestamp(end))]
        out = []
        for d0 in pd.Series(d, index=d).groupby([d.year, d.month]).max():
            exp = d0 + pd.Timedelta(days=30)
            path = close[(close.index >= d0) & (close.index <= exp)]
            T = (exp - d0).days / 365
            t = ((path.index - d0).days / 365).to_numpy()
            for kind, m in (("call", 1.0), ("put", 0.95)):
                out.append({"date": d0, "expiry": exp, "kind": kind, "F": path.to_numpy(),
                            "t": np.r_[t[:-1], T], "T": T, "K": path.iloc[0] * m, "vol": 0.15,
                            "settle": path.iloc[-1]})
        return out

    monkeypatch.setattr(history, "history", loader(h))
    monkeypatch.setattr(data, "svi", loader(pd.DataFrame({"date": days})))
    monkeypatch.setattr(data, "market", loader(mkt))
    monkeypatch.setattr(rivals, "iv30", lambda svi: iv)
    monkeypatch.setattr(rivals, "rivals", fake_rivals)
    monkeypatch.setattr(lstm, "walk_forward", walk_forward)
    monkeypatch.setattr(book, "month_cases", month_cases)
    docs = tmp_path / "docs"
    docs.mkdir()
    cm = [f"{d:%Y-%m-%d}" for d in days[days.year < 2021].to_series().groupby(
        [days[days.year < 2021].year, days[days.year < 2021].month]).max()][12:59]
    zero = {f: [0.0] * 47 for f in ("lstm_a", "rv20")}
    (docs / "trade.json").write_text(json.dumps({"chosen": "lstm_a", "series": {
        "months": cm, "ratio": zero, "median": zero}}))
    monkeypatch.setattr(reports, "DOCS", docs)
    p = tmp_path / "check.json"
    p.write_text(json.dumps({"status": "pending", "chosen": "lstm_a", "pins": _pins()}))

    printed = reports.report_check(tmp_path, rule_path=p)

    assert set(seen) == {"running"}
    assert calls == [list(range(2016, 2021)), [2021, 2022]]
    rule = json.loads(p.read_text())
    assert rule["status"] == "done" and set(rule["results"]["verdict"]) >= {"p", "t", "reopens"}

    def strict(c):
        raise ValueError(c)
    out = json.loads((docs / "check.json").read_text(), parse_constant=strict)
    assert not list(docs.glob("*.tmp"))
    assert out["months"][0] == "2021-01-29" and out["n_months"] == rule["results"]["n_months"]
    assert f"{last_jun21:%Y-%m-%d}" in out["no_ratio"]["lstm_a"]
    k = out["months"].index(f"{last_jun21:%Y-%m-%d}")
    assert out["series"]["ratio"]["lstm_a"][k] is None and out["series"]["signal"]["lstm_a"][k] == 0
    assert list(out["rules"]) == ["every", "med_lstm_a", "med_rv20", "med_gjr", "simple_lstm_a"]
    assert printed["pins (sha256 of the bytes this run used)"] == _pins()
    assert out["coverage"] == {"history_last": "2022-06-30", "close_last": "2022-06-30",
                               "svi_last": "2022-06-30", "vix_last": "2022-06-30",
                               "forecast_years": list(range(2016, 2023))}
    assert out["pool_2016_20_equals_topic5"] is False  # synthetic data, not topic 5's
    assert set(out["lstm_cache_hits"]) == {str(y) for y in range(2016, 2023)}
    assert {"python", "torch", "numpy", "pandas"} <= set(out["versions"])
    assert "iv30_raw_longest_gap" in out and "iv30_raw_longest_fill" not in out
    with pytest.raises(RuntimeError, match="runs once only"):
        reports.report_check(tmp_path, rule_path=p)
