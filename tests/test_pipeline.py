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
