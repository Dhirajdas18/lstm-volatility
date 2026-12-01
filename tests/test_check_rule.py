import inspect
import json
import shutil
from pathlib import Path

import pytest

from lv import check, lstm, pipeline, score, trade
from lv.reports import CHECK_PINS, POOL0

RULE = Path("runs/check.json")


def _rule():
    return json.loads(RULE.read_text(encoding="utf-8"))


def test_rule_done_and_pins_match_tree():
    r = _rule()
    assert r["status"] == "done"  # the check has run once
    assert r["results"]["verdict"]["reopens"] is False
    assert r["fixed"].startswith("2026-12-02")
    assert set(r["pins"]) == set(CHECK_PINS)
    assert all(r["pins"][k] == check.sha(Path(k)) for k in CHECK_PINS)


def test_rule_numbers_equal_code_constants():
    r = _rule()
    bp = inspect.signature(trade.block_boot_p).parameters
    assert (bp["block"].default, bp["draws"].default, bp["seed"].default) == (3, 10_000, 20261201)
    assert "3-month blocks, 10,000 draws, seed 20261201" in r["rule"][0]
    assert f"at most {pipeline.FILL_LIMIT} trading days" in r["gaps"] and pipeline.FILL_LIMIT == 5
    assert POOL0 == "2016-01-04" and POOL0 in r["pool"]
    assert (lstm.PATIENCE, lstm.MAX_EPOCHS) == (50, 200)
    assert (len(lstm.SEEDS), lstm.SEEDS[0]) == (20, 20261201)
    assert f"patience {lstm.PATIENCE}; {lstm.MAX_EPOCHS}-epoch cap" in r["forecasts"]["lstm_a"]
    assert str(lstm.GRID) in r["forecasts"]["lstm_a"]
    reh = inspect.getsource(trade.rehearsal)
    assert "p < 0.05" in reh and '>= 2' in reh and '24 * s["mean"]' in reh
    assert "t >= 2" in r["rule"][1] and "24 x" in r["rule"][2]
    assert inspect.signature(score.nw_t).parameters["lags"].default == 21
    assert "21 Newey-West lags" in " ".join(r["beside"])
    assert "lags=1" in inspect.getsource(trade.summary)
    assert "0, 5, 15, 60, 180" in r["history"]


def test_claim_dry_run_on_copy(tmp_path):
    p = tmp_path / "check.json"
    shutil.copy(RULE, p)
    with pytest.raises(RuntimeError, match="runs once only"):  # a second run refuses
        check.claim(p, {k: Path(k) for k in CHECK_PINS})
    r = _rule()
    p.write_text(json.dumps({**r, "status": "pending"}), encoding="utf-8")
    check.claim(p, {k: Path(k) for k in CHECK_PINS})  # pins still match the tree
    assert json.loads(p.read_text())["status"] == "running"
    assert _rule()["status"] == "done"


def test_md_names_every_pin():
    md = Path("runs/check-rule.md").read_text(encoding="utf-8")
    assert all(f"`{k}`" in md for k in CHECK_PINS)
