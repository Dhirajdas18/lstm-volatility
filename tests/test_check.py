import json
import os

import pandas as pd
import pytest

from lv import book, check, data, history

BAD = [{"status": "pending"}, {"status": "done"}, {}]


@pytest.mark.parametrize("g", BAD)
def test_loaders_refuse_unless_running(g):
    for f in (data.svi, data.market, data.lake_ohlc, data.lake_days, history.history):
        with pytest.raises(ValueError):
            f(guard=g)
    with pytest.raises(ValueError):
        book.month_cases(pd.DataFrame(), pd.Series(dtype=float), "2020-01-01", "2020-02-01",
                         guard=g)


def test_default_stays_walled():
    assert data.wall(None) == data.CHECK_START
    assert data.wall({"status": "running"}) is None
    if not os.environ.get("LV_LAKE_DIR"):
        pytest.skip("needs the local lake (LV_LAKE_DIR)")
    assert data.market()["nifty"].index.max() < data.CHECK_START


def test_claim(tmp_path):
    p = tmp_path / "check.json"
    f = tmp_path / "w.bin"
    f.write_bytes(b"abc")
    pins = {"f": f, "d": {"a": 1}}
    want = {"f": check.sha(f), "d": check.sha({"a": 1})}
    p.write_text(json.dumps({"status": "pending", "pins": want}))
    with pytest.raises(RuntimeError):
        check.claim(p, {"f": f, "d": {"a": 2}})
    assert json.loads(p.read_text())["status"] == "pending"
    check.claim(p, pins)
    assert json.loads(p.read_text())["status"] == "running"
    with pytest.raises(RuntimeError):
        check.claim(p, pins)
