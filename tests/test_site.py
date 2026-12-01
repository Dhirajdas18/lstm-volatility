import copy
import json

import numpy as np
import pandas as pd

from lv import site, trade
from lv.reportkit import r4


def test_trade_section_blank_for_null_t(monkeypatch):
    d = json.loads((site.DATA / "trade.json").read_text(encoding="utf-8"))
    d = copy.deepcopy(d)
    d["rules"]["every"]["t"] = None
    d["rehearsal"]["t"] = None
    d["paired"]["a_minus_b"]["t"] = None
    monkeypatch.setattr(site, "_load", lambda name: d if name == "trade" else None)
    html = site.trade_section()
    assert "own t of 2 or more (—)" in html and "<td>—</td>" in html


def test_all_zero_rule_rehearsal_prints():
    z = pd.Series(np.zeros(6))
    r = trade.rehearsal(z, z)
    assert r["t"] is None and r["t_pass"] is False
    # the report's print path
    assert {k: (v if isinstance(v, bool) else r4(v)) for k, v in r.items()}["t"] is None


def test_check_section_shows_verdict_from_check_json():
    d = json.loads((site.DATA / "check.json").read_text(encoding="utf-8"))
    html = site.check_section()
    assert d["verdict"]["reopens"] is False and "is not adopted" in html
    assert "Own t</span></th><td><strong>fail</strong></td><td>1.90</td>" in html  # test 2
    assert html.count("<strong>pass</strong>") == 2
