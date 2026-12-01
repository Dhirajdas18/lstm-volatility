import json
from pathlib import Path

import pytest

from lv.verdict import verdict

DOCS = Path(__file__).parent.parent / "docs" / "data"


@pytest.fixture(scope="module")
def v():
    return verdict(DOCS)


def test_months(v):
    assert len(v["months"]) == 117
    assert v["months"] == sorted(set(v["months"]))
    assert "2020-12" not in v["months"]


def test_book_means_match_committed(v):
    for p, f in (("2017-2020", "trade"), ("2021-2026", "check")):
        rules = json.loads((DOCS / f"{f}.json").read_text())["rules"]
        for r, m in v["books"][p].items():
            assert m == rules[r]["mean"]


def test_stretches_add_up(v):
    for g in v["gaps"].values():
        assert sum(s["n"] for s in g["stretches"].values()) == 117
        assert sum(s["sum"] for s in g["stretches"].values()) == pytest.approx(g["total"])
        assert g["running"][-1] == pytest.approx(g["total"], abs=1e-4)


def test_round_trip(v):
    assert json.loads(json.dumps(v)) == v


def test_ahead_behind_level_add_up(v):
    for g in v["gaps"].values():
        assert g["ahead"] + g["behind"] + g["level"] == 117
