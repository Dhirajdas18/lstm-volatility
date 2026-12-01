"""The final verdict numbers, read from the committed results only (no market data)."""

import json
from pathlib import Path

import numpy as np

RULES = ("every", "med_lstm_a", "med_rv20")
STRETCHES = (("2017-01 to 2020-01", "2017-01", "2020-01"),
             ("2020-02 to 2020-11", "2020-02", "2020-11"),
             ("2021-01 to 2026-10", "2021-01", "2026-10"))


def _load(docs: Path, name: str) -> dict:
    return json.loads((docs / f"{name}.json").read_text(encoding="utf-8"))


def _table(score: dict, keep=None) -> dict:
    rows = {k: v for k, v in score.items() if keep is None or k in keep}
    order = sorted(rows, key=lambda k: rows[k]["qlike"])
    return {k: {"qlike": rows[k]["qlike"], "dm_t_vs_iv30": rows[k]["dm_t_vs_iv30"],
                "rank": order.index(k) + 1} for k in rows}


def verdict(docs: Path) -> dict:
    trade, check = _load(docs, "trade"), _load(docs, "check")
    months, net = [], {r: [] for r in RULES}
    for d in (trade, check):
        months += [m[:7] for m in d["series"]["months"]]
        for r in RULES:
            net[r] += d["series"]["net"][r]
            mean = float(np.mean(d["series"]["net"][r]))
            # committed means are rounded to 4 places
            assert abs(round(mean, 4) - d["rules"][r]["mean"]) < 1e-9
    # 2020-12 is absent by design: it settles in 2021, after the trade period
    assert len(months) == 117 and months == sorted(set(months)), "months not 117 unique sorted"
    a = np.array(net["med_lstm_a"])
    gaps = {"vs_every": a - np.array(net["every"]), "vs_rv20": a - np.array(net["med_rv20"])}
    out = {"months": months, "books": {}, "gaps": {}, "forecast": {}}
    for name, d in (("2017-2020", trade), ("2021-2026", check)):
        out["books"][name] = {r: d["rules"][r]["mean"] for r in RULES}
    for key, g in gaps.items():
        lo, hi = int(g.argmin()), int(g.argmax())
        out["gaps"][key] = {
            "running": np.round(np.cumsum(g), 5).tolist(), "total": float(g.sum()),
            "mean": float(g.mean()), "ahead": int((g > 0).sum()), "behind": int((g < 0).sum()),
            "level": int((g == 0).sum()),
            "worst": {"month": months[lo], "value": float(g[lo])},
            "best": {"month": months[hi], "value": float(g[hi])},
            "stretches": {}}
        for lab, s, e in STRETCHES:
            x = g[months.index(s): months.index(e) + 1]
            out["gaps"][key]["stretches"][lab] = {"n": len(x), "sum": float(x.sum()),
                                                  "mean": float(x.mean())}
    out["forecast"]["2017-2020"] = _table(_load(docs, "lstm_b")["score"],
                                          ("rv20", "gjr", "iv30", "lstm_a", "lstm_b"))
    out["forecast"]["2021-2026"] = _table(check["score"])
    return out
