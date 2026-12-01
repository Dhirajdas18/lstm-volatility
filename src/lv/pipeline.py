"""One filtered-book pipeline for both periods: the 2017-2020 choosing period (`lv report trade`)
and the once-only 2021-2026 check (`lv report check`). No data loading and no dates here: the
callers load their period's data and pass it in, so both run exactly this code."""

import numpy as np
import pandas as pd

from lv import trade
from lv.reportkit import r4

FILL_LIMIT = 5  # C4: iv30_raw carried forward at most this many trading days
KEEP = ("n", "traded", "worst_date", "t_note")


def _round(d: dict) -> dict:
    return {k: (v if k in KEEP else r4(v)) for k, v in d.items()}


def run_book(bk_sell: pd.DataFrame, bk_buy: pd.DataFrame, fc: pd.DataFrame, months, pool0,
             chosen: str, base: str = "rv20", extra: dict | None = None) -> dict:
    """The filtered books on `months`. fc: iv30_raw plus one column per forecast (column order is
    the rule order); bk_sell/bk_buy: book.book() at side -1/+1. Each forecast's median rule sells
    in months whose iv30_raw / forecast is above the median of that ratio on [pool0, d0); LSTM
    forecasts also get the ratio > 1 rule and side (b), the bought book in below-median months.
    `extra`: more sell signals (0/1 by month), added last. iv30_raw is carried forward at most
    FILL_LIMIT days; a day still missing is out of the pool and a month-end with no ratio is out
    (0) for every rule that needs it. `tests` are the three once-only tests of `chosen` against
    the median rule of `base`. Returns raw series ("rules", "ratio", "signal", "median"), the
    summaries and "json", the rounded sections written to docs/data."""
    months = pd.DatetimeIndex(months)
    pool0, last = pd.Timestamp(pool0), months[-1]
    fs = [c for c in fc.columns if c != "iv30_raw"]
    lstms = [f for f in fs if f.startswith("lstm")]
    raw = fc["iv30_raw"]
    gap = raw[(raw.index >= pool0) & (raw.index <= last)].isna()
    longest = int(gap.groupby((~gap).cumsum()).sum().max()) if len(gap) else 0
    fc = fc.assign(iv30_raw=raw.ffill(limit=FILL_LIMIT))
    after = fc["iv30_raw"].reindex(gap.index).isna()
    filled, left = gap.index[gap & ~after], gap.index[after]

    ratio = {f: fc["iv30_raw"] / fc[f] for f in fs}
    sm = {f: trade.median_signal(ratio[f], months, pool0, with_median=True) for f in fs}
    sig = {f: v[0] for f, v in sm.items()}
    med = {f: v[1] for f, v in sm.items()}
    r1 = {f: (ratio[f].reindex(months) > 1).astype(int) for f in lstms}  # NaN ratio: 0
    no_ratio = {f: [f"{d:%Y-%m-%d}" for d in months if np.isnan(ratio[f].get(d, np.nan))]
                for f in fs}

    def rules_for(col):
        net = bk_sell[col]
        out = {"every": net}
        for f in fs:
            out[f"med_{f}"] = trade.apply(net, sig[f], 1)
        for f in r1:
            out[f"simple_{f}"] = trade.apply(net, r1[f], 1)
        for k, s in (extra or {}).items():
            out[k] = trade.apply(net, s, 1)
        return out

    rules, rules_d = rules_for("net"), rules_for("net_dated")
    assert all(x.index.equals(months) for x in (*rules.values(), *rules_d.values()))
    assert bk_buy.index.equals(months)
    side_b = {f"buy_{f}": trade.summary(trade.apply(bk_buy["net"], sig[f], -1)) for f in lstms}
    summ = {k: {**trade.summary(v), "mean_dated": float(rules_d[k].mean())}
            for k, v in rules.items()}

    ch, bs = rules[f"med_{chosen}"], rules[f"med_{base}"]
    paired = {**({"a_minus_b": trade.paired(rules["med_lstm_a"], rules["med_lstm_b"])}
                 if {"lstm_a", "lstm_b"} <= set(fs) else {}),
              f"chosen_minus_med_{base}": trade.paired(ch, bs),
              "chosen_minus_every": trade.paired(ch, rules["every"])}
    tests = trade.rehearsal(ch, bs)
    tests_dated = trade.rehearsal(rules_d[f"med_{chosen}"], rules_d[f"med_{base}"])  # beside

    series = {"months": [f"{x:%Y-%m-%d}" for x in months],
              "ratio": {f: [round(float(v), 4) for v in ratio[f].reindex(months)] for f in fs},
              "signal": {f: [int(v) for v in sig[f]] for f in fs},
              "median": {f: [round(float(v), 4) for v in med[f]] for f in fs},
              "net": {k: [round(float(v), 4) for v in x] for k, x in rules.items()}}
    return {
        "months": months, "rules": rules, "ratio": ratio, "signal": sig, "median": med,
        "summ": summ, "side_b": side_b, "paired": paired, "tests": tests,
        "tests_dated": tests_dated,
        "filled": filled, "left_out": left, "longest": longest, "no_ratio": no_ratio,
        "json": {
            "n_months": len(months), "months": series["months"],
            "iv30_raw_filled": [f"{x:%Y-%m-%d}" for x in filled],
            "iv30_raw_longest_fill": longest,
            "rules": {k: _round(v) for k, v in summ.items()},
            "paired": {k: {kk: (vv if kk in ("better", "worse", "same", "n") else r4(vv))
                           for kk, vv in v.items()} for k, v in paired.items()},
            "rehearsal": {k: (v if isinstance(v, bool) else r4(v)) for k, v in tests.items()},
            "side_b": {k: _round(v) for k, v in side_b.items()},
            "series": series}}
