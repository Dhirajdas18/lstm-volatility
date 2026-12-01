"""Helpers the topic reports share: number formatting, forecast labels, the daily forecast table."""

import numpy as np
import pandas as pd

START, END = "2017-01-01", "2020-12-31"
A_YEARS = range(2016, 2021)  # 2016 is burn-in, never scored
LABELS = {"rv20": "20-day", "har": "HAR", "gjr": "GJR-GARCH", "vix": "India VIX",
          "iv30": "30-day implied", "iv30_raw": "Implied, unscaled", "lstm_a": "LSTM A",
          "lstm_b": "LSTM B", "b_hist": "B, history only", "b_no_vix": "B without VIX",
          "b_no_iv30": "B without implied", "b_no_skew30": "B without skew"}


def pct(s) -> list[float]:
    return [round(100 * float(v), 2) for v in s]


def r4(v) -> float | None:
    return None if v is None or np.isnan(v) else round(float(v), 4)


def daily_forecasts(h, svi) -> pd.DataFrame:
    """Rivals, unscaled implied vol and the LSTM A and B forecasts on the rivals' index. The LSTM
    fits come from lstm.walk_forward (disk-cached); fc.attrs["wf"] keeps both for fit stats."""
    from lv import data, lstm, rivals
    from lv.targets import rv21

    y = rv21(h["r"])
    x = lstm.option_inputs(h, data.market()["vix"], rivals.iv30(svi), rivals.skew30(svi))
    wf = {"lstm_a": lstm.walk_forward(lstm.with_lr2(h[["r", "gap"]]), y, A_YEARS),
          "lstm_b": lstm.walk_forward(x, y, A_YEARS)}
    fc = rivals.rivals()
    fc["iv30_raw"] = rivals.iv30(svi).reindex(fc.index)
    for k, w in wf.items():
        fc[k] = w.reindex(fc.index)
    fc.attrs["wf"] = wf
    return fc


def scored_sample(fc, y, start: str = START, end: str = END) -> pd.DataFrame:
    """The days the scoreboard scores: every forecast and the target there, target window over."""
    from lv.targets import target_end

    d = fc.loc[start:end].assign(y=y).dropna()
    return d[target_end(y.index).reindex(d.index) <= pd.Timestamp(end)]
