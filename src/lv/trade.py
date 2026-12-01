"""Trade filters and statistics for the filtered books."""

import numpy as np
import pandas as pd

from lv.score import nw_t


def median_signal(ratio: pd.Series, d0s, pool_start, with_median: bool = False):
    """+1 sell, -1 buy, 0 out: ratio at d0 vs the median of ratios in [pool_start, d0). With
    `with_median`, returns (signal, pool median per d0; NaN when the pool is empty)."""
    out, med = {}, {}
    for d0 in d0s:
        pool = ratio[(ratio.index >= pool_start) & (ratio.index < d0)].dropna()
        r = ratio.get(d0, np.nan)
        med[d0] = pool.median() if not pool.empty else np.nan
        out[d0] = 0 if pool.empty or np.isnan(r) else int(np.sign(r - med[d0]))
    sig = pd.Series(out, dtype=int)
    return (sig, pd.Series(med, dtype=float)) if with_median else sig


def apply(book_net: pd.Series, signal: pd.Series, side: int) -> pd.Series:
    """Net P&L where the signal equals side, else 0, on the book's full index."""
    return book_net.where(signal.reindex(book_net.index).fillna(0) == side, 0.0)


def summary(x: pd.Series) -> dict:
    x = pd.Series(x, dtype=float)
    run = x.cumsum()
    t = nw_t(x, lags=1)
    return {
        "n": len(x),
        "traded": int((x != 0).sum()),
        "mean": float(x.mean()),
        "sd": float(x.std()),
        "t": None if t != t else t,
        **({"t_note": "all zero: no variance, t undefined"} if t != t else {}),
        "pos": float((x > 0).mean()),
        "worst": float(x.min()),
        "worst_date": f"{x.idxmin():%Y-%m-%d}" if isinstance(x.index, pd.DatetimeIndex)
        else str(x.idxmin()),
        "fall": float((run - run.cummax()).min()),
    }


def paired(x: pd.Series, y: pd.Series) -> dict:
    d = pd.Series(x, dtype=float) - pd.Series(y, dtype=float)
    return {"mean": float(d.mean()), "t": nw_t(d, lags=1), "better": int((d > 0).sum()),
            "worse": int((d < 0).sum()), "same": int((d == 0).sum()), "n": len(d)}


def block_boot_p(d, block: int = 3, draws: int = 10_000, seed: int = 20261201) -> float:
    """One-sided moving-block bootstrap p: share of centred resampled means >= observed."""
    d = np.asarray(d, float)
    n = len(d)
    if n < block:
        raise ValueError(f"need at least {block} months for block {block}, got {n}")
    c = d - d.mean()
    k = -(-n // block)
    starts = np.random.default_rng(seed).integers(0, n - block + 1, size=(draws, k))
    idx = (starts[:, :, None] + np.arange(block)).reshape(draws, -1)[:, :n]
    return float((c[idx].mean(axis=1) >= d.mean()).mean())


def rehearsal(chosen: pd.Series, base: pd.Series) -> dict:
    """The three topic-6 tests on the choosing period (a rehearsal, not a verdict)."""
    assert chosen.index.equals(base.index), "rehearsal: series must share one index"
    d = chosen - base
    s = summary(chosen)
    p = block_boot_p(d)
    return {
        "diff_mean": float(d.mean()),
        "p": p,
        "p_pass": bool(d.mean() > 0 and p < 0.05),
        "t": s["t"],
        "t_pass": bool(s["t"] is not None and s["t"] >= 2),
        "fall": s["fall"],
        "fall_pass": bool(s["mean"] > 0 and abs(s["fall"]) <= 24 * s["mean"]),
    }
