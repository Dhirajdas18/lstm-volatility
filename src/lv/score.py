"""Scoring: QLIKE on variance and a Diebold-Mariano test on a common sample."""

import numpy as np
import pandas as pd

from lv.targets import target_end


def qlike(y_var, f_var) -> np.ndarray:
    """QLIKE loss y/f - ln(y/f) - 1 on variances; zero when the forecast equals the truth."""
    q = np.asarray(y_var, float) / np.asarray(f_var, float)
    return q - np.log(q) - 1


def nw_t(x, lags: int = 21) -> float:
    """Newey-West t-statistic of the mean of x."""
    # Copied from implied-vol-surface iv/forecast.py nw_t
    x = np.asarray(x, float)
    m = float(np.mean(x))
    e = x - m
    n = len(e)
    v = e @ e / n
    for lag in range(1, lags + 1):
        v += 2 * (1 - lag / (lags + 1)) * (e[lag:] @ e[:-lag]) / n
    return m / np.sqrt(v / n) if v > 0 else float("nan")


def scoreboard(fc: pd.DataFrame, target: pd.Series, start, end, vs: str = "iv30") -> pd.DataFrame:
    """Per rival on the days in [start, end] where the target and every rival are present:
    n, mean QLIKE, QLIKE relative to rv20, and the Newey-West t (21 lags) of the daily loss minus
    the `vs` column's (positive: the rival loses more than `vs`)."""
    df = fc.loc[pd.Timestamp(start) : pd.Timestamp(end)].assign(y=target).dropna()
    df = df[target_end(target.index).reindex(df.index) <= pd.Timestamp(end)]  # window inside end
    loss = pd.DataFrame({c: qlike(df["y"] ** 2, df[c] ** 2) for c in fc.columns}, index=df.index)
    q = loss.mean()
    return pd.DataFrame({
        "n": len(df),
        "qlike": q,
        "rel_to_rv20": q / q["rv20"],
        f"dm_t_vs_{vs}": [nw_t(loss[c] - loss[vs]) for c in fc.columns],
    })
