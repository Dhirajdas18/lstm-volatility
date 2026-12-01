"""The forecast target: NIFTY's realised volatility over the next 21 trading days."""

import numpy as np
import pandas as pd

H = 21


def rv21(r: pd.Series) -> pd.Series:
    """sqrt(252 * mean(r[t+1..t+21]^2)), dated t; NaN when fewer than 21 later returns exist."""
    return np.sqrt(252 * (r**2).rolling(H).mean().shift(-H))


def target_end(index: pd.DatetimeIndex) -> pd.Series:
    """For each day t, the date its target window ends (the 21st next trading day); NaT if none."""
    return pd.Series(index, index=index).shift(-H)
