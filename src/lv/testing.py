"""Check shared by every forecaster's tests: no forecast may change when later inputs change."""

import pandas as pd


def assert_causal(forecast, inputs: dict, t, scale: float = 3.0) -> None:
    """Call `forecast(**inputs)`, then again with every input row dated after `t` multiplied by
    `scale`. Every forecast dated on or before t must be identical, and every forecast column must
    change somewhere after t (so the perturbation really reached the forecast)."""
    t = pd.Timestamp(t)
    base = forecast(**inputs)
    later = {}
    for k, v in inputs.items():
        v = v.copy()
        v.loc[v.index > t] *= scale
        later[k] = v
    alt = forecast(**later)
    pd.testing.assert_frame_equal(base.loc[:t], alt.loc[:t], check_exact=True)
    after = base.index > t
    for c in base.columns:
        assert not base.loc[after, c].equals(alt.loc[after, c]), f"{c} ignores inputs after {t}"
