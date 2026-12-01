"""Check shared by every forecaster's tests: no forecast may change when later inputs change."""

import numpy as np
import pandas as pd


def assert_causal(forecast, inputs: dict, t, scale: float = 3.0, mode: str = "mul") -> None:
    """Call `forecast(**inputs)`, then again with every input row dated after `t` multiplied by
    `scale`. Every forecast dated on or before t must be identical, and every forecast column must
    change somewhere after t (so the perturbation really reached the forecast). `mode` "add" adds
    `scale` x the column's sd to later rows instead; "nan" sets later rows to NaN."""
    assert mode in ("mul", "add", "nan"), mode
    t = pd.Timestamp(t)
    base = forecast(**inputs)
    later = {}
    for k, v in inputs.items():
        v = v.copy()
        late = v.index > t
        if mode == "mul":
            v.loc[late] *= scale
        elif mode == "add":
            v.loc[late] += scale * v.std()
        else:
            v.loc[late] = np.nan
        later[k] = v
    alt = forecast(**later)
    pd.testing.assert_frame_equal(base.loc[:t], alt.loc[:t], check_exact=True)
    after = base.index > t
    for c in base.columns:
        assert not base.loc[after, c].equals(alt.loc[after, c]), f"{c} ignores inputs after {t}"
