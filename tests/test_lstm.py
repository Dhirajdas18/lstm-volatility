import numpy as np
import pandas as pd
import pytest
import torch

from lv import lstm
from lv.targets import target_end
from lv.testing import assert_causal


def frame(n, k=1, seed=0):
    idx = pd.bdate_range("2010-01-01", periods=n)
    return pd.DataFrame(np.random.default_rng(seed).normal(size=(n, k)), index=idx)


def test_windows_shape():
    x = frame(10)
    X, y, d = lstm.windows(x, pd.Series(np.arange(10.0), x.index), 3)
    assert X.shape == (8, 3, 1) and X.dtype == np.float32
    assert np.array_equal(X[-1, :, 0], x[0].to_numpy(np.float32)[7:10])
    assert d[-1] == x.index[9] and np.array_equal(y, np.arange(2.0, 10) ** 2)


def test_windows_drop_nan():
    x = frame(10)
    x.iloc[4] = np.nan
    X, _, d = lstm.windows(x, pd.Series(1.0, x.index), 3)
    assert list(d) == [x.index[i] for i in (2, 3, 7, 8, 9)]
    assert not np.isnan(X).any() and (X != 0).all()


def test_scaler_train_only():
    x = frame(50, 2)
    cut = x.index[30]
    m, s = lstm.fit_scaler(x, cut)
    x.loc[x.index >= cut] = 1e6
    assert all(np.array_equal(a, b) for a, b in zip((m, s), lstm.fit_scaler(x, cut), strict=True))


def test_split_purge():
    x = frame(400)
    y = pd.Series(1.0, x.index)
    cut = pd.Timestamp(x.index[350])
    tr, es = lstm.split(y, x, cut)
    es_start = es[0]
    assert (target_end(x.index).reindex(tr) < es_start).all()
    assert (es >= es_start).all() and tr.max() < es_start
    n_fit = (target_end(x.index) < cut).sum()
    assert abs(len(es) - 0.2 * n_fit) <= 1


def test_qlike_loss_minimum():
    x = frame(320, 2)
    X, y, _ = lstm.windows(x, pd.Series(0.2, x.index), 5)
    y = y[:300]
    net, info = lstm.train_one(X[:240], y[:240], X[240:300], y[240:], 4, 1)
    f = np.exp(net(torch.as_tensor(X[:300])).detach().numpy())
    assert np.abs(f / 0.04 - 1).max() < 0.1 and info["epochs"] >= 1


def test_deterministic():
    x = frame(120, 2)
    X, y, _ = lstm.windows(x, pd.Series(np.abs(x[0]) + 0.1, x.index), 5)
    runs = [lstm.train_one(X[:80], y[:80], X[80:], y[80:], 4, 7)[0].state_dict() for _ in range(2)]
    assert all(torch.equal(runs[0][k], runs[1][k]) for k in runs[0])


@pytest.mark.parametrize("mode", ["mul", "add", "nan"])
def test_causal_modes(mode):
    x = frame(60).squeeze()
    t = x.index[30]

    def good(r):
        return pd.DataFrame({"f": r.rolling(5, min_periods=1).mean()})

    def bad(r):
        return pd.DataFrame({"f": r.shift(-1).fillna(0.0)})

    assert_causal(good, {"r": x}, t, mode=mode)
    with pytest.raises(AssertionError):
        assert_causal(bad, {"r": x}, t, mode=mode)
