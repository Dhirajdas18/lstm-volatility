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


TINY = {"grid": [(2, 5)], "seeds": [1, 2], "max_epochs": 3}


def data3(seed=0):
    idx = pd.bdate_range("2010-01-01", "2012-12-31")
    g = np.random.default_rng(seed)
    x = pd.DataFrame({"r": g.normal(0, 0.01, len(idx)), "gap": g.normal(0, 0.005, len(idx))}, idx)
    y = pd.Series(0.15 + 0.1 * np.abs(g.normal(size=len(idx))), idx)
    return x, y


def test_lstm_train_never_finite():
    X = np.zeros((20, 3, 1), np.float32)
    with np.errstate(invalid="ignore"), pytest.raises(RuntimeError, match="early-stopping QLIKE"):
        lstm.train_one(X, np.ones(20), X, np.full(20, np.inf), 2, 1, max_epochs=2)


@pytest.mark.parametrize("mode", ["mul", "add", "nan"])
def test_lstm_causal(mode):
    x, y = data3()

    def f(x, y):
        return lstm.walk_forward(x, y, [2011, 2012], workers=1, cache=None, **TINY).to_frame()

    assert_causal(f, {"x": x, "y": y}, "2011-07-01", mode=mode)


def test_pool_equals_serial():
    x, y = data3()
    a = lstm.walk_forward(x, y, [2011, 2012], workers=1, cache=None, **TINY)
    b = lstm.walk_forward(x, y, [2011, 2012], workers=2, cache=None, **TINY)
    assert a.notna().sum() > 400 and a.name == "lstm"
    pd.testing.assert_series_equal(a, b, check_exact=True)
    assert a.attrs["fits"] == b.attrs["fits"]


def test_pool_forwards_lr():
    x, y = data3()
    a, b, c = (lstm.walk_forward(x, y, [2011], workers=w, cache=None, lr=lr, **TINY)
               for w, lr in ((1, 3e-4), (2, 3e-4), (2, lstm.LR)))
    pd.testing.assert_series_equal(a, b, check_exact=True)
    assert not a.equals(c)


def test_cache_resume(tmp_path, monkeypatch):
    x, y = data3()
    a = lstm.walk_forward(x, y, [2011, 2012], workers=1, cache=tmp_path, **TINY)
    assert len(list(tmp_path.glob("*.npz"))) == 4  # 2 years x 1 config x 2 seeds

    def boom(*a, **k):
        raise AssertionError("trained on resume")

    monkeypatch.setattr(lstm, "train_one", boom)
    b = lstm.walk_forward(x, y, [2011, 2012], workers=1, cache=tmp_path, **TINY)
    pd.testing.assert_series_equal(a, b, check_exact=True)
    assert a.attrs["fits"] == b.attrs["fits"]


def test_cache_key_changes():
    x, y = data3()
    k = lstm._key(x, y, 2011, 2, 5, 1, 3, 20)
    assert k == lstm._key(x.copy(), y.copy(), 2011, 2, 5, 1, 3, 20)
    x2 = x.copy()
    x2.iloc[10, 1] += 1e-9
    y2 = y.copy()
    y2.iloc[-1] += 1e-9
    others = [lstm._key(x2, y, 2011, 2, 5, 1, 3, 20), lstm._key(x, y2, 2011, 2, 5, 1, 3, 20),
              lstm._key(x, y, 2012, 2, 5, 1, 3, 20), lstm._key(x, y, 2011, 4, 5, 1, 3, 20),
              lstm._key(x, y, 2011, 2, 6, 1, 3, 20), lstm._key(x, y, 2011, 2, 5, 2, 3, 20),
              lstm._key(x, y, 2011, 2, 5, 1, 4, 20), lstm._key(x, y, 2011, 2, 5, 1, 3, 50),
              lstm._key(x, y, 2011, 2, 5, 1, 3, 20, clip=None),
              lstm._key(x, y, 2011, 2, 5, 1, 3, 20, lr=3e-4)]
    assert len({k, *others}) == 11
    assert k == lstm._key(x, y, 2011, 2, 5, 1, 3, 20, clip=lstm.CLIP, lr=lstm.LR)


def test_lr_setting():
    g = np.random.default_rng(0)
    X, y = g.normal(size=(60, 5, 1)).astype(np.float32), g.exponential(size=60)
    a, b = (lstm.train_one(X[:40], y[:40], X[40:], y[40:], 4, 1, max_epochs=3, lr=v)[0]
            .state_dict() for v in (3e-4, 1e-3))
    assert not all(torch.equal(a[k], b[k]) for k in a)


def test_clip_none_runs():
    g = np.random.default_rng(0)
    X = (5 * g.normal(size=(60, 5, 8))).astype(np.float32)  # big inputs + net: grad norm > 1
    y = np.exp(3 * X[:, -1, 0] / 5) * g.exponential(size=60) ** 2
    nets = [lstm.train_one(X[:40], y[:40], X[40:], y[40:], 32, 1, max_epochs=5, clip=c)[0]
            for c in (None, 1.0)]
    a, b = (n.state_dict() for n in nets)
    assert all(torch.isfinite(v).all() for v in a.values())
    assert not all(torch.equal(a[k], b[k]) for k in a)


def test_choice_rule(monkeypatch):
    x, y = data3()
    loss = {(2, 5): 0.30, (4, 5): 0.20, (2, 6): 0.20, (4, 6): 0.10}
    real = lstm._es_qlike

    def fake(cfg, yes, f):
        real(cfg, yes, f)
        return loss[cfg]

    monkeypatch.setattr(lstm, "_es_qlike", fake)
    run = {"seeds": [1], "max_epochs": 1, "workers": 1, "cache": None}
    fit = lstm.walk_forward(x, y, [2011], grid=list(loss), **run).attrs["fits"][2011]
    assert fit["config"] == (4, 6) and fit["es_qlike"] == {str(c): q for c, q in loss.items()}
    loss[(4, 6)] = 0.20  # three-way tie -> smaller hidden, then shorter look-back
    fit = lstm.walk_forward(x, y, [2011], grid=list(loss), **run).attrs["fits"][2011]
    assert fit["config"] == (2, 6)


def test_workers(monkeypatch):
    out = "Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free: 262144.\n" \
          "Pages active: 5.\nPages inactive: 262144.\n"  # 4 GB + 4 GB
    monkeypatch.setattr(lstm.subprocess, "check_output", lambda *a, **k: out)
    assert lstm.workers(per_gb=0.5, keep_gb=6) == 4
    assert lstm.workers(per_gb=0.5, keep_gb=8) == 1
    assert lstm.workers(per_gb=0.001, keep_gb=0) == __import__("os").cpu_count()


@pytest.mark.parametrize("name", ["rivals.py", "score.py", "targets.py"])
def test_cache_key_hashes_helpers(monkeypatch, name):
    x, y = data3()
    k = lstm._key(x, y, 2011, 2, 5, 1, 3, 20)
    real = type(lstm.CACHE).read_bytes

    def edited(self):
        return real(self) + (b"# edit" if self.name == name else b"")

    monkeypatch.setattr(type(lstm.CACHE), "read_bytes", edited)
    assert lstm._key(x, y, 2011, 2, 5, 1, 3, 20) != k


def test_patience_stops_training():
    g = np.random.default_rng(0)
    X, y = g.normal(size=(40, 5, 1)).astype(np.float32), g.exponential(size=40)
    Xe, ye = g.normal(size=(40, 5, 1)).astype(np.float32), g.exponential(size=40)
    info = {p: lstm.train_one(X, y, Xe, ye, 2, 1, max_epochs=200, patience=p)[1] for p in (1, 5)}
    eps = [info[p]["epochs"] for p in (1, 5)]
    assert eps[0] < eps[1] < 200
    for p, i in info.items():  # stopped early: the restored epoch is `patience` before the last
        assert 1 <= i["best_epoch"] == i["epochs"] - p


def test_best_epoch_at_cap():
    g = np.random.default_rng(0)
    X, y = g.normal(size=(40, 5, 1)).astype(np.float32), g.exponential(size=40)
    i = lstm.train_one(X, y, X, y, 2, 1, max_epochs=3, patience=50)[1]
    assert i["epochs"] == 3 and 1 <= i["best_epoch"] <= 3


def test_with_lr2():
    x = pd.DataFrame({"r": [0.01, np.nan, 0.0]})
    out = lstm.with_lr2(x)
    assert out["lr2"].iloc[0] == pytest.approx(np.log(1e-4 + 1e-8))
    assert np.isnan(out["lr2"].iloc[1]) and out["lr2"].iloc[2] == pytest.approx(np.log(1e-8))
    assert lstm.SEEDS == [20261201 + i for i in range(20)]


def test_option_inputs_ffill_only():
    idx = pd.bdate_range("2014-12-24", periods=12)  # idx[3:6] in 2014
    hist = pd.DataFrame({"open": 1.0, "close": 1.0, "r": np.linspace(0.01, 0.02, 12),
                         "gap": 0.001}, idx)
    vix = pd.Series(np.arange(10.0, 22.0), idx)
    iv = pd.Series(np.linspace(0.1, 0.2, 12), idx)
    iv.iloc[:3] = np.nan  # first iv30 value on idx[3]
    skew = pd.Series(np.linspace(0.01, 0.05, 12), idx)
    d = idx[6]
    vix[d], skew[d] = np.nan, np.nan
    iv = iv.drop(d)  # a missing day, not just a NaN
    x = lstm.option_inputs(hist, vix, iv, skew)
    assert list(x.columns) == ["r", "gap", "lr2", "vix", "iv30", "skew30"]
    assert x.index[0] == idx[3] and x.index.equals(idx[3:])
    prev = idx[5]
    assert x.loc[d, "vix"] == np.log(vix[prev])
    assert x.loc[d, "iv30"] == np.log(iv[prev])
    assert x.loc[d, "skew30"] == skew[prev]
    assert x.attrs["filled"] == {2014: {"vix": 0, "iv30": 0, "skew30": 0},
                                 2015: {"vix": 1, "iv30": 1, "skew30": 1}}
    assert x.attrs["longest_fill"] == {"vix": 1, "iv30": 1, "skew30": 1}
    later = idx[7:]
    vix2, iv2, skew2 = vix.copy(), iv.copy(), skew.copy()
    vix2[later], iv2[later], skew2[later] = 99.0, 0.9, 0.9
    y = lstm.option_inputs(hist, vix2, iv2, skew2)
    pd.testing.assert_frame_equal(x.loc[:d], y.loc[:d])
    with pytest.raises(ValueError, match="iv30"):  # no iv30 at all: refuse, never keep every row
        lstm.option_inputs(hist, vix, iv * np.nan, skew)


def test_equal_es_rows():
    x, y = data3()
    x.loc[x.index[450], "gap"] = np.nan  # in 2012's ES rows: drops 5 windows at L 5, 10 at L 10
    run = {"seeds": [1], "max_epochs": 1, "workers": 1, "cache": None}
    with pytest.raises(AssertionError, match="2012.*early-stopping"):
        lstm.walk_forward(x, y, [2012], grid=[(2, 5), (2, 10)], **run)


def test_empty_split_raises():
    x, y = data3()
    run = {"seeds": [1], "max_epochs": 1, "workers": 1, "cache": None}
    with pytest.raises(ValueError, match=r"2010.*\(2, 5\)"):
        lstm.walk_forward(x, y, [2010], grid=[(2, 5)], **run)
    with pytest.raises(ValueError, match=r"2011.*\(2, 400\)"):  # look-back longer than the data
        lstm.walk_forward(x, y, [2011], grid=[(2, 400)], **run)
