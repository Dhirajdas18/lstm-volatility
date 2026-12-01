"""History-only LSTM volatility forecaster: windows, train-only scaler, purged early-stopping
split, one seeded training run, and the yearly walk-forward (grid chosen on the early-stopping
set, seeds averaged, restart-safe cache, low-priority process pool). Labels and forecasts are
annual variances inside; the walk-forward returns annualised vol."""

import hashlib
import multiprocessing
import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from numpy.lib.stride_tricks import sliding_window_view
from torch import nn

from lv.rivals import fit_rows
from lv.score import qlike

BATCH, MAX_EPOCHS, PATIENCE, LR, CLIP = 256, 200, 50, 1e-3, 1.0
GRID = [(8, 20), (8, 60), (16, 20), (16, 60)]  # (hidden, look-back)
SEEDS = [20261201 + i for i in range(20)]  # adopted on simulated paths (docs/data/lstm_debug.json)
OPTION_COLS = ["vix", "iv30", "skew30"]
CACHE = Path(__file__).resolve().parents[2] / "data" / "cache" / "lstm"
# Sources whose edit must invalidate cached fits: this file and the helpers it trains through.
SOURCES = [Path(__file__).with_name(f) for f in ("lstm.py", "rivals.py", "score.py", "targets.py")]


def with_lr2(x: pd.DataFrame) -> pd.DataFrame:
    """x plus lr2 = log(r^2 + 1e-8): squared-return size on a log scale (NaN where r is NaN)."""
    return x.assign(lr2=np.log(x["r"] ** 2 + 1e-8))


def option_inputs(hist: pd.DataFrame, vix: pd.Series, iv: pd.Series,
                  skew: pd.Series) -> pd.DataFrame:
    """LSTM B's inputs on history()'s index: r, gap, lr2, vix = log India VIX, iv30 = log 30-day
    implied vol, skew30. The three option columns are carried forward from the last known day
    (no limit, never filled from a later day); rows before the first iv30 value are dropped.
    attrs["filled"] = {year: {column: days filled}}, attrs["longest_fill"] = {column: longest run
    of consecutive filled days}."""
    opt = pd.DataFrame({"vix": np.log(vix.reindex(hist.index)),
                        "iv30": np.log(iv.reindex(hist.index)),
                        "skew30": skew.reindex(hist.index)})
    first = opt["iv30"].first_valid_index()
    if first is None:  # .loc[None:] would keep every row
        raise ValueError("option_inputs: iv30 has no valid value on history()'s index")
    x = with_lr2(hist[["r", "gap"]]).join(opt.ffill()).loc[first:]
    filled = opt.loc[x.index].isna() & x[OPTION_COLS].notna()
    x.attrs["filled"] = {int(yr): {c: int(v) for c, v in g.sum().items()}
                         for yr, g in filled.groupby(filled.index.year)}
    x.attrs["longest_fill"] = {c: int(b.groupby((~b).cumsum()).sum().max())
                               for c, b in filled.items()}
    return x


def windows(x: pd.DataFrame, y: pd.Series, L: int):
    """Window for day t = rows t-L+1..t of x. Returns (X n x L x k float32, y^2 per window with
    NaN where y is NaN, dates of t). Windows containing a NaN input are dropped."""
    a = x.to_numpy(np.float32)
    w = sliding_window_view(a, L, axis=0).transpose(0, 2, 1)  # (len-L+1, L, k)
    keep = ~np.isnan(w).any(axis=(1, 2))
    dates = x.index[L - 1 :][keep]
    lab = (y.reindex(x.index).to_numpy(float)[L - 1 :][keep]) ** 2
    return np.ascontiguousarray(w[keep]), lab, dates


def fit_scaler(x: pd.DataFrame, cutoff: pd.Timestamp):
    """Per-column mean and sd (ddof 0) from rows dated before `cutoff`."""
    a = x[x.index < cutoff].dropna().to_numpy(float)
    return a.mean(axis=0), a.std(axis=0)


def split(y: pd.Series, x: pd.DataFrame, cutoff):
    """(train dates, early-stopping dates): fit rows for `cutoff`; es_start = date of the row at
    the 80% position; train = fit rows for es_start (21-day purge); ES = fit rows >= es_start."""
    fy, _ = fit_rows(y, x, pd.Timestamp(cutoff))
    if not len(fy):
        return fy.index, fy.index
    es_start = pd.Timestamp(fy.index[int(0.8 * len(fy))]).normalize()
    train = fit_rows(y, x, es_start)[0].index
    return train, fy.index[fy.index >= es_start]


class VolLSTM(nn.Module):
    def __init__(self, k: int, hidden: int):
        super().__init__()
        self.lstm = nn.LSTM(k, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, X):
        return self.head(self.lstm(X)[0][:, -1]).squeeze(-1)


def _loss(o, y):
    return (y / torch.exp(o) + o).mean()  # QLIKE up to a constant


def train_one(Xtr, ytr, Xes, yes, hidden: int, seed: int, max_epochs: int = MAX_EPOCHS,
              patience: int = PATIENCE, clip: float | None = CLIP, lr: float = LR):
    """One seeded run (`clip`: max gradient norm, None = no clipping; `lr`: Adam step size).
    Returns (net with best early-stopping weights, {epochs, best_epoch, best_es_qlike}); best_epoch
    is the 1-based epoch whose weights are restored."""
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    net = VolLSTM(Xtr.shape[2], hidden)
    with torch.no_grad():
        net.head.bias.fill_(float(np.log(np.mean(ytr))))
    Xtr, ytr, Xes = (torch.as_tensor(a, dtype=torch.float32) for a in (Xtr, ytr, Xes))
    yes = np.asarray(yes, float)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed)
    best, best_state, best_ep, since, ep = np.inf, None, 0, 0, 0
    while ep < max_epochs:
        ep += 1
        net.train()
        for i in torch.randperm(len(Xtr), generator=g).split(BATCH):
            opt.zero_grad()
            _loss(net(Xtr[i]), ytr[i]).backward()
            if clip is not None:
                nn.utils.clip_grad_norm_(net.parameters(), clip)
            opt.step()
        net.eval()
        with torch.no_grad():
            f = np.exp(net(Xes).numpy().astype(float))
        q = float(qlike(yes, f).mean())
        if q < best:
            best, best_ep, since = q, ep, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            since += 1
            if since >= patience:
                break
    if best_state is None:
        raise RuntimeError(f"early-stopping QLIKE never finite in {ep} epochs (seed {seed})")
    net.load_state_dict(best_state)
    net.eval()
    return net, {"epochs": ep, "best_epoch": best_ep, "best_es_qlike": best}


def workers(per_gb: float = 0.5, keep_gb: float = 6) -> int:
    """Worker count that leaves `keep_gb` free: (free + inactive - keep) / per_gb, in 1..cpus."""
    out = subprocess.check_output(["vm_stat"], text=True)
    page = int(re.search(r"page size of (\d+) bytes", out).group(1))
    pages = sum(int(re.search(rf"Pages {k}:\s+(\d+)", out).group(1)) for k in ("free", "inactive"))
    n = int((pages * page / 2**30 - keep_gb) // per_gb)
    return max(1, min(n, os.cpu_count()))


def _key(x: pd.DataFrame, y: pd.Series, year: int, hidden: int, L: int, seed: int,
         max_epochs: int, patience: int, clip: float | None = CLIP, lr: float = LR) -> str:
    """sha256 of the SOURCES, the settings, the year, the seed and the input data bytes."""
    h = hashlib.sha256()
    for f in SOURCES:
        h.update(f.read_bytes())
    h.update(repr((year, hidden, L, seed, max_epochs, patience, list(x.columns), clip)
                  + (() if lr == LR else (lr,))).encode())  # default lr: keys unchanged
    for a in (x.index.asi8, x.to_numpy(float), y.index.asi8, y.to_numpy(float)):
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def _init():
    os.nice(10)
    torch.set_num_threads(1)


def _predict(net, X) -> np.ndarray:
    if not len(X):
        return np.empty(0)
    with torch.no_grad():
        return np.exp(net(torch.as_tensor(X)).numpy().astype(float))


def _job(a: dict) -> dict:
    """Train one (year, config, seed); return its ES and year variance forecasts and epochs. With
    a cache path, written atomically (tmp + rename) so a killed run resumes."""
    net, info = train_one(a["Xtr"], a["ytr"], a["Xes"], a["yes"], a["hidden"], a["seed"],
                          a["max_epochs"], a["patience"], a["clip"], a["lr"])
    out = {"f_es": _predict(net, a["Xes"]), "f_year": _predict(net, a["Xy"]),
           "epochs": info["epochs"], "best_epoch": info["best_epoch"]}
    if a["path"] is not None:
        tmp = a["path"].with_suffix(".tmp.npz")
        np.savez(tmp, **out)
        os.replace(tmp, a["path"])
    return out


def _load(path: Path) -> dict:
    with np.load(path) as z:
        return {"f_es": z["f_es"], "f_year": z["f_year"], "epochs": int(z["epochs"]),
                "best_epoch": int(z["best_epoch"])}


def _es_qlike(cfg, yes, f) -> float:
    return float(qlike(yes, f).mean())


def walk_forward(x: pd.DataFrame, y: pd.Series, years, grid=GRID, seeds=SEEDS,
                 workers: int | None = None, cache: Path | None = CACHE,
                 max_epochs: int = MAX_EPOCHS, patience: int = PATIENCE,
                 clip: float | None = CLIP, lr: float = LR) -> pd.Series:
    """Annualised vol `lstm` for every day of `years` (NaN where no full window). Each year Y:
    scaler from rows < Y-01-01, purged train / early-stopping split of fit rows, every (hidden,
    L) in `grid` x `seeds` trained; per config the seeds' variances are averaged and the config
    with the lowest early-stopping QLIKE of that mean wins (tie: smaller hidden, then shorter L).
    Per-year details in attrs["fits"]."""
    n_work = globals()["workers"]() if workers is None else workers
    if cache is not None:
        cache = Path(cache)
        cache.mkdir(parents=True, exist_ok=True)
    plan, jobs, done = {}, [], {}
    for year in years:
        cut = pd.Timestamp(year, 1, 1)
        m, s = fit_scaler(x, cut)
        xs = (x - m) / s
        tr, es = split(y, x, cut)
        es_ref = None  # every config is scored on the first config's ES dates
        for hidden, L in grid:
            X, lab, d = windows(xs, y, L)
            itr, ies, iy = d.isin(tr), d.isin(es), d.year == year
            if not itr.any() or not ies.any():
                raise ValueError(f"year {year}, config {(hidden, L)}: empty train ({itr.sum()}) "
                                 f"or early-stopping ({ies.sum()}) set")
            es_ref = d[ies] if es_ref is None else es_ref
            assert d[ies].equals(es_ref), (
                f"year {year}, config {(hidden, L)}: early-stopping rows differ from {grid[0]}'s")
            assert not np.isnan(lab[itr | ies]).any()
            plan[year, (hidden, L)] = {"yes": lab[ies], "dates": d[iy], "n_train": int(itr.sum()),
                                       "n_es": int(ies.sum()), "es_start": es[0]}
            for seed in seeds:
                key = _key(x, y, year, hidden, L, seed, max_epochs, patience, clip, lr)
                path = None if cache is None else cache / f"{key}.npz"
                if path is not None and path.exists():
                    done[year, (hidden, L), seed] = _load(path)
                    continue
                jobs.append(((year, (hidden, L), seed), {
                    "Xtr": X[itr], "ytr": lab[itr], "Xes": X[ies], "yes": lab[ies], "Xy": X[iy],
                    "hidden": hidden, "seed": seed, "max_epochs": max_epochs,
                    "patience": patience, "clip": clip, "lr": lr, "path": path}))
    if jobs and n_work > 1:
        ctx = multiprocessing.get_context("spawn")
        with ctx.Pool(min(n_work, len(jobs)), initializer=_init) as pool:
            outs = pool.map(_job, [a for _, a in jobs], chunksize=1)
    else:
        outs = [_job(a) for _, a in jobs]
    done.update({k: o for (k, _), o in zip(jobs, outs, strict=True)})

    out, fits = [], {}
    for year in years:
        ens = {}
        for cfg in grid:
            p = plan[year, cfg]
            runs = [done[year, cfg, seed] for seed in seeds]
            f_year = np.array([r["f_year"] for r in runs])
            ens[cfg] = (_es_qlike(cfg, p["yes"], np.mean([r["f_es"] for r in runs], axis=0)),
                        f_year, [r["epochs"] for r in runs], [r["best_epoch"] for r in runs])
        best = min(grid, key=lambda c: (np.nan_to_num(ens[c][0], nan=np.inf), c))
        p, (_, f_year, epochs, best_epoch) = plan[year, best], ens[best]
        vol = np.sqrt(f_year.mean(axis=0))
        out.append(pd.Series(vol, p["dates"]).reindex(x.index[x.index.year == year]))
        fits[year] = {"config": best, "es_qlike": {str(c): ens[c][0] for c in grid},
                      "epochs": epochs, "best_epoch": best_epoch,
                      "all_runs": {str(c): {"epochs": ens[c][2], "best_epoch": ens[c][3]}
                                   for c in grid},
                      "seed_sd": float(np.sqrt(f_year).std(axis=0, ddof=1).mean())
                      if len(seeds) > 1 and f_year.shape[1] else float("nan"),
                      "n_train": p["n_train"], "n_es": p["n_es"], "es_start": p["es_start"]}
    res = pd.concat(out).rename("lstm")
    res.attrs["fits"] = fits
    return res
