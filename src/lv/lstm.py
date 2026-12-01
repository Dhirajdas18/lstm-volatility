"""History-only LSTM volatility forecaster: windows, train-only scaler, purged early-stopping
split, and one seeded training run. Labels and forecasts are annual variances."""

import numpy as np
import pandas as pd
import torch
from numpy.lib.stride_tricks import sliding_window_view
from torch import nn

from lv.rivals import fit_rows
from lv.score import qlike

BATCH, MAX_EPOCHS, PATIENCE, LR, CLIP = 256, 200, 20, 1e-3, 1.0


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


def train_one(Xtr, ytr, Xes, yes, hidden: int, seed: int):
    """One seeded run. Returns (net with best early-stopping weights, {epochs, best_es_qlike})."""
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    net = VolLSTM(Xtr.shape[2], hidden)
    with torch.no_grad():
        net.head.bias.fill_(float(np.log(np.mean(ytr))))
    Xtr, ytr, Xes = (torch.as_tensor(a, dtype=torch.float32) for a in (Xtr, ytr, Xes))
    yes = np.asarray(yes, float)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    g = torch.Generator().manual_seed(seed)
    best, best_state, since, ep = np.inf, None, 0, 0
    while ep < MAX_EPOCHS:
        ep += 1
        net.train()
        for i in torch.randperm(len(Xtr), generator=g).split(BATCH):
            opt.zero_grad()
            _loss(net(Xtr[i]), ytr[i]).backward()
            nn.utils.clip_grad_norm_(net.parameters(), CLIP)
            opt.step()
        net.eval()
        with torch.no_grad():
            f = np.exp(net(Xes).numpy().astype(float))
        q = float(qlike(yes, f).mean())
        if q < best:
            best, since = q, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            since += 1
            if since >= PATIENCE:
                break
    net.load_state_dict(best_state)
    net.eval()
    return net, {"epochs": ep, "best_es_qlike": best}
