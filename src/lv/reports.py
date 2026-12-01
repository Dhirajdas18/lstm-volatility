"""`lv report <topic>`: each topic's numbers and charts, built from committed code only.

Adapted from deep-hedging's dh/reports.py. Topics register here as they ship.
"""

import os
import sys
from collections.abc import Callable
from pathlib import Path

from lv.reportkit import (
    A_YEARS,
    END,
    LABELS,
    START,
    daily_forecasts,
    pct,
    r4,
    scored_sample,
)

REPORTS: dict[str, Callable[[Path], dict]] = {}


DOCS = Path("docs/data")
POOL0 = "2016-01-04"  # C3/T3: the median pool starts here, expanding, strictly earlier days


def report_rivals(out_dir: Path) -> dict:
    """Topic 1: the five rival forecasts scored against the 21-day realised vol on 2017-2020."""
    import json

    import numpy as np
    import pandas as pd

    from lv import data, history, plots, rivals, score
    from lv.targets import rv21, target_end

    h = history.history()
    fc = rivals.rivals()
    # Not a rival for later topics: the same 30-day implied vol before the yearly scale factor.
    svi = data.svi()
    fc["iv30_raw"] = rivals.iv30(svi).reindex(fc.index)
    y = rv21(h["r"])
    sb = score.scoreboard(fc, y, START, END)
    dm = {vs: score.scoreboard(fc, y, START, END, vs=vs)[f"dm_t_vs_{vs}"]
          for vs in ("gjr", "iv30_raw")}
    cal = h.attrs["calendar"]
    d = scored_sample(fc, y)
    raw = fc.loc[START:END]
    fits = fc.attrs["fits"]
    ok = target_end(y.index)
    fit_mean = {yr: float(y[(ok < pd.Timestamp(yr, 1, 1)) & y.notna()].mean()) for yr in fits}
    prev_mean = {yr: float(y[y.index.year == yr - 1].mean()) for yr in fits}
    t = d["y"].mean()
    loss = pd.DataFrame({c: score.qlike(d["y"] ** 2, d[c] ** 2) for c in fc.columns}, index=d.index)
    by_year = loss.groupby(loss.index.year).mean()
    by_year.index.name = "year"
    crash = (loss.index >= "2020-02-15") & (loss.index <= "2020-05-01")
    ex = loss[~crash].mean()

    DOCS.mkdir(parents=True, exist_ok=True)
    (DOCS / "rivals.json").write_text(json.dumps({
        "dates": [f"{x:%Y-%m-%d}" for x in d.index], "rv21": pct(d["y"]),
        **{c: pct(d[c]) for c in fc.columns},
        "score": {c: {k: (None if np.isnan(v) else round(float(v), 4)) for k, v in r.items()}
                  for c, r in sb.iterrows()},
        "qlike_by_year": {str(yr): {c: round(float(v), 4) for c, v in r.items()}
                          for yr, r in by_year.iterrows()},
    }), encoding="utf-8")

    labels = LABELS
    _plot_rivals(d, sb, labels, out_dir, plots)
    return {
        "common sample": f"{len(d)} days, {d.index[0]:%Y-%m-%d} to {d.index[-1]:%Y-%m-%d}",
        "days dropped from 2017-20 (a rival or the target missing)": len(raw) - len(d),
        "missing per rival 2017-20 (days)": raw.isna().sum().to_dict(),
        "mean rv21": round(float(t), 4),
        "rival mean / mean rv21": {c: round(float(d[c].mean() / t), 3) for c in fc.columns},
        "scoreboard (qlike: lower is better; dm_t > 0: loses to iv30)": "\n"
        + sb.round(4).to_string(),
        "diebold-mariano t vs gjr and vs unscaled implied (> 0: loses to it)": "\n"
        + pd.DataFrame(dm).round(2).to_string(),
        "qlike by year (mean daily loss)": "\n" + by_year.round(4).to_string(),
        f"qlike excluding {len(d) - int((~crash).sum())} days 2020-02-15..2020-05-01 "
        f"(n {int((~crash).sum())})": "\n" + pd.DataFrame(
            {"qlike": ex, "rel_to_rv20": ex / ex["rv20"]}).round(4).to_string(),
        "k_vix by year": {yr: round(f["k_vix"], 3) for yr, f in fits.items()},
        "k_iv by year": {yr: round(f["k_iv"], 3) for yr, f in fits.items()},
        "fit rows (har, k_vix, k_iv) by year": {
            yr: (f["har_n"], f["n_vix"], f["n_iv"]) for yr, f in fits.items()},
        "mean rv21 on all fit rows by year": {yr: round(v, 4) for yr, v in fit_mean.items()},
        "mean rv21 on the year before, by year": {yr: round(v, 4) for yr, v in prev_mean.items()},
        "har coefficients (const, daily, weekly, monthly) by year": {
            yr: [float(f"{b:.4g}") for b in f["har"]] for yr, f in fits.items()},
        "har variance floor by year": {
            yr: float(f"{f['har_floor']:.4g}") for yr, f in fits.items()},
        "gjr params by year": {yr: {k: round(v, 4) for k, v in f["gjr"].items()}
                               for yr, f in fits.items()},
        "history": f"{h.index[0]:%Y-%m-%d} to {h.index[-1]:%Y-%m-%d}, {len(h)} days",
        "trading days per year, history vs NSE calendar (Muhurat left out)": "\n"
        + cal["days"].T.to_string(),
        "trading days, history vs NSE calendar, all years": cal["days"].sum().to_dict(),
        "days filled from NSE index files": cal["filled"],
        f"NSE days still missing (next return spans two days; {len(cal['unfilled'])})": (
            cal["unfilled"]),
        "history days not in the NSE calendar": cal["extra"],
        "Muhurat sessions dropped": cal["muhurat_dropped"],
        "Muhurat dates: NSE session, traded value / nearby median": "\n"
        + history.muhurat_check().round(3).to_string(),
        "svi slices sharing a date and T (monthly kept)": rivals.duplicate_t(svi),
        "yahoo vs lake 2013 overlap (open/close max |diff|)": (
            f"{h.attrs['check']['common_days']} days, open {h.attrs['check']['open_max']:.2e}, "
            f"close {h.attrs['check']['close_max']:.2e}, ok {h.attrs['check']['ok']}"),
        "yahoo vs NSE files 2012-03..12 (open/close/high/low max |diff|)": (
            f"{h.attrs['official']['common_days']} days, open "
            f"{h.attrs['official']['open_max']:.2e}, close {h.attrs['official']['close_max']:.2e},"
            f" high {h.attrs['official']['high_max']:.4%}, low {h.attrs['official']['low_max']:.4%}"
            f"; days only NSE has: {h.attrs['official']['only_nse']}"),
        "yahoo 2008-2012 open == previous close share (gate <= 5%)": (
            f"{h.attrs['check']['open_eq_prev_share']:.2%}"),
        "yahoo 2008-2012 high > low share (not used)": (
            f"{h.attrs['check']['range_ok_share']:.2%}"),
        "yahoo_ok (open+close used from 2008)": h.attrs["yahoo_ok"],
        "yahoo_hl_ok (high/low used)": h.attrs["yahoo_hl_ok"],
    }


def _plot_rivals(d, sb, labels, out_dir, plots) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(d.index, 100 * d["y"], color=plots.TEXT, lw=2.4, label="Realised, next 21 days")
    cols = {"rv20": plots.SERIES[1], "har": plots.SERIES[3], "gjr": plots.SERIES[2],
            "vix": plots.SERIES[6], "iv30": plots.SERIES[0], "iv30_raw": plots.MUTED}
    for c, col in cols.items():
        ax.plot(d.index, 100 * d[c], color=col, lw=1, label=labels[c],
                ls="--" if c == "iv30_raw" else "-")
    ax.set_ylabel("Volatility, % a year")
    ax.set_title("What each forecast said against what NIFTY then did, 2017–2020")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    plots.save(fig, out_dir, "rivals_time")

    fig, ax = plt.subplots(figsize=(8, 3.4))
    s = sb["rel_to_rv20"].sort_values(ascending=False)
    cols = [plots.SERIES[2] if c == "gjr" else plots.MUTED for c in s.index]
    ax.barh([labels[c] for c in s.index], s.values, color=cols)
    ax.axvline(1, color=plots.TEXT_2, lw=1)
    for i, v in enumerate(s.values):
        ax.text(v + 0.01, i, f"{v:.2f}", va="center", fontsize=9, color=plots.TEXT)
    ax.set_xlabel("Forecast error against the 20-day forecast's (1.00; lower is better)")
    ax.set_title("GJR-GARCH is the least wrong, 2017–2020, the COVID crash included")
    ax.grid(axis="y", visible=False)
    plots.save(fig, out_dir, "rivals_score")


REPORTS["rivals"] = report_rivals


SIM_N, SIM_SEED = 4000, 20261201
PATIENCES = (20, 50)  # the failed first gate run, then the one allowed rerun
RECORD = {"20": 1.2345, "50": 1.2124}  # topic-2 ratios (input r, 5 seeds); reruns must match
CHANGED = "patience 20 -> 50 after the patience-20 gate failed; one rerun; threshold 1.10 unchanged"


def _stops(fits: dict, max_epochs: int) -> dict:
    """Median restored (best) epoch and runs that hit `max_epochs`, over every trained run (all
    configs x seeds) and over the kept config's runs only."""
    import numpy as np

    out = {}
    for name, runs in (
            ("all configs", [r for f in fits.values() for r in f["all_runs"].values()]),
            ("kept config", [{"epochs": f["epochs"], "best_epoch": f["best_epoch"]}
                             for f in fits.values()])):
        ep = [e for r in runs for e in r["epochs"]]
        be = [b for r in runs for b in r["best_epoch"]]
        out[name] = {"runs": len(ep), "median_best_epoch": float(np.median(be)),
                     "median_epochs": float(np.median(ep)),
                     "at_cap": sum(e == max_epochs for e in ep)}
    return out


def _smooth(d) -> dict:
    """How much each forecast moves day to day on the scored days, and the OLS slope of log LSTM vol
    on log true vol (1 = moves one for one with the truth; below 1 = moves less)."""
    import numpy as np

    lg = np.log(d[["lstm", "true", "y"]])
    sd = lg.diff().std()
    return {**{f"sd_dlog_{c}": round(float(sd[c]), 4) for c in ("lstm", "true", "y")},
            "slope_log_lstm_on_log_true": round(float(np.polyfit(lg["true"], lg["lstm"], 1)[0]), 4)}


def _caps(fits: dict, max_epochs: int) -> dict:
    """Per year and config (hidden, look-back): runs that hit `max_epochs`, and how many of those
    had their best pass at the cap itself (still improving on the last pass)."""
    return {str(yr): {c: {"at_cap": sum(e == max_epochs for e in r["epochs"]),
                          "best_at_cap": sum(b == max_epochs for b in r["best_epoch"])}
                      for c, r in f["all_runs"].items()} for yr, f in fits.items()}


def report_lstm_sim(out_dir: Path) -> dict:
    """Simulation check: on GJR-t returns simulated with the 2016 GJR parameters, the LSTM
    walk-forward on the last two whole years against the true GJR forecast. Topic 2's record runs
    (input r, 5 seeds, patience 20 then 50; both failed the 1.10 gate) are rerun and must match;
    the adopted machinery (inputs r + lr2, 20 seeds) is run on the same path as an illustration.
    The gate of record is lstm-debug's stage-3 fresh-path mean, read from the committed
    docs/data/lstm_debug.json. Run order: lstm-sim, then lstm-debug (which reads the committed
    docs/data/lstm_sim.json for topic 2's record), then lstm-sim again for the gate of record.
    Needs LV_LAKE_DIR (the 2016 GJR fit comes from real history)."""
    import json

    import numpy as np
    import pandas as pd

    from lv import lstm, plots, rivals, score
    from lv.targets import rv21

    prm = rivals.rivals(years=[2016]).attrs["fits"][2016]["gjr"]
    r = rivals.simulate_gjr(prm, SIM_N, SIM_SEED)
    whole = [yr for yr in sorted(set(r.index.year))
             if r.index[0] <= pd.Timestamp(yr, 1, 1) and pd.Timestamp(yr, 12, 31) <= r.index[-1]]
    years = whole[-2:]
    start, end = f"{years[0]}-01-01", f"{years[-1]}-12-31"
    x, y = r.to_frame("r"), rv21(r)
    days = r.index[r.index.year.isin(years)]
    true = rivals._gjr_path(100 * r, prm, days)
    rv20 = np.sqrt(252 * (r**2).rolling(20).mean()).loc[days]
    specs = {**{str(p): (x, {"patience": p, "seeds": SEEDS5}) for p in PATIENCES},
             "adopted": (lstm.with_lr2(x), {})}  # default machinery: 20 seeds, patience 50
    labels = {"20": "topic-2 record, patience 20 (input r, 5 seeds)",
              "50": "topic-2 record, patience 50 (input r, 5 seeds)",
              "adopted": "adopted, inputs r + lr2, 20 seeds, patience 50 (illustration on this "
                         "path, not re-gated)"}
    runs, out = {}, {}
    for pat, (xin, kw) in specs.items():
        wf = lstm.walk_forward(xin, y, years, **kw)
        fc = pd.DataFrame({"lstm": wf, "true": true, "rv20": rv20}, index=days)
        sb = score.scoreboard(fc, y, start, end, vs="true")
        d = scored_sample(fc, y, start, end)
        q = sb["qlike"]
        ratio = float(q["lstm"] / q["true"])
        fits = wf.attrs["fits"]
        runs[pat] = {
            "qlike_lstm": round(float(q["lstm"]), 4), "qlike_true": round(float(q["true"]), 4),
            "qlike_rv20": round(float(q["rv20"]), 4), "ratio": round(ratio, 4),
            "median_abs_err": round(float((d["lstm"] / d["true"] - 1).abs().median()), 4),
            "gate": bool(ratio <= 1.10 and q["lstm"] < q["rv20"]),
            "median_epochs": float(np.median([e for f in fits.values() for e in f["epochs"]])),
            "stops": _stops(fits, lstm.MAX_EPOCHS),
            "smooth": _smooth(d)}
        if pat == "adopted":
            del runs[pat]["gate"]  # judged on fresh paths in lstm-debug, not on this seen path
        else:
            assert runs[pat]["ratio"] == RECORD[pat], (pat, runs[pat]["ratio"])
        out[labels[pat]] = {
            **{k: v for k, v in runs[pat].items() if k not in ("stops", "smooth")},
            "sd of daily log change on the scored days (lstm, true, realised y); "
            "slope of log lstm on log true": runs[pat]["smooth"],
            f"stopping, scored years (best epoch = restored weights; cap {lstm.MAX_EPOCHS})": "\n"
            + "\n".join(f"    {k}: {v}" for k, v in runs[pat]["stops"].items()),
            "scoreboard (qlike: lower is better; dm_t > 0: loses to the true forecast)": "\n"
            + sb.round(4).to_string(),
            "lstm fits by year": {yr: {
                "config": f["config"], "epochs": f["epochs"], "best_epoch": f["best_epoch"],
                "es_qlike": {c: round(v, 4) for c, v in f["es_qlike"].items()},
                "seed_sd": round(f["seed_sd"], 4), "n_train": f["n_train"], "n_es": f["n_es"],
                "es_start": f"{f['es_start']:%Y-%m-%d}"} for yr, f in fits.items()}}
    main = runs["adopted"]  # d is the last (adopted) run's sample
    s3 = json.loads((DOCS / "lstm_debug.json").read_text(encoding="utf-8"))["stage3"]
    single = [v["ratio"] for k, v in s3["fresh"].items() if k != "mean"]
    record = {"adopted": s3["adopted"], "gate": s3["gate"], "paths": len(single),
              "seeds": list(map(int, (k for k in s3["fresh"] if k != "mean"))),
              "mean_ratio": s3["fresh"]["mean"]["ratio"],
              "mean_floor_ratio": s3["fresh"]["mean"]["floor_ratio"],
              "min_ratio": min(single), "max_ratio": max(single)}

    DOCS.mkdir(parents=True, exist_ok=True)
    (DOCS / "lstm_sim.json").write_text(json.dumps({
        **main, "runs": runs, "changed": CHANGED, "gate_of_record": record,
        "params": prm, "n": SIM_N, "seed": SIM_SEED, "years": years, "days": len(d),
        "dates": [f"{t:%Y-%m-%d}" for t in d.index],
        **{c: [round(100 * float(v), 2) for v in d[c]] for c in ("lstm", "true", "y")},
    }), encoding="utf-8")

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(d.index, 100 * d["true"], color=plots.TEXT, lw=2.4, label="True GJR forecast")
    ax.plot(d.index, 100 * d["lstm"], color=plots.SERIES[0], lw=1.2, label="LSTM forecast")
    ax.set_ylabel("Volatility, % a year")
    ax.set_title(f"On one simulated path the LSTM's error is {main['ratio']:.2f}× the true "
                 f"forecast's, {years[0]}–{years[-1]}")
    ax.legend(loc="upper right")
    plots.save(fig, out_dir, "lstm_sim")
    return {
        "gate of record (lstm-debug stage 3: mean lstm/true qlike ratio <= 1.10 and lstm < rv20 "
        "on fresh paths)": "\n" + "\n".join(f"  {k}: {v}" for k, v in record.items()),
        "topic-2 record ratios reproduced": {k: runs[k]["ratio"] for k in RECORD},
        "changed": CHANGED,
        **{k: "\n" + "\n".join(f"  {a}: {b}" for a, b in v.items()) for k, v in out.items()},
        "simulation": f"GJR-t, {SIM_N} business days from {r.index[0]:%Y-%m-%d} to "
                      f"{r.index[-1]:%Y-%m-%d}, seed {SIM_SEED}, scored years {years}",
        "gjr params (2016 fit)": {k: round(v, 4) for k, v in prm.items()},
        "sample variance / unconditional variance": round(float(r.var() / (
            prm["omega"] / (1 - prm["alpha[1]"] - prm["gamma[1]"] / 2 - prm["beta[1]"]) / 1e4)),
            3),
    }

REPORTS["lstm-sim"] = report_lstm_sim


A_FIRST_RUN = {  # topic 2's committed LSTM A run (commit 11a0f85's lstm_a.json), kept as the record
    "setup": "inputs r and gap, 5 seeds",
    "score": {"n": 927.0, "qlike": 0.6365, "rel_to_rv20": 1.1797, "dm_t_vs_gjr": 1.506,
              "dm_t_vs_iv30": 1.0123},
    "qlike_by_year": {"2017": 0.3982, "2018": 0.2007, "2019": 0.1534, "2020": 1.8145}}


def report_lstm_a(out_dir: Path) -> dict:
    """LSTM A (history only: r, gap and lr2 = log r^2; the adopted 20-seed machinery), refit every
    January 2016-2020, scored against the topic-1 rivals on 2017-2020 with DM t vs GJR (lead) and
    vs the scaled 30-day implied vol. Topic 2's first run (inputs r and gap, 5 seeds) is kept in
    the JSON as first_run."""
    import json
    import time

    import numpy as np
    import pandas as pd

    from lv import data, history, lstm, plots, score
    from lv.targets import rv21

    h = history.history()
    y = rv21(h["r"])
    t0 = time.perf_counter()
    fc = daily_forecasts(h, data.svi())
    secs = time.perf_counter() - t0
    wf = fc.attrs["wf"]["lstm_a"]
    fc = fc.drop(columns="lstm_b")  # topic 3's forecast is not scored here
    sb = score.scoreboard(fc, y, START, END, vs="gjr")
    sb["dm_t_vs_iv30"] = score.scoreboard(fc, y, START, END)["dm_t_vs_iv30"]
    assert sb["n"].iloc[0] == 927, sb["n"].iloc[0]
    d = scored_sample(fc, y)
    loss = pd.DataFrame({c: score.qlike(d["y"] ** 2, d[c] ** 2) for c in fc.columns}, index=d.index)
    by_year = loss.groupby(loss.index.year).mean()
    by_year.index.name = "year"
    crash = (loss.index >= "2020-02-15") & (loss.index <= "2020-05-01")
    ex = loss[~crash].mean()
    wins = (loss["lstm_a"] < loss["gjr"]).groupby(loss.index.year).mean()
    fits = wf.attrs["fits"]
    t = d["y"].mean()
    chg = np.log(d[list(fc.columns)]).diff().std()  # day-to-day move of each forecast

    caps = _caps({yr: f for yr, f in fits.items() if yr > A_YEARS[0]}, lstm.MAX_EPOCHS)
    fitrows = {str(yr): {"hidden": f["config"][0], "lookback": f["config"][1],
                         "epochs": f["epochs"], "best_epoch": f["best_epoch"],
                         "seed_sd": r4(f["seed_sd"]),
                         "es_qlike": {c: r4(v) for c, v in f["es_qlike"].items()},
                         "n_train": f["n_train"], "n_es": f["n_es"],
                         "es_start": f"{f['es_start']:%Y-%m-%d}"} for yr, f in fits.items()}
    DOCS.mkdir(parents=True, exist_ok=True)
    first = A_FIRST_RUN
    (DOCS / "lstm_a.json").write_text(json.dumps({
        "dates": [f"{x:%Y-%m-%d}" for x in d.index], "rv21": pct(d["y"]),
        **{c: pct(d[c]) for c in fc.columns},
        "score": {c: {k: r4(v) for k, v in r.items()} for c, r in sb.iterrows()},
        "qlike_by_year": {str(yr): {c: r4(v) for c, v in r.items()}
                          for yr, r in by_year.iterrows()},
        "fits": fitrows, "caps": caps, "first_run": first,
    }), encoding="utf-8")

    labels = LABELS
    _plot_lstm_a(d, sb, labels, out_dir, plots)
    return {
        "inputs": list(lstm.with_lr2(h[["r", "gap"]]).columns),
        "walk-forward time (s; cached fits load in seconds)": round(secs),
        "common sample": f"{len(d)} days, {d.index[0]:%Y-%m-%d} to {d.index[-1]:%Y-%m-%d}",
        "lstm_a missing 2017-20 (days)": int(fc["lstm_a"].loc[START:END].isna().sum()),
        "mean rv21": round(float(t), 4),
        "forecast mean / mean rv21": {c: round(float(d[c].mean() / t), 3) for c in fc.columns},
        "forecast mean / mean rv21, by year": "\n" + (
            d[list(fc.columns)].groupby(d.index.year).mean().div(
                d["y"].groupby(d.index.year).mean(), axis=0)).round(3).to_string(),
        "2020 peak, % a year (realised y and each forecast)": {
            c: round(100 * float(d.loc["2020", c].max()), 1) for c in ["y", *fc.columns]},
        "sd of daily log change of each forecast": {c: round(float(v), 4) for c, v in chg.items()},
        "scoreboard (qlike: lower is better; dm_t > 0: loses to gjr / iv30)": "\n"
        + sb.round(4).to_string(),
        "qlike by year (mean daily loss)": "\n" + by_year.round(4).to_string(),
        f"first run ({first['setup']}), kept from topic 2": "\n" + "\n".join(
            f"  {k}: {v}" for k, v in first.items() if k != "setup"),
        "rank of lstm_a by qlike among the 6 forecasts, iv30_raw left out (1 = best)": int(
            sb["qlike"].drop("iv30_raw").rank().loc["lstm_a"]),
        "share of days lstm_a loss < gjr loss, by year": {
            int(k): round(float(v), 3) for k, v in wins.items()},
        f"qlike excluding {int(crash.sum())} days 2020-02-15..2020-05-01 "
        f"(n {int((~crash).sum())})": "\n" + pd.DataFrame(
            {"qlike": ex, "rel_to_rv20": ex / ex["rv20"]}).round(4).to_string(),
        "lstm fits by year (chosen config = hidden, look-back)": "\n" + "\n".join(
            f"  {yr}: {v}" for yr, v in fitrows.items()),
        f"stopping, scored years (best epoch = restored weights; cap {lstm.MAX_EPOCHS})": "\n"
        + "\n".join(f"  {k}: {v}" for k, v in _stops(
            {yr: f for yr, f in fits.items() if yr > A_YEARS[0]}, lstm.MAX_EPOCHS).items()),
        f"runs at the {lstm.MAX_EPOCHS}-epoch cap per year and (hidden, look-back), of "
        f"{len(lstm.SEEDS)} seeds; "
        "best_at_cap = best pass was the last": "\n" + "\n".join(
            f"  {yr}: {v}" for yr, v in caps.items()),
        "configs chosen": {yr: f"hidden {v['hidden']}, look-back {v['lookback']}"
                           for yr, v in fitrows.items()},
        f"seed spread (mean over days of the sd of the {len(lstm.SEEDS)} seeds' vol), by year": {
            yr: v["seed_sd"] for yr, v in fitrows.items()},
    }


def _plot_lstm_a(d, sb, labels, out_dir, plots) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(d.index, 100 * d["y"], color=plots.TEXT, lw=2.4, label="Realised, next 21 days")
    ax.plot(d.index, 100 * d["gjr"], color=plots.SERIES[2], lw=1, label=labels["gjr"])
    ax.plot(d.index, 100 * d["lstm_a"], color=plots.SERIES[4], lw=1.4, label=labels["lstm_a"])
    ax.set_ylabel("Volatility, % a year")
    ax.set_title("LSTM A and GJR-GARCH against what NIFTY then did, 2017–2020")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    plots.save(fig, out_dir, "lstm_a_time")

    fig, ax = plt.subplots(figsize=(8, 3.6))
    s = sb["rel_to_rv20"].sort_values(ascending=False)
    hi = {"lstm_a": plots.SERIES[4], "gjr": plots.SERIES[2]}
    ax.barh([labels[c] for c in s.index], s.values, color=[hi.get(c, plots.MUTED) for c in s.index])
    ax.axvline(1, color=plots.TEXT_2, lw=1)
    for i, v in enumerate(s.values):
        ax.text(v + 0.01, i, f"{v:.2f}", va="center", fontsize=9, color=plots.TEXT)
    ax.set_xlabel("Forecast error against the 20-day forecast's (1.00; lower is better)")
    a, g = s["lstm_a"], s["gjr"]
    ax.set_title(f"LSTM A's error is {a:.2f}× the 20-day forecast's; GJR-GARCH's is {g:.2f}×")
    ax.grid(axis="y", visible=False)
    plots.save(fig, out_dir, "lstm_a_score")


REPORTS["lstm-a"] = report_lstm_a


DEBUG_VARIANTS = {  # each one change from the topic-2 baseline (patience 50, clip 1.0, input r)
    "V1": {"clip": None},
    "V2": {"lr2": True},
    "V3": {"grid": [(8, 60), (8, 120), (16, 60), (16, 120)]},
}
DEBUG_V4_N = 8000  # diagnostic only: is the gap a data-size limit? never adoptable
CONFIRM_SEEDS = (20261202, 20261203)
SEEDS5 = [20261201 + i for i in range(5)]  # the topic-2 seeds every debug variant but V7 used
GATE, TIE, FLOOR_WARN = 1.10, 0.005, 1.05
# Stage 2 (user ruling 2026-12-01): V2 vs V2 at a smaller Adam step, chosen on the three seen
# paths, then the winner judged once on five fresh paths drawn after the choice.
STAGE2 = {"V2": {"lr2": True}, "V5": {"lr2": True, "lr": 3e-4}}
SEEN_SEEDS = (SIM_SEED, *CONFIRM_SEEDS)
FRESH_SEEDS = tuple(range(20261204, 20261209))
# Stage 3 (user ruling 2026-12-01): longer training at the smaller step vs more seeds, chosen on
# all eight paths seen so far; the winner is adopted either way, judged on five fresh paths.
STAGE3 = {"V2": {"lr2": True},
          "V6": {"lr2": True, "lr": 3e-4, "max_epochs": 600},
          "V7": {"lr2": True, "seeds": [20261201 + i for i in range(20)]}}
SEEN3_SEEDS = (*SEEN_SEEDS, *FRESH_SEEDS)
FRESH3_SEEDS = tuple(range(20261209, 20261214))


def _sim_case(prm: dict, n: int, seed: int) -> dict:
    """A simulated GJR-t path: last two whole years, inputs, target, and on those years the true
    forecast, rv20 and the floor (GJR-t refitted each January on the path's earlier returns)."""
    import numpy as np
    import pandas as pd

    from lv import rivals
    from lv.targets import rv21

    r = rivals.simulate_gjr(prm, n, seed)
    whole = [yr for yr in sorted(set(r.index.year))
             if r.index[0] <= pd.Timestamp(yr, 1, 1) and pd.Timestamp(yr, 12, 31) <= r.index[-1]]
    years = whole[-2:]
    days = r.index[r.index.year.isin(years)]
    r_pct = 100 * r
    floor = pd.concat([rivals._gjr_path(r_pct, rivals._gjr_fit(
        r_pct[r_pct.index < pd.Timestamp(yr, 1, 1)], yr), days[days.year == yr]) for yr in years])
    return {"r": r, "y": rv21(r), "years": years, "days": days, "n": n, "seed": seed,
            "true": rivals._gjr_path(r_pct, prm, days), "floor": floor,
            "rv20": np.sqrt(252 * (r**2).rolling(20).mean()).loc[days]}


def _debug_run(case: dict, spec: dict) -> dict:
    """LSTM walk-forward on `case` with one settings `spec` (clip / lr2 input / grid), scored on
    the scoreboard's sample: ratio to the true forecast, gate, and the floor's ratio."""
    import numpy as np
    import pandas as pd

    from lv import lstm, score

    r, y, years = case["r"], case["y"], case["years"]
    x = r.to_frame("r")
    if spec.get("lr2"):
        x = x.assign(lr2=np.log(r**2 + 1e-8))  # squared-return size on a log scale
    wf = lstm.walk_forward(x, y, years, grid=spec.get("grid", lstm.GRID),
                           clip=spec.get("clip", lstm.CLIP), lr=spec.get("lr", lstm.LR),
                           max_epochs=spec.get("max_epochs", lstm.MAX_EPOCHS),
                           seeds=spec.get("seeds", SEEDS5))
    start, end = f"{years[0]}-01-01", f"{years[-1]}-12-31"
    fc = pd.DataFrame({"lstm": wf, **{c: case[c] for c in ("true", "rv20", "floor")}},
                      index=case["days"])
    q = score.scoreboard(fc, y, start, end, vs="true")["qlike"]
    d = scored_sample(fc, y, start, end)
    ratio = float(q["lstm"] / q["true"])
    return {"ratio": round(ratio, 4), "qlike_lstm": round(float(q["lstm"]), 4),
            "qlike_true": round(float(q["true"]), 4), "qlike_rv20": round(float(q["rv20"]), 4),
            "gate": bool(ratio <= GATE and q["lstm"] < q["rv20"]),
            "median_abs_err": round(float((d["lstm"] / d["true"] - 1).abs().median()), 4),
            "floor_ratio": round(float(q["floor"] / q["true"]), 4),
            "configs": {yr: f["config"] for yr, f in wf.attrs["fits"].items()}, "days": len(d),
            "years": years, "fits": wf.attrs["fits"],
            "raw": {"ratio": ratio, "lstm": float(q["lstm"]), "rv20": float(q["rv20"])}}


def _choose(res: dict) -> str | None:
    """Among V1-V3 that pass the gate, the lowest ratio; within TIE of it, V1, then V2, then V3."""
    ok = [v for v in DEBUG_VARIANTS if res[v]["gate"]]
    if not ok:
        return None
    best = min(res[v]["ratio"] for v in ok)
    return next(v for v in ok if res[v]["ratio"] <= best + TIE)


def report_lstm_debug(out_dir: Path) -> dict:
    """Pre-registered diagnosis of the topic-2 simulation-gate failure, on simulated GJR-t returns
    only: baseline refit (must reproduce topic 2's ratio), V1-V4 each one change, the GJR-refit
    floor, the choice rule, and confirmation on two fresh paths made after the choice. Reads the
    committed docs/data/lstm_sim.json (topic 2's record and the simulation parameters), so run it
    after lstm-sim; lstm-sim in turn reads this report's docs/data/lstm_debug.json. Needs no
    LV_LAKE_DIR."""
    import json

    from lv import lstm

    sim = json.loads((DOCS / "lstm_sim.json").read_text(encoding="utf-8"))
    prm = sim["params"]  # the 2016 GJR fit topic 2 simulated with; no real data is read here
    cases = {}

    def path(seed):
        if seed not in cases:
            cases[seed] = _sim_case(prm, SIM_N, seed)
        return cases[seed]

    case = path(SIM_SEED)
    res = {"baseline": _debug_run(case, {})}
    assert res["baseline"]["ratio"] == sim["runs"]["50"]["ratio"], (res["baseline"], sim["ratio"])
    for v, spec in DEBUG_VARIANTS.items():
        res[v] = _debug_run(case, spec)
    res["V4"] = _debug_run(_sim_case(prm, DEBUG_V4_N, SIM_SEED), {})
    floor_ratio = res["baseline"]["floor_ratio"]

    adopted, rule, spec = _choose(res), "adopted", None
    if adopted:
        spec = DEBUG_VARIANTS[adopted]
    else:
        lowered = [v for v in DEBUG_VARIANTS if res[v]["ratio"] < res["baseline"]["ratio"]]
        if len(lowered) > 1:  # one lowering variant alone already failed: its "combination" is it
            spec = {k: s for v in lowered for k, s in DEBUG_VARIANTS[v].items()}
            res["combination"] = {**_debug_run(case, spec), "of": lowered}
            if res["combination"]["gate"]:
                adopted, rule = "+".join(lowered), "combination"
        if not adopted:
            rule = "stop"
    confirm = {}
    if adopted:  # fresh paths drawn only now, after the choice
        confirm = {str(s): _debug_run(path(s), spec) for s in CONFIRM_SEEDS}
        if not all(c["gate"] for c in confirm.values()):
            rule = "stop (confirmation failed)"
    note = (f"floor ratio {floor_ratio} > {FLOOR_WARN}: the {GATE} gate may be out of reach for "
            "any fitted model; propose re-stating the gate relative to the floor"
            if rule.startswith("stop") and floor_ratio > FLOOR_WARN else "")

    s2 = _stage(path, 2, STAGE2, SEEN_SEEDS, FRESH_SEEDS, "V2 vs V5 = V2 + lr 3e-4", False)
    s3 = _stage(path, 3, STAGE3, SEEN3_SEEDS, FRESH3_SEEDS,
                "V2 vs V6 = V2 + lr 3e-4, 600 epochs vs V7 = V2 with 20 seeds", True)
    m = {**STAGE2["V2"], **STAGE3[s3["adopted"]]}
    keep = ("ratio", "qlike_lstm", "qlike_true", "qlike_rv20", "gate", "median_abs_err",
            "floor_ratio")
    DOCS.mkdir(parents=True, exist_ok=True)
    (DOCS / "lstm_debug.json").write_text(json.dumps({
        **{k: {f: v[f] for f in (*keep, "of") if f in v} for k, v in res.items()},
        "floor_ratio": floor_ratio, "chosen": adopted,
        "adopted": adopted if not rule.startswith("stop") else None, "rule": rule, "note": note,
        "confirm": {s: {f: c[f] for f in keep} for s, c in confirm.items()},
        "params": prm, "n": SIM_N, "seed": SIM_SEED, "v4_n": DEBUG_V4_N,
        "years": case["years"], "gate": GATE, "stage2": s2["json"], "stage3": s3["json"],
        "machinery": {"variant": s3["adopted"], "inputs": ["r", "lr2"],
                      "lr": m.get("lr", lstm.LR),
                      "max_epochs": m.get("max_epochs", lstm.MAX_EPOCHS),
                      "seeds": len(m.get("seeds", SEEDS5))},
    }), encoding="utf-8")

    def line(v):
        return ", ".join(f"{k} {v[k]}" for k in (*keep, "days")) + f", configs {v['configs']}"

    return {
        "simulation": f"GJR-t (2016 params), n {SIM_N}, seed {SIM_SEED}, scored years "
                      f"{case['years']}; V4 n {DEBUG_V4_N} scored on its own last two years "
                      f"{res['V4']['years']}",
        "baseline (patience 50, clip 1.0, input r, GRID; reproduces topic 2's "
        f"{sim['runs']['50']['ratio']})": line(res["baseline"]),
        "V1 no clipping": line(res["V1"]),
        "V2 inputs r + lr2": line(res["V2"]),
        "V3 grid hidden {8,16} x look-back {60,120}": line(res["V3"]),
        f"V4 n {DEBUG_V4_N} (diagnostic only)": line(res["V4"]),
        **({f"combination of {res['combination']['of']}": line(res["combination"])}
           if "combination" in res else {}),
        "floor (GJR-t refit each January) / true, diagnosis path": floor_ratio,
        "rule applied": rule + (f": {adopted}" if adopted else ""),
        **{f"confirmation seed {s}": line(c) for s, c in confirm.items()},
        **({"note": note} if note else {}),
        **s2["print"],
        **s3["print"],
    }


def _stage(path, n: int, variants: dict, seen_seeds, fresh_seeds, title: str,
           adopt_always: bool) -> dict:
    """Every variant on the seen paths; choice = lowest mean ratio, but within TIE of it the first
    in `variants` order (simpler first); then the winner on fresh paths drawn only after the
    choice: gate = mean ratio <= GATE and mean LSTM QLIKE < mean rv20 QLIKE."""
    import numpy as np

    from lv import lstm

    keep = ("ratio", "qlike_lstm", "qlike_true", "qlike_rv20", "floor_ratio")
    seen = {v: {s: _debug_run(path(s), spec) for s in seen_seeds} for v, spec in variants.items()}
    mean = {v: float(np.mean([o["raw"]["ratio"] for o in runs.values()]))
            for v, runs in seen.items()}
    best = min(mean.values())
    chosen = next(v for v in variants if mean[v] <= best + TIE)
    fresh = {s: _debug_run(path(s), variants[chosen]) for s in fresh_seeds}  # drawn after choice
    f_ratio = float(np.mean([o["raw"]["ratio"] for o in fresh.values()]))
    f_lstm = float(np.mean([o["raw"]["lstm"] for o in fresh.values()]))
    f_rv20 = float(np.mean([o["raw"]["rv20"] for o in fresh.values()]))
    gate = bool(f_ratio <= GATE and f_lstm < f_rv20)
    adopted = chosen if gate or adopt_always else None
    means = {"ratio": round(f_ratio, 4), "qlike_lstm": round(f_lstm, 4),
             "qlike_rv20": round(f_rv20, 4),
             **{k: round(float(np.mean([o[k] for o in fresh.values()])), 4)
                for k in ("qlike_true", "floor_ratio")}}
    caps = {v: spec.get("max_epochs", lstm.MAX_EPOCHS) for v, spec in variants.items()}
    stops = {v: _stops({(s, yr): f for s, o in runs.items() for yr, f in o["fits"].items()},
                       caps[v]) for v, runs in seen.items()}

    def line(o):
        return ", ".join(f"{k} {o[k]}" for k in keep) + f", configs {o['configs']}"

    return {"chosen": chosen, "adopted": adopted, "json": {
        "seen": {v: {**{str(s): o["ratio"] for s, o in runs.items()}, "mean": round(mean[v], 4)}
                 for v, runs in seen.items()},
        "chosen": chosen,
        "fresh": {**{str(s): {k: o[k] for k in keep} for s, o in fresh.items()}, "mean": means},
        "gate": gate, "adopted": adopted, "stops": stops},
        "print": {
            f"stage {n} ({title}; seen seeds {list(seen_seeds)})": "\n" + "\n".join(
                f"  {v} seed {s}: {line(o)}" for v, runs in seen.items() for s, o in runs.items()),
            f"stage {n} seen mean ratio": {v: round(m, 4) for v, m in mean.items()},
            f"stage {n} stopping on seen paths (best epoch = restored weights)": "\n" + "\n".join(
                f"  {v} (cap {caps[v]}) {k}: {st}"
                for v, d in stops.items() for k, st in d.items()),
            f"stage {n} chosen (lowest mean ratio; within {TIE}: first of {list(variants)})":
                chosen,
            f"stage {n} fresh paths": "\n" + "\n".join(f"  seed {s}: {line(o)}"
                                                       for s, o in fresh.items()),
            f"stage {n} fresh means": means,
            f"stage {n} gate (mean ratio <= {GATE} and mean lstm qlike < mean rv20)": gate,
            f"stage {n} adopted" + (" (best found, regardless of gate)" if adopt_always else ""):
                adopted}}


REPORTS["lstm-debug"] = report_lstm_debug


B_DROPS = {"b_hist": ["vix", "iv30", "skew30"], "b_no_vix": ["vix"], "b_no_iv30": ["iv30"],
           "b_no_skew30": ["skew30"]}  # drop-input refits: B's inputs minus these columns


def _copy_test(y, f, iv, lags: int = 21) -> dict:
    """corr(log f, log iv), and OLS log y - log iv = a + b (log f - log iv) + e with the slope's
    Newey-West t (`lags`). b > 0 with t >= 2: f's departures from iv carry information."""
    import numpy as np

    from lv import score

    ly, lf, li = np.log(y), np.log(f), np.log(iv)
    X, Y = np.asarray(lf - li, float), np.asarray(ly - li, float)
    xc = X - X.mean()
    b = float(xc @ (Y - Y.mean()) / (xc @ xc))
    a = float(Y.mean() - b * X.mean())
    e = Y - a - b * X
    # Slope's influence terms x_c*e_t/mean(x_c^2) average exactly 0 under OLS; nw_t demeans its
    # input, so nw_t(b + influence) = b / (Newey-West standard error of b).
    t = score.nw_t(b + xc * e / np.mean(xc**2), lags)
    return {"corr_log": float(np.corrcoef(lf, li)[0, 1]), "a": a, "b": b, "b_nw_t": float(t),
            "n": len(X)}


def report_lstm_b(out_dir: Path) -> dict:
    """LSTM B (A's inputs plus log India VIX, log 30-day implied vol and 30-day skew, carried
    forward over gaps; rows from 2015), refit every January 2016-2020 with A's machinery, scored
    on 2017-2020 with DM t vs GJR, scaled implied and LSTM A; four drop-input refits; the copy
    test of B against the scaled 30-day implied vol."""
    import json
    import time

    import numpy as np
    import pandas as pd

    from lv import data, history, lstm, plots, rivals, score
    from lv.targets import rv21

    h = history.history()
    y = rv21(h["r"])
    svi = data.svi()
    x = lstm.option_inputs(h, data.market()["vix"], rivals.iv30(svi), rivals.skew30(svi))
    t0 = time.perf_counter()
    fc = daily_forecasts(h, svi)
    secs_ab = round(time.perf_counter() - t0)
    wfs, secs = {"lstm_b": fc.attrs["wf"]["lstm_b"]}, {}
    for name, cols in B_DROPS.items():
        t0 = time.perf_counter()
        wfs[name] = lstm.walk_forward(x.drop(columns=cols), y, A_YEARS)
        secs[name] = round(time.perf_counter() - t0)
    sb = score.scoreboard(fc, y, START, END, vs="gjr")
    for vs in ("iv30", "lstm_a"):
        sb[f"dm_t_vs_{vs}"] = score.scoreboard(fc, y, START, END, vs=vs)[f"dm_t_vs_{vs}"]
    assert sb["n"].iloc[0] == 927, sb["n"].iloc[0]
    rank = sb["qlike"].drop("iv30_raw").rank().astype(int)
    drop_sb = score.scoreboard(fc.assign(**{k: wfs[k].reindex(fc.index) for k in B_DROPS}), y,
                               START, END, vs="lstm_b")
    assert drop_sb["n"].iloc[0] == 927, drop_sb["n"].iloc[0]  # same days as the main scoreboard
    drop_sb = drop_sb.loc[["lstm_b", *B_DROPS], ["qlike", "rel_to_rv20", "dm_t_vs_lstm_b"]]
    d = scored_sample(fc, y)
    copy = _copy_test(d["y"], d["lstm_b"], d["iv30"])  # iv30 = the scaled rival column
    loss = pd.DataFrame({c: score.qlike(d["y"] ** 2, d[c] ** 2) for c in fc.columns}, index=d.index)
    by_year = loss.groupby(loss.index.year).mean()
    by_year.index.name = "year"
    crash = (loss.index >= "2020-02-15") & (loss.index <= "2020-05-01")
    ex = loss[~crash].mean()
    t = d["y"].mean()

    scored = lambda f: {yr: v for yr, v in f.items() if yr > A_YEARS[0]}  # noqa: E731

    def fitrows(fits):
        return {str(yr): {"hidden": f["config"][0], "lookback": f["config"][1],
                          "median_best_epoch": float(np.median(f["best_epoch"])),
                          "at_cap": sum(e == lstm.MAX_EPOCHS for e in f["epochs"]),
                          "seed_sd": r4(f["seed_sd"]), "n_train": f["n_train"],
                          "n_es": f["n_es"], "es_start": f"{f['es_start']:%Y-%m-%d}"}
                for yr, f in fits.items()}

    fits = {k: fitrows(w.attrs["fits"]) for k, w in wfs.items()}
    DOCS.mkdir(parents=True, exist_ok=True)
    (DOCS / "lstm_b.json").write_text(json.dumps({
        "dates": [f"{x:%Y-%m-%d}" for x in d.index], "rv21": pct(d["y"]),
        **{c: pct(d[c]) for c in ("lstm_b", "lstm_a", "gjr", "iv30")},
        "score": {c: {k: r4(v) for k, v in r.items()} for c, r in sb.iterrows()},
        "rank": rank.to_dict(),
        "qlike_by_year": {str(yr): {c: r4(v) for c, v in r.items()}
                          for yr, r in by_year.iterrows()},
        "drop": {c: {k: r4(v) for k, v in r.items()} for c, r in drop_sb.iterrows()},
        "copy": {k: (v if k == "n" else r4(v)) for k, v in copy.items()},
        "fits": fits["lstm_b"], "caps": _caps(scored(wfs["lstm_b"].attrs["fits"]), lstm.MAX_EPOCHS),
        "drop_fits": {k: fits[k] for k in B_DROPS},
        "filled": {str(k): v for k, v in x.attrs["filled"].items()},
        "longest_fill": x.attrs["longest_fill"],
    }), encoding="utf-8")

    labels = LABELS
    _plot_lstm_b(d, sb, drop_sb, labels, out_dir, plots)
    return {
        "inputs": list(x.columns),
        "rows": f"{x.index[0]:%Y-%m-%d} to {x.index[-1]:%Y-%m-%d}, {len(x)} days",
        "option days filled from the last known day, by year": "\n" + pd.DataFrame(
            x.attrs["filled"]).T.to_string(),
        "longest run of filled days": x.attrs["longest_fill"],
        "walk-forward time per fit (s; cached fits load in seconds)": {
            "lstm_a and lstm_b": secs_ab, **secs},
        "common sample": f"{len(d)} days, {d.index[0]:%Y-%m-%d} to {d.index[-1]:%Y-%m-%d}",
        "lstm_b missing 2017-20 (days)": int(fc["lstm_b"].loc[START:END].isna().sum()),
        "mean rv21": round(float(t), 4),
        "forecast mean / mean rv21": {c: round(float(d[c].mean() / t), 3) for c in fc.columns},
        "forecast mean / mean rv21, by year": "\n" + (
            d[list(fc.columns)].groupby(d.index.year).mean().div(
                d["y"].groupby(d.index.year).mean(), axis=0)).round(3).to_string(),
        "2020 peak, % a year (realised y and each forecast)": {
            c: round(100 * float(d.loc["2020", c].max()), 1) for c in ["y", *fc.columns]},
        "lstm_b range in 2017, % a year (min, max)": [
            round(100 * float(v), 2) for v in (d.loc["2017", "lstm_b"].min(),
                                               d.loc["2017", "lstm_b"].max())],
        "scoreboard (qlike: lower is better; dm_t > 0: loses to gjr / iv30 / lstm_a)": "\n"
        + sb.round(4).to_string(),
        "rank by qlike excluding iv30_raw (1 = best, of 7)": rank.to_dict(),
        "qlike by year (mean daily loss)": "\n" + by_year.round(4).to_string(),
        f"qlike excluding {int(crash.sum())} days 2020-02-15..2020-05-01 "
        f"(n {int((~crash).sum())})": "\n" + pd.DataFrame(
            {"qlike": ex, "rel_to_rv20": ex / ex["rv20"]}).round(4).to_string(),
        "drop-input refits (dm_t > 0: loses to full lstm_b)": "\n" + drop_sb.round(4).to_string(),
        "copy test (log rv21 - log iv30 = a + b (log lstm_b - log iv30); iv30 = scaled rival; "
        "slope t: Newey-West 21 lags)": {k: (v if k == "n" else round(v, 4))
                                         for k, v in copy.items()},
        "lstm_b fits by year (chosen config = hidden, look-back)": "\n" + "\n".join(
            f"  {yr}: {v}" for yr, v in fits["lstm_b"].items()),
        f"lstm_b stopping, scored years (best epoch = restored weights; cap {lstm.MAX_EPOCHS})":
        "\n" + "\n".join(f"  {k}: {v}" for k, v in _stops(
            scored(wfs["lstm_b"].attrs["fits"]), lstm.MAX_EPOCHS).items()),
        f"lstm_b runs at the {lstm.MAX_EPOCHS}-epoch cap per year and (hidden, look-back), of "
        f"{len(lstm.SEEDS)} seeds; best_at_cap = best pass was the last": "\n" + "\n".join(
            f"  {yr}: {v}" for yr, v in _caps(scored(wfs["lstm_b"].attrs["fits"]),
                                               lstm.MAX_EPOCHS).items()),
        "drop-input refits: configs chosen, median best epoch, runs at cap (scored years)": "\n"
        + "\n".join(f"  {k} {yr}: hidden {v['hidden']}, look-back {v['lookback']}, "
                    f"median best {v['median_best_epoch']}, at cap {v['at_cap']}"
                    for k in B_DROPS for yr, v in fits[k].items() if int(yr) > A_YEARS[0]),
    }


def _plot_lstm_b(d, sb, drop_sb, labels, out_dir, plots) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(d.index, 100 * d["y"], color=plots.TEXT, lw=2.4, label="Realised, next 21 days")
    ax.plot(d.index, 100 * d["iv30"], color=plots.SERIES[0], lw=1, label=labels["iv30"])
    ax.plot(d.index, 100 * d["lstm_b"], color=plots.SERIES[7], lw=1.4, label=labels["lstm_b"])
    ax.set_ylabel("Volatility, % a year")
    ax.set_title("LSTM B and the 30-day implied volatility against what NIFTY then did, 2017–2020")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    plots.save(fig, out_dir, "lstm_b_time")

    fig, ax = plt.subplots(figsize=(8, 3.4))
    s = drop_sb["qlike"].sort_values(ascending=False)
    ax.barh([labels[c] for c in s.index], s.values,
            color=[plots.SERIES[7] if c == "lstm_b" else plots.MUTED for c in s.index])
    for c, col in (("gjr", plots.SERIES[2]), ("lstm_a", plots.SERIES[4])):
        ax.axvline(sb.loc[c, "qlike"], color=col, lw=1.2, ls="--",
                   label=f"{labels[c]} {sb.loc[c, 'qlike']:.3f}")
    for i, v in enumerate(s.values):
        ax.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=9, color=plots.TEXT)
    ax.set_xlabel("Forecast error, QLIKE (lower is better)")
    ax.set_title("LSTM B refitted without each option input, 2017–2020")
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    ax.grid(axis="y", visible=False)
    plots.save(fig, out_dir, "lstm_b_drop")


REPORTS["lstm-b"] = report_lstm_b


def report_pricing(out_dir: Path) -> dict:
    """Each forecast's Black-76 price for the monthly book (ATM call and 95% put sold at every
    month-end 2017-20), against the market price (SVI implied vol) and the fair price (the
    volatility that followed). Sanity gate first; then the paired-by-month book error."""
    import json

    import pandas as pd

    from lv import data, history, plots, pricing, score

    h = history.history()
    svi = data.svi()
    fc = daily_forecasts(h, svi)
    opts = pricing.book_options(svi, h["close"], START, END)
    gaps = pricing.price_gaps(opts, fc, h["r"])

    # Gate first: iv30_raw reads the same surface at 30 days, so its ATM call must sit near market.
    atm = gaps[(gaps["source"] == "iv30_raw") & (gaps["kind"] == "call")]["gap_mkt"].dropna()
    gate = {"median_abs_atm_gap_iv30_raw": r4(atm.abs().median()), "limit": 0.15, "n": len(atm)}
    gate["pass"] = bool(atm.abs().median() <= gate["limit"])
    DOCS.mkdir(parents=True, exist_ok=True)
    if not gate["pass"]:
        (DOCS / "pricing.json").write_text(json.dumps({"gate": gate}), encoding="utf-8")
        raise RuntimeError(f"sanity gate failed: {gate}")

    # Common sample (P5): both legs priced by every lead forecast; no fill.
    lead = ["gjr", "iv30", "lstm_a"]
    px = gaps[gaps["source"].isin(lead)].pivot_table(index="date", columns=["source", "kind"],
                                                     values="price", dropna=False)
    months_all = pd.DatetimeIndex(sorted(opts["date"].unique()))
    ok = px.reindex(months_all).notna().all(axis=1)
    months, dropped = months_all[ok.values], months_all[~ok.values]
    n_options = int(2 * len(months))
    assert (len(months_all), len(months), n_options) == (47, 44, 88), (
        len(months_all), len(months), n_options)
    g = gaps[gaps["date"].isin(months)]
    excluded = {c: list(g[(g["source"] == c) & g["price"].isna()]["date"].unique())
                for c in fc.columns}
    excluded = {c: v for c, v in excluded.items() if v}
    assert not excluded, excluded  # P5: every forecast prices every common month
    srcs = list(fc.columns)
    crash = [d for d in (pd.Timestamp("2020-02-28"), pd.Timestamp("2020-03-31")) if d in months]

    def legs(src, col, kind, fn=lambda s: s):
        return float(fn(g[(g["source"] == src) & (g["kind"] == kind)][col]).mean())

    table, ex_crash = {}, {}
    for s in srcs:
        e = pricing.book_errors(g, s)
        assert len(e) == len(months), (s, len(e))
        table[s] = {
            "mean_gap_mkt_call": legs(s, "gap_mkt", "call"),
            "mean_gap_mkt_put": legs(s, "gap_mkt", "put"),
            "mean_abs_fair_call": legs(s, "gap_fair", "call", abs),
            "mean_abs_fair_put": legs(s, "gap_fair", "put", abs),
            "mean_e": float(e["e_src"].mean()), "mean_diff_vs_mkt": float(e["diff"].mean()),
            "t_vs_mkt": float(score.nw_t(e["diff"], lags=1)),
            "months_better": int((e["diff"] < 0).sum()),
        }
        for k in ("call", "put"):
            d = pricing.leg_errors(g, s, k)
            assert len(d) == len(months), (s, k, len(d))
            table[s].update({f"diff_vs_mkt_{k}": float(d.mean()),
                             f"t_vs_mkt_{k}": float(score.nw_t(d, lags=1)),
                             f"months_better_{k}": int((d < 0).sum())})
        if s in lead:
            x = e[~e.index.isin(crash)]
            ex_crash[s] = {"diff": float(x["diff"].mean()),
                           "t": float(score.nw_t(x["diff"], lags=1)), "n": len(x)}
    mkt_e = pricing.book_errors(g, "gjr")["e_mkt"]
    market = {"mean_e": float(mkt_e.mean()),
              "mean_gap_fair_call": legs("market", "gap_fair", "call"),
              "mean_gap_fair_put": legs("market", "gap_fair", "put")}
    for k in ("call", "put"):  # the market's own signed gap to fair, one value per sale month
        m = g[(g["source"] == "market") & (g["kind"] == k)].set_index("date")["gap_fair"]
        market[f"t_gap_fair_{k}"] = float(score.nw_t(m, lags=1))

    book = g.pivot_table(index="date", columns="source", values="price", aggfunc="sum")
    series = {"months": [f"{x:%Y-%m-%d}" for x in book.index],
              **{s: [round(float(v), 4) for v in book[s]] for s in ["market", "fair", *srcs]}}
    (DOCS / "pricing.json").write_text(json.dumps({
        "n_months_all": len(months_all), "n_months": len(months), "n_options": n_options,
        "dropped": [f"{x:%Y-%m-%d}" for x in dropped],
        "ex_crash": {"dropped": [f"{x:%Y-%m-%d}" for x in crash],
                                  **{s: {k: (v if k == "n" else r4(v)) for k, v in r.items()}
                                     for s, r in ex_crash.items()}},
        "gate": gate,
        "table": {s: {k: (int(v) if k.startswith("months_better") else r4(v)) for k, v in r.items()}
                  for s, r in table.items()},
        "market": {k: r4(v) for k, v in market.items()}, "series": series}), encoding="utf-8")

    _plot_pricing(table, market, book, out_dir, plots)
    t = pd.DataFrame(table).T
    return {
        "gate (median |iv30_raw ATM call gap to market|, % of F0; limit 0.15)": gate,
        "book months, common months, options": (len(months_all), len(months), n_options),
        "months dropped (a lead forecast missing)": [f"{x:%Y-%m-%d}" for x in dropped],
        "without the crash months (iv30, GJR, LSTM A): diff vs market, NW t, months": {
            "dropped": [f"{x:%Y-%m-%d}" for x in crash],
            **{s: {k: round(v, 4) for k, v in r.items()} for s, r in ex_crash.items()}},
        "market: mean book error, signed gap to fair per leg, NW t of each gap (% of F0)": {
            k: round(v, 4) for k, v in market.items()},
        "per source (gaps and errors in % of F0; t = NW, 1 lag, diff vs market)": "\n" + t.round(
            4).to_string(),
    }


def _plot_pricing(table, market, book, out_dir, plots) -> None:
    import matplotlib.pyplot as plt

    labels = {**LABELS, "market": "Market price", "fair": "Fair price"}
    colors = {"gjr": plots.SERIES[2], "iv30": plots.SERIES[0], "lstm_a": plots.SERIES[4]}
    s = sorted(table, key=lambda c: table[c]["mean_e"], reverse=True)
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(s) + 1.6))
    ax.scatter([table[c]["mean_e"] for c in s], [labels[c] for c in s], s=70, zorder=3,
               color=[colors.get(c, plots.MUTED) for c in s])
    ax.axvline(market["mean_e"], color=plots.TEXT, lw=1.2, ls="--",
               label=f"Market price {market['mean_e']:.3f}")
    for i, c in enumerate(s):
        ax.text(table[c]["mean_e"] + 0.004, i + 0.22, f"{table[c]['mean_e']:.3f}", fontsize=9,
                color=plots.TEXT)
    ax.set_xlabel("Average miss against the fair price, call plus put, % of the forward price")
    ax.set_title("How far each price sits from the fair price, 2017–2020")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2))
    ax.grid(axis="y", visible=False)
    plots.save(fig, out_dir, "pricing_error")

    fig, ax = plt.subplots(figsize=(8, 4.2))
    for c, col in (("market", plots.TEXT), ("gjr", plots.SERIES[2]), ("iv30", plots.SERIES[0]),
                   ("lstm_a", plots.SERIES[4])):
        y = book[c] - book["fair"]
        ax.plot(book.index, y, color=col, lw=2 if c == "market" else 1.3, label=labels[c])
    ax.axhline(0, color=plots.MUTED, lw=1)
    ax.set_ylabel("Call plus put price minus fair price, % of the forward price")
    ax.set_title("Monthly book price against the fair price, 2017–2020")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    plots.save(fig, out_dir, "pricing_months")


REPORTS["pricing"] = report_pricing


def report_trade(out_dir: Path) -> dict:
    """Topic 5: the filtered NIFTY option books on 2017-20 (the book months, months out = 0),
    the A/B choice by after-cost profit of the median rule, and a rehearsal of the topic-6 tests."""
    import json

    import numpy as np
    import pandas as pd

    from lv import book, data, history, pipeline, plots

    h = history.history()
    svi = data.svi()
    fc = daily_forecasts(h, svi)
    close = data.market()["nifty"].dropna()
    bk = book.book(book.month_cases(svi, close, START, END))
    months = bk.index
    assert len(months) == 47, len(months)  # Task-1 gate: same 47 months as dhs/07
    assert months.isin(fc.index).all()
    win = fc.loc[POOL0:months[-1], ["lstm_a", "lstm_b", "rv20", "gjr"]]
    assert not win.isna().any().any(), win.isna().sum().to_dict()

    rets = np.log(close[close.index < data.CHECK_START]).diff()
    hist20 = np.sqrt((rets ** 2).rolling(20).mean() * 252).reindex(months)
    assert hist20.notna().all()
    bk_buy = book.book(book.month_cases(svi, close, START, END), side=1)
    old = DOCS / "trade.json"
    was = json.loads(old.read_text(encoding="utf-8")).get("chosen") if old.exists() else None

    def run(ch):
        return pipeline.run_book(bk, bk_buy, fc[["lstm_a", "lstm_b", "rv20", "gjr", "iv30_raw"]],
                                 months, POOL0, ch, extra={"dhs07": (bk["call_vol"] > hist20)
                                                           .astype(int)})

    res = run(was or "lstm_a")
    assert res["longest"] <= 5 and not len(res["left_out"]), "2017-20 gate: every gap filled"
    assert not any(res["no_ratio"].values()), res["no_ratio"]
    rules, summ, side_b = res["rules"], res["summ"], res["side_b"]
    months, filled, longest = res["months"], res["filled"], res["longest"]
    ratio, med, sig = res["ratio"], res["median"], res["signal"]
    sold = {k: summ[k]["traded"] for k in summ}
    KEEP_NUM = ("mean", "sd", "t", "pos", "worst", "fall", "mean_dated")

    a, b = rules["med_lstm_a"], rules["med_lstm_b"]
    q = json.loads((DOCS / "lstm_b.json").read_text())["score"]
    qa, qb = q["lstm_a"]["qlike"], q["lstm_b"]["qlike"]
    diff = float(a.mean() - b.mean())
    tie = abs(diff) <= 0.01
    if tie:
        chosen, by = ("lstm_a" if qa < qb else "lstm_b"), "qlike"
    else:
        chosen, by = ("lstm_a" if diff > 0 else "lstm_b"), "profit"
    # T6: the choice is written once and never changed
    assert was in (None, chosen), f"chosen changed from {was} to {chosen}; T6 forbids it"
    if chosen != (was or "lstm_a"):
        res = run(chosen)
    paired, rehearsal, j = res["paired"], res["tests"], res["json"]

    DOCS.mkdir(parents=True, exist_ok=True)
    (DOCS / "trade.json").write_text(json.dumps({
        "n_months": j["n_months"], "months": j["months"],
        "iv30_raw_filled": j["iv30_raw_filled"],
        "iv30_raw_longest_fill": j["iv30_raw_longest_fill"],
        "gate": {"n_months": len(months)},
        "rules": j["rules"],
        "paired": j["paired"],
        "chosen": chosen,
        "choice": {"mean_a": r4(a.mean()), "mean_b": r4(b.mean()), "diff": r4(diff),
                   "tie": bool(tie), "by": by, "qlike_a": qa, "qlike_b": qb},
        "rehearsal": j["rehearsal"],
        "side_b": j["side_b"],
        "series": j["series"]}, allow_nan=False), encoding="utf-8")

    _plot_trade(rules, ratio[chosen], med[chosen], sig[chosen], chosen, months, out_dir, plots)
    t = pd.DataFrame(summ).T.astype({c: float for c in KEEP_NUM})
    return {
        "book months (gate: 47)": len(months),
        "iv30_raw days carried forward": len(filled),
        "iv30_raw longest run carried forward (limit 5)": longest,
        "months sold per rule": sold,
        "per rule (net, % of F0 per month; t = NW, 1 lag; mean_dated = dated STT)":
            "\n" + t.round(4).to_string(),
        "worst month per rule": {k: v["worst_date"] for k, v in summ.items()},
        "choice": {"mean_a": round(float(a.mean()), 4), "mean_b": round(float(b.mean()), 4),
                   "diff": round(diff, 4), "tie": bool(tie), "by": by, "chosen": chosen},
        "paired": {k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in paired.items()},
        "rehearsal on the choosing period (not a verdict)": {
            k: (v if isinstance(v, bool) else r4(v)) for k, v in rehearsal.items()},
        "side b (buy below-median months, net)": {
            k: {"traded": v["traded"], "mean": round(v["mean"], 4),
                "t": None if v["t"] is None else round(v["t"], 4),
                "worst_date": v["worst_date"]}
            for k, v in side_b.items()},
    }


def _plot_trade(rules, ratio, med, sig, chosen, months, out_dir, plots) -> None:
    import matplotlib.pyplot as plt

    shown = (("every", "Sell every month", plots.MUTED),
             ("med_rv20", "Median rule, 20-day", plots.SERIES[2]),
             ("med_lstm_a", "Median rule, LSTM A", plots.SERIES[4]),
             ("med_lstm_b", "Median rule, LSTM B", plots.SERIES[0]))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for k, lab, col in shown:
        ax.plot(months, rules[k].cumsum(), color=col, lw=1.6, label=lab)
    ax.axhline(0, color=plots.MUTED, lw=1)
    ax.set_ylabel("Running sum of monthly profit after costs, % of the forward price")
    ax.set_title("Option book profit, 2017–2020")
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    plots.save(fig, out_dir, "trade_cumulative")

    r = ratio.reindex(months)
    sold = sig.reindex(months) == 1
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(months, r, color=plots.SERIES[0], lw=1.6, label=f"Implied ÷ {LABELS[chosen]} forecast")
    ax.plot(months, med, color=plots.TEXT, lw=1.2, ls="--", label="Its median so far")
    ax.scatter(months[sold.values], r[sold.values], color=plots.SERIES[1], s=36, zorder=3,
               label="Sold that month")
    ax.set_ylabel("Implied volatility divided by the forecast")
    ax.set_title(f"When the filter sold: {LABELS[chosen]}, month-ends 2017–2020")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    plots.save(fig, out_dir, "trade_ratio")


REPORTS["trade"] = report_trade


CHECK = Path("runs/check.json")
CHECK_PINS = (*(f"src/lv/{m}.py" for m in (
    "book", "check", "cli", "data", "history", "lstm", "pipeline", "pricing", "reportkit",
    "reports", "rivals", "score", "targets", "trade")), "uv.lock")


def _cache_hits(x, y, years) -> dict:
    """Per year: LSTM fits already in the cache before walk_forward runs (of grid x seeds)."""
    from lv import lstm

    return {str(yr): sum((lstm.CACHE / f"{lstm._key(x, y, yr, hd, L, sd, lstm.MAX_EPOCHS,
                                                      lstm.PATIENCE)}.npz").exists()
                         for hd, L in lstm.GRID for sd in lstm.SEEDS) for yr in years}


def report_check(out_dir: Path, rehearse: bool = False, rule_path: Path = CHECK) -> dict:
    """Topic 6: the once-only check of the chosen LSTM median rule against the rv20 median rule on
    the 2021-2026 month-ends (rule in runs/check.json, pushed before the run; C1-C8). Claims the
    check first (pending -> running, pins verified), so nothing but the rule file and the pinned
    files is read before it; a crash leaves it running (C8). `rehearse`: the same code with no
    claim, the walled loaders and the 2017-2020 months; asserts topic 5's committed numbers and
    writes nothing."""
    import json

    import numpy as np
    import pandas as pd
    import torch

    from lv import book, check, data, history, lstm, pipeline, rivals, score, trade
    from lv.targets import rv21

    guard = None if rehearse else check.claim(rule_path, {k: Path(k) for k in CHECK_PINS})
    committed = json.loads((DOCS / "trade.json").read_text(encoding="utf-8"))
    chosen = committed["chosen"]  # never re-derived
    assert chosen == "lstm_a", "only LSTM A is refitted on the check path (C7)"
    assert guard is None or guard.get("chosen", chosen) == chosen

    h = history.history(guard)
    svi = data.svi(guard)
    mkt = data.market(guard)
    close = mkt["nifty"].dropna()
    iv = rivals.iv30(svi)
    start, end = (START, END) if rehearse else (data.CHECK_START, close.index[-1])
    years = range(A_YEARS[0], h.index[-1].year + 1)

    # C2: LSTM A. Years to 2020 are topic 5's fits on data before the wall (cache hits; they also
    # fill the median pool, C3); each later year is refitted on all data to the end of the year
    # before, same code and settings.
    old = h[h.index < data.CHECK_START]
    xy_old = (lstm.with_lr2(old[["r", "gap"]]), rv21(old["r"]))
    hits = _cache_hits(*xy_old, A_YEARS)
    wf = [lstm.walk_forward(*xy_old, A_YEARS)]
    new_years = [y for y in years if y > A_YEARS[-1]]
    if new_years:
        xy_new = (lstm.with_lr2(h[["r", "gap"]]), rv21(h["r"]))
        hits |= _cache_hits(*xy_new, new_years)
        wf.append(lstm.walk_forward(*xy_new, new_years))
    fits = {y: f for w in wf for y, f in w.attrs["fits"].items() if y >= pd.Timestamp(start).year}
    fc = rivals.rivals(years, hist=h, vix=mkt["vix"], iv=iv)
    fc["iv30_raw"] = iv.reindex(fc.index)
    fc["lstm_a"] = pd.concat(wf).reindex(fc.index)

    # C1: month-ends whose monthly 20-45-day expiry settles on or before the last close.
    cases = [c for c in book.month_cases(svi, close, start, end, guard=guard)
             if c["expiry"] <= close.index[-1]]
    bk, bk_buy = book.book(cases), book.book(cases, side=1)
    res = pipeline.run_book(bk, bk_buy, fc[["lstm_a", "rv20", "gjr", "iv30_raw"]], bk.index,
                            POOL0, chosen)
    j = json.loads(json.dumps(res["json"]))
    # Record only: the 2016-20 pool at topic 5's 47 months, as committed in trade.json.
    cm = pd.DatetimeIndex(committed["series"]["months"])
    pool = {f: {"ratio": [r4(v) for v in res["ratio"][f].reindex(cm)]
                == committed["series"]["ratio"][f],
                "median": [r4(v) for v in trade.median_signal(res["ratio"][f], cm, POOL0,
                                                              with_median=True)[1]]
                == committed["series"]["median"][f]} for f in ("lstm_a", "rv20")}
    t, s = res["tests"], res["summ"][f"med_{chosen}"]
    verdict = {**{k: (v if isinstance(v, bool) else r4(v)) for k, v in t.items()},
               "limit": r4(24 * s["mean"]), "reopens": t["p_pass"] and t["t_pass"]
               and t["fall_pass"]}
    sb = score.scoreboard(fc[["lstm_a", "gjr", "iv30", "rv20"]], rv21(h["r"]), start, end)
    out = {"chosen": chosen, "period": [f"{pd.Timestamp(start):%Y-%m-%d}",
                                        f"{pd.Timestamp(end):%Y-%m-%d}"],
           **j, "verdict": verdict,
           "verdict_dated": {k: (v if isinstance(v, bool) else r4(v))
                             for k, v in res["tests_dated"].items()},
           "iv30_raw_left_out": [f"{x:%Y-%m-%d}" for x in res["left_out"]],
           "no_ratio": res["no_ratio"],
           "score": {c: {k: r4(v) for k, v in row.items()} for c, row in sb.T.to_dict().items()},
           "pool_2016_20_equals_topic5": all(all(v.values()) for v in pool.values()),
           "pool_2016_20_detail": pool,
           "coverage": {"history_last": f"{h.index[-1]:%Y-%m-%d}",
                        "close_last": f"{close.index[-1]:%Y-%m-%d}",
                        "svi_last": f"{svi['date'].max():%Y-%m-%d}",
                        "vix_last": f"{mkt['vix'].dropna().index[-1]:%Y-%m-%d}",
                        "forecast_years": list(years)},
           "versions": {"python": sys.version, "torch": torch.__version__,
                        "numpy": np.__version__, "pandas": pd.__version__},
           "lstm_cache_hits_of": len(lstm.GRID) * len(lstm.SEEDS), "lstm_cache_hits": hits,
           "fits": {"stops": _stops(fits, lstm.MAX_EPOCHS), "caps": _caps(fits, lstm.MAX_EPOCHS),
                    "config": {str(y): list(f["config"]) for y, f in fits.items()}}}

    out["iv30_raw_longest_gap"] = out.pop("iv30_raw_longest_fill")  # check.json name
    json.dumps(out, allow_nan=False)  # NaN/inf fail here, in both modes, before any write
    if rehearse:  # Step 2: the shared code reproduces topic 5 exactly
        assert j["months"] == committed["months"] and len(j["months"]) == 47
        for k in ("iv30_raw_filled", "iv30_raw_longest_fill", "rehearsal"):
            assert j[k] == committed[k], k
        for k, v in j["rules"].items():
            assert v == committed["rules"][k], k
            assert j["series"]["net"][k] == committed["series"]["net"][k], k
        for k in ("ratio", "signal", "median"):
            for f in j["series"][k]:
                assert j["series"][k][f] == committed["series"][k][f], (k, f)
        for k, v in j["paired"].items():
            assert v == committed["paired"][k], k
        assert j["side_b"] == {"buy_lstm_a": committed["side_b"]["buy_lstm_a"]}
    else:
        DOCS.mkdir(parents=True, exist_ok=True)
        tmp = DOCS / "check.json.tmp"  # atomic: a crash never leaves half a file (C8)
        tmp.write_text(json.dumps(out, allow_nan=False), encoding="utf-8")
        os.replace(tmp, DOCS / "check.json")
        guard.update({"status": "done", "results": {"verdict": verdict,
                                                    "verdict_dated": out["verdict_dated"],
                                                    "months": [j["months"][0], j["months"][-1]],
                                                    "n_months": j["n_months"]}})
        check._save(rule_path, guard)

    summ = pd.DataFrame(res["summ"]).T[["traded", "mean", "t", "fall", "mean_dated"]]
    return {
        "mode": "rehearsal on 2017-2020 (no claim, nothing written)" if rehearse
        else "the once-only check",
        "book months (C1, printed not asserted)": f"{j['n_months']}: {j['months'][0]} to "
        f"{j['months'][-1]}",
        "iv30_raw carried forward (C4, max 5 days)": out["iv30_raw_filled"],
        "iv30_raw longest gap": out["iv30_raw_longest_gap"],
        "data coverage (record)": out["coverage"],
        "2016-20 pool equals topic 5 (record)": out["pool_2016_20_equals_topic5"],
        "LSTM fits already cached, per year (of 80)": hits,
        "versions": out["versions"],
        "iv30_raw days left out of the pool (C4)": out["iv30_raw_left_out"],
        "month-ends out for no ratio (C4)": out["no_ratio"],
        "LSTM A fits (C2)": out["fits"]["stops"],
        "LSTM A config per year": out["fits"]["config"],
        "per rule (net, % of F0 per month; t = NW, 1 lag; mean_dated = dated STT)":
            "\n" + summ.astype(float).round(4).to_string(),
        f"verdict (C5): med_{chosen} vs med_rv20": verdict,
        "beside: same tests at each trade's own day's STT (C6)": out["verdict_dated"],
        "beside: side b, bought below-median months": j["side_b"],
        "beside: forecast scores (C7)": "\n" + sb.round(4).to_string(),
        "pins (sha256 of the bytes this run used)": {k: check.sha(Path(k)) for k in CHECK_PINS},
    }


REPORTS["check"] = report_check
