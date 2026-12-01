"""Draw the README chart of the once-only check (out/check_cumulative.png and .gif) from the
committed docs/data/check.json. The check's report code is pinned, so its chart is drawn here."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lv import plots


def main() -> None:
    d = json.loads(Path("docs/data/check.json").read_text(encoding="utf-8"))
    months = pd.DatetimeIndex(d["series"]["months"])
    net = d["series"]["net"]
    plots.style()
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=220)  # PNG about 1,700 px wide
    shown = (("every", "Sell every month", "Every", plots.MUTED, "--"),
             ("med_rv20", "Median rule, 20-day", "20-day", plots.SERIES[2], "-"),
             ("med_lstm_a", "Median rule, LSTM A", "LSTM A", plots.SERIES[4], "-"))
    for k, lab, short, col, ls in shown:
        run = np.cumsum(net[k])
        ax.plot(months, run, color=col, lw=2.4 if k == "med_lstm_a" else 1.6, ls=ls, label=lab)
        plots.label_line_end(ax, months[-1], run[-1], short, col)
    ax.axhline(0, color=plots.MUTED, lw=1)
    ax.set_ylabel("Running sum of monthly profit after costs,\n% of the forward price")
    ax.set_title(f"Option book profit, {months[0]:%b %Y} to {months[-1]:%b %Y}")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    print(plots.save(fig, Path("out"), "check_cumulative"))


if __name__ == "__main__":
    main()
