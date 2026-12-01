"""Write docs/data/verdict.json and draw the README chart (out/verdict.png and .gif, copied to
docs/img/) from the committed results of topics 5 and 6."""

import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lv import plots
from lv.verdict import verdict


def main() -> None:
    docs = Path("docs")
    v = verdict(docs / "data")
    (docs / "data" / "verdict.json").write_text(json.dumps(v, indent=1) + "\n", encoding="utf-8")
    for p, b in v["books"].items():
        print(f"book mean {p}, % a month: " + ", ".join(f"{r} {m:+.4f}" for r, m in b.items()))
    for key, g in v["gaps"].items():
        print(f"LSTM A filter {key}: {len(v['months'])} months, mean {g['mean']:+.4f}% a month, "
              f"total {g['total']:+.2f}%, ahead/behind/level "
              f"{g['ahead']}/{g['behind']}/{g['level']} of {len(v['months'])}, "
              f"worst {g['worst']['month']} {g['worst']['value']:+.3f}, "
              f"best {g['best']['month']} {g['best']['value']:+.3f}")
        for lab, s in g["stretches"].items():
            print(f"  {lab}: {s['n']} months, sum {s['sum']:+.2f}%, mean {s['mean']:+.4f}")
    for p, t in v["forecast"].items():
        print(f"QLIKE {p}: " + ", ".join(f"{k} {r['qlike']:.4f} (rank {r['rank']}, DM t vs iv30 "
              f"{'n/a' if r['dm_t_vs_iv30'] is None else format(r['dm_t_vs_iv30'], '+.2f')})"
              for k, r in t.items()))

    x = pd.to_datetime([m + "-01" for m in v["months"]])
    plots.style()
    fig, ax = plt.subplots(figsize=(8.6, 4.4), dpi=220)  # PNG about 1,700 px wide
    ax.axvspan(pd.Timestamp("2021-01-01"), x[-1], color=plots.MUTED, alpha=0.12, lw=0)
    ax.text(pd.Timestamp("2021-02-01"), 0.02, "once-only check", color=plots.MUTED, fontsize=8,
            transform=ax.get_xaxis_transform())
    for key, lab, col in (("vs_every", "LSTM A filter minus sell every month", plots.SERIES[4]),
                          ("vs_rv20", "LSTM A filter minus 20-day rule", plots.SERIES[2])):
        run = np.array(v["gaps"][key]["running"])
        ax.plot(x, run, color=col, lw=2, label=lab)
        plots.label_line_end(ax, x[-1], run[-1], f"{run[-1]:+.1f}", col)
    ax.axhline(0, color=plots.MUTED, lw=1)
    ax.set_ylabel("Running total of monthly gap,\n% of the forward price")
    ax.set_title("Option book: LSTM A filter against two rivals, 2017 to 2026")
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.1), fontsize=8)
    print(plots.save(fig, Path("out"), "verdict"))
    for ext in ("png", "gif"):
        shutil.copy(f"out/verdict.{ext}", docs / "img" / f"verdict.{ext}")


if __name__ == "__main__":
    main()
