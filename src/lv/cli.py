"""Command line: `lv report <topic>` builds a topic's charts and prints its numbers.

Adapted from deep-hedging's dh/cli.py.
"""

import argparse
from pathlib import Path

OUT = Path("out")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="lv", description="LSTM volatility")
    sub = parser.add_subparsers(dest="cmd", required=True)
    rep = sub.add_parser("report", help="build a topic's charts and print its numbers")
    rep.add_argument("topic")
    rep.add_argument("--rehearse", action="store_true",
                     help="check only: run on 2017-2020 with no claim and write nothing")
    args = parser.parse_args(argv)

    from lv import plots, reports

    if args.topic not in reports.REPORTS:
        topics = ", ".join(reports.REPORTS) or "none yet"
        parser.error(f"unknown topic {args.topic!r}; topics: {topics}")
    plots.style()
    kw = {"rehearse": True} if args.rehearse else {}
    for key, value in reports.REPORTS[args.topic](OUT, **kw).items():
        print(f"{key}: {value}")
    print(f"charts -> {OUT.resolve()}")
    return 0
