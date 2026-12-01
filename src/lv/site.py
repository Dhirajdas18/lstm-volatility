"""The LSTM volatility lab: one static page built from code and the committed derived results
(docs/data), so the Pages build needs no raw data.

Adapted from deep-hedging's dh/site.py. Sections are added as topics ship.
"""

import datetime
import json
import re
from collections.abc import Callable
from pathlib import Path
from string import Template

from lv import plots
from lv.reportkit import LABELS

FONT = 'system-ui, -apple-system, "Segoe UI", Roboto, sans-serif'
ICON = (
    "data:image/svg+xml,%3Csvg xmlns=%22http://www.w3.org/2000/svg%22 viewBox=%220 0 16 16%22%3E"
    "%3Cpath d=%22M1 10c2-6 4-6 6 0s4 6 6 0M1 8h14%22 fill=%22none%22"
    " stroke=%22%232a78d6%22 stroke-width=%221.6%22 stroke-linecap=%22round%22/%3E"
    "%3C/svg%3E"
)
HERE = Path(__file__).parent
PAGE = Template((HERE / "page.html").read_text(encoding="utf-8"))
REPO = "https://github.com/Dhirajdas18/lstm-volatility"
RIVALS = Template((HERE / "rivals.html").read_text(encoding="utf-8"))
RIVALSJS = (HERE / "rivals.js").read_text(encoding="utf-8")
LSTMA = Template((HERE / "lstm_a.html").read_text(encoding="utf-8"))
LSTMAJS = (HERE / "lstm_a.js").read_text(encoding="utf-8")
LSTMB = Template((HERE / "lstm_b.html").read_text(encoding="utf-8"))
LSTMBJS = (HERE / "lstm_b.js").read_text(encoding="utf-8")
PRICING = Template((HERE / "pricing.html").read_text(encoding="utf-8"))
PRICINGJS = (HERE / "pricing.js").read_text(encoding="utf-8")
TRADE = Template((HERE / "trade.html").read_text(encoding="utf-8"))
TRADEJS = (HERE / "trade.js").read_text(encoding="utf-8")
CHECK = Template((HERE / "check.html").read_text(encoding="utf-8"))
CHECKJS = (HERE / "check.js").read_text(encoding="utf-8")
VERDICT = Template((HERE / "verdict.html").read_text(encoding="utf-8"))
VERDICTJS = (HERE / "verdict.js").read_text(encoding="utf-8")
RULES = {"every": "Sell every month", "med_lstm_a": "Median rule, LSTM A",
         "med_lstm_b": "Median rule, LSTM B", "med_rv20": "Median rule, 20-day",
         "med_gjr": "Median rule, GJR-GARCH (reference)",
         "simple_lstm_a": "Above 1, LSTM A (reference)",
         "simple_lstm_b": "Above 1, LSTM B (reference)",
         "dhs07": "Earlier simulator’s rule (reference)"}
DATA = Path("docs/data")
NAMES = LABELS
PICK = ' class="pick"'


def _load(name: str) -> dict | None:
    f = DATA / f"{name}.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def rivals_section() -> str:
    d = _load("rivals")
    if d is None:
        return '<p class="note">The rival forecasts are being scored.</p>'
    sc, yr = d["score"], d["qlike_by_year"]
    best = min((c for c in sc if c != "iv30_raw"), key=lambda c: sc[c]["qlike"])
    headline = (f"2017–2020 includes the COVID crash, and {NAMES[best]} had the smallest error "
                f"({sc[best]['rel_to_rv20']:.2f} times the 20-day forecast’s); the scaled 30-day "
                f"implied volatility came out at {sc['iv30']['rel_to_rv20']:.2f}.")
    t = lambda v: "—" if v is None else f"{v:+.2f}"  # noqa: E731
    rows = "".join(
        f'<tr><th scope="row"><span class="text">{NAMES[c]}</span></th><td>{r["qlike"]:.3f}</td>'
        f'<td>{r["rel_to_rv20"]:.2f}</td><td>{t(r["dm_t_vs_iv30"])}</td></tr>'
        for c, r in sc.items())
    years = list(yr)
    yearrows = "".join(
        f'<tr><th scope="row"><span class="text">{NAMES[c]}</span></th>'
        + "".join(f"<td>{yr[y][c]:.3f}</td>" for y in years) + "</tr>" for c in sc)
    opts = "".join(f'<option value="{c}"{" selected" if c == "gjr" else ""}>{NAMES[c]}</option>'
                   for c in sc)
    keys = ("dates", "rv21", *sc)
    return RIVALS.substitute(
        headline=headline, opts=opts, rows=rows, n=f"{sc['rv20']['n']:,.0f}", yearrows=yearrows,
        yearhead="".join(f'<th scope="col">{y}</th>' for y in years),
        data=json.dumps({k: d[k] for k in keys}), js=RIVALSJS)


def lstm_a_section() -> str:
    d, sim = _load("lstm_a"), _load("lstm_sim")
    if d is None or sim is None:
        return '<p class="note">LSTM A is being scored.</p>'
    sc, yr = d["score"], d["qlike_by_year"]
    a, g = sc["lstm_a"], sc["gjr"]
    headline = (f"LSTM A’s error was {a['rel_to_rv20']:.2f} times the 20-day forecast’s, against "
                f"{g['rel_to_rv20']:.2f} for GJR-GARCH (t {a['dm_t_vs_gjr']:+.2f} against GJR; "
                f"{a['dm_t_vs_iv30']:+.2f} against scaled implied).")
    g, dbg = sim["gate_of_record"], _load("lstm_debug")
    fresh = [v["ratio"] for k, v in dbg["stage3"]["fresh"].items() if k != "mean"]
    over = sorted((r for r in fresh if r > 1.10), reverse=True)
    r1 = dbg["confirm"]["20261203"]["ratio"]
    r2 = dbg["stage2"]["fresh"]["mean"]["ratio"]
    r3 = dbg["stage3"]["seen"]["V7"]["mean"]
    simnote = (
        "Before this run, the fitting was checked on simulated returns whose true volatility is "
        "known, and the pass rule changed after a failure. The first setup missed the check. "
        "Round 1 required each fresh simulated path to pass on its own, and the squared-return "
        f"input failed one ({r1:.4f}); the rule was then restated as the mean over 5 fresh paths, "
        f"and that setup failed it too (mean {r2:.4f}). Round 3 was set to adopt its winner "
        "whatever the result: twenty random starts, best on 8 seen paths at a mean of "
        f"{r3:.4f}. On {g['paths']} fresh paths its error averaged {g['mean_ratio']:.4f} times "
        "the true forecast’s (limit 1.10; a GARCH model refitted on the same paths scored "
        f"{g['mean_floor_ratio']:.4f}), but {len(over)} of the {g['paths']} paths were above "
        "1.10 on their own (" + " and ".join(f"{r:.4f}" for r in over) + ").")
    t = lambda v: "—" if v is None else f"{v:+.2f}"  # noqa: E731
    rows = "".join(
        f'<tr{PICK if c == "lstm_a" else ""}><th scope="row"><span class="text">{NAMES[c]}</span>'
        f'</th><td>{r["qlike"]:.3f}</td><td>{r["rel_to_rv20"]:.2f}</td>'
        f'<td>{t(r["dm_t_vs_gjr"])}</td><td>{t(r["dm_t_vs_iv30"])}</td></tr>'
        for c, r in sc.items())
    years = list(yr)
    yearrows = "".join(
        f'<tr><th scope="row"><span class="text">{NAMES[c]}</span></th>'
        + "".join(f"<td>{yr[y][c]:.3f}</td>" for y in years) + "</tr>" for c in sc)
    fitrows = "".join(
        f'<tr><th scope="row"><span class="text">{y}</span></th><td>{f["hidden"]}</td>'
        f'<td>{f["lookback"]}</td><td>{", ".join(map(str, f["epochs"]))}</td>'
        f'<td>{100 * f["seed_sd"]:.2f}</td></tr>' for y, f in d["fits"].items() if int(y) > 2016)
    opts = "".join(f'<option value="{c}"{" selected" if c == "gjr" else ""}>{NAMES[c]}</option>'
                   for c in sc if c != "lstm_a")
    keys = ("dates", "rv21", *sc)
    return LSTMA.substitute(
        headline=headline, simnote=simnote, opts=opts, rows=rows, n=f"{a['n']:,.0f}",
        yearrows=yearrows, yearhead="".join(f'<th scope="col">{y}</th>' for y in years),
        fitrows=fitrows, data=json.dumps({k: d[k] for k in keys}), js=LSTMAJS)


def lstm_b_section() -> str:
    d = _load("lstm_b")
    if d is None:
        return '<p class="note">LSTM B is being scored.</p>'
    sc, cp = d["score"], d["copy"]
    b, rank = sc["lstm_b"], d["rank"]
    headline = (f"LSTM B’s error was {b['rel_to_rv20']:.2f} times the 20-day forecast’s, "
                f"ranking {rank['lstm_b']} of {len(rank)} forecasts "
                f"(t {b['dm_t_vs_gjr']:+.2f} against GJR; {b['dm_t_vs_iv30']:+.2f} against "
                f"scaled implied; {b['dm_t_vs_lstm_a']:+.2f} against LSTM A).")
    copynote = ("Does it just copy implied volatility? Over the 927 days, the logs of LSTM B and "
                f"the scaled 30-day implied volatility have a correlation of {cp['corr_log']:.2f}. "
                "Where B sits above or below implied, realised volatility moved "
                f"{cp['b']:.2f} times as far the same way (t {cp['b_nw_t']:+.2f}; 0 would mean "
                "B’s departures from implied carry no information, 1 that realised follows B).")
    t = lambda v: "—" if v is None else f"{v:+.2f}"  # noqa: E731
    rows = "".join(
        f'<tr{PICK if c == "lstm_b" else ""}><th scope="row"><span class="text">{NAMES[c]}</span>'
        f'</th><td>{r["qlike"]:.3f}</td><td>{r["rel_to_rv20"]:.2f}</td>'
        f'<td>{t(r["dm_t_vs_gjr"])}</td><td>{t(r["dm_t_vs_iv30"])}</td>'
        f'<td>{t(r["dm_t_vs_lstm_a"])}</td></tr>' for c, r in sc.items())
    droprows = "".join(
        f'<tr{PICK if c == "lstm_b" else ""}><th scope="row"><span class="text">{NAMES[c]}</span>'
        f'</th><td>{r["qlike"]:.3f}</td><td>{r["rel_to_rv20"]:.2f}</td>'
        f'<td>{t(r["dm_t_vs_lstm_b"] if c != "lstm_b" else None)}</td></tr>'
        for c, r in d["drop"].items())
    fitrows = "".join(
        f'<tr><th scope="row"><span class="text">{y}</span></th><td>{f["hidden"]}</td>'
        f'<td>{f["lookback"]}</td><td>{f["median_best_epoch"]:.0f}</td><td>{f["at_cap"]}</td>'
        f'<td>{100 * f["seed_sd"]:.2f}</td></tr>' for y, f in d["fits"].items() if int(y) > 2016)
    filled = {c: sum(v[c] for y, v in d["filled"].items() if int(y) > 2016)
              for c in ("iv30", "skew30")}
    opts = "".join(f'<option value="{c}"{" selected" if c == "iv30" else ""}>{NAMES[c]}</option>'
                   for c in ("iv30", "gjr", "lstm_a"))
    keys = ("dates", "rv21", "lstm_b", "lstm_a", "gjr", "iv30")
    return LSTMB.substitute(
        headline=headline, copynote=copynote, opts=opts, rows=rows, droprows=droprows,
        n=f"{b['n']:,.0f}", fitrows=fitrows,
        filled=(f"{filled['iv30']} days in 2017–2020 for implied volatility and "
                f"{filled['skew30']} for skew; at most {d['longest_fill']['iv30']} and "
                f"{d['longest_fill']['skew30']} in a row since 2015"),
        data=json.dumps({k: d[k] for k in keys}), js=LSTMBJS)


def pricing_section() -> str:
    d = _load("pricing")
    if d is None:
        return '<p class="note">The option-pricing error is being measured.</p>'
    tb, mk = d["table"], d["market"]
    lead = ("gjr", "iv30", "lstm_a")
    each = ", ".join(
        f"{NAMES[c]} (mean miss {tb[c]['mean_e']:.3f}%; call {tb[c]['diff_vs_mkt_call']:+.3f}, t "
        f"{tb[c]['t_vs_mkt_call']:+.2f}; put {tb[c]['diff_vs_mkt_put']:+.3f}, t "
        f"{tb[c]['t_vs_mkt_put']:+.2f})" for c in lead)
    headline = (f"The market’s call plus put missed the fair price by {mk['mean_e']:.3f}% of the "
                f"forward price on average. Scaled implied came closer, but on the put "
                f"leg: the fair price is one flat volatility with no skew, so the market’s skew "
                f"counts as a miss. Difference from the market per leg, in % of the forward price "
                f"(forecast’s miss minus the market’s; negative is closer): {each}.")
    rows = "".join(
        f'<tr><th scope="row"><span class="text">{NAMES[c]}</span></th><td>{r["mean_e"]:.3f}</td>'
        f'<td>{r["mean_diff_vs_mkt"]:+.3f}</td><td>{r["t_vs_mkt"]:+.2f}</td>'
        f'<td>{r["months_better"]} of {d["n_months"]}</td>'
        f'<td>{r["diff_vs_mkt_call"]:+.3f}</td><td>{r["t_vs_mkt_call"]:+.2f}</td>'
        f'<td>{r["diff_vs_mkt_put"]:+.3f}</td><td>{r["t_vs_mkt_put"]:+.2f}</td>'
        f'<td>{r["mean_gap_mkt_call"]:+.3f}</td>'
        f'<td>{r["mean_gap_mkt_put"]:+.3f}</td></tr>' for c, r in tb.items())
    opts = "".join(f'<option value="{c}"{" selected" if c == "iv30" else ""}>{NAMES[c]}</option>'
                   for c in lead)
    keys = ("months", "market", "fair", *lead)
    return PRICING.substitute(
        headline=headline, opts=opts, rows=rows, n=d["n_months"], opts_n=d["n_options"],
        mkt=f"{mk['mean_e']:.3f}", data=json.dumps({k: d["series"][k] for k in keys}), js=PRICINGJS)


def trade_section() -> str:
    d = _load("trade")
    if d is None:
        return '<p class="note">The option book is being run.</p>'
    ru, ch, re_, pa = d["rules"], d["choice"], d["rehearsal"], d["paired"]
    c = d["chosen"]
    ok = lambda b: "passed" if b else "failed"  # noqa: E731
    t2 = lambda v: "—" if v is None else f"{v:.2f}"  # noqa: E731
    ts = lambda v: "—" if v is None else f"{v:+.2f}"  # noqa: E731
    headline = (
        f"Chosen before the final check: {NAMES[c]}, by after-cost profit of its median rule "
        f"({ch['mean_a']:.4f}% of the forward price a month for LSTM A against {ch['mean_b']:.4f}% "
        f"for LSTM B; the gap’s t is {t2(pa['a_minus_b']['t'])}, not significant). "
        f"Months sold of {d['n_months']}: LSTM A {ru['med_lstm_a']['traded']}, LSTM B "
        f"{ru['med_lstm_b']['traded']}, 20-day {ru['med_rv20']['traded']}. A rehearsal of the "
        f"final check’s three tests on these same months (not the verdict): beat the 20-day "
        f"rule ({re_['diff_mean']:+.4f}, bootstrap p {re_['p']:.2f}) {ok(re_['p_pass'])}; own t "
        f"of 2 or more ({t2(re_['t'])}) {ok(re_['t_pass'])}; worst fall no deeper "
        f"than 24 months of its mean profit ({re_['fall']:.2f}) {ok(re_['fall_pass'])}.")
    rows = "".join(
        f'<tr{PICK if k == "med_" + c else ""}><th scope="row"><span class="text">{RULES[k]}'
        f'</span></th><td>{r["traded"]}</td><td>{r["mean"]:+.4f}</td><td>{ts(r["t"])}</td>'
        f'<td>{round(r["pos"] * r["n"])}</td><td>{r["worst"]:+.2f}</td><td>{r["fall"]:+.2f}</td>'
        f'<td>{r["mean_dated"]:+.4f}</td></tr>' for k, r in ru.items())
    fs = d["series"]["ratio"]
    opts = "".join(f'<option value="{f}"{" selected" if f == c else ""}>{NAMES[f]}</option>'
                   for f in fs)
    data = {**d["series"], "names": RULES, "chosen": c}
    return TRADE.substitute(headline=headline, rows=rows, n=d["n_months"], opts=opts,
                            data=json.dumps(data), js=TRADEJS)


def check_section() -> str:
    d = _load("check")
    if d is None:
        return '<p class="note">The once-only check on 2021–2026 has not run yet.</p>'
    v, vd, ru, sc = d["verdict"], d["verdict_dated"], d["rules"], d["score"]
    ok = lambda b: "pass" if b else "fail"  # noqa: E731
    a, first, last = ru["med_lstm_a"], d["months"][0], d["months"][-1]
    headline = (
        f"The filter is not adopted: it passed two of the three tests and failed the second, "
        f"its own t of {v['t']:.2f} being under 2. On the {d['n_months']} month-ends from {first} "
        f"to {last}, LSTM A’s median rule earned {a['mean']:+.4f}% of the forward price a month "
        f"and beat the 20-day rule by {v['diff_mean']:+.4f} (bootstrap p {v['p']:.4f}). "
        f"Beside the verdict, with each trade charged the tax of its own day, all three tests "
        f"pass (t {vd['t']:.2f}); the rule fixed before the run uses today’s rates, so this does "
        f"not change the verdict.")
    tests = (
        ("1. Beat the 20-day rule", "mean gap above 0, bootstrap p under 0.05",
         f"{v['diff_mean']:+.4f}, p {v['p']:.4f}", v["p_pass"],
         f"{vd['diff_mean']:+.4f}, p {vd['p']:.4f}", vd["p_pass"]),
        ("2. Own t", "Newey–West t of 2 or more", f"{v['t']:.2f}", v["t_pass"],
         f"{vd['t']:.2f}", vd["t_pass"]),
        ("3. Worst fall", f"no deeper than 24 months of its mean ({-v['limit']:.2f})",
         f"{v['fall']:.2f}", v["fall_pass"], f"{vd['fall']:.2f}", vd["fall_pass"]))
    test_rows = "".join(
        f'<tr><th scope="row"><span class="text">{n}</span></th><td><strong>{ok(p)}</strong></td>'
        f'<td>{m}</td><td>{need}</td><td>{md} ({ok(pd_)})</td></tr>'
        for n, need, m, p, md, pd_ in tests)
    ts = lambda v: "—" if v is None else f"{v:+.2f}"  # noqa: E731
    rows = "".join(
        f'<tr{PICK if k == "med_lstm_a" else ""}><th scope="row"><span class="text">{RULES[k]}'
        f'</span></th><td>{r["traded"]}</td><td>{r["mean"]:+.4f}</td><td>{ts(r["t"])}</td>'
        f'<td>{round(r["pos"] * r["n"])}</td><td>{r["worst"]:+.2f}</td><td>{r["fall"]:+.2f}</td>'
        f'<td>{r["mean_dated"]:+.4f}</td></tr>' for k, r in ru.items())
    scores = (
        f"Forecast error on {sc['rv20']['n']:,.0f} days of 2021–2026 (QLIKE, lower is better): "
        + ", ".join(f"{NAMES[c]} {sc[c]['qlike']:.4f}" for c in ("iv30", "gjr", "lstm_a", "rv20"))
        + ". LSTM A’s Diebold–Mariano t against scaled implied is "
        f"{ts(sc['lstm_a']['dm_t_vs_iv30'])}, so scaled implied volatility forecast better.")
    data = {"months": d["series"]["months"], "net": d["series"]["net"], "names": RULES}
    return CHECK.substitute(headline=headline, tests=test_rows, rows=rows, n=d["n_months"],
                            first=first, last=last, scores=scores, data=json.dumps(data),
                            js=CHECKJS)


def verdict_section() -> str:
    d = _load("verdict")
    if d is None:
        return '<p class="note">The verdict has not been put together yet.</p>'
    g, b, f = d["gaps"], d["books"], d["forecast"]
    ve, vr = g["vs_every"], g["vs_rv20"]
    st = ve["stretches"]
    first, last = d["months"][0], d["months"][-1]
    headline = (
        f"The filter does not make the option sale worth more than selling every month: over the "
        f"{len(d['months'])} month-ends from {first} to {last} LSTM A’s filter earned "
        f"{abs(ve['mean']):.4f}% of the forward price a month less than selling every month "
        f"({ve['total']:+.2f}% in all), and implied volatility stays the forecast. It beat the "
        f"20-day rule by {vr['total']:+.2f}% in all, almost all of "
        f"that in 2021–2026, when the 20-day rule "
        f"earned only {b['2021-2026']['med_rv20']:.4f} a month.")
    names = {"rv20": "20-day", "gjr": "GJR-GARCH", "iv30": "Scaled implied", "lstm_a": "LSTM A",
             "lstm_b": "LSTM B"}
    cell = lambda w, c: (  # noqa: E731
        "<td>—</td><td>—</td><td>—</td>" if c not in f[w] else
        f'<td>{f[w][c]["qlike"]:.4f}</td><td>'
        f'{"—" if f[w][c]["dm_t_vs_iv30"] is None else format(f[w][c]["dm_t_vs_iv30"], "+.2f")}'
        f'</td><td>{f[w][c]["rank"]}</td>')
    rows = "".join(
        f'<tr><th scope="row"><span class="text">{names[c]}</span></th>'
        f'{cell("2017-2020", c)}{cell("2021-2026", c)}</tr>'
        for c in ("iv30", "gjr", "lstm_a", "rv20", "lstm_b"))
    stretches = "Filter minus selling every month by stretch: " + "; ".join(
        f"{k} {v['sum']:+.2f}% over {v['n']} months" for k, v in st.items()) + (
        ". In the middle stretch the filter sold in every month, so it did exactly what selling "
        "every month did.")
    data = {"months": d["months"], "gaps": g, "zone": ["2021-01", last],
            "names": {"vs_every": "LSTM A filter minus sell every month",
                      "vs_rv20": "LSTM A filter minus 20-day rule"}}
    return VERDICT.substitute(headline=headline, rows=rows, stretches=stretches,
                              every=f"{ve['total']:+.1f}%", rv20=f"{vr['total']:+.1f}%",
                              data=json.dumps(data), js=VERDICTJS)


def method_section() -> str:
    return (HERE / "method.html").read_text(encoding="utf-8")


SECTIONS: list[tuple[str, str, Callable[[], str]]] = [
    ("Rival forecasts",
     "Five classic forecasts of NIFTY’s next 21 days of volatility, scored on 2017–2020. "
     "Research only, not investment advice.", rivals_section),
    ("LSTM A",
     "A small LSTM network that reads only NIFTY’s past returns and overnight gaps, refitted "
     "each January and scored against the rivals on 2017–2020.", lstm_a_section),
    ("LSTM B",
     "LSTM A plus three option-market inputs (India VIX, 30-day implied volatility and skew), "
     "refitted each January and scored on 2017–2020.", lstm_b_section),
    ("Option pricing",
     "What each forecast’s volatility would have charged for a NIFTY at-the-money call and a "
     "put struck 5% below the forward, against the market’s price and the fair price, "
     "month-ends 2017–2020.", pricing_section),
    ("Option book",
     "A NIFTY call and put sold and hedged each month-end of 2017–2020, sold only in months "
     "when implied volatility was rich against a forecast, and the choice between LSTM A and "
     "LSTM B by after-cost profit. Paper only.", trade_section),
    ("Once-only check",
     "The chosen rule run once on the 2021–2026 month-ends, under a rule fixed and committed "
     "before any 2021 data was read. Paper only.", check_section),
    ("Verdict",
     "The two results side by side: LSTM A’s filter against selling every month and against the "
     "20-day rule over 2017–2026, and the forecasts’ error in both windows. Paper only.",
     verdict_section),
    ("Method and caveats", "What the lab assumes, and what it leaves out.", method_section),
]


def _slug(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")


def build_html() -> str:
    parts, nav = [], []
    for title, blurb, make in SECTIONS:
        sid = _slug(title)
        nav.append(f'<li><a href="#{sid}">{title}</a></li>')
        body = make()
        parts.append(f'<section id="{sid}">\n<h2>{title}</h2>\n<p>{blurb}</p>\n{body}\n</section>')
    dk = plots.DARK
    s = plots.SERIES
    return PAGE.substitute(
        updated=datetime.date.today().strftime("%d %b %Y").lstrip("0"),
        icon=ICON,
        font=FONT,
        repo=REPO,
        surface=plots.SURFACE,
        text=plots.TEXT,
        text2=plots.TEXT_2,
        grid=plots.GRID,
        accent=s[0],
        accent2=s[1],
        green=s[2],
        violet=s[6],
        yellow=s[3],
        pink=s[4],
        red=s[7],
        muted=plots.MUTED,
        d_surface=dk[plots.SURFACE],
        d_text=dk[plots.TEXT],
        d_text2=dk[plots.TEXT_2],
        d_grid=dk[plots.GRID],
        d_accent=dk[s[0]],
        d_accent2=dk[s[1]],
        d_green=dk[s[2]],
        d_violet=dk[s[6]],
        d_yellow=dk[s[3]],
        d_pink=dk[s[4]],
        d_red=dk[s[7]],
        d_muted="#6b6a64",
        nav="\n".join(nav),
        sections="\n".join(parts),
    )
