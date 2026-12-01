# LSTM volatility

[![CI](https://github.com/Dhirajdas18/lstm-volatility/actions/workflows/ci.yml/badge.svg)](https://github.com/Dhirajdas18/lstm-volatility/actions/workflows/ci.yml)
[![Lab](https://img.shields.io/badge/lab-live-2a78d6)](https://dhirajdas18.github.io/lstm-volatility/)

An LSTM that forecasts NIFTY volatility over the next 21 trading days, scored out of sample against
HAR, GARCH, India VIX and option-implied volatility. NIFTY history runs from 2008: Yahoo opens and closes matched NSE's own
files (2012-03 to 12) and the NSE archive (2013) to about 1e-8. Highs and lows are not used, because
one day (2012-05-31) was off by 0.5% against NSE; only derived results are committed, never the raw NSE data.

**Live lab: [dhirajdas18.github.io/lstm-volatility](https://dhirajdas18.github.io/lstm-volatility/)**: browse each finding's interactive chart and numbers.

## Features

- [x] 1. NIFTY history and the 21-day realised-volatility target
- [x] 2. Rival forecasts: 20-day volatility, HAR, GJR-GARCH, India VIX, implied volatility
- [x] 3. Scoring: QLIKE and the Diebold-Mariano test on a common sample
- [ ] 4. The LSTM forecaster, fitted yearly walk-forward
- [ ] 5. LSTM against the rivals on 2017-2020
- [ ] 6. Trading on implied versus forecast volatility, measured through option pricing
- [ ] 7. The final check on 2021 onward, run once

## Findings

### 1. In 2017–2020, the COVID crash included, GJR-GARCH beat the market's own implied volatility

<a href="docs/img/rivals_time.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/rivals_time.png"><img src="docs/img/rivals_time.gif" alt="NIFTY's realised volatility over the next 21 days in black against five forecasts, 2017 to 2020: 20-day, HAR, GJR-GARCH, India VIX and 30-day implied volatility, plus the implied volatility without its scale factor" width="720"></picture></a>

<a href="docs/img/rivals_score.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/rivals_score.png"><img src="docs/img/rivals_score.gif" alt="Forecast error of each forecast against the 20-day forecast's, 2017 to 2020: GJR-GARCH 0.76, implied unscaled 0.95, 20-day 1.00, India VIX 1.02, HAR 1.02, 30-day implied 1.03" width="720"></picture></a>

Each day from 2017 to 2020, five forecasts of NIFTY's volatility over the next 21 trading days are scored
against what happened (the annualised volatility of the next 21 close-to-close returns). The 20-day forecast is the last 20 days'
volatility. HAR is a regression on the day's, week's and month's squared returns. GJR-GARCH uses t errors on
the returns. India VIX and the 30-day at-the-money implied volatility (from the implied-vol-surface table) are each multiplied by
a scale factor. All models are refitted each January on data up to the year before, with
the last 21 days left out (no fit sees its own forecast year); NIFTY's history starts in 2008. Error is QLIKE on variance, and
differences are tested with Diebold–Mariano, a Newey–West t on the daily loss differences (21 lags). Only the 929
days where every forecast and the realised value exist count (the implied volatility has
no reading on 38 days). This differs from 2021–2026 in
[implied-vol-surface](https://github.com/Dhirajdas18/implied-vol-surface), where implied volatility beat the 20-day and GARCH
forecasts: this window holds a crash, and the scale factors were fitted in calm years.

- **GJR-GARCH had the smallest error, but no gap is clear.** QLIKE 0.411 against 0.539 for the 20-day forecast (0.76 times), 0.548 for India VIX, 0.549 for HAR and 0.556 for scaled implied volatility. Against scaled implied volatility, Diebold–Mariano t is −0.90 for GJR, −0.53 for VIX, −0.17 for the 20-day and −0.04 for HAR; none is near 2.
- **The crash decides it.** Error by year, GJR against scaled implied volatility: 2017 0.283 against 0.125, 2018 0.194 against 0.141, 2019 0.142 against 0.203, 2020 1.038 against 1.777. Without 2020-02-15 to 2020-05-01 (48 days), QLIKE is GJR 0.222, VIX 0.235, scaled implied 0.236, unscaled implied 0.230, 20-day 0.265, HAR 0.354.
- **The scale factor hurt in 2020.** The VIX factor was 0.906, 0.874, 0.868 and 0.857 for 2017 to 2020, the implied one 1.011, 0.970, 0.966 and 0.950. Unscaled implied volatility (shown for reference, not a rival later) scores 0.514 (0.95 times the 20-day), against 0.556 scaled; its 2020 error is 1.608 against 1.777.
- **HAR and GJR run high.** Their forecasts average 1.256 and 1.150 times the realised mean of 15.2% a year, since they are fitted from 2008 (volatility over their fit period averages 20.6% to 18.3% by year, against 9.0% to 14.3% in the year before); the 20-day forecast averages 0.989, India VIX 1.028, scaled implied 1.032.
- **NIFTY history from 2008 passed its checks.** Yahoo opens and closes match the NSE archive on 246 days in 2013 to 4e-8 and NSE's own files on 202 days in 2012-03 to 12 to 4e-8; highs differ by up to 0.51% on one day (2012-05-31), so highs and lows are not used and the high–low range input is dropped. Four NSE days in 2012 are missing from Yahoo, giving two-day returns.

## Quick start

```bash
uv sync
uv run lv report rivals         # topics: rivals
uv run python scripts/build_site.py
uv run pytest
```

Data is read locally and never committed: set `LV_LAKE_DIR` to the NSE lake folder (daily index OHLC and
`market.parquet`) and `LV_IV_DIR` to the implied-vol-surface checkout (default
`~/quant-learn/implied-vol-surface`).

## Design

- `src/lv/data.py`: loaders for NIFTY OHLC, close and India VIX, and the SVI table, each cut off before 2021-01-01.
- `src/lv/history.py`: NIFTY daily history from 2008 (the lake from 2013, Yahoo before it once it matches NSE's files).
- `src/lv/targets.py`: the 21-day realised-volatility target and its window end.
- `src/lv/rivals.py`: the five yearly walk-forward forecasts (20-day, HAR, GJR-GARCH, India VIX, 30-day implied).
- `src/lv/score.py`: QLIKE, the Newey–West t and the common-sample scoreboard.
- `src/lv/reports.py`: one report per topic, printing every number the README quotes.
- `src/lv/plots.py`: shared chart style, PNG and growth GIF writer.
- `src/lv/site.py`: builds the lab page from code and the committed `docs/data`.
- Conventions: every forecast is annualised volatility over the next 21 trading days, from data up to its date only; fits are yearly walk-forward with a 21-day purge.
- Data: NSE lake and implied-vol-surface, read locally; 2021 onward is held back for the final check.
- Charts: a growth GIF and a PNG per finding, plus an interactive chart in the lab.

Research only, not investment advice. MIT licence.
