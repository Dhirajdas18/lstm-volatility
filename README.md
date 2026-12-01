# LSTM volatility

[![CI](https://github.com/Dhirajdas18/lstm-volatility/actions/workflows/ci.yml/badge.svg)](https://github.com/Dhirajdas18/lstm-volatility/actions/workflows/ci.yml)
[![Lab](https://img.shields.io/badge/lab-live-2a78d6)](https://dhirajdas18.github.io/lstm-volatility/)

An LSTM that forecasts NIFTY volatility over the next 21 trading days, scored out of sample against
HAR, GARCH, India VIX and option-implied volatility. NIFTY history runs from 2008: Yahoo opens and closes matched NSE's own
files (2012-03 to 12) and the NSE archive (2013) to about 4e-8. Highs and lows are not used, because
one day (2012-05-31) was off by 0.5% against NSE; only derived results are committed, never the raw NSE data.

**Live lab: [dhirajdas18.github.io/lstm-volatility](https://dhirajdas18.github.io/lstm-volatility/)**: browse each finding's interactive chart and numbers.

## Features

- [x] NIFTY history, the 21-day volatility target, and the five rival forecasts scored on 2017–2020
- [x] LSTM forecaster from price history only, fitted yearly walk-forward
- [ ] LSTM with option-market inputs (India VIX, implied volatility)
- [ ] Forecast error measured as a Black–Scholes option-pricing error
- [ ] Trading implied versus forecast volatility, and choosing the model
- [ ] The final check on 2021–2026, run once
- [ ] Verdict

## Findings

### 1. In 2017–2020, the COVID crash included, GJR-GARCH had the lowest error; only its lead over HAR is significant

<a href="docs/img/rivals_time.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/rivals_time.png"><img src="docs/img/rivals_time.gif" alt="NIFTY's realised volatility over the next 21 days in black against five forecasts, 2017 to 2020: 20-day, HAR, GJR-GARCH, India VIX and 30-day implied volatility, plus the implied volatility without its scale factor" width="720"></picture></a>

<a href="docs/img/rivals_score.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/rivals_score.png"><img src="docs/img/rivals_score.gif" alt="Forecast error of each forecast against the 20-day forecast's, 2017 to 2020: GJR-GARCH 0.76, implied unscaled 0.96, 20-day 1.00, India VIX 1.02, HAR 1.02, 30-day implied 1.03" width="720"></picture></a>

Each day from 2017 to 2020, five forecasts of NIFTY's volatility over the next 21 trading days are scored
against what happened (the annualised volatility of the next 21 close-to-close returns). The 20-day forecast is the last 20 days'
volatility. HAR is a regression on the day's, week's and month's squared returns. GJR-GARCH uses t errors on
the returns. India VIX and the 30-day at-the-money implied volatility (from the implied-vol-surface table) are each multiplied by
a scale factor. All models are refitted each January on data up to the year before, with
the last 21 days left out (no fit sees its own forecast year); NIFTY's history starts in 2008. Error is QLIKE on variance, and
differences are tested with Diebold–Mariano, a Newey–West t on the daily loss differences (21 lags). Only the 927
days where every forecast and the realised value exist count (the implied volatility has
no reading on 38 days). This differs from 2021–2026 in
[implied-vol-surface](https://github.com/Dhirajdas18/implied-vol-surface), where implied volatility beat the 20-day and GARCH
forecasts: this window holds a crash, and the scale factors were fitted in calm years.

- **GJR-GARCH had the smallest error, but beat only HAR clearly.** QLIKE 0.411 against 0.540 for the 20-day forecast (0.76 times), 0.548 for India VIX, 0.549 for HAR and 0.557 for scaled implied volatility. Diebold–Mariano t against GJR is 3.73 for HAR, 1.50 for the 20-day, 0.93 for VIX, 0.90 for scaled and 0.85 for unscaled implied volatility; only HAR's is above 2. Against unscaled implied volatility, GJR's t is −0.85; against scaled implied, every t lies between −1.05 and −0.05.
- **The crash decides it.** Error by year, GJR against scaled implied volatility: 2017 0.284 against 0.125, 2018 0.193 against 0.140, 2019 0.143 against 0.203, 2020 1.036 against 1.776. Without 2020-02-15 to 2020-05-01 (48 days), QLIKE is GJR 0.222, VIX 0.235, scaled implied 0.236, unscaled implied 0.231, 20-day 0.264, HAR 0.354.
- **The scale factor hurt in 2020.** The VIX factor was 0.906, 0.875, 0.869 and 0.857 for 2017 to 2020, the implied one 1.010, 0.970, 0.966 and 0.951. Unscaled implied volatility (shown for reference, not a rival later) scores 0.515 (0.96 times the 20-day), against 0.557 scaled; its 2020 error is 1.608 against 1.776.
- **HAR and GJR run high.** Their forecasts average 1.255 and 1.150 times the realised mean of 15.2% a year, since they are fitted from 2008 (volatility over their fit period averages 20.6% to 18.3% by year, against 9.0% to 14.3% in the year before); the 20-day forecast averages 0.989, India VIX 1.028, scaled implied 1.032.
- **NIFTY history from 2008 passed its checks.** Yahoo opens and closes match the NSE archive on 246 days in 2013 to 4e-8 and NSE's own files on 202 days in 2012-03 to 12 to 4e-8; highs differ by up to 0.51% on one day (2012-05-31), so highs and lows are not used and the high–low range input is dropped. Opens from 2008 to 2012-02 cannot be checked against NSE files (none exist before 2012-03); for those years only the share of opens equal to the previous close was checked: 2.71% of days, under the 5% limit.
- **The days match NSE's trading calendar.** Against NSE's own equity files (its bhavcopy archive to 2012, the lake from 2013), the history has every session except 18 of 3,197, whose next return spans two days: 6 Yahoo days in 2009–2012 and 12 lake days in 2013–2016 for which NSE publishes no index file. Three more 2012 days missing from Yahoo are filled from NSE's index files. The one-hour Diwali Muhurat sessions are left out (4 were in the lake: 2014-10-23, 2015-11-11, 2017-10-19, 2018-11-07); each of the 13 dates from 2008 to 2020 has an NSE session trading 12% to 30% of its neighbours' value.

### 2. LSTM A, from NIFTY's returns alone, had the largest error of all seven forecasts; its gaps to GJR and implied are not significant

<a href="docs/img/lstm_a_time.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/lstm_a_time.png"><img src="docs/img/lstm_a_time.gif" alt="NIFTY's realised volatility over the next 21 days in black against LSTM A and GJR-GARCH, 2017 to 2020; in the March 2020 crash LSTM A peaks near 38% a year while realised volatility reaches 88%" width="720"></picture></a>

<a href="docs/img/lstm_a_score.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/lstm_a_score.png"><img src="docs/img/lstm_a_score.gif" alt="Forecast error of each forecast against the 20-day forecast's, 2017 to 2020: GJR-GARCH 0.76, implied unscaled 0.96, 20-day 1.00, India VIX 1.02, HAR 1.02, 30-day implied 1.03, LSTM A 1.18" width="720"></picture></a>

LSTM A is a one-layer LSTM (a network that reads a sequence of days and keeps a running summary of it) whose
inputs are NIFTY's daily close-to-close return and overnight gap only. It outputs the log variance of the next
21 days and is trained on QLIKE with Adam, stopping when the error on the last 20% of the fit rows has not improved
for 50 passes. Each January from 2016 to 2020 it is refitted on data up to the year before (2016 is a burn-in
year, never scored): four sizes (8 or 16 memory units, 20 or 60 days read) are each trained from five random
starts, the five forecasts are averaged, and the size with the lowest error on that last 20% is kept. The scaler
and the early-stopping rows both come from before the forecast year, with the 21-day purge of finding 1. It is
scored on the same 927 days as the rivals.

- **LSTM A had the largest error.** QLIKE 0.637, 1.18 times the 20-day forecast's, against GJR-GARCH 0.411 (0.76 times) and scaled implied 0.557. Diebold–Mariano t is +1.51 against GJR and +1.01 against scaled implied, both under 2, so neither gap is significant.
- **It missed its simulation check first.** On 4,000 simulated GJR-t days with the 2016 GJR parameters, its QLIKE on the last two years was 1.23 times the true GJR forecast's with a patience of 20 passes and 1.21 times with 50 (limit 1.10); the patience was raised once after the first miss and the limit was not changed. It still beat the 20-day forecast there (0.165 against 0.225), and its median distance from the true forecast was 4.5%. The kept weights came from a median pass of 22 at patience 20 and 24 at 50 across all 40 trained runs of each (20 and 26.5 for the chosen size), and no run reached the 200-pass cap, so stopping too early does not explain the miss. Its forecasts were too smooth: the day-to-day change in their log had a standard deviation of 0.0446 against 0.0530 for the true forecast (patience 50), and log LSTM volatility moved 0.88 for each 1 of log true volatility. Why is not yet known.
- **The crash and 2017 cost the most.** Error by year, LSTM A against GJR: 2017 0.398 against 0.284, 2018 0.201 against 0.193, 2019 0.153 against 0.143, 2020 1.815 against 1.036. Its 2020 forecasts averaged 0.63 times realised volatility and peaked at 38.4% a year, against a realised peak of 88.4% and GJR's 104.7%; in 2017 they averaged 1.65 times realised. Without 2020-02-15 to 2020-05-01 (48 days) its QLIKE is 0.275, 1.04 times the 20-day's, against GJR 0.222.
- **It lost to GJR on most days of every year.** LSTM A's daily loss was below GJR's on 7.3% of days in 2017, 47.1% in 2018, 46.1% in 2019 and 43.2% in 2020.
- **The larger network won each year, though the 200-pass cap stopped 16 of 20 smaller-network runs in 2018–19; the five starts sat 0.69 to 1.75 points apart.** 16 memory units were chosen for every year from 2016 to 2020, reading 60 days except in 2018 (20 days). In 2018 and 2019, 16 of the 20 runs of the 8-unit sizes (5, 3, 3 and 5 of 5 per size and year) reached the 200-pass cap before early stopping could act, so the size choice there is limited by the cap; no run reached the cap in 2017 or 2020, the two years that cost the most. The five starts' forecasts sat on average 0.69, 0.83, 1.42 and 1.75 points of volatility apart in 2017 to 2020. 4 of the 20 runs of the chosen sizes in 2017 to 2020 hit the 200-pass cap without stopping (22 of all 80 runs).

## Quick start

```bash
uv sync
uv run lv report rivals         # topics: rivals, lstm-sim, lstm-a
uv run lv report lstm-sim       # LSTM check on simulated returns: about 50 s
uv run lv report lstm-a         # LSTM A walk-forward: about 75 s on a 12-core Mac, seconds once cached
uv run python scripts/build_site.py
uv run pytest
```

Data is read locally and never committed: set `LV_LAKE_DIR` to the NSE lake folder (daily index OHLC and
`market.parquet`) and `LV_IV_DIR` to the implied-vol-surface checkout (default
`~/quant-learn/implied-vol-surface`).

## Design

- `src/lv/data.py`: loaders for NIFTY OHLC, close and India VIX, and the SVI table, each cut off before 2021-01-01.
- `src/lv/history.py`: NIFTY daily history from 2008 (the lake from 2013, Yahoo before it once it matches NSE's files), checked day by day against NSE's trading calendar, with Diwali Muhurat sessions left out.
- `src/lv/targets.py`: the 21-day realised-volatility target and its window end.
- `src/lv/rivals.py`: the five yearly walk-forward forecasts (20-day, HAR, GJR-GARCH, India VIX, 30-day implied).
- `src/lv/lstm.py`: LSTM A: windows, train-only scaler, purged early-stopping split, seeded training, and the yearly walk-forward over sizes and starts with an on-disk cache.
- `src/lv/score.py`: QLIKE, the Newey–West t and the common-sample scoreboard.
- `src/lv/testing.py`: a shared check that no forecast changes when data after its date changes.
- `src/lv/reports.py`: one report per topic, printing every number the README quotes.
- `src/lv/plots.py`: shared chart style, PNG and growth GIF writer.
- `src/lv/site.py`: builds the lab page from code and the committed `docs/data`.
- Conventions: every forecast is annualised volatility over the next 21 trading days, from data up to its date only; fits are yearly walk-forward with a 21-day purge.
- Data: NSE lake and implied-vol-surface, read locally; 2021 onward is held back for the final check.
- Charts: a growth GIF and a PNG per finding, plus an interactive chart in the lab.

Research only, not investment advice. MIT licence.
