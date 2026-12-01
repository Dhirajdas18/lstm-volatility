# LSTM volatility

[![CI](https://github.com/Dhirajdas18/lstm-volatility/actions/workflows/ci.yml/badge.svg)](https://github.com/Dhirajdas18/lstm-volatility/actions/workflows/ci.yml)
[![Lab](https://img.shields.io/badge/lab-live-2a78d6)](https://dhirajdas18.github.io/lstm-volatility/)

An LSTM that forecasts NIFTY volatility over the next 21 trading days, scored out of sample against
HAR, GARCH, India VIX and option-implied volatility. NIFTY history runs from 2013 (NSE archive). Yahoo ^NSEI
back to 2008 was tested and not used: its closes match the archive on 2013, but against NSE's own
2012 files one day's high and low (2012-05-31) differ by 0.5% and 0.2%, past the 0.5% / 0.05% limits; only derived results are committed, never the raw NSE data.

**Live lab: [dhirajdas18.github.io/lstm-volatility](https://dhirajdas18.github.io/lstm-volatility/)**: browse each finding's interactive chart and numbers.

## Features

- [ ] 1. NIFTY history and the 21-day realised-volatility target
- [ ] 2. Rival forecasts: 20-day volatility, HAR, GJR-GARCH, India VIX, implied volatility
- [ ] 3. Scoring: QLIKE and the Diebold-Mariano test on a common sample
- [ ] 4. The LSTM forecaster, fitted yearly walk-forward
- [ ] 5. LSTM against the rivals on 2017-2020
- [ ] 6. Trading on implied versus forecast volatility, measured through option pricing
- [ ] 7. The final check on 2021 onward, run once

## Quick start

```bash
uv sync
uv run lv report <topic>        # topics: none yet
uv run python scripts/build_site.py
uv run pytest
```

Data is read locally and never committed: set `LV_LAKE_DIR` to the NSE lake folder (daily index OHLC and
`market.parquet`) and `LV_IV_DIR` to the implied-vol-surface checkout (default
`~/quant-learn/implied-vol-surface`).

## Design

- `src/lv/data.py`: loaders for NIFTY OHLC, close and India VIX, and the SVI table, each cut off before 2021-01-01.
- `src/lv/reports.py`: one report per topic, printing every number the README quotes.
- `src/lv/plots.py`: shared chart style, PNG and growth GIF writer.
- `src/lv/site.py`: builds the lab page from code and the committed `docs/data`.
- Conventions: every forecast is annualised volatility over the next 21 trading days, from data up to its date only; fits are yearly walk-forward with a 21-day purge.
- Data: NSE lake and implied-vol-surface, read locally; 2021 onward is held back for the final check.
- Charts: a growth GIF and a PNG per finding, plus an interactive chart in the lab.

Research only, not investment advice. MIT licence.
