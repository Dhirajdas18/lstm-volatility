# The once-only check: rule, fixed 2026-12-02 before any 2021 data is read

Question: does the chosen rule (LSTM A, sell when 30-day implied volatility divided by the forecast is above its median on earlier days) beat the same rule on the 20-day forecast, on the month-ends from 2021 on? It runs once. The numbers are in `check.json`; this file says the same in plain words.

**Chosen model:** LSTM A, as in `docs/data/trade.json`. It is never re-chosen. LSTM B is not refitted.

**Months:** month-ends from 2021-01 whose monthly option (20 to 45 days out) settles on or before the last NIFTY close in the data. A month whose listed expiry is after the last close is dropped even if a holiday moved settlement earlier. The count is printed (the design expects 70, 2021-01 to 2026-10).

**Forecasts:** LSTM A is refitted each year from 2021 with the same code and settings as topic 3 (inputs return, gap and squared-return; 4 size and look-back pairs, 20 random starts each, patience 50, 200-epoch cap), each year on all data to the end of the year before. The 20-day forecast and 30-day implied volatility are computed as before. The 2016 to 2020 values in the median pool are topic 5's cached walk-forward LSTM A forecasts; only 2021 onward is refitted. The run records whether those reproduce topic 5 and how many fits came from the cache.

**Median pool:** expanding from 2016-01-04, using only strictly earlier days. A gap in implied volatility is carried forward at most 5 trading days; a day still missing is left out of the pool, and a month-end with no ratio is not sold (counts as 0) for every rule that needs it.

**Costs:** today's rates for the verdict. Each trade charged the tax of its own day is shown beside it, not in the verdict.

**The three tests, all must hold for the question to reopen:**
1. The LSTM A median rule's monthly profit minus the 20-day median rule's has mean above 0 and a one-sided moving-block bootstrap p below 0.05 (3-month blocks, 10,000 draws, seed 20261201).
2. The LSTM A median rule's own Newey-West t (1 lag) is at least 2.
3. Its worst running fall, measured from the running high starting at the first month (not from zero), is no deeper than 24 times its own monthly mean profit, with that mean above 0.

All three hold: the question reopens. Otherwise it stays closed, and the measured difference is recorded.

**Beside, not in the verdict:** selling every month; the 20-day median rule alone; the bought book in below-median months for LSTM A; the dated-tax version; forecast scores on 2021 to 2026 days (QLIKE of LSTM A, GJR-GARCH, scaled implied and the 20-day forecast, with a Diebold-Mariano t against scaled implied, 21 lags).

**Data handling:** Diwali Muhurat sessions are dropped from the LSTM and rival history but kept in the book's close series, as in 2017 to 2020. NSE files are fetched with 5 tries (waits 0, 5, 15, 60, 180 seconds). The run records the last date of each data source and the library versions. No verdict is published if the data ends before the last month above or the 2016 to 2020 pool does not reproduce topic 5; the run reports that instead.

**Crash rule:** the run marks `check.json` as running before reading any 2021 data. A crash leaves it running; there is no automatic retry.

**Pins:** `check.json` holds the sha256 of these files, and the run refuses to start if any differs: `src/lv/book.py`, `src/lv/check.py`, `src/lv/cli.py`, `src/lv/data.py`, `src/lv/history.py`, `src/lv/lstm.py`, `src/lv/pipeline.py`, `src/lv/pricing.py`, `src/lv/reportkit.py`, `src/lv/reports.py`, `src/lv/rivals.py`, `src/lv/score.py`, `src/lv/targets.py`, `src/lv/trade.py` and `uv.lock`.

**Read or run but not pinned, and why:** `src/lv/__init__.py` (96 bytes, no numbers); `pyproject.toml` (dependency floors only; the resolved versions are pinned by `uv.lock` and recorded in the run); `docs/data/trade.json` (only `chosen` is used and it is asserted to be lstm_a; the 2016 to 2020 pool comparison against it is a record, not an input); cached LSTM fits (data, covered by the cache-hit counts and the pool reproduction boolean).

Paper only.
