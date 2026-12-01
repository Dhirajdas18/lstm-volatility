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
- [x] LSTM with option-market inputs (India VIX, implied volatility)
- [x] Forecast error measured as a Black–Scholes option-pricing error
- [x] Trading implied versus forecast volatility, and choosing the model
- [x] The final check on 2021–2026, run once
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

### 2. Refitted after its simulation check, LSTM A from NIFTY's returns alone came second to GJR-GARCH; neither gap to GJR nor to implied is significant

<a href="docs/img/lstm_a_time.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/lstm_a_time.png"><img src="docs/img/lstm_a_time.gif" alt="NIFTY's realised volatility over the next 21 days in black against LSTM A and GJR-GARCH, 2017 to 2020; in the March 2020 crash LSTM A peaks near 37% a year while realised volatility reaches 88%" width="720"></picture></a>

<a href="docs/img/lstm_a_score.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/lstm_a_score.png"><img src="docs/img/lstm_a_score.gif" alt="Forecast error of each forecast against the 20-day forecast's, 2017 to 2020: GJR-GARCH 0.76, implied unscaled 0.96, LSTM A 0.98, 20-day 1.00, India VIX 1.02, HAR 1.02, 30-day implied 1.03" width="720"></picture></a>

LSTM A is a one-layer LSTM (a network that reads a sequence of days and keeps a running summary of it) whose
inputs come from NIFTY's own history only: the daily close-to-close return, the overnight gap, and the log of the
squared return (the return's size on a log scale, which tames the fat tails). It outputs the log variance of the
next 21 days and is trained on QLIKE with Adam, stopping when the error on the last 20% of the fit rows has not
improved for 50 passes. Each January from 2016 to 2020 it is refitted on data up to the year before (2016 is a
burn-in year, never scored): four sizes (8 or 16 memory units, 20 or 60 days read) are each trained from twenty
random starts, the twenty forecasts are averaged, and the size with the lowest error on that last 20% is kept. The
scaler and the early-stopping rows both come from before the forecast year, with the 21-day purge of finding 1.
It is scored on the same 927 days as the rivals. The squared-return input and the twenty starts were chosen on
simulated returns only; no 2017–2020 result was looked at to choose them.

- **LSTM A came second of the six forecasts, behind GJR-GARCH.** QLIKE 0.526, 0.98 times the 20-day forecast's, against GJR-GARCH 0.411 (0.76 times), the 20-day 0.540 and scaled implied 0.557; only unscaled implied, shown for reference, also scored lower (0.515). Diebold–Mariano t is +1.26 against GJR and −0.23 against scaled implied, both under 2, so neither gap is significant.
- **The first run, kept for the record, scored worse and missed its simulation check.** With inputs return and gap only and five random starts, LSTM A scored QLIKE 0.637, 1.18 times the 20-day forecast's (t +1.51 against GJR, +1.01 against scaled implied); by year 0.398, 0.201, 0.153 and 1.815 for 2017 to 2020. On 4,000 simulated GJR-t days with the 2016 GJR parameters, that setup's QLIKE on the last two years was 1.23 times the true GJR forecast's at a patience of 20 passes and 1.21 times at 50 (limit 1.10); both reproduce on rerun. Three rounds of changes followed, judged on simulated data only, and the pass rule changed after a failure. Round 1 required each of two fresh paths to pass on its own; the squared-return input passed one (0.9773) and failed the other (1.1719). The rule was then restated as the mean over 5 fresh paths; the squared-return input failed that too (mean 1.1767). Round 3 compared it with longer training and with twenty starts on 8 seen paths (twenty starts best, mean 1.1307, itself above 1.10), and was set in advance to adopt the winner whatever the fresh result. The twenty-start LSTM with the squared-return input averaged 1.0488 times the true forecast's on 5 fresh paths, under the 1.10 limit, against 1.0128 for GJR-GARCH refitted each January on the same paths; 2 of the 5 paths were above 1.10 on their own (1.2557 and 1.2293). On the first simulated path it scores 1.07, and its forecasts move more like the truth there (day-to-day sd of log change 0.0518 against the true 0.0530, from 0.0446).
- **The crash and 2017 still cost the most.** Error by year, LSTM A against GJR: 2017 0.357 against 0.284, 2018 0.219 against 0.193, 2019 0.164 against 0.143, 2020 1.38 against 1.036. Its 2020 forecasts averaged 0.71 times realised volatility and peaked at 37.4% a year, against a realised peak of 88.4% and GJR's 104.7%; in 2017 they averaged 1.59 times realised. Without 2020-02-15 to 2020-05-01 (48 days) its QLIKE is 0.245, 0.93 times the 20-day's, against GJR 0.222.
- **It lost to GJR on most days in three of the four years.** LSTM A's daily loss was below GJR's on 11.6% of days in 2017, 40.4% in 2018, 25.7% in 2019 and 51.5% in 2020.
- **The larger network won each year, though the 200-pass cap stopped 41 of 80 smaller-network runs in 2018–19; the twenty starts sat 0.89 to 1.57 points apart.** 16 memory units were chosen for every year from 2016 to 2020, reading 60 days except in 2018 (20 days). In 2018 and 2019, 41 of the 80 runs of the 8-unit sizes (16, 9, 8 and 8 of 20 per size and year) reached the 200-pass cap before early stopping could act, 2 of them with their best pass at the cap; in 2017 none reached it and in 2020 one did. The twenty starts' forecasts sat on average 0.89, 1.33, 1.24 and 1.57 points of volatility apart in 2017 to 2020. 9 of the 80 runs of the chosen sizes in 2017 to 2020 hit the cap (53 of all 320 runs).

### 3. LSTM B, which also reads VIX, implied volatility and skew, came last of seven; it moves little with implied volatility, and no gap is significant

<a href="docs/img/lstm_b_time.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/lstm_b_time.png"><img src="docs/img/lstm_b_time.gif" alt="NIFTY's realised volatility over the next 21 days in black against LSTM B and the 30-day implied volatility, 2017 to 2020; LSTM B is flat near 16% a year through 2017 and peaks near 22% in the March 2020 crash while realised volatility reaches 88%" width="720"></picture></a>

<a href="docs/img/lstm_b_drop.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/lstm_b_drop.png"><img src="docs/img/lstm_b_drop.gif" alt="Forecast error of LSTM B and of LSTM B refitted without some of its inputs, 2017 to 2020: history only 0.668, LSTM B 0.831, without VIX 0.863, without implied 0.871, without skew 0.883; GJR-GARCH 0.411 and LSTM A 0.526 marked" width="720"></picture></a>

LSTM B is LSTM A with three more daily inputs from the option market: the log of India VIX, the log of the
30-day at-the-money implied volatility, and the 30-day skew (implied volatility 10% below the forward minus 10%
above it, so positive when downside options are dearer), all from the implied-vol-surface table. Option data
starts on 2015-01-02, so B's rows start there and the 2016 fit learns from 2015 alone. On days with no option
reading, the last known value is carried forward (never a later one): 15, 20, 3 and 0 days of implied volatility
and skew in 2017 to 2020, at most 5 in a row since 2015; VIX has no gaps. The training setup, sizes, twenty starts and
choice rule are LSTM A's, fixed before any of B's results were seen, and B is scored on the same 927 days. To
see what the option inputs add, B is refitted from scratch four more times: without all three (history only,
on B's 2015-on rows) and without each one in turn. A last check asks whether B just copies implied volatility:
the regression of log realised minus log implied on log B minus log implied (slope near 0: B's departures from
implied carry no information), with a Newey–West t (21 lags).

- **LSTM B came last of the seven forecasts.** QLIKE 0.831, 1.54 times the 20-day forecast's, against GJR-GARCH 0.411, LSTM A 0.526, the 20-day 0.540 and scaled implied 0.557. Diebold–Mariano t is +1.52 against GJR, +0.99 against scaled implied and +1.48 against LSTM A, all under 2, so no gap is significant.
- **No option input helped significantly; dropping all three scored lower.** Refitted without all three option inputs (history only, on B's 2015-on rows), QLIKE is 0.668 (t −1.76 against full B). Without VIX it is 0.863 (t +1.16), without implied volatility 0.871 (+1.51), without skew 0.883 (+0.48). Each single drop scored worse than full B and the history-only refit better, but none of these t reach 2.
- **B does not just copy implied volatility, and its departures from it carry no significant information.** The daily logs of B and scaled implied volatility have a correlation of 0.148. In the regression, the slope is 0.079 with t 0.98 (n 927).
- **2017 and the crash cost the most.** Error by year, LSTM B against GJR: 2017 0.529 against 0.284, 2018 0.166 against 0.193, 2019 0.180 against 0.143, 2020 2.475 against 1.036; 2018 is the one year B beat both GJR and LSTM A (0.219). Its 2017 forecasts stayed between 16.29% and 16.58% a year, 1.82 times realised on average; in the 2017 fit, trained on 328 days of 2015–16, the median start kept its weights from the first pass. In 2020 its forecasts averaged 0.56 times realised and peaked at 21.6% a year, against a realised peak of 88.4%. Without 2020-02-15 to 2020-05-01 (48 days) its QLIKE is 0.302, 1.14 times the 20-day's, against GJR 0.222.
- **B trained on far fewer days than A.** Training rows for 2017 to 2020 were 328, 486, 722 and 877, against 1,656 to 2,245 for LSTM A. The chosen size was 8 memory units reading 20 days in 2017 and 2019, and 16 reading 60 in 2018 and 2020. None of the 80 runs of the chosen sizes hit the 200-pass cap (4 of all 320 runs did); the median kept pass was 1, 53, 30.5 and 57.5 for 2017 to 2020.

### 4. Priced into NIFTY options, scaled implied volatility and India VIX came closer to the fair price than the market's, but only on the put leg, where the fair price has no skew; GJR-GARCH and LSTM A did not differ from the market

<a href="docs/img/pricing_error.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/pricing_error.png"><img src="docs/img/pricing_error.gif" alt="Average miss against the fair price, call plus put, in % of the forward price, 2017 to 2020: India VIX 0.855, 30-day implied 0.868, implied unscaled 0.911, LSTM A 0.959, GJR-GARCH 1.068, 20-day 1.081, LSTM B 1.129, HAR 1.198; the market price's miss is 1.024" width="720"></picture></a>

<a href="docs/img/pricing_months.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/pricing_months.png"><img src="docs/img/pricing_months.gif" alt="Monthly call plus put price minus the fair price, % of the forward price, 2017 to 2020, for the market, GJR-GARCH, 30-day implied and LSTM A; for options sold on 2020-02-28 the fair price is 15.55 against the market's 3.22 and the three forecasts' 2.71 to 4.12" width="720"></picture></a>

Each month-end from 2017 to 2020 an at-the-money call (struck at the forward) and a put struck 5% below the forward are priced with Black-76 (the option formula built on the forward price) at the SVI-fitted forward and expiry of that day, 20 to 45 days out, in % of the forward price so months compare. The **market price** uses the SVI implied volatility at the strike: the fitted surface stands in for the market, not a raw quote. The **forecast price** uses one flat volatility, the forecast made that day, for both options; the market price carries skew (the 5%-below put is priced at a higher volatility than the at-the-money call) and a flat volatility does not. The fair price is flat too, so it has no skew either, and the market's skew counts as a miss against it. The 21-day forecast is used unchanged for these 20 to 45-day expiries, and forecasts are annualised on 252 trading days but priced on calendar-time option lives, a further mismatch, not measured here, alongside the 21-day forecast used unscaled for a 20 to 45-day option. The **fair price** uses the volatility NIFTY really had until expiry: the square root of the sum of squared daily returns after the sale day up to the settle day, divided by the option's life in calendar years (no 252 factor). Error per month is the call's plus the put's absolute gap to the fair price; each forecast's error minus the market's is tested with a Newey–West t (1 lag). Of 47 month-ends that settle before 2021, 44 (88 options) have every lead forecast and the market volatility; 2017-07-31, 2018-04-30 and 2018-12-31 lack the 30-day implied volatility and are dropped. All forecasts are the walk-forward ones of findings 1 to 3. Each leg is also tested on its own: that leg's absolute gap to the fair price, forecast minus market, paired by month, with the same Newey–West t. Check before the results: unscaled implied volatility reads the same surface at 30 days, so on the at-the-money call its price should sit near the market's: over the 44 months where unscaled implied exists (it is missing on the 3 dropped months) the median gap was 0.008% of the forward price (limit 0.15), a pass.

- **Scaled implied volatility and VIX priced closer to the fair price than the market did, and almost all of the difference sits on the put leg.** Average book miss 0.868% of the forward price for 30-day implied and 0.855% for India VIX, against 1.024% for the market: differences −0.156 (t −4.24, closer in 34 of 44 months) and −0.169 (t −3.67, 35 of 44). Per leg, 30-day implied is −0.022 on the call (t −1.64, 24 of 44) and −0.134 on the put (t −5.35, 36 of 44); VIX −0.027 (t −1.33, 21 of 44) and −0.142 (t −5.01, 36 of 44). The call differences are not significant. Unscaled implied, the market's own at-the-money volatility used flat, shown for reference, is +0.003 on the call (t +0.83) and −0.116 on the put (t −5.89), so it "beats" the market only through the put. This is a definition of the benchmark, not forecasting skill: the fair price is one flat volatility, with no skew, and the market's put carries skew, so the market's skew counts as a miss.
- **GJR-GARCH and LSTM A did not differ significantly from the market in the book.** GJR-GARCH missed by 1.068 (+0.044, t +0.31, closer in 21 of 44 months) and LSTM A by 0.959 (−0.064, t −0.68, 21 of 44). Per leg, GJR-GARCH is +0.097 on the call (t +1.20) and −0.052 on the put (t −0.76); LSTM A +0.053 (t +0.89) and −0.117 (t −2.96, closer in 31 of 44). The 20-day forecast 1.081 (+0.058, t +0.31, 25), HAR 1.198 (+0.175, t +1.58, 15) and LSTM B 1.129 (+0.105, t +0.74, 20) also have |t| under 2 in the book; HAR's call leg is +0.212 (t +2.84).
- **The market's own price sat above the fair price on average, not significantly.** Mean market price minus fair price: +0.113% for the call (NW t +0.72) and +0.155% for the put (t +1.24).
- **Every forecast priced the put cheaper than the market, and most priced the call cheaper.** Mean forecast minus market on the put leg runs from −0.048 (HAR) to −0.321 (LSTM B); on the call, GJR-GARCH is +0.149 and HAR +0.313 dearer, the rest −0.004 to −0.151 cheaper.
- **February 2020 is the largest gap on the monthly chart.** Options sold on 2020-02-28 had a fair price of 15.55% of the forward price, against the market's 3.22%, GJR-GARCH's 4.12%, scaled implied's 2.71% and LSTM A's 2.76%. With two months dropped (2020-02-28 and 2020-03-31; 42 left) the book difference against the market is −0.149 (t −3.93) for scaled implied, −0.036 (t −0.37) for GJR-GARCH and −0.051 (t −0.52) for LSTM A; the other tables here include those months.

### 5. Selling options only when they were dear against LSTM A's forecast earned more than against LSTM B's, so LSTM A was chosen; the gap is not significant, and the same rule on the 20-day forecast did as well

<a href="docs/img/trade_cumulative.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/trade_cumulative.png"><img src="docs/img/trade_cumulative.gif" alt="Running sum of the option book's monthly profit after costs, % of the forward price, January 2017 to November 2020, for selling every month and for the median rule on the 20-day forecast, LSTM A and LSTM B; every line except the 20-day rule's falls sharply on the options sold at the end of February 2020" width="720"></picture></a>

<a href="docs/img/trade_ratio.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/trade_ratio.png"><img src="docs/img/trade_ratio.gif" alt="30-day implied volatility divided by LSTM A's forecast at each month-end, 2017 to 2020, against its median so far (near 0.9), with the 26 months the rule sold marked; the ratio peaks near 2.2 at the end of March 2020" width="720"></picture></a>

Each month-end from January 2017 to November 2020 (47 months), the book sells the NIFTY monthly expiry 20 to 45 days out: an at-the-money call and a put struck 5% below the forward, at the fitted surface's implied volatility, 10 lots of 65. Each option is hedged with NIFTY futures at its Black-76 delta, traded only when the delta has moved more than 0.03 (call) or 0.01 (put) from the amount held, until settlement. Profit is after Indian costs at today's rates (securities transaction tax, exchange and SEBI fees, stamp duty, GST, Rs 20 brokerage per order, and a half-spread of 0.5 index points on each option), in % of the forward price, call and put added. It uses the same book and the same raw NIFTY close (Diwali Muhurat sessions kept, unlike findings 1 to 4) as [delta-hedging-simulator](https://github.com/Dhirajdas18/delta-hedging-simulator) and [deep-hedging](https://github.com/Dhirajdas18/deep-hedging). The December 2020 option settles in 2021 and is dropped. Those repos already scored these months, so only a new rule faces them, and nothing is fitted on them. The **median rule** for a forecast sells in a month only if the 30-day at-the-money implied volatility (unscaled) divided by that day's forecast is above the median of the same ratio on every earlier trading day since 2016-01-04; a month not sold counts as 0, so every rule is scored on the same 47 months. Implied volatility has no reading on 55 days since 2016, which carry the last known value forward. The rule for choosing between LSTM A and LSTM B was fixed before any result: the higher mean profit of its median rule, with a tie (0.01% or less) going to the lower forecast error of finding 3. Rules on GJR-GARCH, "sell if the ratio is above 1", and the earlier simulator's own rule (sell if the call's implied volatility is above the last 20 days' volatility) are shown for reference only. Differences between two rules are paired by month with a Newey–West t (1 lag). Finally, the three tests the once-only check on 2021–2026 will apply are rehearsed here, on the same months the choice used, so that code has run before; this rehearsal is not the verdict. Paper only.

- **LSTM A was chosen, by a gap that is not significant.** Its median rule earned 0.1844% of the forward price a month on average, LSTM B's 0.1122%; the difference of 0.0723 has a t of 0.99; A's rule was ahead in 6 of the 47 months, behind in 8 and level in 33 (both out, or the same options sold). A sold in 26 months, B in 36, the 20-day rule in 31. Selling every month earned 0.1555 (t 1.22).
- **The chosen rule did no better than the same rule on the 20-day forecast, and the rehearsal failed two of its three tests.** The 20-day rule earned 0.1871 (t 3.13), and LSTM A's minus it is −0.0027 a month (t −0.03; ahead in 9 months, behind in 12, level in 26). Test 1, beat the 20-day rule: block-bootstrap p 0.51, failed. Test 2, the rule's own t at least 2: 1.82, failed. Test 3, its worst running fall no deeper than 24 months of its mean profit: fall −4.25, passed. Against selling every month, LSTM A's rule is +0.0289 (t 0.39; ahead in 7 months, behind in 14, level in 26).
- **Two reference rules scored higher than the chosen one; they were never eligible.** The median rule on GJR-GARCH earned 0.2233 (t 3.69) and "sell if implied is above LSTM B's forecast" 0.2665 (t 3.20). The choice was fixed before looking to LSTM A or LSTM B under the median rule, so these are reported, not chosen. The earlier simulator's rule earned 0.1148 (t 1.02).
- **The rules that sold in February 2020 carry the same worst month.** Selling every month, the LSTM A and LSTM B median rules, "above 1" on LSTM A and the earlier simulator's rule all lost 4.10% of the forward price on the options sold on 2020-02-28. The 20-day and GJR-GARCH median rules sat that month out; their worst month was −0.82, on the options sold on 2018-09-28, and their worst running falls −1.33 and −1.15, against −4.25 for LSTM A's rule, −6.97 for LSTM B's and −6.52 for selling every month.
- **Buying the same options in the cheap months lost money, and the tax in force at the time was lower.** Buying and hedging in months below the median lost 0.0479 a month on LSTM A's signal (21 months, t −0.67) and 0.0796 on LSTM B's (11 months, t −2.67). With the securities transaction tax in force on each sale date instead of today's, the means are higher: 0.2066 for LSTM A's rule, 0.1432 for B's, 0.2105 for the 20-day's and 0.1935 for selling every month; the choice uses today's rates.

### 6. Run once on 2021–2026, LSTM A's filter beat the same rule on the 20-day forecast, but its own t was 1.90, under 2, so it is not adopted

<a href="docs/img/check_cumulative.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/check_cumulative.png"><img src="docs/img/check_cumulative.gif" alt="Running sum of the option book's monthly profit after costs, % of the forward price, January 2021 to October 2026, for selling every month and for the median rule on LSTM A and on the 20-day forecast; selling every month ends highest, LSTM A's rule second and the 20-day rule lowest, and every line drops on the options sold at the end of May 2024" width="720"></picture></a>

The rule for this check was written down in [`runs/check-rule.md`](runs/check-rule.md) and [`runs/check.json`](runs/check.json) and committed before any 2021 data was read ([b269fe0](https://github.com/Dhirajdas18/lstm-volatility/commit/b269fe0), with every pinned file named in [b82748c](https://github.com/Dhirajdas18/lstm-volatility/commit/b82748c)). `check.json` holds the sha256 of the code and `uv.lock`; the run marked it running before reading 2021 data, and a second run refuses. The chosen model is LSTM A, from finding 5, never re-chosen. Its median rule (sell only when 30-day implied volatility divided by the forecast is above that ratio's median on every earlier day since 2016-01-04) is tested against the same rule on the 20-day forecast, on the same book as finding 5 at today's costs, over the 70 month-ends from 2021-01-29 to 2026-10-30 whose option settles by the last close. LSTM A is refitted each January from 2021 on all data to the end of the year before, with the same code and settings as finding 2; its 2016–2020 forecasts, which fill the median pool, are the cached fits of finding 5 (80 of 80 per year from the cache, 0 for 2021 on). The rule allowed a verdict only if the data reached the last month and the 2016–2020 pool reproduced finding 5: the history runs to 2026-12-01 and the fitted surface to 2026-11-25, past the last month-end 2026-10-30, and the pool's ratios and medians match finding 5 exactly. No implied-volatility day was left out of the pool and no month-end lacked a ratio. Three tests, fixed in advance, had to pass for the reference model's question to reopen. Every number below comes from [`docs/data/check.json`](docs/data/check.json), written by that single run (`lv report check` now refuses). Paper only.

- **Not adopted: the filter passed two of the three tests and failed the second.** Test 1, beat the 20-day rule: mean gap +0.0916% of the forward price a month, one-sided block-bootstrap p 0.0284, passed. Test 2, the rule's own Newey–West t at least 2: 1.90, failed. Test 3, worst running fall no deeper than 24 months of its mean profit: −2.47 against a limit of −2.98, passed. The reference model's question stays closed.
- **With each trade charged the tax of its own day, all three tests pass; this sits beside the verdict and does not change it.** The rule fixed before the run uses today's rates. At the dated tax the gap is +0.0942 (p 0.0293), the rule's own t 2.15 and its worst fall −2.36; its mean is 0.1399 against 0.1240 at today's rates.
- **Selling every month earned more than the filter.** Selling every month earned 0.1630% of the forward price a month (t 2.01), LSTM A's median rule 0.1240 (36 of 70 months sold, t 1.90) and the 20-day rule 0.0324 (31 months, t 0.58). LSTM A's rule minus the 20-day's is +0.0916 a month (paired t 1.985; ahead in 21 months, behind in 14, level in 35); minus selling every month it is −0.0390 (t −0.85; ahead in 9, behind in 25, level in 36). The reference rules earned 0.0776 (GJR-GARCH median, t 1.12) and 0.0748 ("above 1" on LSTM A, t 1.27).
- **Every rule's worst month was the same.** All five rules sold the options of 2024-05-31 and lost 2.39% of the forward price on them; their worst running falls were −2.47 (selling every month, LSTM A's median rule and "above 1" on LSTM A), −2.54 (20-day) and −2.60 (GJR-GARCH).
- **Buying in the cheap months lost again, and scaled implied volatility forecast best.** Buying and hedging in months below LSTM A's median lost 0.1099 a month (34 months, t −2.31). Forecast error on 1,433 days of 2021–2026 (QLIKE): scaled implied 0.1571, GJR-GARCH 0.2298, LSTM A 0.2666, 20-day 0.3001; Diebold–Mariano t against scaled implied is +2.55 for LSTM A, +2.44 for GJR-GARCH and +2.42 for the 20-day, so each scored significantly worse than implied.

## Quick start

```bash
uv sync
uv run lv report rivals         # topics: rivals, lstm-sim, lstm-a, lstm-debug, lstm-b, pricing, trade, check
uv run lv report lstm-sim       # LSTM check on simulated returns: about 190 s
uv run lv report lstm-a         # LSTM A walk-forward: about 410 s on a 12-core Mac, seconds once cached
uv run lv report lstm-debug     # the training-setup check on simulated returns: the slowest report (several thousand fits)
uv run lv report lstm-b         # LSTM B and its four drop-input refits: about 380 s, seconds once cached
uv run lv report pricing        # option-pricing error of every forecast: about 5 s once cached
uv run lv report trade          # filtered option books and the LSTM choice: about 5 s once cached
uv run lv report check          # the once-only 2021-2026 check: it has run, so it now refuses
uv run python scripts/check_chart.py   # finding 6's chart, from docs/data/check.json
uv run python scripts/build_site.py
uv run pytest
```

Every report except `lstm-debug` (simulated returns only) reads the lake, so set `LV_LAKE_DIR` first. Data is read locally and never committed: set `LV_LAKE_DIR` to the NSE lake folder (daily index OHLC and
`market.parquet`) and `LV_IV_DIR` to the implied-vol-surface checkout (default
`~/quant-learn/implied-vol-surface`).

## Design

- `src/lv/data.py`: loaders for NIFTY OHLC, close and India VIX, and the SVI table, each cut off before 2021-01-01.
- `src/lv/history.py`: NIFTY daily history from 2008 (the lake from 2013, Yahoo before it once it matches NSE's files), checked day by day against NSE's trading calendar, with Diwali Muhurat sessions left out.
- `src/lv/targets.py`: the 21-day realised-volatility target and its window end.
- `src/lv/rivals.py`: the five yearly walk-forward forecasts (20-day, HAR, GJR-GARCH, India VIX, 30-day implied).
- `src/lv/lstm.py`: LSTM A and B: B's option inputs carried forward over gaps, windows, train-only scaler, purged early-stopping split, seeded training, and the yearly walk-forward over sizes and starts with an on-disk cache.
- `src/lv/pricing.py`: Black-76 prices at the SVI forward, the market's, a forecast's and the fair price from the volatility that followed, and the paired book errors.
- `src/lv/book.py`: the month-by-month sell-and-hedge NIFTY option book with Indian costs (band delta hedge with futures), bought or sold, at today's or the dated tax.
- `src/lv/trade.py`: the median filter, the per-rule and paired statistics, and the block bootstrap and three tests of the once-only check.
- `src/lv/check.py`: the once-only guard: marks the check running and refuses a second run or any changed pinned file.
- `src/lv/score.py`: QLIKE, the Newey–West t and the common-sample scoreboard.
- `src/lv/testing.py`: a shared check that no forecast changes when data after its date changes.
- `src/lv/reports.py`: one report per topic, printing every number the README quotes.
- `src/lv/plots.py`: shared chart style, PNG and growth GIF writer.
- `src/lv/site.py`: builds the lab page from code and the committed `docs/data`.
- Conventions: every forecast is annualised volatility over the next 21 trading days, from data up to its date only; fits are yearly walk-forward with a 21-day purge.
- Data: NSE lake and implied-vol-surface, read locally; 2021 onward was held back until the once-only check, which has run.
- Charts: a growth GIF and a PNG per finding, plus an interactive chart in the lab; finding 6's are drawn by `scripts/check_chart.py`, since the check's report code is pinned.

Research only, not investment advice. MIT licence.
