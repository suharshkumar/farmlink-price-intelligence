# FarmLink Price Intelligence

Daily wholesale and retail vegetable price forecasting, built as a sourcing-desk
tool. The question it answers: what will this crop cost in a week or a month,
and how wide is the uncertainty band I should quote a buyer against?

Built during a Data Analyst internship at FarmLink, an IIT Madras-incubated
Indian agri supply-chain startup. My scope was the pipeline and the models; the
team runs them on FarmLink's internal data.

That internal transaction data is confidential, so this repository develops and
validates the pipeline end to end on a public dataset instead: 125,576 real daily
vegetable price observations (2016-2026) from Central Bank of Sri Lanka daily
reports. I picked it because it is a large, already-cleaned, decade-long daily
series, which is what a forecasting pipeline needs to be tested properly. The
pipeline is source-agnostic; only the input feed is a stand-in.

---

## Headline results

Walk-forward backtest over 8 expanding-window origins with disjoint 90-day test
folds, 55 series (15 commodities x 2 markets x wholesale/retail), roughly 23,000
scored forecasts per horizon.

| Horizon | LightGBM WAPE | Random-walk WAPE | Error reduction | Directional accuracy | Diebold-Mariano |
|--------:|--------------:|-----------------:|----------------:|---------------------:|:----------------|
|  1 day  | 0.1011 | 0.0977 | −3.5% | 62.5% | random walk wins (p<1e-12) |
|  7 days | 0.1729 | 0.1847 | +6.4% | 65.0% | model wins (p<1e-15) |
| 14 days | 0.2208 | 0.2556 | +13.6% | 68.9% | model wins (p<1e-30) |
| 28 days | 0.2861 | 0.3640 | +21.4% | 72.2% | model wins (p<1e-34) |

At 28 days the model cuts mean absolute error from 103.1 to 81.4 LKR/kg.

The negative result at one day is deliberately left in. At that horizon these
prices are close to a pure random walk and the model loses. No amount of feature
engineering fixes that, and a tool that claimed otherwise would be dangerous to
rely on. Skill only shows up once the horizon is long enough that mean reversion
and seasonality start to outweigh day-to-day noise.

### Where the skill comes from

Per-commodity error reduction at 28 days splits along a line that isn't labelled
anywhere in the data:

| Locally grown (weather-exposed) | Skill | Imported (world-priced) | Skill |
|---|---:|---|---:|
| Lime | +34.6% | Red Onion (Imp) | +8.9% |
| Tomato | +25.7% | Big Onion (Imp) | −1.0% |
| Brinjal | +24.3% | Potato (Imp) | −3.5% |
| Beans | +21.4% | | |
| Cabbage | +18.5% | | |

Local perishables respond to monsoon rainfall, growing-degree-days and the
festival calendar, all of which the model can see. Imported staples are priced
off world markets and the LKR exchange rate, none of which is in the feature
set, so the model correctly adds nothing there. If it had "improved" imported
potato prices using local rainfall, that would be fitting noise, and I'd trust
the rest of the table less.

### The interval forecasts aren't trustworthy yet

A sourcing desk commits to a buyer at a price, so what it actually needs is an
honest band rather than a point estimate. I fitted quantile LightGBM (P10/P50/P90)
and scored it on calibration rather than sharpness. It fails:

| Horizon | Nominal coverage | Empirical coverage | Gap | Mean band width (% of price) |
|--------:|-----------------:|-------------------:|----:|-----------------------------:|
|  7 days | 80% | 70.0% | −10.0 pp | 44.4% |
| 28 days | 80% | 62.0% | −18.0 pp | 63.4% |

The bands are too narrow and get worse as the horizon grows. Quoting a buyer an
"80% confidence" price that holds 62% of the time is worse than quoting no band
at all, because it manufactures confidence that isn't there. The cause is that
independently fitted quantile objectives under-model the fat tails of a market
with periodic supply collapses, the same 2022-style shocks that make the point
forecasts hard in the first place.

I've reported this rather than tuning it away. The fix is split-conformal
calibration: hold out a fold, take empirical quantiles of the conformity scores,
and widen the intervals to hit nominal coverage by construction. It's the top
item on the list below, and until it lands the point forecasts are the only part
of this that should be used operationally.

### What the model leans on

Top gain-based features at 28 days: commodity identity (8.1%), price relative to
its own 28-day mean (4.8%), 91-day momentum (4.7%), 91-day realised volatility
(3.8%), rainfall 61-90 days before harvest (3.8%), year-on-year change (3.4%),
growing-degree-days 8-30 days back (3.0%).

The lagged rainfall and GDD terms ranking that high is the sanity check I wanted
to see. It means the model is picking up the agronomic lag between weather and
harvest arrivals rather than only chasing price momentum.

---

## Data

| Source | What | Coverage |
|---|---|---|
| [`vegetablesSriLanka`](https://CRAN.R-project.org/package=vegetablesSriLanka) (CRAN, GPL-3) | Daily wholesale + retail prices, Dambulla & Pettah, 15 commodities | 2016-08-01 → 2026-03-10, 125,576 rows |
| [Open-Meteo ERA5 archive](https://open-meteo.com/) | Daily rainfall, temperature, humidity, radiation | 3 agro-climatic zones, 2016-04 → 2026-03 |

Both get fetched at runtime and cached. Nothing is committed to the repo.

### The data is messy, and handling that was most of the work

Only 50.9% of days carry a real quote, because the bulletin publishes about five
days a week and skips public holidays. The panel gets reindexed onto a full
daily grid so `lag_7` means "7 calendar days ago" rather than "7 observations
ago". Those differ by up to a week around New Year, and the difference would
quietly corrupt every lag feature.

Zero prices are missing data, not free produce. About 0.1% of rows print
0.00 LKR/kg, meaning no quote was received. Treated as null.

Five of 60 series are too thin to model. `Big Onion (Local) | Pettah` only quotes
on 11.9% of days. Anything under a 30% coverage floor is excluded, and the
exclusion is reported rather than quietly dropped.

133 reporting spikes get flagged by a rolling median/MAD filter and dropped from
training targets, but kept as features. On day one a genuine supply shock and a
typo look identical, and telling them apart would mean peeking at the future.

There's also a regime break: the 2022 balance-of-payments crisis roughly tripled
nominal food prices. Tomato wholesale averaged 34 LKR/kg in 2016 and 240 in 2024.

---

## Modelling decisions that mattered

**Forecast the log return, not the price.** `y = log P[t+h] − log P[t]`. A tree
model can't extrapolate outside its training range, so a price-level target
guarantees under-forecasting after the 2022 inflation. Differencing makes the
target roughly stationary and also makes the benchmark honest, since the random
walk becomes "predict zero" and any reported skill is skill over the hardest
naive rule.

**One global panel model instead of 55 per-series models.** I tried per-series
first and it lost: thin series don't have enough history to fit anything stable.
Pooling lets them borrow mean-reversion and seasonality structure from the liquid
series, with series identity passed as a categorical so the model can still
specialise where it has the data.

**A horizon-aware embargo in the backtest.** A training row anchored at `t`
carries a label built from `P[t+h]`, so filtering on `t <= origin` still leaks.
The correct cut is `t + h <= origin`. It's enforced in `split_fold` and asserted
in [`tests/test_leakage.py`](tests/test_leakage.py). Getting this wrong inflates
28-day scores by about a third, and it's the most common silent bug in commodity
forecasting.

**Features from domain mechanics rather than a kitchen sink** (104 total).
Rainfall and growing-degree-days accumulate over windows mapped to crop stages,
because rain in the last week disrupts harvest and transport while rain 31-90
days back sets the size of the harvest arriving now. Spatial spread between
Dambulla and Pettah is the arbitrage the logistics operation exists to capture.
Vertical margin between retail and wholesale compresses when wholesale spikes,
since retail is sticky, which signals imminent reversion. A cross-sectional
basket index separates economy-wide food inflation from crop-specific moves. And
the demand calendar covers Poya days computed astronomically from the synodic
month, plus Sinhala & Tamil New Year, Thai Pongal and Christmas.

**Significance done properly.** Overlapping h-step forecast errors are serially
correlated, so a paired t-test overstates significance. The p-values come from a
Diebold-Mariano test with a Newey-West HAC variance at lag h−1.

---

## Layout

```
src/farmlink_price/
  config.py        tunables, paths, crop -> supply-zone mapping
  ingest.py        CRAN price archive + Open-Meteo, cached to parquet
  calendar_lk.py   Poya/festival calendar, astronomically derived
  clean.py         panel construction, gap handling, outlier flags, basket index
  features.py      104 features + h-step log-return targets
  models.py        random walk, drift, mean reversion, ridge, LightGBM
  backtest.py      walk-forward folds, embargo, WAPE/MASE/pinball, DM test
scripts/run_experiments.py   reproduces every number above
tests/test_leakage.py        13 tests, leakage guards first
```

## Running it

```bash
make setup && make run
```

On macOS LightGBM needs OpenMP: `brew install libomp`.

```bash
make quick   # 3 folds, 2 horizons
make test    # 13 tests
```

Everything lands in `reports/results/` as CSV, plus `headline.json`.

---

## Limitations

The P10/P90 intervals under-cover by 10-18 percentage points and shouldn't be
used for buyer commitments until split-conformal calibration is in. That's the
highest-priority fix.

Volume data doesn't exist publicly. Arrivals at Dambulla would probably be the
single strongest feature, and without it the model has to infer scarcity
indirectly from price behaviour.

The 30% coverage floor discards five series rather than actually solving thin
quoting.

There are no exchange-rate or import-policy features, which is exactly why the
imported lines show no skill. Adding LKR/USD and import-ban announcements is the
obvious next step.

Prices are quotes, not transactions. What the bulletin reports and what a buyer
actually pays can differ.

## Licence

Code is MIT. The price dataset is redistributed from CRAN under GPL-3 and is
fetched at runtime rather than vendored here.
