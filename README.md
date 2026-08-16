# FarmLink Price Intelligence

Daily wholesale/retail price forecasting for Sri Lankan vegetable markets, built as a
sourcing-desk decision tool: **how much will this crop cost in a week, in a month, and
how wide is the uncertainty band I should quote a buyer against?**

Built during a Data Analyst internship at [FarmLink](https://www.farmlink.lk/), an
IIT Madras-incubated agri supply-chain startup operating a farmer-to-buyer platform
across Sri Lanka.

> **Prototype scope.** FarmLink's internal transaction data is confidential, so this is a
> working prototype validated end-to-end on **public market data** — 125,576 real daily
> price observations published in Central Bank of Sri Lanka daily reports. The pipeline,
> the modelling and the evaluation are production-shaped; the inputs are the public proxy
> for the internal feed.

---

## Headline results

Walk-forward backtest: 8 expanding-window origins, disjoint 90-day test folds,
55 series (15 commodities × 2 markets × wholesale/retail), ~23,000 scored forecasts per horizon.

| Horizon | LightGBM WAPE | Random-walk WAPE | Error reduction | Directional accuracy | Diebold-Mariano |
|--------:|--------------:|-----------------:|----------------:|---------------------:|:----------------|
|  1 day  | 0.1011 | **0.0977** | **−3.5%** | 62.5% | random walk wins (p<1e-12) |
|  7 days | **0.1729** | 0.1847 | **+6.4%** | 65.0% | model wins (p<1e-15) |
| 14 days | **0.2208** | 0.2556 | **+13.6%** | 68.9% | model wins (p<1e-30) |
| 28 days | **0.2861** | 0.3640 | **+21.4%** | 72.2% | model wins (p<1e-34) |

At the 28-day horizon the model cuts mean absolute error from **103.1 to 81.4 LKR/kg**.

**The negative result is kept deliberately.** At one day ahead these prices are a near-perfect
random walk and the model *loses* — no amount of feature engineering fixes that, and a tool
that claimed otherwise would be dangerous to trust. Skill only appears once the horizon is long
enough for mean reversion and seasonality to dominate day-to-day noise.

### Where the skill comes from

Per-commodity error reduction at 28 days splits cleanly along a line that isn't in the data
anywhere — it has to be inferred:

| Locally grown (weather-exposed) | Skill | Imported (world-priced) | Skill |
|---|---:|---|---:|
| Lime | +34.6% | Red Onion (Imp) | +8.9% |
| Tomato | +25.7% | Big Onion (Imp) | −1.0% |
| Brinjal | +24.3% | Potato (Imp) | −3.5% |
| Beans | +21.4% | | |
| Cabbage | +18.5% | | |

Local perishables respond to monsoon rainfall, growing-degree-days and the festival calendar,
all of which the model sees. Imported staples are priced off world markets and the LKR exchange
rate — none of which is in the feature set — so the model correctly adds nothing there.
**A model that "improved" imported potato prices from local rainfall would be fitting noise.**

### Interval forecasts are not yet trustworthy — and that matters more than the point scores

A sourcing desk commits to a buyer at a price, so what it actually needs is an honest band, not
a point estimate. Quantile LightGBM (P10/P50/P90) was fitted and scored on **calibration**, not
sharpness — and it fails:

| Horizon | Nominal coverage | Empirical coverage | Gap | Mean band width (% of price) |
|--------:|-----------------:|-------------------:|----:|-----------------------------:|
|  7 days | 80% | **70.0%** | −10.0 pp | 44.4% |
| 28 days | 80% | **62.0%** | −18.0 pp | 63.4% |

The bands are **too narrow**, and they get worse as the horizon grows. Quoting a buyer an "80%
confidence" price that holds 62% of the time is worse than quoting no band at all, because it
manufactures false confidence. The cause is that independently-fitted quantile objectives
under-model the fat tails of a market with periodic supply collapses — the same 2022-style
shocks that make the point forecasts hard.

**This is reported rather than tuned away.** The fix is split-conformal calibration: hold out a
fold, compute empirical quantiles of the conformity scores, and widen the intervals to hit
nominal coverage by construction. That is the top item on the list below, and until it lands the
point forecasts are the only part of this model that should be used operationally.

### What the model leans on

Top gain-based features at 28 days: commodity identity (8.1%), price relative to its own 28-day
mean (4.8%), 91-day momentum (4.7%), 91-day realised volatility (3.8%), **rainfall 61–90 days
before harvest (3.8%)**, year-on-year change (3.4%), growing-degree-days 8–30 days back (3.0%).

The lagged-rainfall and GDD terms ranking that highly is the useful sanity check: the model is
picking up the agronomic lag between weather and harvest arrivals, not just chasing price momentum.

---

## Data

| Source | What | Coverage |
|---|---|---|
| [`vegetablesSriLanka`](https://CRAN.R-project.org/package=vegetablesSriLanka) (CRAN, GPL-3) | Daily wholesale + retail prices, Dambulla & Pettah, 15 commodities | 2016-08-01 → 2026-03-10, 125,576 rows |
| [Open-Meteo ERA5 archive](https://open-meteo.com/) | Daily rainfall, temperature, humidity, radiation | 3 agro-climatic zones, 2016-04 → 2026-03 |

Both are fetched at runtime and cached; nothing is committed to the repo.

### The data is genuinely messy, and that is most of the work

- **Only 50.9% of days carry a real quote.** The bulletin publishes ~5 days a week and skips
  public holidays. The panel is reindexed onto a full daily grid so that `lag_7` means
  "7 calendar days ago" and not "7 observations ago" — those differ by up to a week around
  New Year and would silently corrupt every lag feature.
- **Zero prices are missing data, not free produce.** ~0.1% of rows print 0.00 LKR/kg,
  meaning "no quote received". Treated as null.
- **5 of 60 series are too thin to model** (`Big Onion (Local) | Pettah` quotes on 11.9% of
  days). Excluded above a 30% coverage floor, and the exclusion is reported rather than hidden.
- **133 reporting spikes** flagged by a rolling median/MAD filter and dropped from training
  targets — but kept as features, because on day one a genuine supply shock and a typo look
  identical, and deciding otherwise would require peeking at the future.
- **A regime break.** The 2022 balance-of-payments crisis roughly tripled nominal food prices;
  Tomato wholesale went from a 34 LKR/kg average in 2016 to 240 in 2024.

---

## Modelling decisions that actually mattered

**1. Forecast the log return, not the price.** `y = log P[t+h] − log P[t]`.
A tree model cannot extrapolate outside its training range, so a price-level target guarantees
under-forecasting after the 2022 inflation. Differencing makes the target roughly stationary
*and* makes the benchmark honest: the random walk becomes "predict zero", so reported skill is
skill over the hardest naive rule.

**2. One global panel model, not 55 per-series models.** Per-series was tried first and lost —
thin series have nowhere near enough history to fit anything stable. Pooling lets them borrow
mean-reversion and seasonality structure from the liquid series, with series identity passed as
a categorical so the model can still specialise.

**3. A horizon-aware embargo in the backtest.** A training row anchored at `t` carries a label
built from `P[t+h]`, so filtering on `t <= origin` still leaks. The correct cut is
`t + h <= origin`. This is enforced in `split_fold` and asserted in
[`tests/test_leakage.py`](tests/test_leakage.py). Getting it wrong inflates 28-day scores by
roughly a third and is the most common silent bug in commodity forecasting.

**4. Features built from domain mechanics, not a kitchen sink** (104 total):
- Rainfall and growing-degree-days accumulated over windows mapped to crop stages — rain in the
  last week disrupts *harvest and transport*; rain 31–90 days back sets the *size of the harvest
  now arriving*.
- **Spatial spread** (Dambulla vs Pettah): the arbitrage the logistics operation exists to capture.
- **Vertical margin** (retail vs wholesale): compresses when wholesale spikes because retail is
  sticky, signalling imminent reversion.
- A cross-sectional **basket index** separating economy-wide food inflation from crop-specific moves.
- Sri Lankan demand calendar: Poya days computed astronomically from the synodic month, plus
  Sinhala & Tamil New Year, Thai Pongal and Christmas.

**5. Statistical significance done properly.** Overlapping *h*-step forecast errors are serially
correlated, so a paired t-test overstates significance. Reported p-values come from a
Diebold-Mariano test with a Newey-West HAC variance at lag *h*−1.

---

## Repo layout

```
src/farmlink_price/
  config.py        all tunables, paths, crop -> supply-zone mapping
  ingest.py        CRAN price archive + Open-Meteo, cached to parquet
  calendar_lk.py   Poya/festival calendar, astronomically derived
  clean.py         panel construction, gap handling, outlier flags, basket index
  features.py      104 features + h-step log-return targets
  models.py        random walk, drift, mean reversion, ridge, LightGBM (point + quantile)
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

All outputs land in `reports/results/` as CSV, plus `headline.json`.

---

## Honest limitations

- **The P10/P90 intervals under-cover by 10–18 pp** (see above) and should not be used for
  buyer commitments until split-conformal calibration is added. This is the highest-priority fix.
- **Volume data does not exist publicly.** Arrivals at Dambulla would likely be the single
  strongest feature; without it the model infers scarcity indirectly from price behaviour.
- **The 30% coverage floor discards 5 series** rather than solving thin-quoting.
- **No exchange-rate or import-policy features**, which is precisely why the imported lines
  show no skill. Adding LKR/USD and import-ban announcements is the obvious next step.
- **Prices are quotes, not transactions.** Reported bulletin prices and the price a buyer
  actually pays can differ.

## Licence

Code MIT. The underlying price dataset is redistributed from CRAN under GPL-3 and is fetched
at runtime, not vendored here.
