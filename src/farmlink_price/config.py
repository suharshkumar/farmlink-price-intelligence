"""Central configuration for the FarmLink price-intelligence pipeline.

Every tunable lives here so experiments are reproducible from a single file.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
RESULTS = REPORTS / "results"

for _p in (RAW, INTERIM, PROCESSED, REPORTS, FIGURES, RESULTS):
    _p.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------
# Upstream data sources
# --------------------------------------------------------------------------
# Daily wholesale/retail vegetable prices at Dambulla & Pettah, sourced by the
# package authors from Central Bank of Sri Lanka daily reports (GPL-3).
CRAN_PKG_URL = (
    "https://cran.r-project.org/src/contrib/vegetablesSriLanka_1.1.0.tar.gz"
)
CRAN_RDA_MEMBER = "vegetablesSriLanka/data/vegetables.srilanka.rda"

OPEN_METEO_URL = "https://archive-api.open-meteo.com/v1/archive"

# Weather is pulled for the agro-climatic zone that actually *supplies* each
# market, not the city the market sits in. Dambulla is the up-country /
# dry-zone collection hub; Pettah (Colombo) is fed by the wet zone and by
# up-country produce trucked down from Nuwara Eliya.
WEATHER_SITES: dict[str, tuple[float, float]] = {
    "dambulla": (7.8731, 80.6511),      # dry zone, DL1 - onion, chilli, brinjal
    "nuwara_eliya": (6.9497, 80.7891),  # up-country wet, WU1 - carrot, cabbage, beans, leeks
    "colombo": (6.9271, 79.8612),       # low-country wet, WL1 - Pettah demand centre
}

WEATHER_DAILY_VARS = [
    "temperature_2m_max",
    "temperature_2m_min",
    "temperature_2m_mean",
    "precipitation_sum",
    "relative_humidity_2m_mean",
    "shortwave_radiation_sum",
]

# Which supply zone drives which commodity. Used to attach the right rainfall
# series to the right crop rather than blindly joining all weather to all rows.
ITEM_SUPPLY_ZONE: dict[str, str] = {
    "Beans": "nuwara_eliya",
    "Cabbage": "nuwara_eliya",
    "Carrot": "nuwara_eliya",
    "Leeks": "nuwara_eliya",
    "Tomato": "nuwara_eliya",
    "Brinjal": "dambulla",
    "Pumpkin": "dambulla",
    "Snake gourd": "dambulla",
    "Green Chilli": "dambulla",
    "Lime": "dambulla",
    "Big Onion (Local)": "dambulla",
    "Red Onion (Local)": "dambulla",
    "Potato (Local)": "nuwara_eliya",
    # Imported lines are insulated from local weather; tag them to the demand
    # centre so the feature exists but carries little signal (verified in EDA).
    "Big Onion (Imp)": "colombo",
    "Red Onion (Imp)": "colombo",
    "Potato (Imp)": "colombo",
}

IMPORTED_ITEMS = {"Big Onion (Imp)", "Red Onion (Imp)", "Potato (Imp)"}

# --------------------------------------------------------------------------
# Cleaning rules
# --------------------------------------------------------------------------
MIN_VALID_PRICE = 1.0     # LKR/kg; zeros in the source are "no quote", not free produce
MAX_GAP_FFILL = 3         # forward-fill a stale quote for at most 3 calendar days
OUTLIER_MAD_K = 8.0       # flag |x - median| > k * MAD on rolling 61d window

# --------------------------------------------------------------------------
# Modelling
# --------------------------------------------------------------------------
HORIZONS = [1, 7, 14, 28]          # business-relevant: next-day quote .. 4-week contract
QUANTILES = [0.1, 0.5, 0.9]        # P10/P50/P90 price bands for sourcing desk
SERIES_KEYS = ["Item", "Market", "Type"]

# Walk-forward evaluation: expanding train window, disjoint 90-day test folds
# covering the most recent ~2 years (post-crisis regime).
BACKTEST_ORIGINS = 8
BACKTEST_FOLD_DAYS = 90
MIN_TRAIN_DAYS = 730

LGBM_PARAMS = dict(
    objective="regression",
    metric="l1",
    learning_rate=0.05,
    num_leaves=63,
    min_data_in_leaf=40,
    feature_fraction=0.8,
    bagging_fraction=0.8,
    bagging_freq=1,
    lambda_l2=1.0,
    num_boost_round=600,
    verbose=-1,
    seed=42,
)

SARIMAX_ORDER = (1, 1, 1)
SARIMAX_SEASONAL_ORDER = (1, 0, 1, 7)


@dataclass
class RunConfig:
    """Knobs an experiment run may override from the CLI."""

    horizons: list[int] = field(default_factory=lambda: list(HORIZONS))
    quantiles: list[float] = field(default_factory=lambda: list(QUANTILES))
    origins: int = BACKTEST_ORIGINS
    fold_days: int = BACKTEST_FOLD_DAYS
    include_sarimax: bool = True
    sarimax_max_series: int = 12   # SARIMAX is per-series and slow; cap for CI
    seed: int = 42
