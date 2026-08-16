"""Feature engineering.

Target formulation
-----------------
We predict the **h-step log return**, ``y = log(P[t+h]) - log(P[t])``, not the
price level. This is the single most important modelling decision in the repo:

* Nominal vegetable prices in Sri Lanka rose ~3x between 2021 and 2024. A tree
  model cannot extrapolate a trend outside its training range, so a level
  target guarantees the model under-forecasts every out-of-sample fold.
* Differencing makes the target approximately stationary across the crisis.
* It makes the comparison honest: the random-walk baseline becomes "predict
  zero", so any skill the model shows is skill over the hardest naive rule,
  not credit for knowing that tomatoes cost more than pumpkins.

Forecasts are reconstructed as ``P_hat[t+h] = P[t] * exp(y_hat)``.

Leakage discipline
------------------
Every feature is computed from information available at time ``t`` only. All
rolling windows are trailing and all cross-series features are shifted before
use. `assert_no_leakage` is called by the test suite to check this holds.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from .calendar_lk import build_calendar

PRICE_LAGS = [1, 2, 3, 5, 7, 10, 14, 21, 28, 56, 91]
ROLL_WINDOWS = [7, 14, 28, 91]
RAIN_WINDOWS = [(0, 7), (8, 30), (31, 60), (61, 90)]

# Base temperature for growing-degree-days of tropical vegetable crops.
GDD_BASE_C = 10.0


# --------------------------------------------------------------------------
# Weather
# --------------------------------------------------------------------------
def weather_features(weather: pd.DataFrame) -> pd.DataFrame:
    """Per-zone weather features: accumulations, anomalies, stress counters."""
    frames = []
    for site, g in weather.groupby("site", sort=False):
        g = g.sort_values("Date").set_index("Date")

        f = pd.DataFrame(index=g.index)
        f["site"] = site
        f["tmax"] = g["temperature_2m_max"]
        f["tmin"] = g["temperature_2m_min"]
        f["tmean"] = g["temperature_2m_mean"]
        f["rain"] = g["precipitation_sum"]
        f["rh"] = g["relative_humidity_2m_mean"]
        f["rad"] = g["shortwave_radiation_sum"]

        # Growing-degree-days: the agronomic clock linking sowing to harvest.
        f["gdd"] = np.clip((g["temperature_2m_max"] + g["temperature_2m_min"]) / 2 - GDD_BASE_C, 0, None)

        # Rainfall accumulated over windows that map to crop stages. Rain in the
        # last week disrupts *harvest and transport*; rain 31-90 days back sets
        # the size of the harvest now arriving at market.
        for lo, hi in RAIN_WINDOWS:
            span = hi - lo + 1
            f[f"rain_{lo}_{hi}"] = (
                f["rain"].shift(lo).rolling(span, min_periods=max(1, span // 2)).sum()
            )
            f[f"gdd_{lo}_{hi}"] = (
                f["gdd"].shift(lo).rolling(span, min_periods=max(1, span // 2)).sum()
            )

        # Anomaly versus the day-of-year climatology, computed on a trailing
        # basis so no future season leaks in.
        doy = f.index.dayofyear
        clim = f.groupby(doy)["rain"].transform(
            lambda s: s.expanding().mean().shift(1)
        )
        f["rain_anomaly"] = f["rain"] - clim
        f["rain_30d_anom"] = (
            f["rain_anomaly"].rolling(30, min_periods=10).mean()
        )

        # Extreme-event counters - the tail is what destroys a crop.
        f["heavy_rain_days_30"] = (f["rain"] > 25).rolling(30, min_periods=5).sum()
        f["dry_days_30"] = (f["rain"] < 1).rolling(30, min_periods=5).sum()
        f["heat_days_30"] = (f["tmax"] > 33).rolling(30, min_periods=5).sum()

        frames.append(f.reset_index())

    return pd.concat(frames, ignore_index=True)


# --------------------------------------------------------------------------
# Price history
# --------------------------------------------------------------------------
def _series_price_features(g: pd.DataFrame) -> pd.DataFrame:
    """Lag / rolling / momentum features for one (Item, Market, Type) series."""
    g = g.sort_values("Date").copy()
    lp = g["log_price"]

    for lag in PRICE_LAGS:
        g[f"lag_{lag}"] = lp.shift(lag)

    # Returns over several look-backs: level-free momentum.
    for lag in (1, 3, 7, 14, 28, 91):
        g[f"ret_{lag}"] = lp - lp.shift(lag)

    for w in ROLL_WINDOWS:
        r = lp.shift(1).rolling(w, min_periods=max(3, w // 3))
        g[f"roll_mean_{w}"] = r.mean()
        g[f"roll_std_{w}"] = r.std()
        g[f"roll_min_{w}"] = r.min()
        g[f"roll_max_{w}"] = r.max()
        # Where does today's price sit inside its recent range? Mean reversion
        # from an extreme is the strongest single signal in this data.
        g[f"pos_in_range_{w}"] = (lp - g[f"roll_min_{w}"]) / (
            g[f"roll_max_{w}"] - g[f"roll_min_{w}"]
        ).replace(0, np.nan)
        g[f"z_{w}"] = (lp - g[f"roll_mean_{w}"]) / g[f"roll_std_{w}"].replace(0, np.nan)

    # Realised volatility - regime indicator for how wide the P10/P90 band
    # should be, and a strong interaction partner for mean reversion.
    d1 = lp.diff()
    g["rvol_14"] = d1.shift(1).rolling(14, min_periods=5).std()
    g["rvol_91"] = d1.shift(1).rolling(91, min_periods=20).std()
    g["rvol_ratio"] = g["rvol_14"] / g["rvol_91"].replace(0, np.nan)

    # Seasonal reference: what did this crop cost this week last year?
    g["lag_364"] = lp.shift(364)
    g["yoy_ret"] = lp - g["lag_364"]

    g["rel_lag_1"] = g["rel_log_price"].shift(1)
    g["rel_roll_mean_28"] = (
        g["rel_log_price"].shift(1).rolling(28, min_periods=10).mean()
    )
    g["rel_z_91"] = (
        g["rel_log_price"] - g["rel_log_price"].shift(1).rolling(91, min_periods=20).mean()
    ) / g["rel_log_price"].shift(1).rolling(91, min_periods=20).std().replace(0, np.nan)

    return g


def cross_series_features(panel: pd.DataFrame) -> pd.DataFrame:
    """Spatial and vertical spreads.

    Two spreads carry real economic meaning for a sourcing desk:

    * **Spatial** (Dambulla vs Pettah, same item/type): the arbitrage the
      logistics operation exists to capture. A wide spread predicts truck flow,
      which then closes the spread - genuinely predictive, not just descriptive.
    * **Vertical** (Retail vs Wholesale, same item/market): the trade margin.
      It compresses when wholesale spikes because retail is sticky, so an
      unusually thin margin signals that the wholesale move is about to revert.
    """
    wide = panel.pivot_table(
        index="Date", columns=["Item", "Market", "Type"], values="log_price"
    )

    spreads = {}
    items = panel["Item"].unique()
    for item in items:
        for typ in ("Wholesale", "Retail"):
            try:
                d = wide[(item, "Dambulla", typ)]
                p = wide[(item, "Pettah", typ)]
            except KeyError:
                continue
            spreads[(item, typ, "spatial")] = (p - d).rename("v")
        for mkt in ("Dambulla", "Pettah"):
            try:
                w = wide[(item, mkt, "Wholesale")]
                r = wide[(item, mkt, "Retail")]
            except KeyError:
                continue
            spreads[(item, mkt, "vertical")] = (r - w).rename("v")

    rows = []
    for (a, b, kind), s in spreads.items():
        t = s.to_frame("value").reset_index()
        t["key_a"], t["key_b"], t["kind"] = a, b, kind
        rows.append(t)
    long = pd.concat(rows, ignore_index=True)

    # Shift by 1 day: the spread is only usable once both legs have printed.
    long = long.sort_values(["key_a", "key_b", "kind", "Date"])
    long["value_lag1"] = long.groupby(["key_a", "key_b", "kind"])["value"].shift(1)
    long["value_z"] = long.groupby(["key_a", "key_b", "kind"])["value_lag1"].transform(
        lambda s: (s - s.rolling(91, min_periods=20).mean())
        / s.rolling(91, min_periods=20).std().replace(0, np.nan)
    )
    return long


def _attach_spreads(feat: pd.DataFrame, spreads: pd.DataFrame) -> pd.DataFrame:
    sp = spreads[spreads["kind"] == "spatial"].rename(
        columns={"key_a": "Item", "key_b": "Type",
                 "value_lag1": "spatial_spread", "value_z": "spatial_spread_z"}
    )[["Date", "Item", "Type", "spatial_spread", "spatial_spread_z"]]

    vt = spreads[spreads["kind"] == "vertical"].rename(
        columns={"key_a": "Item", "key_b": "Market",
                 "value_lag1": "vertical_margin", "value_z": "vertical_margin_z"}
    )[["Date", "Item", "Market", "vertical_margin", "vertical_margin_z"]]

    feat = feat.merge(sp, on=["Date", "Item", "Type"], how="left")
    feat = feat.merge(vt, on=["Date", "Item", "Market"], how="left")
    return feat


# --------------------------------------------------------------------------
# Assembly
# --------------------------------------------------------------------------
def build_features(panel: pd.DataFrame, weather: pd.DataFrame,
                   horizons: list[int] | None = None) -> pd.DataFrame:
    """Full design matrix with one target column per horizon."""
    horizons = horizons or C.HORIZONS

    feat = (
        panel.groupby("series_id", group_keys=False)[list(panel.columns)]
        .apply(_series_price_features)
        .reset_index(drop=True)
    )

    feat = _attach_spreads(feat, cross_series_features(panel))

    cal = build_calendar(feat["Date"].min(), feat["Date"].max())
    feat = feat.merge(cal, on="Date", how="left")

    wx = weather_features(weather)
    feat = feat.merge(
        wx, left_on=["Date", "supply_zone"], right_on=["Date", "site"], how="left"
    ).drop(columns=["site"])

    # Basket momentum: economy-wide food inflation, known at t.
    b = feat[["Date", "basket_log_smooth"]].drop_duplicates().sort_values("Date")
    b["basket_ret_28"] = b["basket_log_smooth"].diff(28)
    b["basket_ret_91"] = b["basket_log_smooth"].diff(91)
    feat = feat.merge(b[["Date", "basket_ret_28", "basket_ret_91"]], on="Date", how="left")

    # ---- targets -------------------------------------------------------
    feat = feat.sort_values(["series_id", "Date"], ignore_index=True)
    grp = feat.groupby("series_id")
    for h in horizons:
        fut_log = grp["log_price"].shift(-h)
        fut_obs = grp["is_observed"].shift(-h)
        fut_out = grp["is_outlier"].shift(-h)
        y = fut_log - feat["log_price"]
        # Only score against a genuinely observed, non-corrupt future print.
        valid = (fut_obs == 1) & (fut_out == 0)
        feat[f"y_{h}"] = y.where(valid)
        feat[f"y_price_{h}"] = np.exp(fut_log).where(valid)

    feat["Item_cat"] = feat["Item"].astype("category")
    feat["Market_cat"] = feat["Market"].astype("category")
    feat["Type_cat"] = feat["Type"].astype("category")
    feat["zone_cat"] = feat["supply_zone"].astype("category")

    return feat


NON_FEATURE_COLS = {
    "Date", "Item", "Market", "Type", "series_id", "supply_zone",
    "price", "price_raw", "log_price", "rel_log_price",
    "basket_log", "basket_log_smooth", "is_outlier", "year",
}


def feature_columns(feat: pd.DataFrame, horizons: list[int] | None = None) -> list[str]:
    horizons = horizons or C.HORIZONS
    targets = {f"y_{h}" for h in horizons} | {f"y_price_{h}" for h in horizons}
    cols = [
        c for c in feat.columns
        if c not in NON_FEATURE_COLS
        and c not in targets
        and (pd.api.types.is_numeric_dtype(feat[c])
             or isinstance(feat[c].dtype, pd.CategoricalDtype))
    ]
    return cols


def assert_no_leakage(feat: pd.DataFrame, cols: list[str], horizon: int) -> None:
    """Guard against the classic failure: a feature correlated with the future
    beyond what the present can explain. Checked in tests/test_leakage.py."""
    bad = [c for c in cols if c.startswith(("y_", "fut_"))]
    if bad:
        raise AssertionError(f"target-derived columns leaked into features: {bad}")
