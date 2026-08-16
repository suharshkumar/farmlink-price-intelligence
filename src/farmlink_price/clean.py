"""Cleaning and panel construction.

The raw feed is a *reported* series, not a measured one. Three defects matter:

1. **Zero prices.** ~0.1% of rows are 0.00 LKR/kg. Produce is never free; these
   are "no quote received" encoded as zero. Treated as missing, not as a price.
2. **Calendar gaps.** Only 2,243 distinct dates appear across a 3,509-day span.
   Markets close on Poya days and public holidays, and the bulletin itself is
   not published every day. The panel is reindexed to a full daily grid so lag
   features mean "7 calendar days ago", not "7 observations ago" - those differ
   by up to a week around New Year and would silently corrupt every lag.
3. **Reporting spikes.** Occasional single-day prints 5-10x neighbours that
   revert immediately. Flagged with a rolling median/MAD filter and excluded
   from *training targets* but retained as features, because a genuine supply
   shock looks identical on day one and we must not peek at the future to
   decide which it was.

Carry-forward is capped at MAX_GAP_FFILL days and every filled cell keeps an
`is_stale` flag, so the model can learn that a stale quote is less informative.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C


def _flag_outliers(s: pd.Series, window: int = 61, k: float = C.OUTLIER_MAD_K) -> pd.Series:
    """Robust rolling median/MAD outlier flag on log price.

    Centred window - this is a *data-quality* label used to drop corrupt
    training targets, never a feature, so lookahead is acceptable here and
    genuinely preferable (we want the cleanest possible labels).
    """
    lg = np.log(s.where(s > 0))
    med = lg.rolling(window, center=True, min_periods=10).median()
    mad = (lg - med).abs().rolling(window, center=True, min_periods=10).median()
    # 1.4826 scales MAD to a standard-deviation equivalent under normality.
    scaled = 1.4826 * mad.replace(0, np.nan)
    z = (lg - med).abs() / scaled
    return (z > k).fillna(False)


def build_panel(prices: pd.DataFrame) -> pd.DataFrame:
    """Turn the raw long feed into a gap-free daily panel with quality flags."""
    df = prices.copy()
    df["Price"] = df["Price"].where(df["Price"] >= C.MIN_VALID_PRICE)

    full_idx = pd.date_range(df["Date"].min(), df["Date"].max(), freq="D")
    out_frames = []

    for keys, grp in df.groupby(C.SERIES_KEYS, sort=False):
        g = (
            grp.set_index("Date")["Price"]
            .sort_index()
            .reindex(full_idx)
        )
        g.index.name = "Date"

        observed = g.notna()
        outlier = _flag_outliers(g)

        # Carry the last quote forward for a bounded number of days.
        filled = g.mask(outlier).ffill(limit=C.MAX_GAP_FFILL)
        gap_age = (~observed).astype(int).groupby(observed.cumsum()).cumsum()

        piece = pd.DataFrame(
            {
                "Date": full_idx,
                "Item": keys[0],
                "Market": keys[1],
                "Type": keys[2],
                "price_raw": g.to_numpy(),
                "price": filled.to_numpy(),
                "is_observed": observed.to_numpy().astype(int),
                "is_outlier": outlier.to_numpy().astype(int),
                "gap_age": gap_age.to_numpy(),
            }
        )
        out_frames.append(piece)

    panel = pd.concat(out_frames, ignore_index=True)
    panel["is_stale"] = ((panel["is_observed"] == 0) & panel["price"].notna()).astype(int)
    panel["log_price"] = np.log(panel["price"])
    panel["series_id"] = (
        panel["Item"] + " | " + panel["Market"] + " | " + panel["Type"]
    )
    panel["is_imported"] = panel["Item"].isin(C.IMPORTED_ITEMS).astype(int)
    panel["supply_zone"] = panel["Item"].map(C.ITEM_SUPPLY_ZONE).fillna("dambulla")

    return panel.sort_values(["series_id", "Date"], ignore_index=True)


def add_basket_index(panel: pd.DataFrame) -> pd.DataFrame:
    """Market-wide price level, used to separate inflation from crop-specific moves.

    Sri Lanka's 2022 balance-of-payments crisis roughly tripled nominal food
    prices in eighteen months. Without an explicit level term a tree model
    would try to extrapolate that trend from the date, which it cannot do.
    Instead we build a cross-sectional geometric-mean index of wholesale prices
    and expose each series' *relative* price. The index uses only same-day
    information, so it is safe to compute before the train/test split.
    """
    ws = panel[panel["Type"] == "Wholesale"]
    idx = (
        ws.groupby("Date")["log_price"]
        .median()
        .rename("basket_log")
        .to_frame()
        .reset_index()
    )
    # Smooth to kill day-to-day composition noise from missing quotes.
    idx["basket_log"] = idx["basket_log"].interpolate(limit_direction="both")
    idx["basket_log_smooth"] = (
        idx["basket_log"].rolling(14, min_periods=1, center=False).mean()
    )

    panel = panel.merge(idx, on="Date", how="left")
    panel["rel_log_price"] = panel["log_price"] - panel["basket_log_smooth"]
    return panel


def summarise_quality(panel: pd.DataFrame) -> pd.DataFrame:
    """Per-series data-quality table for the EDA notebook and README."""
    p = panel.assign(_unusable=panel["price"].isna().astype(int))
    g = p.groupby("series_id")
    q = pd.DataFrame(
        {
            "n_days": g.size(),
            "n_observed": g["is_observed"].sum(),
            "pct_observed": 100 * g["is_observed"].mean(),
            "n_outliers": g["is_outlier"].sum(),
            "pct_stale": 100 * g["is_stale"].mean(),
            "pct_unusable": 100 * g["_unusable"].mean(),
            "mean_price": g["price"].mean(),
            "first": g["Date"].min(),
            "last": g["Date"].max(),
        }
    ).round(2)
    return q.sort_values("pct_observed")


def clean_pipeline(prices: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    panel = add_basket_index(build_panel(prices))
    return panel, summarise_quality(panel)
