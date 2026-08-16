"""Leakage and correctness guards.

These are the tests that would have caught the two bugs most likely to make
this project silently wrong: a feature built from the future, and a training
fold whose labels extend past the forecast origin.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from farmlink_price import backtest, calendar_lk, clean, config as C, features  # noqa: E402


@pytest.fixture(scope="module")
def toy_panel() -> pd.DataFrame:
    """Deterministic two-series panel with a known trend and no gaps."""
    dates = pd.date_range("2020-01-01", periods=400, freq="D")
    rows = []
    rng = np.random.default_rng(0)
    for item, market, typ, base in [
        ("Carrot", "Dambulla", "Wholesale", 100.0),
        ("Carrot", "Pettah", "Wholesale", 120.0),
        ("Carrot", "Dambulla", "Retail", 140.0),
        ("Carrot", "Pettah", "Retail", 160.0),
    ]:
        walk = base * np.exp(np.cumsum(rng.normal(0, 0.01, len(dates))))
        rows.append(pd.DataFrame({"Date": dates, "Item": item, "Market": market,
                                  "Type": typ, "Price": walk}))
    return pd.concat(rows, ignore_index=True)


@pytest.fixture(scope="module")
def toy_weather() -> pd.DataFrame:
    dates = pd.date_range("2019-09-01", periods=600, freq="D")
    frames = []
    rng = np.random.default_rng(1)
    for site in C.WEATHER_SITES:
        frames.append(pd.DataFrame({
            "Date": dates, "site": site,
            "temperature_2m_max": 30 + rng.normal(0, 2, len(dates)),
            "temperature_2m_min": 22 + rng.normal(0, 2, len(dates)),
            "temperature_2m_mean": 26 + rng.normal(0, 2, len(dates)),
            "precipitation_sum": np.abs(rng.normal(4, 6, len(dates))),
            "relative_humidity_2m_mean": 75 + rng.normal(0, 5, len(dates)),
            "shortwave_radiation_sum": 18 + rng.normal(0, 3, len(dates)),
        }))
    return pd.concat(frames, ignore_index=True)


# --------------------------------------------------------------------------
def test_target_is_future_log_return(toy_panel, toy_weather):
    """y_h must equal log P[t+h] - log P[t], exactly."""
    panel, _ = clean.clean_pipeline(toy_panel)
    feat = features.build_features(panel, toy_weather, horizons=[7])

    one = feat[feat.series_id == feat.series_id.iloc[0]].sort_values("Date").reset_index(drop=True)
    lp = one["log_price"].to_numpy()
    y = one["y_7"].to_numpy()
    expected = np.full_like(y, np.nan)
    expected[:-7] = lp[7:] - lp[:-7]

    m = np.isfinite(y) & np.isfinite(expected)
    assert m.sum() > 100
    np.testing.assert_allclose(y[m], expected[m], atol=1e-9)


def test_no_target_columns_in_features(toy_panel, toy_weather):
    panel, _ = clean.clean_pipeline(toy_panel)
    feat = features.build_features(panel, toy_weather, horizons=[7, 28])
    cols = features.feature_columns(feat, horizons=[7, 28])
    assert not any(c.startswith("y_") for c in cols)
    features.assert_no_leakage(feat, cols, 7)


def test_lag_features_use_only_the_past(toy_panel, toy_weather):
    """lag_k at time t must equal log_price at t-k, for every k."""
    panel, _ = clean.clean_pipeline(toy_panel)
    feat = features.build_features(panel, toy_weather, horizons=[7])
    one = feat[feat.series_id == feat.series_id.iloc[0]].sort_values("Date").reset_index(drop=True)

    for k in (1, 7, 28):
        lag = one[f"lag_{k}"].to_numpy()
        lp = one["log_price"].to_numpy()
        m = np.isfinite(lag[k:])
        np.testing.assert_allclose(lag[k:][m], lp[:-k][m], atol=1e-9)


def test_rolling_features_exclude_current_value(toy_panel, toy_weather):
    """roll_mean_w must be computed on shifted data, so a spike today cannot
    appear in today's own rolling mean."""
    panel, _ = clean.clean_pipeline(toy_panel)
    feat = features.build_features(panel, toy_weather, horizons=[7])
    one = feat[feat.series_id == feat.series_id.iloc[0]].sort_values("Date").reset_index(drop=True)

    lp = one["log_price"]
    expected = lp.shift(1).rolling(7, min_periods=3).mean().to_numpy()
    got = one["roll_mean_7"].to_numpy()
    m = np.isfinite(expected) & np.isfinite(got)
    np.testing.assert_allclose(got[m], expected[m], atol=1e-9)


# --------------------------------------------------------------------------
def test_train_labels_never_cross_the_origin(toy_panel, toy_weather):
    """The embargo rule: every training row's label date must be <= origin.

    This is the test that protects the headline metric. Without the embargo a
    row anchored 3 days before the origin would carry a label from 25 days
    after it at h=28.
    """
    panel, _ = clean.clean_pipeline(toy_panel)
    feat = features.build_features(panel, toy_weather, horizons=[28])
    folds = backtest.make_folds(feat["Date"], n_origins=2, fold_days=30, min_train_days=200)
    assert folds

    for fold in folds:
        train, test = backtest.split_fold(feat, fold, 28, "y_28")
        label_dates = train["Date"] + pd.Timedelta(days=28)
        assert (label_dates <= fold.origin).all(), "training label crossed the origin"
        assert (test["Date"] >= fold.test_start).all()
        assert (test["Date"] <= fold.test_end).all()
        assert train["Date"].max() < test["Date"].min()


def test_folds_are_disjoint():
    dates = pd.Series(pd.date_range("2018-01-01", periods=2000, freq="D"))
    folds = backtest.make_folds(dates, n_origins=5, fold_days=90)
    assert len(folds) == 5
    for a, b in zip(folds, folds[1:]):
        assert a.test_end < b.test_start


# --------------------------------------------------------------------------
def test_zero_prices_treated_as_missing():
    dates = pd.date_range("2021-01-01", periods=40, freq="D")
    price = np.full(40, 100.0)
    price[10] = 0.0
    raw = pd.DataFrame({"Date": dates, "Item": "Carrot", "Market": "Dambulla",
                        "Type": "Wholesale", "Price": price})
    panel = clean.build_panel(raw)
    assert panel.loc[panel.Date == dates[10], "price_raw"].isna().all()
    assert (panel["price"].dropna() > 0).all()


def test_forward_fill_is_bounded():
    """A stale quote may be carried at most MAX_GAP_FFILL days."""
    dates = pd.date_range("2021-01-01", periods=40, freq="D")
    raw = pd.DataFrame({"Date": dates, "Item": "Carrot", "Market": "Dambulla",
                        "Type": "Wholesale", "Price": 100.0})
    raw = raw.drop(index=range(5, 20))  # a 15-day hole
    panel = clean.build_panel(raw)
    filled = panel.dropna(subset=["price"])
    assert filled["gap_age"].max() <= C.MAX_GAP_FFILL


def test_poya_days_are_monthly_full_moons():
    cal = calendar_lk.build_calendar("2024-01-01", "2024-12-31")
    n_poya = int(cal["is_poya"].sum())
    assert 11 <= n_poya <= 13, f"expected ~12 Poya days, got {n_poya}"
    assert cal.loc[cal.is_vesak_poya == 1, "Date"].dt.month.eq(5).all()


def test_new_year_flag_lands_on_april_13_14():
    cal = calendar_lk.build_calendar("2025-01-01", "2025-12-31")
    ny = cal.loc[cal.is_new_year == 1, "Date"]
    assert set(ny.dt.day) == {13, 14}
    assert set(ny.dt.month) == {4}


# --------------------------------------------------------------------------
def test_wape_matches_hand_calculation():
    actual = np.array([100.0, 200.0, 300.0])
    pred = np.array([110.0, 180.0, 330.0])
    # |10| + |20| + |30| = 60 over 600
    assert backtest.wape(actual, pred) == pytest.approx(0.1)


def test_random_walk_predicts_zero_return(toy_panel, toy_weather):
    from farmlink_price import models

    panel, _ = clean.clean_pipeline(toy_panel)
    feat = features.build_features(panel, toy_weather, horizons=[7])
    rw = models.RandomWalk()
    assert np.allclose(rw.predict(feat, []), 0.0)


def test_directional_accuracy_ignores_flat_forecasts():
    y = np.array([0.1, -0.1, 0.2])
    assert np.isnan(backtest.directional_accuracy(y, np.zeros(3)))
    assert backtest.directional_accuracy(y, y) == pytest.approx(1.0)
