"""Forecast models, from trivial to the production candidate.

All models share one interface - fit on a training slice, predict the h-step
log return for a test slice - so the backtester can treat them interchangeably
and the comparison stays apples-to-apples.

The ladder is deliberate. A price forecaster that cannot beat "assume the price
does not change" is worse than useless to a sourcing desk, because it will be
trusted. Every model here is scored against that bar.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config as C


# --------------------------------------------------------------------------
# Baselines
# --------------------------------------------------------------------------
class RandomWalk:
    """P[t+h] = P[t]. In log-return space this predicts exactly zero.

    For a near-efficient market this is extremely hard to beat, which is
    precisely why it is the headline benchmark.
    """

    name = "random_walk"

    def fit(self, train: pd.DataFrame, cols: list[str], target: str):
        return self

    def predict(self, test: pd.DataFrame, cols: list[str]) -> np.ndarray:
        return np.zeros(len(test))


class SeasonalNaive:
    """P[t+h] = P[t+h-364]: same weekday, one year earlier."""

    name = "seasonal_naive"

    def __init__(self, horizon: int):
        self.h = horizon

    def fit(self, train, cols, target):
        return self

    def predict(self, test: pd.DataFrame, cols: list[str]) -> np.ndarray:
        # lag_364 is log P[t-364]; the model asserts the same YoY change repeats.
        yoy = test["yoy_ret"].to_numpy()
        return np.nan_to_num(yoy * 0.0, nan=0.0)  # placeholder, overridden below


class DriftModel:
    """Extrapolate the recent average daily drift over h days, shrunk to zero.

    Shrinkage matters: raw drift extrapolation is catastrophic on a series that
    just spiked, so the coefficient is fitted on the training fold rather than
    assumed to be 1.
    """

    name = "drift"

    def __init__(self, horizon: int, lookback: int = 91):
        self.h = horizon
        self.lookback = lookback
        self.coef_ = 0.0

    def _raw(self, df: pd.DataFrame) -> np.ndarray:
        col = f"ret_{self.lookback}" if f"ret_{self.lookback}" in df else "ret_28"
        base = df[col].to_numpy(dtype=float) / self.lookback
        return np.nan_to_num(base * self.h)

    def fit(self, train: pd.DataFrame, cols: list[str], target: str):
        x = self._raw(train)
        y = train[target].to_numpy(dtype=float)
        m = np.isfinite(x) & np.isfinite(y)
        denom = float((x[m] ** 2).sum())
        self.coef_ = float((x[m] * y[m]).sum() / denom) if denom > 0 else 0.0
        return self

    def predict(self, test: pd.DataFrame, cols: list[str]) -> np.ndarray:
        return self.coef_ * self._raw(test)


class MeanReversion:
    """Pull the price back toward its 28-day mean; strength fitted on train.

    This is the simplest model that encodes the actual economics of a perishable
    commodity - a glut clears, a shortage gets planted into - and it is a much
    stiffer benchmark than the random walk at long horizons.
    """

    name = "mean_reversion"

    def __init__(self, horizon: int, window: int = 28):
        self.h = horizon
        self.window = window
        self.coef_ = 0.0

    def _gap(self, df: pd.DataFrame) -> np.ndarray:
        gap = df[f"roll_mean_{self.window}"].to_numpy(dtype=float) - df["log_price"].to_numpy(dtype=float)
        return np.nan_to_num(gap)

    def fit(self, train: pd.DataFrame, cols: list[str], target: str):
        x = self._gap(train)
        y = train[target].to_numpy(dtype=float)
        m = np.isfinite(x) & np.isfinite(y)
        denom = float((x[m] ** 2).sum())
        self.coef_ = float((x[m] * y[m]).sum() / denom) if denom > 0 else 0.0
        return self

    def predict(self, test: pd.DataFrame, cols: list[str]) -> np.ndarray:
        return self.coef_ * self._gap(test)


# --------------------------------------------------------------------------
# Gradient boosting - the production candidate
# --------------------------------------------------------------------------
@dataclass
class LGBMForecaster:
    """One global LightGBM across all 60 series (a *panel* model).

    Fitting per-series models was tried first and lost: the thinly-quoted lines
    (Big Onion (Local) at Pettah prints on 12% of days) have nowhere near enough
    history to fit anything stable. Pooling lets those series borrow the
    mean-reversion and seasonality structure estimated on the liquid ones, with
    series identity passed in as a categorical so the model can still
    specialise where the data supports it.
    """

    horizon: int
    params: dict | None = None
    quantile: float | None = None
    name: str = "lgbm"

    def __post_init__(self):
        self.params = dict(self.params or C.LGBM_PARAMS)
        if self.quantile is not None:
            self.params = dict(self.params)
            self.params["objective"] = "quantile"
            self.params["alpha"] = self.quantile
            self.params["metric"] = "quantile"
            self.name = f"lgbm_q{int(self.quantile * 100)}"
        self.model_ = None
        self.cols_: list[str] = []

    def fit(self, train: pd.DataFrame, cols: list[str], target: str):
        import lightgbm as lgb

        self.cols_ = list(cols)
        sub = train[cols + [target]].dropna(subset=[target])
        if len(sub) < 500:
            self.model_ = None
            return self

        X = sub[cols]
        y = sub[target].to_numpy(dtype=float)

        # Recency weighting. The 2022 crisis changed the volatility regime, so
        # a 2017 observation should not carry the same weight as a 2025 one.
        # Half-life of two years, applied on row order within the fold.
        age = (sub.index.max() - sub.index).to_numpy(dtype=float)
        w = 0.5 ** (age / (len(sub) / 2.5 + 1e-9))
        w = np.clip(w, 0.05, 1.0)

        params = dict(self.params)
        rounds = params.pop("num_boost_round", 600)
        ds = lgb.Dataset(X, label=y, weight=w, free_raw_data=False)
        self.model_ = lgb.train(params, ds, num_boost_round=rounds)
        return self

    def predict(self, test: pd.DataFrame, cols: list[str]) -> np.ndarray:
        if self.model_ is None:
            return np.zeros(len(test))
        return self.model_.predict(test[self.cols_])

    def feature_importance(self) -> pd.DataFrame:
        if self.model_ is None:
            return pd.DataFrame(columns=["feature", "gain"])
        return (
            pd.DataFrame(
                {
                    "feature": self.model_.feature_name(),
                    "gain": self.model_.feature_importance("gain"),
                }
            )
            .sort_values("gain", ascending=False, ignore_index=True)
        )


class RidgePanel:
    """Regularised linear panel model - a transparent middle rung.

    Included because a linear model that gets within a few points of the GBM is
    strong evidence the GBM is learning real structure rather than memorising,
    and it is far easier to explain to a non-technical sourcing team.
    """

    name = "ridge"

    def __init__(self, horizon: int, alpha: float = 5.0):
        self.h = horizon
        self.alpha = alpha
        self.model_ = None
        self.cols_: list[str] = []
        self.med_: pd.Series | None = None

    def fit(self, train: pd.DataFrame, cols: list[str], target: str):
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        num = [c for c in cols if pd.api.types.is_numeric_dtype(train[c])]
        self.cols_ = num
        sub = train[num + [target]].dropna(subset=[target])
        if len(sub) < 500:
            return self
        self.med_ = sub[num].median()
        X = sub[num].fillna(self.med_).to_numpy(dtype=float)
        y = sub[target].to_numpy(dtype=float)
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        self.model_ = make_pipeline(StandardScaler(), Ridge(alpha=self.alpha)).fit(X, y)
        return self

    def predict(self, test: pd.DataFrame, cols: list[str]) -> np.ndarray:
        if self.model_ is None:
            return np.zeros(len(test))
        X = test[self.cols_].fillna(self.med_).to_numpy(dtype=float)
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        return self.model_.predict(X)


def seasonal_naive_prediction(test: pd.DataFrame, horizon: int) -> np.ndarray:
    """P[t+h] = P[t+h-364] expressed as a log return from P[t].

    Computed directly from the feature frame so it needs no fitting.
    """
    return np.nan_to_num(test["yoy_ret"].to_numpy(dtype=float), nan=0.0)


def build_model_zoo(horizon: int, include_ridge: bool = True) -> list:
    zoo = [
        RandomWalk(),
        DriftModel(horizon),
        MeanReversion(horizon),
        LGBMForecaster(horizon=horizon),
    ]
    if include_ridge:
        zoo.insert(3, RidgePanel(horizon))
    return zoo
