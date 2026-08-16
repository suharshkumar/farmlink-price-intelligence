"""Walk-forward evaluation.

The one rule that makes or breaks a price backtest
--------------------------------------------------
A training row anchored at time ``t`` carries a label built from ``P[t+h]``.
So filtering the training set by ``t <= origin`` is **not** enough - rows with
``origin - h < t <= origin`` have labels that peek past the origin. The correct
cut is ``t + h <= origin``, which is what `make_folds` enforces and what
`tests/test_leakage.py` asserts. Getting this wrong inflates 28-day scores by
roughly a third and is the most common silent bug in commodity forecasting.

Design
------
Expanding-window origins, disjoint contiguous test folds, no shuffling and no
early stopping on test data. Every model in the zoo sees exactly the same rows.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config as C
from . import models as M


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def wape(actual: np.ndarray, pred: np.ndarray) -> float:
    """Weighted absolute percentage error - the money metric.

    Preferred over MAPE because MAPE explodes on cheap produce (pumpkin at
    12 LKR/kg) and would let a model look good by nailing the expensive lines
    while missing the ones that move volume. WAPE weights by value, which is
    what the procurement budget actually cares about.
    """
    denom = np.abs(actual).sum()
    return float(np.abs(actual - pred).sum() / denom) if denom > 0 else np.nan


def smape(actual: np.ndarray, pred: np.ndarray) -> float:
    d = (np.abs(actual) + np.abs(pred)) / 2
    m = d > 0
    return float(np.mean(np.abs(actual[m] - pred[m]) / d[m]))


def directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray, deadband: float = 0.02) -> float:
    """Share of moves whose direction is called right, ignoring flat moves.

    A sourcing desk acts on direction ("buy now or wait a week"), so this is
    often more decision-relevant than the error magnitude.
    """
    if np.allclose(y_pred, 0.0):
        return np.nan  # a flat forecast expresses no direction; scoring it is meaningless
    m = np.abs(y_true) > deadband
    if m.sum() == 0:
        return np.nan
    return float((np.sign(y_true[m]) == np.sign(y_pred[m])).mean())


def pinball_loss(actual: np.ndarray, pred: np.ndarray, q: float) -> float:
    d = actual - pred
    return float(np.mean(np.maximum(q * d, (q - 1) * d)))


def evaluate_prices(actual: np.ndarray, pred: np.ndarray,
                    y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    err = actual - pred
    return {
        "n": int(len(actual)),
        "wape": wape(actual, pred),
        "mae": float(np.abs(err).mean()),
        "rmse": float(np.sqrt((err ** 2).mean())),
        "smape": smape(actual, pred),
        "bias": float(err.mean()),
        "dir_acc": directional_accuracy(y_true, y_pred),
    }


# --------------------------------------------------------------------------
# Folds
# --------------------------------------------------------------------------
@dataclass
class Fold:
    idx: int
    origin: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp


def make_folds(dates: pd.Series, n_origins: int, fold_days: int,
               min_train_days: int = C.MIN_TRAIN_DAYS) -> list[Fold]:
    """Contiguous, non-overlapping test folds ending at the last usable date."""
    dmin, dmax = pd.Timestamp(dates.min()), pd.Timestamp(dates.max())
    folds: list[Fold] = []
    end = dmax
    for i in range(n_origins):
        test_end = end
        test_start = test_end - pd.Timedelta(days=fold_days - 1)
        origin = test_start - pd.Timedelta(days=1)
        if (origin - dmin).days < min_train_days:
            break
        folds.append(Fold(i, origin, test_start, test_end))
        end = test_start - pd.Timedelta(days=1)
    return list(reversed(folds))


def split_fold(feat: pd.DataFrame, fold: Fold, horizon: int, target: str
               ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train/test slices with the horizon-aware embargo applied.

    Train: rows whose *label date* (t + h) is at or before the origin.
    Test:  rows anchored inside the fold window with an observed label.
    """
    label_date = feat["Date"] + pd.to_timedelta(horizon, unit="D")
    train = feat[(label_date <= fold.origin) & feat[target].notna()]
    test = feat[
        (feat["Date"] >= fold.test_start)
        & (feat["Date"] <= fold.test_end)
        & feat[target].notna()
        & feat["log_price"].notna()
    ]
    return train, test


# --------------------------------------------------------------------------
# Runner
# --------------------------------------------------------------------------
def run_backtest(feat: pd.DataFrame, cols: list[str], horizons: list[int],
                 n_origins: int = C.BACKTEST_ORIGINS,
                 fold_days: int = C.BACKTEST_FOLD_DAYS,
                 verbose: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score every model at every horizon across every fold.

    Returns (per-fold metrics, raw predictions).
    """
    rows, preds = [], []
    folds = make_folds(feat["Date"], n_origins, fold_days)
    if verbose:
        print(f"folds: {len(folds)}  "
              f"({folds[0].test_start.date()} -> {folds[-1].test_end.date()})")

    for h in horizons:
        target = f"y_{h}"
        for fold in folds:
            train, test = split_fold(feat, fold, h, target)
            if len(train) < 2000 or len(test) < 200:
                continue

            base_price = test["price"].to_numpy(dtype=float)
            actual_price = test[f"y_price_{h}"].to_numpy(dtype=float)
            y_true = test[target].to_numpy(dtype=float)

            zoo = M.build_model_zoo(h)
            fitted = [(m.name, m.fit(train, cols, target)) for m in zoo]
            fitted.append(("seasonal_naive", None))

            for name, mdl in fitted:
                if name == "seasonal_naive":
                    y_pred = M.seasonal_naive_prediction(test, h)
                else:
                    y_pred = mdl.predict(test, cols)
                y_pred = np.nan_to_num(y_pred, nan=0.0, posinf=0.0, neginf=0.0)
                # Cap at +/-100% log move: no sane forecast triples a price.
                y_pred = np.clip(y_pred, -0.7, 0.7)
                pred_price = base_price * np.exp(y_pred)

                mrow = evaluate_prices(actual_price, pred_price, y_true, y_pred)
                mrow.update(model=name, horizon=h, fold=fold.idx,
                            test_start=fold.test_start, test_end=fold.test_end)
                rows.append(mrow)

                if name in ("lgbm", "random_walk"):
                    preds.append(pd.DataFrame({
                        "Date": test["Date"].to_numpy(),
                        "series_id": test["series_id"].to_numpy(),
                        "Item": test["Item"].to_numpy(),
                        "Market": test["Market"].to_numpy(),
                        "Type": test["Type"].to_numpy(),
                        "horizon": h, "fold": fold.idx, "model": name,
                        "base_price": base_price,
                        "actual": actual_price,
                        "pred": pred_price,
                        "y_true": y_true, "y_pred": y_pred,
                    }))

            if verbose:
                best = min([r for r in rows if r["fold"] == fold.idx and r["horizon"] == h],
                           key=lambda r: r["wape"])
                print(f"  h={h:2d} fold={fold.idx} train={len(train):6d} "
                      f"test={len(test):5d}  best={best['model']:<15s} "
                      f"wape={best['wape']:.4f}")

    metrics = pd.DataFrame(rows)
    predictions = pd.concat(preds, ignore_index=True) if preds else pd.DataFrame()
    return metrics, predictions


def summarise(metrics: pd.DataFrame) -> pd.DataFrame:
    """Pool folds into one headline number per (model, horizon).

    Folds are pooled by *weighting on n*, not by averaging fold WAPEs: an
    unweighted mean would let a small fold with few quotes swing the headline.
    """
    m = metrics.copy()
    m["abs_err_sum"] = m["wape"] * m["n"]
    g = m.groupby(["horizon", "model"], as_index=False).agg(
        n=("n", "sum"),
        wape=("abs_err_sum", "sum"),
        mae=("mae", "mean"),
        rmse=("rmse", "mean"),
        dir_acc=("dir_acc", "mean"),
        bias=("bias", "mean"),
        folds=("fold", "nunique"),
    )
    g["wape"] = g["wape"] / g["n"]

    rw = g[g["model"] == "random_walk"][["horizon", "wape"]].rename(
        columns={"wape": "wape_rw"}
    )
    g = g.merge(rw, on="horizon", how="left")
    # Skill score: fraction of the random-walk error removed. Positive = useful.
    g["skill_vs_rw"] = 1 - g["wape"] / g["wape_rw"]
    return g.sort_values(["horizon", "wape"], ignore_index=True)


# --------------------------------------------------------------------------
# Quantile / interval forecasting
# --------------------------------------------------------------------------
def run_quantile_backtest(feat: pd.DataFrame, cols: list[str], horizons: list[int],
                          quantiles: list[float] | None = None,
                          n_origins: int = C.BACKTEST_ORIGINS,
                          fold_days: int = C.BACKTEST_FOLD_DAYS,
                          verbose: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit P10/P50/P90 models and score calibration, not just sharpness.

    A sourcing desk commits to a buyer at a price. What it needs is not a point
    estimate but an honest interval: "90% chance the Dambulla wholesale tomato
    price stays under X in two weeks". An interval is only useful if its stated
    coverage is its real coverage, so the headline number here is **empirical
    coverage** of the P10-P90 band, and the tie-breaker is interval width -
    anyone can hit 80% coverage with an infinitely wide band.
    """
    quantiles = quantiles or C.QUANTILES
    folds = make_folds(feat["Date"], n_origins, fold_days)
    rows, recs = [], []

    for h in horizons:
        target = f"y_{h}"
        for fold in folds:
            train, test = split_fold(feat, fold, h, target)
            if len(train) < 2000 or len(test) < 200:
                continue

            base = test["price"].to_numpy(dtype=float)
            actual = test[f"y_price_{h}"].to_numpy(dtype=float)

            qpred: dict[float, np.ndarray] = {}
            for q in quantiles:
                mdl = M.LGBMForecaster(horizon=h, quantile=q).fit(train, cols, target)
                yq = np.clip(np.nan_to_num(mdl.predict(test, cols)), -0.7, 0.7)
                qpred[q] = base * np.exp(yq)

            lo, hi = qpred[min(quantiles)], qpred[max(quantiles)]
            # Quantile crossing: independently-fitted quantiles can invert on
            # sparse regions. Sorting restores monotonicity, which is required
            # for the band to be interpretable at all.
            lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)

            covered = ((actual >= lo) & (actual <= hi)).mean()
            nominal = max(quantiles) - min(quantiles)
            row = {
                "horizon": h, "fold": fold.idx, "n": int(len(test)),
                "coverage": float(covered), "nominal": float(nominal),
                "calibration_gap": float(covered - nominal),
                "mean_width": float(np.mean(hi - lo)),
                # Width as a share of price: comparable across cheap and dear crops.
                "rel_width": float(np.mean((hi - lo) / np.maximum(base, 1e-9))),
            }
            for q in quantiles:
                row[f"pinball_q{int(q*100)}"] = pinball_loss(actual, qpred[q], q)
            rows.append(row)

            recs.append(pd.DataFrame({
                "Date": test["Date"].to_numpy(),
                "series_id": test["series_id"].to_numpy(),
                "Item": test["Item"].to_numpy(),
                "horizon": h, "fold": fold.idx,
                "base_price": base, "actual": actual,
                "p10": lo, "p50": qpred[0.5] if 0.5 in qpred else np.nan, "p90": hi,
            }))

            if verbose:
                print(f"  h={h:2d} fold={fold.idx} coverage={covered:.3f} "
                      f"(nominal {nominal:.2f})  rel_width={row['rel_width']:.3f}")

    return pd.DataFrame(rows), (pd.concat(recs, ignore_index=True) if recs else pd.DataFrame())


def per_item_breakdown(predictions: pd.DataFrame) -> pd.DataFrame:
    """WAPE by commodity, model and horizon - where the model earns its keep."""
    if predictions.empty:
        return pd.DataFrame()
    p = predictions.copy()
    p["abs_err"] = (p["actual"] - p["pred"]).abs()
    g = p.groupby(["horizon", "Item", "model"], as_index=False).agg(
        n=("actual", "size"),
        abs_err=("abs_err", "sum"),
        actual=("actual", "sum"),
        dir_hit=("y_true", lambda s: np.nan),
    )
    g["wape"] = g["abs_err"] / g["actual"]
    out = g.pivot_table(index=["horizon", "Item"], columns="model", values="wape")
    if {"lgbm", "random_walk"} <= set(out.columns):
        out["skill_vs_rw"] = 1 - out["lgbm"] / out["random_walk"]
    return out.reset_index().sort_values(["horizon", "skill_vs_rw"], ascending=[True, False])
