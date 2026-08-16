"""End-to-end experiment run.

Reproduces every number quoted in the README:

    python scripts/run_experiments.py            # full run
    python scripts/run_experiments.py --quick    # 3 folds, 2 horizons (CI)

Outputs land in reports/results/ as CSV so they can be diffed between runs.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from farmlink_price import backtest, clean, config as C, features, ingest, models  # noqa: E402

MIN_COVERAGE = 0.30  # series quoted on fewer than 30% of days are excluded


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="short run for CI")
    ap.add_argument("--force-download", action="store_true")
    args = ap.parse_args()

    horizons = [7, 28] if args.quick else C.HORIZONS
    q_horizons = [7] if args.quick else [7, 28]
    origins = 3 if args.quick else C.BACKTEST_ORIGINS

    t0 = time.time()
    stamp = lambda msg: print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)

    # ---- data ----------------------------------------------------------
    stamp("ingesting")
    prices, weather = ingest.ingest_all(force=args.force_download)
    panel, quality = clean.clean_pipeline(prices)
    quality.to_csv(C.RESULTS / "data_quality.csv")
    stamp(f"panel {panel.shape}  |  {panel.series_id.nunique()} series")

    feat = features.build_features(panel, weather, horizons=C.HORIZONS)
    feat.to_parquet(C.PROCESSED / "features.parquet", index=False)

    coverage = feat.groupby("series_id")["is_observed"].mean()
    keep = coverage[coverage >= MIN_COVERAGE].index
    dropped = sorted(set(coverage.index) - set(keep))
    feat = feat[feat["series_id"].isin(keep)].copy()
    stamp(f"kept {len(keep)}/{len(coverage)} series (>={MIN_COVERAGE:.0%} quoted); "
          f"dropped: {dropped}")

    cols = features.feature_columns(feat)
    features.assert_no_leakage(feat, cols, horizons[0])
    stamp(f"design matrix {feat.shape}  |  {len(cols)} features")

    # ---- point forecasts ------------------------------------------------
    stamp("point-forecast backtest")
    metrics, preds = backtest.run_backtest(
        feat, cols, horizons=horizons, n_origins=origins, fold_days=C.BACKTEST_FOLD_DAYS
    )
    summary = backtest.summarise(metrics)
    metrics.to_csv(C.RESULTS / "backtest_folds.csv", index=False)
    summary.to_csv(C.RESULTS / "backtest_summary.csv", index=False)
    preds.to_parquet(C.PROCESSED / "predictions.parquet", index=False)
    print("\n=== POINT FORECAST SUMMARY ===")
    print(summary.to_string(index=False))

    item_tbl = backtest.per_item_breakdown(preds)
    item_tbl.to_csv(C.RESULTS / "per_item_wape.csv", index=False)

    # ---- statistical significance ---------------------------------------
    stamp("significance vs random walk")
    sig = significance_tests(preds, horizons)
    sig.to_csv(C.RESULTS / "significance.csv", index=False)
    print("\n=== DIEBOLD-MARIANO vs RANDOM WALK ===")
    print(sig.to_string(index=False))

    # ---- interval forecasts ---------------------------------------------
    stamp("quantile backtest")
    qmetrics, qpreds = backtest.run_quantile_backtest(
        feat, cols, horizons=q_horizons, n_origins=origins,
        fold_days=C.BACKTEST_FOLD_DAYS
    )
    qmetrics.to_csv(C.RESULTS / "quantile_folds.csv", index=False)
    qsummary = (
        qmetrics.groupby("horizon", as_index=False)
        .agg(coverage=("coverage", "mean"), nominal=("nominal", "first"),
             rel_width=("rel_width", "mean"), n=("n", "sum"), folds=("fold", "nunique"))
    )
    qsummary["calibration_gap"] = qsummary["coverage"] - qsummary["nominal"]
    qsummary.to_csv(C.RESULTS / "quantile_summary.csv", index=False)
    qpreds.to_parquet(C.PROCESSED / "quantile_predictions.parquet", index=False)
    print("\n=== INTERVAL CALIBRATION (P10-P90) ===")
    print(qsummary.to_string(index=False))

    # ---- final model + importance ---------------------------------------
    stamp("final fit + feature importance")
    imp_frames = []
    for h in horizons:
        tgt = f"y_{h}"
        train = feat[feat[tgt].notna()]
        mdl = models.LGBMForecaster(horizon=h).fit(train, cols, tgt)
        imp = mdl.feature_importance()
        imp["gain_pct"] = 100 * imp["gain"] / imp["gain"].sum()
        imp["horizon"] = h
        imp_frames.append(imp)
    importance = pd.concat(imp_frames, ignore_index=True)
    importance.to_csv(C.RESULTS / "feature_importance.csv", index=False)
    print("\n=== TOP FEATURES (h=7) ===")
    print(importance[importance.horizon == horizons[min(1, len(horizons)-1)]]
          .head(15)[["feature", "gain_pct"]].to_string(index=False))

    # ---- headline json ---------------------------------------------------
    headline = build_headline(summary, qsummary, sig, feat, panel, keep, coverage)
    (C.RESULTS / "headline.json").write_text(json.dumps(headline, indent=2, default=str))
    print("\n=== HEADLINE ===")
    print(json.dumps(headline, indent=2, default=str))
    stamp("done")


def significance_tests(preds: pd.DataFrame, horizons: list[int]) -> pd.DataFrame:
    """Diebold-Mariano test of LightGBM vs the random walk.

    Forecast errors from overlapping h-step windows are serially correlated, so
    a plain paired t-test overstates significance. DM with a Newey-West HAC
    variance at lag h-1 is the standard correction and is what is reported.
    """
    rows = []
    for h in horizons:
        a = preds[(preds.horizon == h) & (preds.model == "lgbm")]
        b = preds[(preds.horizon == h) & (preds.model == "random_walk")]
        key = ["Date", "series_id", "fold"]
        m = a.merge(b, on=key, suffixes=("_m", "_b"))
        if m.empty:
            continue
        # Loss differential on absolute error; negative means the model wins.
        d = ((m.actual_m - m.pred_m).abs() - (m.actual_b - m.pred_b).abs()).to_numpy(float)
        d = d[np.isfinite(d)]
        n = len(d)
        dbar = d.mean()
        lag = max(0, h - 1)
        gamma0 = np.var(d, ddof=1)
        var = gamma0
        for k in range(1, lag + 1):
            if k >= n:
                break
            cov = np.cov(d[:-k], d[k:], ddof=1)[0, 1]
            var += 2 * (1 - k / (lag + 1)) * cov
        var = max(var, 1e-12)
        dm = dbar / np.sqrt(var / n)
        from scipy.stats import norm  # scipy ships with scikit-learn
        p = float(2 * norm.cdf(-abs(dm)))
        rows.append({
            "horizon": h, "n_pairs": n, "mean_loss_diff_lkr": float(dbar),
            "dm_stat": float(dm), "p_value": p,
            "verdict": "lgbm better" if dbar < 0 and p < 0.05 else
                       ("no difference" if p >= 0.05 else "random walk better"),
        })
    return pd.DataFrame(rows)


def build_headline(summary, qsummary, sig, feat, panel, keep, coverage) -> dict:
    best = summary[summary.model == "lgbm"].set_index("horizon")
    rw = summary[summary.model == "random_walk"].set_index("horizon")
    out = {
        "dataset": {
            "rows_raw": int(panel.shape[0]),
            "series_total": int(len(coverage)),
            "series_modelled": int(len(keep)),
            "date_start": str(panel.Date.min().date()),
            "date_end": str(panel.Date.max().date()),
            "pct_days_quoted": round(100 * float(panel.is_observed.mean()), 1),
            "n_features": int(len(features.feature_columns(feat))),
        },
        "horizons": {},
    }
    for h in best.index:
        out["horizons"][int(h)] = {
            "wape_lgbm": round(float(best.loc[h, "wape"]), 4),
            "wape_random_walk": round(float(rw.loc[h, "wape"]), 4),
            "skill_vs_rw_pct": round(100 * float(best.loc[h, "skill_vs_rw"]), 1),
            "directional_accuracy": round(float(best.loc[h, "dir_acc"]), 3),
            "mae_lkr": round(float(best.loc[h, "mae"]), 1),
        }
    for _, r in qsummary.iterrows():
        h = int(r["horizon"])
        out["horizons"].setdefault(h, {})
        out["horizons"][h]["p10_p90_coverage"] = round(float(r["coverage"]), 3)
        out["horizons"][h]["p10_p90_rel_width"] = round(float(r["rel_width"]), 3)
    out["significance"] = sig.to_dict("records")
    return out


if __name__ == "__main__":
    main()
