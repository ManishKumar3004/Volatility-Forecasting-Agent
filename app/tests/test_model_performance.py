"""
test_model_performance.py
The formal, automated version of the Phase 4D/4E/4H diagnostic suite:
overfitting check, directional accuracy, regime-split, residual/spike
bias, feature importance, per-stock breakdown, final test-set
evaluation, error-distribution calibration, and val-vs-test
consistency (checks tuning didn't subtly overfit to validation).
"""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def get_metrics(y_true, y_pred) -> dict:
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def test_overfitting(model, X_train, y_train, X_val, y_val) -> dict:
    """Train vs Validation - checks the model isn't memorizing training data."""
    train_metrics = get_metrics(y_train, model.predict(X_train))
    val_metrics = get_metrics(y_val, model.predict(X_val))
    rmse_gap = val_metrics["rmse"] - train_metrics["rmse"]
    print(f"[performance] TRAIN vs VAL - Train RMSE: {train_metrics['rmse']:.5f}, "
          f"Val RMSE: {val_metrics['rmse']:.5f}, Gap: {rmse_gap:.5f}")
    return {"train": train_metrics, "val": val_metrics, "rmse_gap": rmse_gap}


def test_val_vs_test_consistency(model, X_val, y_val, X_test, y_test) -> dict:
    """
    VALIDATION vs TEST - checks whether performance on the TEST set
    (never touched during tuning) is reasonably consistent with
    VALIDATION performance (which WAS used for Optuna tuning). A large
    degradation on test would suggest tuning subtly overfit to the
    validation window rather than genuinely improving the model.
    """
    val_metrics = get_metrics(y_val, model.predict(X_val))
    test_metrics = get_metrics(y_test, model.predict(X_test))

    rmse_change_pct = ((test_metrics["rmse"] - val_metrics["rmse"])
                        / val_metrics["rmse"]) * 100
    r2_change = test_metrics["r2"] - val_metrics["r2"]

    # Flag (not necessarily fail) if test RMSE is meaningfully worse than val
    # - >15% relative RMSE increase is treated as a soft warning threshold
    flagged = rmse_change_pct > 15.0

    print(f"[performance] VAL vs TEST - Val RMSE: {val_metrics['rmse']:.5f}, "
          f"Test RMSE: {test_metrics['rmse']:.5f}, "
          f"RMSE change: {rmse_change_pct:+.1f}%, "
          f"R2 change: {r2_change:+.4f} - "
          f"{'WARNING: possible val-overfit' if flagged else 'OK'}")

    return {
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "rmse_change_pct": rmse_change_pct,
        "r2_change": r2_change,
        "flagged_possible_val_overfit": bool(flagged),
    }


def test_directional_accuracy(model, X, y, naive_col: str) -> float:
    preds = model.predict(X)
    actual_dir = (y.values > X[naive_col].values).astype(int)
    pred_dir = (preds > X[naive_col].values).astype(int)
    acc = float((actual_dir == pred_dir).mean())
    print(f"[performance] Directional accuracy: {acc*100:.1f}%")
    return acc


def test_regime_split(model, X, y, regime_col: str) -> dict:
    preds = model.predict(X)
    calm_mask = X[regime_col] < 0.5
    stressed_mask = X[regime_col] >= 0.5
    calm_rmse = float(np.sqrt(mean_squared_error(y.values[calm_mask], preds[calm_mask])))
    stressed_rmse = float(np.sqrt(mean_squared_error(y.values[stressed_mask], preds[stressed_mask])))
    print(f"[performance] Calm RMSE: {calm_rmse:.5f}, Stressed RMSE: {stressed_rmse:.5f}")
    return {"calm_rmse": calm_rmse, "stressed_rmse": stressed_rmse}


def test_spike_bias(model, X, y, spike_percentile: int = 90) -> dict:
    preds = model.predict(X)
    residuals = y.values - preds
    threshold = np.percentile(y.values, spike_percentile)
    spike_mask = y.values > threshold
    spike_bias = float(residuals[spike_mask].mean())
    spike_actual_mean = float(y.values[spike_mask].mean())
    relative_error = (spike_bias / spike_actual_mean) * 100 if spike_actual_mean != 0 else None
    print(f"[performance] Spike residual bias: {spike_bias:.5f} "
          f"({relative_error:.1f}% relative)")
    return {"spike_bias": spike_bias, "spike_actual_mean": spike_actual_mean,
            "relative_error_pct": relative_error, "n_spike_obs": int(spike_mask.sum())}


def test_error_distribution(model, X, y) -> dict:
    """
    Descriptive check: mean error (should be near zero) and % of
    errors within 1 SD / 2 SD of that mean.
    """
    preds = model.predict(X)
    errors = y.values - preds
    error_mean = float(errors.mean())
    error_std = float(errors.std())
    within_1sd = float((np.abs(errors - error_mean) <= error_std).mean() * 100)
    within_2sd = float((np.abs(errors - error_mean) <= 2 * error_std).mean() * 100)
    print(f"[performance] Error mean: {error_mean:.5f}, std: {error_std:.5f}, "
          f"within 1SD: {within_1sd:.1f}%, within 2SD: {within_2sd:.1f}%")
    return {"error_mean": error_mean, "error_std": error_std,
            "pct_within_1sd": within_1sd, "pct_within_2sd": within_2sd}


def test_feature_importance(model, feature_names, top_n=15) -> list:
    importances = model.feature_importances_
    ranked = sorted(zip(feature_names, importances), key=lambda x: -x[1])[:top_n]
    print(f"[performance] Top feature: {ranked[0][0]} ({ranked[0][1]:.3f})")
    return [{"feature": f, "importance": float(i)} for f, i in ranked]


def test_per_stock_rmse(model, X, y, tickers: pd.Series) -> dict:
    preds = model.predict(X)
    df = pd.DataFrame({"Ticker": tickers.values, "actual": y.values, "pred": preds})
    per_stock = df.groupby("Ticker").apply(
        lambda g: np.sqrt(mean_squared_error(g["actual"], g["pred"])),
        include_groups=False,
    )
    return {"mean_per_stock_rmse": float(per_stock.mean()),
            "worst_ticker": per_stock.idxmax(), "worst_rmse": float(per_stock.max()),
            "best_ticker": per_stock.idxmin(), "best_rmse": float(per_stock.min())}


def run_performance_tests(model, X_train, y_train, X_val, y_val, X_test, y_test,
                           train_tickers, val_tickers, test_tickers,
                           naive_col="YZVol_5D", regime_col="YZVol_Percentile_252D",
                           spike_percentile=90) -> dict:
    print("\n=== MODEL PERFORMANCE TESTS ===")

    overfitting = test_overfitting(model, X_train, y_train, X_val, y_val)
    val_vs_test = test_val_vs_test_consistency(model, X_val, y_val, X_test, y_test)
    directional_val = test_directional_accuracy(model, X_val, y_val, naive_col)
    directional_test = test_directional_accuracy(model, X_test, y_test, naive_col)
    regime_val = test_regime_split(model, X_val, y_val, regime_col)
    spike_val = test_spike_bias(model, X_val, y_val, spike_percentile)
    spike_test = test_spike_bias(model, X_test, y_test, spike_percentile)
    error_dist_test = test_error_distribution(model, X_test, y_test)
    feature_importance = test_feature_importance(model, X_train.columns.tolist())
    per_stock_val = test_per_stock_rmse(model, X_val, y_val, val_tickers)

    test_metrics = get_metrics(y_test, model.predict(X_test))
    val_metrics = get_metrics(y_val, model.predict(X_val))

    results = {
        "overfitting_train_vs_val": overfitting,
        "val_vs_test_consistency": val_vs_test,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "directional_accuracy_val": directional_val,
        "directional_accuracy_test": directional_test,
        "regime_split_val": regime_val,
        "spike_bias_val": spike_val,
        "spike_bias_test": spike_test,
        "error_distribution_test": error_dist_test,
        "top_feature_importance": feature_importance,
        "per_stock_val": per_stock_val,
    }
    print("=== MODEL PERFORMANCE TESTS COMPLETE ===\n")
    return results
