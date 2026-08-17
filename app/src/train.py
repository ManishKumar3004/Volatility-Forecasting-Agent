"""
train.py
Orchestrates the FULL pipeline: data pull -> features -> split ->
integrity tests -> baseline model -> Optuna tuning -> performance
tests -> SHAP -> save model + timestamped results.

Run this ONLY when you want to retrain (new tickers, periodic
refresh). Everyday use goes through run.py -> agent.py, which loads
the already-trained model and does NOT run this pipeline.

Usage:
    python -m src.train
"""

import json
import os
from datetime import datetime

import numpy as np
import pandas as pd
import xgboost as xgb
import optuna
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error

import config
from src.data_pipeline import run_full_pipeline
from tests.test_data_integrity import run_data_integrity_tests
from tests.test_split_integrity import run_split_integrity_tests
from tests.test_model_performance import run_performance_tests


class EarlyStoppingCallback:
    def __init__(self, patience=5):
        self.patience = patience
        self.best_value = float("inf")
        self.no_improvement_count = 0

    def __call__(self, study, trial):
        if study.best_value < self.best_value:
            self.best_value = study.best_value
            self.no_improvement_count = 0
        else:
            self.no_improvement_count += 1
        if self.no_improvement_count >= self.patience:
            print(f"Early stopping: no improvement for {self.patience} trials")
            study.stop()


def split_data(df: pd.DataFrame):
    exclude_cols = ["Date", "Ticker", "Open", "High", "Low", "Close", "Volume",
                     "Prev_Close", "Target_YZVol_Forward"]
    feature_cols = [c for c in df.columns if c not in exclude_cols]

    train_df = df[df["Date"] <= config.TRAIN_END].copy()
    val_df = df[(df["Date"] > config.TRAIN_END) & (df["Date"] <= config.VALIDATION_END)].copy()
    test_df = df[df["Date"] > config.VALIDATION_END].copy()

    X_train, y_train = train_df[feature_cols], train_df["Target_YZVol_Forward"]
    X_val, y_val = val_df[feature_cols], val_df["Target_YZVol_Forward"]
    X_test, y_test = test_df[feature_cols], test_df["Target_YZVol_Forward"]

    return (train_df, val_df, test_df, X_train, y_train, X_val, y_val,
            X_test, y_test, feature_cols)


def tune_and_train(X_train, y_train, X_val, y_val):
    def objective(trial):
        params = {
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "n_estimators": trial.suggest_int("n_estimators", 100, 500),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 0, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0, 2.0),
        }
        m = xgb.XGBRegressor(**params, random_state=42, n_jobs=-1)
        m.fit(X_train, y_train)
        preds = m.predict(X_val)
        return np.sqrt(mean_squared_error(y_val, preds))

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=config.OPTUNA_N_TRIALS,
                    callbacks=[EarlyStoppingCallback(config.OPTUNA_EARLY_STOP_PATIENCE)])

    print(f"Best hyperparameters: {study.best_params}")
    print(f"Best validation RMSE: {study.best_value:.5f}")

    best_model = xgb.XGBRegressor(**study.best_params, random_state=42, n_jobs=-1)
    best_model.fit(X_train, y_train)
    return best_model, study


def run_shap(model, X_val, timestamp: str):
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_val)

    shap.summary_plot(shap_values, X_val, max_display=15, show=False)
    plt.tight_layout()
    plot_path = os.path.join(config.TEST_RESULTS_DIR, f"{timestamp}_shap_summary.png")
    plt.savefig(plot_path)
    plt.close()

    importance = pd.DataFrame({
        "feature": X_val.columns,
        "mean_abs_shap": np.abs(shap_values).mean(axis=0),
    }).sort_values("mean_abs_shap", ascending=False)

    top_features = importance.head(15).to_dict(orient="records")
    with open(os.path.join(config.TEST_RESULTS_DIR, f"{timestamp}_shap_top_features.json"), "w") as f:
        json.dump(top_features, f, indent=2)

    print(f"SHAP saved: {plot_path}")
    return top_features


def main():
    os.makedirs(os.path.dirname(config.RAW_DATA_PATH), exist_ok=True)
    os.makedirs(os.path.dirname(config.PROCESSED_DATA_PATH), exist_ok=True)
    os.makedirs(os.path.dirname(config.MODEL_PATH), exist_ok=True)
    os.makedirs(config.TEST_RESULTS_DIR, exist_ok=True)

    timestamp = datetime.now().strftime("%Y-%m-%d_%H%M")

    print("STEP 1-2: Pulling data + engineering Yang-Zhang features...")
    df_final = run_full_pipeline()

    exclude_cols = ["Date", "Ticker", "Open", "High", "Low", "Close", "Volume",
                     "Prev_Close", "Target_YZVol_Forward"]
    feature_cols = [c for c in df_final.columns if c not in exclude_cols]

    print("\nSTEP 3: Data integrity tests...")
    data_integrity_results = run_data_integrity_tests(df_final, feature_cols, "Target_YZVol_Forward")

    print("STEP 4: Splitting data...")
    (train_df, val_df, test_df, X_train, y_train, X_val, y_val,
     X_test, y_test, feature_cols) = split_data(df_final)

    split_integrity_results = run_split_integrity_tests(
        train_df, val_df, test_df, X_train, X_val, X_test)

    print("STEP 5: Training baseline + Optuna tuning...")
    best_model, study = tune_and_train(X_train, y_train, X_val, y_val)

    print("STEP 6: Performance tests...")
    performance_results = run_performance_tests(
        best_model, X_train, y_train, X_val, y_val, X_test, y_test,
        train_df["Ticker"], val_df["Ticker"], test_df["Ticker"],
        naive_col="YZVol_5D", regime_col="YZVol_Percentile_252D",
        spike_percentile=config.SPIKE_PERCENTILE,
    )

    print("STEP 7: SHAP analysis...")
    shap_features = run_shap(best_model, X_val, timestamp)

    print("STEP 8: Saving model + results...")
    best_model.save_model(config.MODEL_PATH)
    with open(config.FEATURE_COLUMNS_PATH, "w") as f:
        json.dump(feature_cols, f)

    all_results = {
        "timestamp": timestamp,
        "n_tickers": df_final["Ticker"].nunique(),
        "n_features": len(feature_cols),
        "optuna_best_params": study.best_params,
        "optuna_trials_run": len(study.trials),
        "data_integrity": data_integrity_results,
        "split_integrity": split_integrity_results,
        "performance": performance_results,
        "shap_top_features": shap_features,
    }

    results_path = os.path.join(config.TEST_RESULTS_DIR, f"{timestamp}_results.json")
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)

    latest_path = os.path.join(config.TEST_RESULTS_DIR, "latest_results.json")
    with open(latest_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)

    print(f"\nTraining complete. Model saved to {config.MODEL_PATH}")
    print(f"Results saved to {results_path}")
    print(f"Test RMSE: {performance_results['test_metrics']['rmse']:.5f}")
    print(f"Test spike relative error: "
          f"{performance_results['spike_bias_test']['relative_error_pct']:.1f}%")


if __name__ == "__main__":
    main()
