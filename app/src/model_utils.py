"""
model_utils.py
Loads the already-trained model (no training happens here) and
provides forecast_volatility() for any ticker, live, using fresh
yfinance data + the same Yang-Zhang feature formulas used in training.
"""

import json

import numpy as np
import pandas as pd
import xgboost as xgb
import yfinance as yf

import config
from src.data_pipeline import yang_zhang_volatility, _rolling_zscore


def load_model():
    """Loads the trained model + its feature column list from disk.
    Does NOT train anything - purely reads saved files."""
    model = xgb.XGBRegressor()
    model.load_model(config.MODEL_PATH)
    with open(config.FEATURE_COLUMNS_PATH, "r") as f:
        feature_columns = json.load(f)
    return model, feature_columns


def forecast_volatility(ticker: str, model=None, feature_columns=None) -> dict:
    """
    Given any ticker, pulls ~18 months of fresh data, computes the
    same features used in training, and returns the model's forward
    volatility prediction using the LAST CONFIRMED close-of-business
    row (never an incomplete/in-progress trading day).
    """
    if model is None or feature_columns is None:
        model, feature_columns = load_model()

    data = yf.download(ticker, period="18mo", progress=False, auto_adjust=True)
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    data = data.reset_index()

    if len(data) < 260:
        return {"error": f"Insufficient history for {ticker} ({len(data)} days, need 260+)"}

    d = data.copy()
    d["Return_1D"] = d["Close"].pct_change(fill_method=None)
    d["Prev_Close"] = d["Close"].shift(1)

    for window in [5, 10, 20, 60, 120, 252]:
        d[f"YZVol_{window}D"] = yang_zhang_volatility(d, window)

    d["Lag_YZVol_5D"] = d["YZVol_5D"].shift(1)
    d["Lag_YZVol_20D"] = d["YZVol_20D"].shift(1)
    d["Lag_YZVol_60D"] = d["YZVol_60D"].shift(1)
    d["YZVol_20D_div_60D"] = d["YZVol_20D"] / d["YZVol_60D"]
    d["YZVol_5D_div_20D"] = d["YZVol_5D"] / d["YZVol_20D"]
    d["YZVol_20D_minus_60D"] = d["YZVol_20D"] - d["YZVol_60D"]
    d["YZVol_5D_minus_20D"] = d["YZVol_5D"] - d["YZVol_20D"]
    d["YZVol_ZScore_20D"] = _rolling_zscore(d["YZVol_20D"])
    d["YZVol_ZScore_60D"] = _rolling_zscore(d["YZVol_60D"])

    d["Return_5D"] = d["Close"].pct_change(5, fill_method=None)
    d["Return_20D"] = d["Close"].pct_change(20, fill_method=None)
    d["Cumulative_Return_5D"] = d["Return_5D"]
    d["Cumulative_Return_20D"] = d["Return_20D"]
    d["Positive_Return_5D"] = d["Return_1D"].rolling(5).apply(lambda w: w[w > 0].sum(), raw=True)
    d["Negative_Return_5D"] = d["Return_1D"].rolling(5).apply(lambda w: w[w < 0].sum(), raw=True)
    d["Positive_Return_Count_20D"] = (d["Return_1D"] > 0).rolling(20).sum()
    d["Negative_Return_Count_20D"] = (d["Return_1D"] < 0).rolling(20).sum()
    d["Max_Negative_Return_20D"] = d["Return_1D"].rolling(20).min()
    d["Crash_Indicator"] = (d["Return_1D"] < -0.03).astype(int)

    d["YZVol_Percentile_252D"] = d["YZVol_20D"].rolling(252).apply(
        lambda w: pd.Series(w).rank(pct=True).iloc[-1], raw=False)
    d["YZVol_Rank_252D"] = d["YZVol_Percentile_252D"] * 252

    regime = (d["YZVol_20D"] > d["YZVol_60D"]).astype(int)
    d["Regime_Transition_Flag"] = (regime != regime.shift(1)).astype(int)

    d["Volume_Change_1D"] = d["Volume"].pct_change(fill_method=None)
    d["Volume_MA20"] = d["Volume"].rolling(20).mean()
    d["Volume_MA60"] = d["Volume"].rolling(60).mean()
    d["Volume_Ratio_20D"] = d["Volume"] / d["Volume_MA20"]
    d["Volume_Ratio_60D"] = d["Volume"] / d["Volume_MA60"]
    d["Volume_ZScore_20D"] = _rolling_zscore(d["Volume"], window=20)
    d["YZVol_20D_x_VolumeRatio"] = d["YZVol_20D"] * d["Volume_Ratio_20D"]

    d["High_Low_Range"] = (d["High"] - d["Low"]) / d["Close"]
    d["Intraday_Return"] = (d["Close"] - d["Open"]) / d["Open"]
    d["Overnight_Gap"] = (d["Open"] - d["Prev_Close"]) / d["Prev_Close"]
    d["Absolute_Gap"] = d["Overnight_Gap"].abs()
    d["Upper_Shadow"] = (d["High"] - d[["Open", "Close"]].max(axis=1)) / d["Close"]
    d["Lower_Shadow"] = (d[["Open", "Close"]].min(axis=1) - d["Low"]) / d["Close"]
    d["True_Range"] = d[["High", "Low", "Prev_Close"]].apply(
        lambda r: max(r["High"] - r["Low"], abs(r["High"] - r["Prev_Close"]),
                      abs(r["Low"] - r["Prev_Close"])), axis=1)

    # Market-wide features (VIX, Treasury) are NOT re-fetched here for
    # a single-ticker live call; any such columns in feature_columns
    # that aren't present get filled with 0 as a safe neutral default.
    for col in feature_columns:
        if col not in d.columns:
            d[col] = 0.0

    # Always use the last CONFIRMED close-of-business row - never an
    # incomplete/in-progress trading day (yfinance sometimes returns
    # a placeholder row with NaN OHLC for the current day).
    last_confirmed_cob = d.dropna(subset=feature_columns)
    if len(last_confirmed_cob) == 0:
        return {"error": "No complete trading day data available"}

    latest = last_confirmed_cob.iloc[[-1]][feature_columns]
    cob_date = last_confirmed_cob.iloc[-1]["Date"].date()

    prediction = model.predict(latest)[0]
    current_vol = last_confirmed_cob.iloc[-1]["YZVol_5D"]

    return {
        "ticker": ticker,
        "as_of_cob_date": str(cob_date),
        "predicted_forward_volatility": round(float(prediction), 5),
        "current_5day_volatility": round(float(current_vol), 5),
        "predicted_annualized_vol_pct": round(
            float(prediction) / (config.TARGET_HORIZON_DAYS ** 0.5) * (252 ** 0.5) * 100, 2),
        "note": ("Yang-Zhang-based model. Known limitation: under-predicts volatility "
                 "during extreme market stress by ~20% relative error (statistically "
                 "confirmed). Treat cautiously alongside other risk indicators during "
                 "known market turmoil."),
    }
