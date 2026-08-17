"""
data_pipeline.py
Phase 1 (data collection) + Phase 2 (Yang-Zhang feature engineering)
+ target calculation and final cleanup.

Exposes:
    pull_and_clean_data() -> raw_df, market_df
    engineer_features(raw_df, market_df) -> df_with_features
    build_target_and_finalize(df) -> df_final
    run_full_pipeline() -> df_final
"""

import time
import numpy as np
import pandas as pd
import yfinance as yf

import config


# ============================================================
# YANG-ZHANG VOLATILITY ESTIMATOR
# ============================================================
def yang_zhang_volatility(group: pd.DataFrame, window: int) -> pd.Series:
    """
    Computes Yang-Zhang volatility over a rolling window, combining
    overnight, open-to-close, and Rogers-Satchell (intraday, drift-
    independent) components. Requires Open, High, Low, Close, Prev_Close.
    """
    log_ho = np.log(group["High"] / group["Open"])
    log_lo = np.log(group["Low"] / group["Open"])
    log_co = np.log(group["Close"] / group["Open"])
    log_oc = np.log(group["Open"] / group["Prev_Close"])

    rs = log_ho * (log_ho - log_co) + log_lo * (log_lo - log_co)

    overnight_var = log_oc.rolling(window).var()
    openclose_var = log_co.rolling(window).var()
    rs_mean = rs.rolling(window).mean()

    k = 0.34 / (1.34 + (window + 1) / (window - 1))
    yz_variance = (overnight_var + k * openclose_var + (1 - k) * rs_mean).clip(lower=0)
    return np.sqrt(yz_variance)


def _forward_yang_zhang(group: pd.DataFrame, horizon: int) -> np.ndarray:
    """Forward-looking YZ volatility (used for the TARGET only)."""
    reversed_group = group.iloc[::-1].reset_index(drop=True)
    yz_reversed = yang_zhang_volatility(reversed_group, horizon)
    yz_forward = yz_reversed.iloc[::-1].reset_index(drop=True)
    return yz_forward.values


def _rolling_zscore(series: pd.Series, window: int = 252) -> pd.Series:
    roll_mean = series.rolling(window).mean()
    roll_std = series.rolling(window).std()
    return (series - roll_mean) / roll_std


# ============================================================
# PHASE 1: DATA COLLECTION
# ============================================================
def pull_and_clean_data():
    print(f"Pulling data for {len(config.TICKERS)} tickers "
          f"from {config.DATA_START_DATE}...")

    all_data = []
    failed_tickers, skipped_tickers = [], []

    for ticker in config.TICKERS:
        try:
            data = yf.download(
                ticker, start=config.DATA_START_DATE, end=config.DATA_END_DATE,
                progress=False, auto_adjust=True,
            )
            if isinstance(data.columns, pd.MultiIndex):
                data.columns = data.columns.get_level_values(0)

            if len(data) < config.MIN_ROWS:
                skipped_tickers.append((ticker, len(data)))
                continue

            data["Ticker"] = ticker
            all_data.append(data)
            print(f"  {ticker}: {len(data)} rows")
        except Exception as e:
            failed_tickers.append((ticker, str(e)))
            print(f"  {ticker}: FAILED - {e}")
        time.sleep(0.2)

    raw_df = pd.concat(all_data).reset_index()
    raw_df = raw_df.loc[:, ~raw_df.columns.duplicated()]

    # --- cleaning ---
    raw_df["Date"] = pd.to_datetime(raw_df["Date"])
    numeric_cols = ["Open", "High", "Low", "Close", "Volume"]
    for col in numeric_cols:
        raw_df[col] = pd.to_numeric(raw_df[col], errors="coerce")

    raw_df = raw_df.dropna(subset=numeric_cols)
    raw_df = raw_df.drop_duplicates(subset=["Ticker", "Date"])
    raw_df = raw_df[(raw_df[numeric_cols[:-1]] > 0).all(axis=1)]
    raw_df = raw_df[raw_df["High"] >= raw_df["Low"]]
    raw_df = raw_df.sort_values(["Ticker", "Date"]).reset_index(drop=True)

    # --- market-wide series (VIX, Treasury) ---
    market_frames = []
    for name, tkr in config.MARKET_TICKERS.items():
        try:
            m = yf.download(tkr, start=config.DATA_START_DATE, end=config.DATA_END_DATE,
                             progress=False, auto_adjust=True)
            if isinstance(m.columns, pd.MultiIndex):
                m.columns = m.columns.get_level_values(0)
            m = m.reset_index()[["Date", "Close"]].rename(columns={"Close": name})
            market_frames.append(m)
            print(f"  Market series {name} ({tkr}): {len(m)} rows")
        except Exception as e:
            print(f"  Market series {name} ({tkr}): FAILED - {e}")

    market_df = market_frames[0]
    for m in market_frames[1:]:
        market_df = market_df.merge(m, on="Date", how="outer")
    market_df = market_df.sort_values("Date").reset_index(drop=True)
    market_df["Date"] = pd.to_datetime(market_df["Date"])
    market_df = market_df.ffill()

    raw_df.to_csv(config.RAW_DATA_PATH, index=False)
    market_df.to_csv(config.RAW_DATA_PATH.replace(".csv", "_market.csv"), index=False)

    print(f"\nPhase 1 complete: {len(raw_df)} rows, {raw_df['Ticker'].nunique()} tickers")
    print(f"Skipped ({len(skipped_tickers)}): {[t for t, _ in skipped_tickers]}")
    print(f"Failed ({len(failed_tickers)}): {[t for t, _ in failed_tickers]}")

    return raw_df, market_df


# ============================================================
# PHASE 2: FEATURE ENGINEERING (Yang-Zhang based)
# ============================================================
def engineer_features(df: pd.DataFrame, market_df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["Ticker", "Date"]).reset_index(drop=True)
    df["Return_1D"] = df.groupby("Ticker")["Close"].pct_change(fill_method=None)
    df["Prev_Close"] = df.groupby("Ticker")["Close"].shift(1)

    for window in [5, 10, 20, 60]:
        df[f"YZVol_{window}D"] = df.groupby("Ticker", group_keys=False).apply(
            lambda g, w=window: pd.Series(yang_zhang_volatility(g, w).values, index=g.index),
            include_groups=False,
        )

    df["Lag_YZVol_5D"] = df.groupby("Ticker")["YZVol_5D"].shift(1)
    df["Lag_YZVol_20D"] = df.groupby("Ticker")["YZVol_20D"].shift(1)
    df["Lag_YZVol_60D"] = df.groupby("Ticker")["YZVol_60D"].shift(1)

    df["YZVol_20D_div_60D"] = df["YZVol_20D"] / df["YZVol_60D"]
    df["YZVol_5D_div_20D"] = df["YZVol_5D"] / df["YZVol_20D"]
    df["YZVol_20D_minus_60D"] = df["YZVol_20D"] - df["YZVol_60D"]
    df["YZVol_5D_minus_20D"] = df["YZVol_5D"] - df["YZVol_20D"]

    df["YZVol_ZScore_20D"] = df.groupby("Ticker")["YZVol_20D"].transform(_rolling_zscore)
    df["YZVol_ZScore_60D"] = df.groupby("Ticker")["YZVol_60D"].transform(_rolling_zscore)

    df["Return_5D"] = df.groupby("Ticker")["Close"].pct_change(5, fill_method=None)
    df["Return_20D"] = df.groupby("Ticker")["Close"].pct_change(20, fill_method=None)
    df["Cumulative_Return_5D"] = df["Return_5D"]
    df["Cumulative_Return_20D"] = df["Return_20D"]

    df["Positive_Return_5D"] = df.groupby("Ticker")["Return_1D"].transform(
        lambda x: x.rolling(5).apply(lambda w: w[w > 0].sum(), raw=True))
    df["Negative_Return_5D"] = df.groupby("Ticker")["Return_1D"].transform(
        lambda x: x.rolling(5).apply(lambda w: w[w < 0].sum(), raw=True))
    df["Positive_Return_Count_20D"] = df.groupby("Ticker")["Return_1D"].transform(
        lambda x: (x > 0).rolling(20).sum())
    df["Negative_Return_Count_20D"] = df.groupby("Ticker")["Return_1D"].transform(
        lambda x: (x < 0).rolling(20).sum())
    df["Max_Negative_Return_20D"] = df.groupby("Ticker")["Return_1D"].transform(
        lambda x: x.rolling(20).min())
    df["Crash_Indicator"] = (df["Return_1D"] < -0.03).astype(int)

    for window in [120, 252]:
        df[f"YZVol_{window}D"] = df.groupby("Ticker", group_keys=False).apply(
            lambda g, w=window: pd.Series(yang_zhang_volatility(g, w).values, index=g.index),
            include_groups=False,
        )

    df["YZVol_Percentile_252D"] = df.groupby("Ticker")["YZVol_20D"].transform(
        lambda x: x.rolling(252).apply(lambda w: pd.Series(w).rank(pct=True).iloc[-1], raw=False))
    df["YZVol_Rank_252D"] = df["YZVol_Percentile_252D"] * 252

    _regime = (df["YZVol_20D"] > df["YZVol_60D"]).astype(int)
    df["Regime_Transition_Flag"] = df.groupby("Ticker", group_keys=False).apply(
        lambda g: (_regime.loc[g.index] != _regime.loc[g.index].shift(1)).astype(int),
        include_groups=False,
    )

    df["Volume_Change_1D"] = df.groupby("Ticker")["Volume"].pct_change(fill_method=None)
    df["Volume_MA20"] = df.groupby("Ticker")["Volume"].rolling(20).mean().reset_index(level=0, drop=True)
    df["Volume_MA60"] = df.groupby("Ticker")["Volume"].rolling(60).mean().reset_index(level=0, drop=True)
    df["Volume_Ratio_20D"] = df["Volume"] / df["Volume_MA20"]
    df["Volume_Ratio_60D"] = df["Volume"] / df["Volume_MA60"]
    df["Volume_ZScore_20D"] = df.groupby("Ticker")["Volume"].transform(
        lambda x: _rolling_zscore(x, window=20))
    df["YZVol_20D_x_VolumeRatio"] = df["YZVol_20D"] * df["Volume_Ratio_20D"]

    df["High_Low_Range"] = (df["High"] - df["Low"]) / df["Close"]
    df["Intraday_Return"] = (df["Close"] - df["Open"]) / df["Open"]
    df["Overnight_Gap"] = (df["Open"] - df["Prev_Close"]) / df["Prev_Close"]
    df["Absolute_Gap"] = df["Overnight_Gap"].abs()
    df["Upper_Shadow"] = (df["High"] - df[["Open", "Close"]].max(axis=1)) / df["Close"]
    df["Lower_Shadow"] = (df[["Open", "Close"]].min(axis=1) - df["Low"]) / df["Close"]
    df["True_Range"] = df[["High", "Low", "Prev_Close"]].apply(
        lambda r: max(r["High"] - r["Low"], abs(r["High"] - r["Prev_Close"]),
                      abs(r["Low"] - r["Prev_Close"])), axis=1)

    # --- merge market-wide features (VIX, Treasury) by Date ---
    m = market_df.copy()
    if "VIX" in m.columns:
        m["VIX_Level"] = m["VIX"]
        m["VIX_Change_1D"] = m["VIX"].pct_change(fill_method=None)
        m["VIX_ZScore_20D"] = _rolling_zscore(m["VIX"], window=20)
    if "Treasury10Y" in m.columns:
        m["Treasury_10Y_Level"] = m["Treasury10Y"]
        m["Treasury_10Y_Change_1D"] = m["Treasury10Y"].diff()
    if "Treasury2Y" in m.columns:
        m["Treasury_2Y_Level"] = m["Treasury2Y"]
    if "Treasury10Y" in m.columns and "Treasury2Y" in m.columns:
        m["Treasury_10Y_2Y_Spread"] = m["Treasury10Y"] - m["Treasury2Y"]

    market_feature_cols = [c for c in [
        "VIX_Level", "VIX_Change_1D", "VIX_ZScore_20D",
        "Treasury_10Y_Level", "Treasury_2Y_Level",
        "Treasury_10Y_2Y_Spread", "Treasury_10Y_Change_1D",
    ] if c in m.columns]

    df = df.merge(m[["Date"] + market_feature_cols], on="Date", how="left")

    print(f"Phase 2 complete: {df.shape}")
    return df


# ============================================================
# TARGET + FINAL CLEANUP
# ============================================================
def build_target_and_finalize(df: pd.DataFrame) -> pd.DataFrame:
    df["Target_YZVol_Forward"] = df.groupby("Ticker", group_keys=False).apply(
        lambda g: pd.Series(_forward_yang_zhang(g, config.TARGET_HORIZON_DAYS), index=g.index)
    )

    exclude_cols = ["Date", "Ticker", "Open", "High", "Low", "Close", "Volume",
                     "Prev_Close", "Target_YZVol_Forward"]
    feature_cols = [c for c in df.columns if c not in exclude_cols]
    
# Replace any inf/-inf (from division-based features, e.g. rare 
    # zero-denominator cases) with NaN so they get dropped by dropna()
    df[feature_cols] = df[feature_cols].replace([np.inf, -np.inf], np.nan)

    before = len(df)
    df_final = df.dropna(subset=feature_cols + ["Target_YZVol_Forward"])

    before = len(df)
    df_final = df.dropna(subset=feature_cols + ["Target_YZVol_Forward"])
    df_final = df_final.drop_duplicates(subset=["Ticker", "Date"])

    print(f"Dropped {before - len(df_final)} rows (insufficient history)")
    print(f"Final: {len(df_final)} rows, {df_final['Ticker'].nunique()} tickers, "
          f"{len(feature_cols)} features")

    df_final.to_csv(config.PROCESSED_DATA_PATH, index=False)
    return df_final


def run_full_pipeline() -> pd.DataFrame:
    raw_df, market_df = pull_and_clean_data()
    df = engineer_features(raw_df, market_df)
    df_final = build_target_and_finalize(df)
    return df_final


if __name__ == "__main__":
    run_full_pipeline()
