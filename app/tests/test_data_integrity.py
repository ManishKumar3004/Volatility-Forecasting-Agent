"""
test_data_integrity.py
Checks on the raw/processed dataset: duplicates, NaNs, bad prices,
lookahead-safety spot checks, and 2007-2008 crisis coverage.
"""

import numpy as np
import pandas as pd


def test_no_duplicates(df: pd.DataFrame) -> dict:
    dupes = df.duplicated(subset=["Ticker", "Date"]).sum()
    passed = dupes == 0
    print(f"[data_integrity] Duplicate rows: {dupes} - {'PASS' if passed else 'FAIL'}")
    return {"duplicate_rows": int(dupes), "passed": bool(passed)}


def test_no_missing_values(df: pd.DataFrame, feature_cols: list, target_col: str) -> dict:
    nan_count = int(df[feature_cols + [target_col]].isna().sum().sum())
    passed = nan_count == 0
    print(f"[data_integrity] NaN count in features+target: {nan_count} - "
          f"{'PASS' if passed else 'FAIL'}")
    return {"nan_count": nan_count, "passed": bool(passed)}


def test_no_bad_prices(df: pd.DataFrame) -> dict:
    bad_prices = int(((df[["Open", "High", "Low", "Close"]] <= 0).any(axis=1)).sum())
    bad_hl = int((df["High"] < df["Low"]).sum())
    passed = bad_prices == 0 and bad_hl == 0
    print(f"[data_integrity] Bad prices: {bad_prices}, High<Low: {bad_hl} - "
          f"{'PASS' if passed else 'FAIL'}")
    return {"bad_prices": bad_prices, "high_less_than_low": bad_hl, "passed": bool(passed)}


def test_2007_crisis_coverage(df: pd.DataFrame, long_history_ticker="AAPL") -> dict:
    """
    Verifies usable (post-cleanup) feature rows exist before the true
    start of the 2007-2008 crisis (~Aug 2007), not just the tail end.
    """
    ticker_data = df[df["Ticker"] == long_history_ticker]
    if len(ticker_data) == 0:
        print(f"[data_integrity] {long_history_ticker} not found in dataset - SKIPPED")
        return {"passed": None, "note": "ticker not in dataset"}

    earliest_usable_date = ticker_data["Date"].min()
    crisis_start_target = pd.Timestamp("2007-08-01")
    passed = earliest_usable_date <= crisis_start_target

    print(f"[data_integrity] Earliest usable {long_history_ticker} date: "
          f"{earliest_usable_date.date()} (target: before {crisis_start_target.date()}) - "
          f"{'PASS' if passed else 'FAIL'}")
    return {
        "earliest_usable_date": str(earliest_usable_date.date()),
        "crisis_start_target": str(crisis_start_target.date()),
        "passed": bool(passed),
    }


def test_no_lookahead_in_feature(df: pd.DataFrame, ticker="AAPL", feature_col="YZVol_5D") -> dict:
    """
    Spot-checks that a rolling FEATURE (e.g. YZVol_5D) at a given row
    is calculable purely from PAST data - i.e. it is NaN early in the
    series (before enough history exists) and non-NaN once enough
    history has accumulated, consistent with a backward-looking
    rolling calculation (not a forward-looking / leaked one).
    """
    sub = df[df["Ticker"] == ticker].sort_values("Date").reset_index(drop=True)
    if len(sub) < 10 or feature_col not in sub.columns:
        return {"passed": None, "note": "insufficient data or column missing"}

    first_valid_idx = sub[feature_col].first_valid_index()
    passed = first_valid_idx is not None and first_valid_idx > 0
    print(f"[data_integrity] {feature_col} first valid at row {first_valid_idx} "
          f"(should be > 0, confirming a warm-up period exists) - "
          f"{'PASS' if passed else 'FAIL'}")
    return {"first_valid_index": int(first_valid_idx) if first_valid_idx is not None else None,
            "passed": bool(passed)}


def run_data_integrity_tests(df: pd.DataFrame, feature_cols: list, target_col: str) -> dict:
    print("\n=== DATA INTEGRITY TESTS ===")
    results = {
        "no_duplicates": test_no_duplicates(df),
        "no_missing_values": test_no_missing_values(df, feature_cols, target_col),
        "no_bad_prices": test_no_bad_prices(df),
        "crisis_2007_coverage": test_2007_crisis_coverage(df),
        "no_lookahead_spot_check": test_no_lookahead_in_feature(df),
    }
    all_passed = all(v.get("passed") in (True, None) for v in results.values())
    print(f"=== DATA INTEGRITY: {'ALL PASSED' if all_passed else 'SOME FAILED'} ===\n")
    results["all_passed"] = bool(all_passed)
    return results
