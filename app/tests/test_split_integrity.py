"""
test_split_integrity.py
Checks on the train/validation/test split: zero overlap, correct
chronological ordering, and consistent feature columns across splits.
"""

import pandas as pd


def _check_overlap(df1: pd.DataFrame, df2: pd.DataFrame, name1: str, name2: str) -> int:
    overlap = pd.merge(df1[["Ticker", "Date"]], df2[["Ticker", "Date"]],
                        on=["Ticker", "Date"], how="inner")
    n = len(overlap)
    print(f"[split_integrity] Overlap {name1}-{name2}: {n} - {'PASS' if n == 0 else 'FAIL'}")
    return n


def test_no_split_overlap(train_df, val_df, test_df) -> dict:
    tv = _check_overlap(train_df, val_df, "train", "val")
    vt = _check_overlap(val_df, test_df, "val", "test")
    tt = _check_overlap(train_df, test_df, "train", "test")
    passed = (tv == 0) and (vt == 0) and (tt == 0)
    return {"train_val_overlap": tv, "val_test_overlap": vt,
            "train_test_overlap": tt, "passed": bool(passed)}


def test_chronological_order(train_df, val_df, test_df) -> dict:
    train_max = train_df["Date"].max()
    val_min, val_max = val_df["Date"].min(), val_df["Date"].max()
    test_min = test_df["Date"].min()

    passed = (train_max < val_min) and (val_max < test_min)
    print(f"[split_integrity] Train ends {train_max.date()}, Val: "
          f"{val_min.date()}-{val_max.date()}, Test starts {test_min.date()} - "
          f"{'PASS' if passed else 'FAIL'}")
    return {"train_max_date": str(train_max.date()), "val_min_date": str(val_min.date()),
            "val_max_date": str(val_max.date()), "test_min_date": str(test_min.date()),
            "passed": bool(passed)}


def test_consistent_feature_columns(X_train, X_val, X_test) -> dict:
    cols_match = (list(X_train.columns) == list(X_val.columns) == list(X_test.columns))
    print(f"[split_integrity] Feature columns consistent across splits: "
          f"{'PASS' if cols_match else 'FAIL'}")
    return {"n_features": len(X_train.columns), "passed": bool(cols_match)}


def run_split_integrity_tests(train_df, val_df, test_df, X_train, X_val, X_test) -> dict:
    print("\n=== SPLIT INTEGRITY TESTS ===")
    results = {
        "no_overlap": test_no_split_overlap(train_df, val_df, test_df),
        "chronological_order": test_chronological_order(train_df, val_df, test_df),
        "consistent_columns": test_consistent_feature_columns(X_train, X_val, X_test),
    }
    all_passed = all(v["passed"] for v in results.values())
    print(f"=== SPLIT INTEGRITY: {'ALL PASSED' if all_passed else 'SOME FAILED'} ===\n")
    results["all_passed"] = bool(all_passed)
    return results
