"""
config.py
Central configuration: ticker universe, date ranges, file paths, API keys.
Edit THIS file to add/remove tickers or change settings - nothing else
in the project should need to change.
"""

import os

# ============================================================
# API KEYS - loaded from environment (.env file), never hardcoded
# ============================================================
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
FINNHUB_API_KEY = os.environ.get("FINNHUB_API_KEY", "")
GEMINI_MODEL_NAME = "gemini-3.1-flash-lite"

# ============================================================
# DATE RANGE
# ============================================================
# Start date pulled back to 2006 (not 2007) deliberately: rolling
# features need ~252 days of history before they're usable, so
# starting in 2006 ensures USABLE (non-NaN) rows begin before the
# 2007-2008 crisis actually started (~Aug 2007), rather than only
# capturing the tail end of the crisis.
DATA_START_DATE = "2006-01-01"
DATA_END_DATE = None  # None = pull through today

TRAIN_END = "2019-12-31"
VALIDATION_END = "2021-12-31"
# everything after VALIDATION_END = test set

# ============================================================
# STOCK UNIVERSE - 150 tickers across 11 sectors
# ============================================================
TICKERS = [
    # Technology (15)
    "AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "ORCL", "CSCO", "IBM", "INTC",
    "ADBE", "CRM", "TXN", "QCOM", "AMD",

    # Financials / Banks (10)
    "JPM", "BAC", "WFC", "C", "GS", "MS", "USB", "PNC", "AXP", "SCHW",

    # Energy (10)
    "XOM", "CVX", "COP", "SLB", "OXY", "EOG", "MPC", "PSX", "VLO", "HAL",

    # Healthcare (10)
    "JNJ", "PFE", "UNH", "MRK", "ABBV", "TMO", "ABT", "LLY", "BMY", "AMGN",

    # Consumer (10)
    "PG", "KO", "PEP", "WMT", "MCD", "NKE", "SBUX", "TGT", "HD", "LOW",

    # Industrials (10)
    "GE", "BA", "CAT", "MMM", "HON", "UPS", "RTX", "LMT", "DE", "EMR",

    # Newer Tech / Fintech (20)
    "SNAP", "XYZ", "PYPL", "TWLO", "OKTA", "DOCU", "CRWD", "NET", "DDOG", "ZM",
    "PINS", "UBER", "LYFT", "PLTR", "ABNB", "COIN", "RBLX", "AFRM", "U", "DASH",

    # REITs (10)
    "O", "SPG", "PLD", "AMT", "PSA", "EQIX", "WELL", "DLR", "AVB", "VTR",

    # Utilities (10)
    "NEE", "DUK", "SO", "AEP", "EXC", "D", "PEG", "ED", "XEL", "WEC",

    # Materials (8)
    "FCX", "NEM", "DOW", "LIN", "NUE", "APD", "ECL", "VMC",

    # Telecom (5)
    "VZ", "T", "TMUS", "CMCSA", "CHTR",

    # Mid-cap diversification (12)
    "WSM", "POOL", "TXRH", "CROX", "RH", "SFM", "CAKE", "ULTA", "DECK", "CHWY",
    "ETSY", "YETI",
]
TICKERS = list(dict.fromkeys(TICKERS))  # dedupe, preserve order

MIN_ROWS = 500  # minimum trading days required to keep a ticker

# ============================================================
# MARKET-WIDE TICKERS (not looped as individual stocks - merged
# onto every stock's rows by Date instead)
# ============================================================
MARKET_TICKERS = {
    "VIX": "^VIX",
    "Treasury10Y": "^TNX",
    "Treasury2Y": "^IRX",  # verified in data_pipeline.py at runtime;
                            # falls back gracefully if unavailable
}

# ============================================================
# MODEL / TARGET SETTINGS
# ============================================================
TARGET_HORIZON_DAYS = 5   # predict forward N-day volatility
SPIKE_PERCENTILE = 90      # top (100-90)=10% of actual vol = "spike" days

# ============================================================
# FILE PATHS (relative to app/ folder)
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_DATA_PATH = os.path.join(BASE_DIR, "data", "raw", "stock_data_cleaned.csv")
PROCESSED_DATA_PATH = os.path.join(BASE_DIR, "data", "processed", "stock_data_YZ_full.csv")

MODEL_PATH = os.path.join(BASE_DIR, "models", "volatility_model_YZ.json")
FEATURE_COLUMNS_PATH = os.path.join(BASE_DIR, "models", "feature_columns.json")

TEST_RESULTS_DIR = os.path.join(BASE_DIR, "test_results")

# ============================================================
# OPTUNA SETTINGS
# ============================================================
OPTUNA_N_TRIALS = 30
OPTUNA_EARLY_STOP_PATIENCE = 5
