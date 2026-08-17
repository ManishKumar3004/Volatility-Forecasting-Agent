"""
run_jupyter.py
Jupyter-friendly version of run.py. Since Jupyter cells don't have
__file__, this version uses the current working directory instead -
run os.chdir() to the volatility_model folder BEFORE running this,
or just place/run this file from inside that folder.

Usage in a Jupyter cell:
    import os
    os.chdir(r"C:\path\to\volatility_model")   # your actual path
    %run run_jupyter.py
"""
import os
import sys

PROJECT_ROOT = os.getcwd()
APP_DIR = os.path.join(PROJECT_ROOT, "app")

if not os.path.isdir(APP_DIR):
    raise SystemExit(
        f"Could not find 'app' folder inside {PROJECT_ROOT}.\n"
        f"Run os.chdir() to your volatility_model folder first, e.g.:\n"
        f'  os.chdir(r"C:\\path\\to\\volatility_model")'
    )

sys.path.insert(0, APP_DIR)

from dotenv import load_dotenv
load_dotenv(os.path.join(APP_DIR, ".env"))

from src.agent import ask_about_v2

ticker = input("Enter a stock ticker (e.g. TSLA, AAPL, JPM): ").strip().upper()
print(f"\nFetching volatility forecast and news for {ticker}...\n")
print(ask_about_v2(ticker))
