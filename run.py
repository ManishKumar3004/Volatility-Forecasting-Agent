import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "app"))
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "app", ".env"))

from src.agent import ask_about_v2

ticker = input("Enter a stock ticker (e.g. TSLA, AAPL, JPM): ").strip().upper()

print(f"\nFetching volatility forecast and news for {ticker}...\n")
print(ask_about_v2(ticker))
