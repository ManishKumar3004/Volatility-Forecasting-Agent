"""
setup.py
One-time setup: installs dependencies and creates app/.env with your
real API keys, entered securely (not visible in code or notebook history).

Usage (from the top volatility_model/ folder):
    python setup.py
"""

import os
import subprocess
import sys
import getpass

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
APP_DIR = os.path.join(BASE_DIR, "app")
REQUIREMENTS_PATH = os.path.join(APP_DIR, "requirements.txt")
ENV_PATH = os.path.join(APP_DIR, ".env")


def install_dependencies():
    print("Installing dependencies from requirements.txt...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", REQUIREMENTS_PATH])
    print("Dependencies installed.\n")


def create_env_file():
    if os.path.exists(ENV_PATH):
        with open(ENV_PATH, "r") as f:
            content = f.read()
        if "your_gemini_api_key_here" not in content and "your_finnhub_api_key_here" not in content:
            print(".env already exists with real keys - leaving it untouched.\n")
            return

    print("Setting up your API keys (input is hidden, nothing is printed or saved to code).\n")
    gemini_key = getpass.getpass("Paste your Gemini API key and press Enter: ")
    finnhub_key = getpass.getpass("Paste your Finnhub API key and press Enter: ")

    with open(ENV_PATH, "w") as f:
        f.write(f"GEMINI_API_KEY={gemini_key}\n")
        f.write(f"FINNHUB_API_KEY={finnhub_key}\n")

    print(f"\n.env saved to {ENV_PATH}\n")


if __name__ == "__main__":
    install_dependencies()
    create_env_file()
    print("Setup complete. Next steps:")
    print("  1. Run: python train.py   (first-time training, 15-30+ min)")
    print("  2. Run: python run.py      (everyday use, after training)")
