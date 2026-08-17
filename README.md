# Stock Volatility Forecasting Agent

## Prerequisites
- Python 3.10 or higher
- A free Google Gemini API key ([aistudio.google.com/apikey](https://aistudio.google.com/apikey))
- A free Finnhub API key ([finnhub.io](https://finnhub.io))

## Overview
This project forecasts short-horizon (5-day forward) stock volatility using
a gradient-boosted (XGBoost) model trained on 150 stocks across 11 sectors,
and wraps it in an LLM agent that combines the forecast with real-time news
to produce a connected, explained answer for any ticker - not just a number.

## Why XGBoost
XGBoost was chosen over a purely statistical model (e.g. GARCH) for its
ability to flexibly combine many engineered signals (volatility clustering,
volume, intraday range, market-wide indicators) without manually specifying
their relationship, while remaining fast to train and interpret via feature
importance and SHAP. Comparison against a formal GARCH(1,1) benchmark is
noted as future work below.

## Volatility Estimator: Close-Close SD vs Yang-Zhang
The initial version of this model used standard close-to-close standard
deviation as its volatility measure (both as the training target and as
input features). This is a statistically noisy, information-poor estimator
that ignores intraday range and overnight gaps entirely.

The model was rebuilt using the **Yang-Zhang estimator**, which combines
overnight, open-to-close, and Rogers-Satchell (drift-independent intraday)
variance components using the full OHLC data available for every stock.
Rigorous, out-of-sample comparison (train/val/test, SHAP, statistical
significance testing) confirmed Yang-Zhang meaningfully outperforms
close-close SD: ~16-22% lower RMSE and a ~30-37% reduction in the model's
worst known weakness (see Known Limitation below).

## Test Suite
Run automatically as part of `train.py`. Results saved to `test_results/`.

| Test | What it checks |
|---|---|
| `test_no_duplicates` | No duplicate (Ticker, Date) rows in the dataset |
| `test_no_missing_values` | Zero NaNs in final features/target after cleanup |
| `test_no_bad_prices` | No zero/negative prices, no High < Low |
| `test_2007_crisis_coverage` | Usable data genuinely covers the true start of the 2007-08 crisis (~Aug 2007), not just its tail end |
| `test_no_lookahead_in_feature` | Spot-checks a rolling feature has a warm-up NaN period, confirming it isn't leaking future data |
| `test_no_split_overlap` | Zero (Ticker, Date) overlap between train/val/test |
| `test_chronological_order` | Train dates strictly precede val dates, which strictly precede test dates |
| `test_consistent_feature_columns` | Identical feature columns/order across train, val, and test sets |
| `test_overfitting` | Compares train vs validation RMSE/MAE/R2 to check the model isn't memorizing training data |
| `test_directional_accuracy` | % of predictions that correctly call whether volatility rises or falls |
| `test_regime_split` | RMSE calculated separately for calm vs stressed historical-volatility periods |
| `test_spike_bias` | Residual bias specifically during the top-10% most extreme actual volatility days |
| `test_error_distribution` | Descriptive: mean error (should be ~0) and % of errors within 1SD/2SD |
| `test_feature_importance` | Records the model's top relied-upon features, for sanity-checking and drift monitoring |
| `test_per_stock_rmse` | Confirms performance is reasonably consistent across all 150 stocks, not concentrated in a few |
| Final test-set evaluation | One-time, honest check on 2022-2026 data never touched during training or tuning |

## Optuna Optimization
Hyperparameters (`max_depth`, `learning_rate`, `n_estimators`, `subsample`,
`colsample_bytree`, `reg_alpha`, `reg_lambda`) are tuned by minimizing
**validation-set RMSE** across up to 30 trials, with early stopping after
5 consecutive trials without improvement. Tuning is evaluated exclusively
on the validation set; the test set is never touched until the final,
one-time evaluation in `train.py`.

## Known Limitation
The model **statistically confirmed** (one-sample t-test, p < 0.0001)
under-predicts volatility during extreme market stress (top-10% actual
volatility days) by approximately **20% relative error** on out-of-sample
test data. This was reduced from ~30-31% under the original close-close
estimator, but was not eliminated by hyperparameter tuning, spike-weighted
objectives, additional market-wide features, or feature reduction - it
appears to be a structural property of predicting the conditional *mean*
of a fat-tailed target with a single model. Do not use this model as the
sole input for tail-risk/crisis decisions; combine with a separate
stress-testing overlay or manual floor during known periods of elevated
market stress.

## Test Results (Most Recent Training Run)
Full details in `app/test_results/latest_results.json`. Headline numbers from
the one-time, held-out test set (2022-2026, never touched during training or
hyperparameter tuning).

**Naive baseline, referenced throughout this section:** simply assuming the
next period's volatility equals `YZVol_5D` (today's Yang-Zhang 5-day
volatility, carried forward unchanged, with no model involved). Both the
naive baseline and the trained model use the same Yang-Zhang estimator
throughout - as the prediction target, as the input features, and as this
comparison point - so the numbers below are a fair, apples-to-apples test
of whether the model adds value, not a comparison across two different
volatility measurement methods.

| Metric | Value |
|---|---|
| Test RMSE | 0.00877 |
| Validation RMSE | 0.01014 |
| Train RMSE | 0.00485 |
| Val vs Test RMSE change | -13.5% (test actually better than validation) |
| Directional accuracy (validation / test) | 66.5% / 66.6% |
| Calm-period RMSE (validation) | 0.00668 |
| Stressed-period RMSE (validation) | 0.01305 |
| Spike relative error (validation, top-10% volatility days) | 22.0% |
| Spike relative error (test, top-10% volatility days) | 9.3% |
| Error mean (test) | -0.00168 (small, close to zero) |
| % of errors within 1 SD / 2 SD (test) | 85.1% / 95.6% |
| Top feature (SHAP / importance) | High_Low_Range (0.380) |

**Discussion.** The automated val-vs-test consistency check (new in this
version of the test suite) confirms the model generalizes well: test RMSE
is 13.5% *better* than validation RMSE, well inside the "no overfitting"
threshold, meaning the Optuna hyperparameter search - tuned exclusively
against the validation set - did not quietly overfit to that specific
window. Directional accuracy sits at roughly two-thirds correct on both
validation and test, meaningfully better than a coin flip and reasonably
stable across the two periods. Calm-period RMSE (0.00668) is about half of
stressed-period RMSE (0.01305), which is expected - volatility itself is
simply harder to pin down precisely during turbulent periods, regardless
of model quality. The spike relative error is the most important number to
read carefully: it dropped from ~30-31% under the original close-close
volatility estimator to 22.0% (validation) and 9.3% (test) after switching
to Yang-Zhang, a genuinely large improvement, though these two figures also
show real run-to-run variation, since each training run pulls fresh,
current market data rather than a frozen dataset. The error distribution
is close to unbiased (mean of -0.00168, near zero) and reasonably
concentrated (85.1% of test errors within one standard deviation). The
consistent, cross-run finding - regardless of the exact numbers on any
single run - is that Yang-Zhang meaningfully and repeatedly outperforms the
original close-close estimator on the metric that matters most for this
model's intended risk use case: accuracy during genuine market stress. The
model still under-predicts the worst days to some degree, which remains
this model's documented, honest limitation - see below.

## APIs Used
| API | Purpose |
|---|---|
| **Google Gemini** (`google-genai`) | Powers the agent: decides which tool(s) a question needs and writes the final connected explanation |
| **Finnhub** | Provides real, current news headlines (ticker-specific and general market) |

Both require a free API key, set in `app/.env` (see `.env.example`).

## Packages Used
| Package | Purpose |
|---|---|
| `pandas` | Data manipulation, the core DataFrame used throughout |
| `numpy` | Numerical computation, array operations |
| `yfinance` | Pulls historical and live OHLCV stock/index data |
| `xgboost` | The gradient-boosted model used for forecasting |
| `optuna` | Bayesian hyperparameter optimization |
| `scikit-learn` | Evaluation metrics (RMSE, MAE, R2) |
| `shap` | Model interpretability - per-feature contribution to predictions |
| `matplotlib` | Renders the SHAP summary plot |
| `requests` | HTTP calls to the Finnhub news API |
| `python-dotenv` | Loads API keys from `.env` without hardcoding them |
| `google-genai` | Gemini LLM client, used by the agent |
| `pytest` | Test runner (optional, for running tests standalone) |

## Project Structure
```
volatility_model/
├── setup.py                    <- run once: installs deps + saves your API keys
├── train.py                     <- run to (re)train the model (15-30+ min)
├── run.py                        <- everyday use, from a terminal
├── run_jupyter.py                  <- everyday use, from Jupyter (see below)
└── app/
    ├── config.py                  <- ticker list, dates, file paths, API keys
    ├── src/
    │   ├── data_pipeline.py         <- Phase 1-2: data pull + Yang-Zhang features
    │   ├── train.py                   <- orchestrates full retrain + test suite
    │   ├── model_utils.py               <- loads model, forecast_volatility()
    │   └── agent.py                       <- news tool + Gemini agent
    ├── tests/
    │   ├── test_data_integrity.py
    │   ├── test_split_integrity.py
    │   └── test_model_performance.py
    ├── data/{raw,processed}/            <- generated by train.py
    ├── models/                            <- trained model + feature list (committed)
    └── test_results/                       <- timestamped results per training run (committed)
```

## How to Run

### Step 1: Create a virtual environment (one-time, do this first)

A virtual environment is an isolated Python installation dedicated to this
project, so its packages never conflict with anything else on your machine.
This is standard practice for any real Python project - not optional
convenience.

**Open a terminal where the `python` command is recognized.** If you
installed Python via Anaconda, use **Anaconda Prompt** specifically -
plain Command Prompt or PowerShell often do not have Python configured,
even if Anaconda is installed on your machine. You can check by typing
`python --version` in any terminal; if it says "Python was not found,"
that terminal is not set up for it - use Anaconda Prompt instead.

**Navigate to the `volatility_model` folder:**
```bash
cd path\to\volatility_model
```
Replace `path\to\volatility_model` with wherever you actually saved this
project, e.g. `cd "C:\Users\YourName\Desktop\volatility_model"`.

**Create the virtual environment** (this creates a new folder called `venv`
inside your project):
```bash
python -m venv venv
```

**Activate it:**
```bash
# Windows:
venv\Scripts\activate

# Mac/Linux:
source venv/bin/activate
```
Your terminal prompt should now show `(venv)` at the start of the line,
confirming you are inside the isolated environment. You will need to
activate it again (repeat this step only) every time you open a new
terminal window to work on this project.

### Step 2: Run setup (one-time, after activating the venv)
```bash
python setup.py
```
This installs all required packages (from `requirements.txt`) into the
venv, then prompts you - with hidden input, nothing printed or saved in
plain text anywhere - for your Gemini and Finnhub API keys. These are
saved to `app/.env` and are never committed to GitHub.

> Note: if running inside Jupyter, `!python setup.py` can hang with no
> visible output due to how Jupyter handles subprocess calls. Run
> `setup.py` from a real terminal for reliability.

### Step 3: Everyday use

**Option A - Terminal (Anaconda Prompt, Command Prompt, etc.):**
```bash
python run.py
```
You will be prompted to type a ticker (e.g. `TSLA`, `AAPL`, `JPM`). This
uses the already-trained model included in this repo - no waiting, no
retraining needed.

**Option B - Jupyter:**

First, register this same venv as a Jupyter kernel. Run these commands
in your **terminal** (the same one you used for setup - e.g. Anaconda
Prompt, NOT inside a Jupyter notebook cell), one-time only:
```bash
venv\Scripts\activate
pip install ipykernel
python -m ipykernel install --user --name=volatility-model
```
Then open Jupyter, open a notebook, and select **"volatility-model"**
from the kernel dropdown (Kernel menu -> Change Kernel) - this makes
the kernel available to pick, it does not run any code by itself.

In a cell:
```python
import os
os.chdir(r"path\to\volatility_model")   # your actual path
%run run_jupyter.py
```
`run_jupyter.py` is a Jupyter-compatible copy of `run.py` (Jupyter cells
do not support the `__file__` variable that `run.py` relies on to locate
itself, so a separate version is provided). `%run` executes it inside
the notebook's own process, so the ticker prompt works correctly - using
`!python run.py` instead can hang indefinitely waiting for input it
never receives.

### (Optional) Retraining the model
Only needed if you want to retrain on new/updated data, or change the
ticker universe in `config.py`. Not required for normal use - a trained
model is already included in this repo.
```bash
python train.py
```
Takes 15-30+ minutes (data pull for 150 tickers + Optuna tuning). Saves
the model to `app/models/`, and full test results (including SHAP) to
`app/test_results/{timestamp}_results.json`.

### Run tests standalone (optional, without a full retrain)
```bash
cd app
pytest tests/
```

### Example Output
```
As of August 13, 2026, the Yang-Zhang-based volatility model indicates
that Tesla (TSLA) is poised for a period of heightened market activity,
with a predicted five-day volatility of 0.02531 - a notable increase
from the current level of 0.02049, resulting in an annualized volatility
forecast of 40.18%. This expected rise in volatility is likely driven by
escalating geopolitical instability highlighted in recent headlines...
```

## Future Work
- Benchmark against a formal GARCH(1,1) model (the field's actual standard tool)
- Incorporate implied volatility from options data
- Address survivorship bias (current universe only includes companies that
  still trade today)
- Expand to genuine small-cap, international, and cross-asset (FX, commodities)
  coverage
- Explore quantile regression or a two-stage regime-switching model to
  further address the spike-bias limitation
