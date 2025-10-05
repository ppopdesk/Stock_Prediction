#!/usr/bin/env python3
"""Stock Market Analysis and Prediction (Modernized)
Fetches data via yfinance, plots prices/volume, computes MAs & returns, correlation,
VaR (historical & parametric), and runs a Monte Carlo GBM simulation.
"""

   # To change tickers or years, set env vars before running:
   #   TICKERS="TSLA,NVDA,SPY" YEARS_BACK=3 python stock_analysis.py

import sys
try:
    get_ipython  # type: ignore
    IN_NOTEBOOK = True
except Exception:
    IN_NOTEBOOK = False

if IN_NOTEBOOK:
    # In notebooks, we already have display/plt inline.
    pass
else:
    # When running as a script, add plt.show() at the end of each figure via a simple wrapper.
    import matplotlib.pyplot as plt
    # Monkey-patch plt.figure to auto-show on creation of a new figure when used with this script
    _orig_figure = plt.figure
    def _auto_show(*args, **kwargs):
        fig = _orig_figure(*args, **kwargs)
        # We won't auto-show here to preserve multiple plots per figure.
        return fig
    plt.figure = _auto_show  # not strictly necessary, but keeps parity if adapted

# ---- Shared analysis code ----
from IPython.display import display  # safe in script; no-op if not in IPython

import os
import sys
import math
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import yfinance as yf
from scipy.stats import norm
from datetime import date, timedelta

warnings.filterwarnings("ignore")
pd.options.display.width = 120
pd.options.display.max_columns = 50

# ------------------------------
# Config (edit me)
# ------------------------------
TICKERS = os.environ.get("TICKERS", "AAPL,MSFT,AMZN,GOOGL").split(",")
YEARS_BACK = int(os.environ.get("YEARS_BACK", "5"))
END = date.today()
START = END - timedelta(days=365*YEARS_BACK)

print(f"Using tickers: {TICKERS}")
print(f"Date window: {START} to {END}")

# ------------------------------
# Data Download
# ------------------------------
data = yf.download(
    tickers=TICKERS,
    start=str(START),
    end=str(END),
    interval="1d",
    auto_adjust=True, # adjust for splits/dividends
    progress=False,
    threads=True,
    group_by="ticker"
)

# Normalize structure to a tidy dict of DataFrames per ticker
prices = {}
for tkr in TICKERS:
    df = data[tkr].dropna().copy() if (len(TICKERS) > 1 and tkr in data.columns.get_level_values(0)) else data.copy()
    if len(TICKERS) == 1:
        # Single ticker download returns single-level columns
        df = df.dropna().copy()
    prices[tkr] = df

# ------------------------------
# Helper: compute returns & MA
# ------------------------------
def add_indicators(df, windows=(20, 50, 200)):
    out = df.copy()
    out["Return"] = out["Close"].pct_change()
    for w in windows:
        out[f"MA_{w}"] = out["Close"].rolling(window=w, min_periods=max(1, w//2)).mean()
    return out

prices = {tkr: add_indicators(df) for tkr, df in prices.items()}

# ------------------------------
# Preview
# ------------------------------
for tkr, df in prices.items():
    print(f"\n[{tkr}] rows: {len(df):,}")
    display(df.head(3))
    display(df.tail(3))

# ------------------------------
# Plot Close & Volume
# ------------------------------
for tkr, df in prices.items():
    fig = plt.figure(figsize=(10,4))
    plt.plot(df.index, df["Close"], label=f"{tkr} Close")
    plt.title(f"{tkr} - Close Price")
    plt.xlabel("Date"); plt.ylabel("Price")
    plt.legend(); plt.tight_layout(); plt.show()

    fig = plt.figure(figsize=(10,3))
    plt.plot(df.index, df["Volume"])
    plt.title(f"{tkr} - Volume")
    plt.xlabel("Date"); plt.ylabel("Volume")
    plt.tight_layout(); plt.show()

# ------------------------------
# Moving Averages Overlay
# ------------------------------
for tkr, df in prices.items():
    fig = plt.figure(figsize=(10,4))
    plt.plot(df.index, df["Close"], label="Close")
    for w in (20, 50, 200):
        col = f"MA_{w}"
        plt.plot(df.index, df[col], label=col)
    plt.title(f"{tkr} - Close with Moving Averages")
    plt.xlabel("Date"); plt.ylabel("Price"); plt.legend()
    plt.tight_layout(); plt.show()

# ------------------------------
# Daily Returns & Stats
# ------------------------------
returns_df = pd.DataFrame({tkr: df["Return"] for tkr, df in prices.items()})
# Align columns by index, drop all-NaN rows early window
returns_df = returns_df.dropna(how="all")

desc = returns_df.describe().T
print("\nDaily return summary:\n", desc)

fig = plt.figure(figsize=(10,4))
for tkr in returns_df.columns:
    returns_df[tkr].plot(kind="hist", bins=80, alpha=0.35, density=True, label=tkr)
plt.title("Histogram of Daily Returns")
plt.xlabel("Daily Return"); plt.ylabel("Density"); plt.legend()
plt.tight_layout(); plt.show()

# KDE plot for one example ticker (first)
first_ticker = returns_df.columns[0]
fig = plt.figure(figsize=(10,4))
returns_df[first_ticker].plot(kind="kde")
plt.title(f"KDE of Daily Returns - {first_ticker}")
plt.xlabel("Daily Return"); plt.tight_layout(); plt.show()

# ------------------------------
# Correlation Heatmap
# ------------------------------
corr = returns_df.corr()
fig = plt.figure(figsize=(6,5))
sns.heatmap(corr, annot=True, fmt=".2f")
plt.title("Correlation of Daily Returns")
plt.tight_layout(); plt.show()

# ------------------------------
# VaR (Historical & Parametric) for first ticker
# ------------------------------
r = returns_df[first_ticker].dropna()
alpha = 0.05
hist_var = -np.quantile(r, alpha)  # positive number
mu, sigma = r.mean(), r.std(ddof=1)
z = norm.ppf(alpha)  # ~ -1.64485 for 5%
parametric_var = -(mu + z * sigma)

print(f"\n[{first_ticker}] 5% Historical VaR (1-day): {hist_var:.4f}")
print(f"[{first_ticker}] 5% Parametric VaR (1-day): {parametric_var:.4f} "
      f"(mu={mu:.5f}, sigma={sigma:.5f})")

# ------------------------------
# Monte Carlo (GBM) Simulation for first ticker
# ------------------------------
def gbm_paths(S0, mu, sigma, days=252, n_sims=1000, dt=1/252.0, random_state=42):
    rng = np.random.default_rng(random_state)
    # dS/S = mu*dt + sigma*sqrt(dt)*Z
    increments = (mu - 0.5*sigma**2) * dt + sigma * math.sqrt(dt) * rng.standard_normal((days, n_sims))
    log_paths = np.vstack([np.zeros((1, n_sims)), np.cumsum(increments, axis=0)])
    paths = S0 * np.exp(log_paths)
    return paths  # shape: (days+1, n_sims)

last_close = prices[first_ticker]["Close"].iloc[-1]
paths = gbm_paths(S0=last_close, mu=mu, sigma=sigma, days=252, n_sims=2000, dt=1/252.0, random_state=1)

# Plot sample trajectories
fig = plt.figure(figsize=(10,4))
plt.plot(paths[:, :50])  # first 50 paths
plt.title(f"GBM Monte Carlo - {first_ticker} (50 sample paths)")
plt.xlabel("Days Ahead"); plt.ylabel("Simulated Price")
plt.tight_layout(); plt.show()

# Distribution of terminal prices
terminal = paths[-1, :]
fig = plt.figure(figsize=(10,4))
plt.hist(terminal, bins=60, density=True, alpha=0.7)
plt.title(f"Terminal Price Distribution (1Y) - {first_ticker}")
plt.xlabel("Price"); plt.ylabel("Density")
plt.tight_layout(); plt.show()

# VaR over 1-day hypothetical P&L using MC
# Simulate one-day return distribution with GBM assumption
mc_one_day = np.exp((mu - 0.5*sigma**2) * (1/252.0) + sigma * math.sqrt(1/252.0) * np.random.standard_normal(200000)) - 1.0
mc_var_1d = -np.quantile(mc_one_day, alpha)  # positive
print(f"[{first_ticker}] 5% Monte Carlo VaR (1-day): {mc_var_1d:.4f}")

print("\nDone.")
