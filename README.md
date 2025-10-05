# Stock Market Analysis and Prediction (Modernized)

Updated on 2025-10-05. This project fetches **fresh market data** via `yfinance`, performs **technical analysis** (moving averages, returns, correlation), estimates **Value at Risk (VaR)**, and runs a **Monte Carlo (GBM) price simulation**. It includes an interactive Jupyter Notebook and a script version.

## Quickstart

1. **Create a clean environment (recommended)**
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # Windows: .venv\Scripts\activate
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

2. **Run the notebook**
   ```bash
   jupyter lab
   ```
   Open `stock_analysis.ipynb` and run the cells top-to-bottom.

3. **Or run the script**
   ```bash
   python stock_analysis.py
   ```

## Tickers & Dates

- Default tickers: AAPL, MSFT, AMZN, GOOGL (editable in the first config cell / top of the script).
- Default window: **last 5 years to today**.
- Data provider: [`yfinance`](https://github.com/ranaroussi/yfinance).

## Features

- Auto-download & cache daily OHLCV for specified tickers
- Closing-price plots + volume plots
- Moving averages (20/50/200) and overlays
- Daily returns + summary stats
- Correlation heatmap
- Historical VaR (quantile) and Parametric VaR
- Monte Carlo (GBM) forward simulation with drift/vol estimated from history

## Notes

- Some tickers may have holidays/missing dates; the notebook/script handles alignment and forward-filling responsibly for plots only.
- VaR is illustrative and **not investment advice**.
- Internet access is required at runtime to download market data.
