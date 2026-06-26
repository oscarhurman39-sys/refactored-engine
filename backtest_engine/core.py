"""
backtest_engine.core
====================
Global config constants and data-loading utilities.
"""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
TICKER: str = "SPY"
PAIRS_TICKER: str = "IVV"
START_DATE: str = "2005-01-01"
END_DATE: str = "2023-12-31"
TRAIN_END: str = "2018-12-31"   # all tuning/sweeps run on data up to here only
TEST_START: str = "2019-01-01"  # final evaluation — never touch during dev

INITIAL_CASH: float = 10_000.0
COMMISSION: float = 0.001    # 0.1% per trade
SLIPPAGE: float = 0.0005     # 0.05% per trade
SPREAD_COST: float = 0.0002  # effective bid-ask spread per trade
EFFECTIVE_COMMISSION: float = COMMISSION + SLIPPAGE + SPREAD_COST


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_data(ticker: str, start: str, end: str) -> pd.DataFrame:
    """Download OHLCV from yfinance, auto-adjusted, business-day index."""
    logger.info("Downloading %s  %s → %s", ticker, start, end)
    df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    if df.empty:
        raise ValueError(f"No data returned for {ticker} between {start} and {end}")
    return df


def load_data_pair(ticker1: str, ticker2: str, start: str, end: str) -> pd.DataFrame:
    """
    Load two tickers for pairs trading.

    Returns ticker1 OHLCV with an extra ``{ticker2}_Close`` column (inner join).
    backtesting.py exposes extra columns via ``self.data.ColumnName``.
    """
    logger.info("Downloading pair %s/%s  %s → %s", ticker1, ticker2, start, end)
    df1 = yf.download(ticker1, start=start, end=end, auto_adjust=True, progress=False)
    df2 = yf.download(ticker2, start=start, end=end, auto_adjust=True, progress=False)
    for df in (df1, df2):
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [c[0] for c in df.columns]
    df1 = df1[["Open", "High", "Low", "Close", "Volume"]].dropna()
    df2 = df2[["Close"]].rename(columns={"Close": f"{ticker2}_Close"}).dropna()
    result = df1.join(df2, how="inner").dropna()
    if result.empty:
        raise ValueError(f"No overlapping data for {ticker1}/{ticker2}")
    return result


def make_synthetic_ohlcv(
    n: int = 1400,
    seed: int = 7,
    drift: float = 0.0004,
    vol: float = 0.012,
    start: str = "2015-01-01",
) -> pd.DataFrame:
    """Geometric Brownian Motion OHLCV — used in tests and offline validation."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, periods=n)
    r = rng.normal(drift, vol, n)
    close = 100.0 * np.exp(np.cumsum(r))
    hi = close * (1 + np.abs(rng.normal(0, 0.004, n)))
    lo = close * (1 - np.abs(rng.normal(0, 0.004, n)))
    op = np.concatenate([[close[0]], close[:-1]])
    volume = rng.integers(1_000_000, 5_000_000, n).astype(float)
    return pd.DataFrame(
        {"Open": op, "High": hi, "Low": lo, "Close": close, "Volume": volume},
        index=idx,
    )
