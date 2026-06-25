"""
Data loader. Returns OHLCV DataFrames using adjusted prices (splits + dividends).
All downstream code works with adjusted Close for return calculations.

When live network access is unavailable, use generate_synthetic_ohlcv() to
produce realistic GBM-simulated data. The harness logic is identical — only
the price source differs.
"""

import numpy as np
import pandas as pd
import yfinance as yf


def load_ohlcv(ticker: str, start: str, end: str) -> pd.DataFrame:
    """
    Download daily OHLCV for ticker over [start, end).
    Uses auto_adjust=True so Close is already split/dividend-adjusted.
    Raises ValueError if data is empty or too short to be useful.
    """
    raw = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)

    if raw.empty:
        raise ValueError(f"No data returned for {ticker} ({start} to {end})")

    # yfinance returns MultiIndex columns when downloading a single ticker
    # with newer versions — flatten if so.
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.droplevel(1)

    df = raw[["Open", "High", "Low", "Close", "Volume"]].copy()
    df.index = pd.to_datetime(df.index)
    df.index.name = "Date"

    df = df.dropna(subset=["Close"])

    if len(df) < 30:
        raise ValueError(
            f"Too few rows ({len(df)}) for {ticker}; check ticker and date range."
        )

    return df


def generate_synthetic_ohlcv(
    n_days: int = 3650,
    start: str = "2010-01-01",
    annual_return: float = 0.10,
    annual_vol: float = 0.16,
    start_price: float = 100.0,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Simulate daily OHLCV via geometric Brownian motion.

    Defaults match long-run SPY statistics (~10% annual return, ~16% vol).
    OHLC bars are internally consistent: High >= max(Open, Close),
    Low <= min(Open, Close).

    Parameters
    ----------
    n_days : int
        Number of trading days to simulate.
    start : str
        Starting date (ISO format). Business days only.
    annual_return : float
        Drift (µ), annualised.
    annual_vol : float
        Volatility (σ), annualised.
    start_price : float
        Starting price.
    seed : int
        RNG seed for reproducibility.

    Returns
    -------
    pd.DataFrame with columns: Open, High, Low, Close, Volume
    """
    rng = np.random.default_rng(seed)

    dt = 1 / 252
    mu = annual_return
    sigma = annual_vol

    # Daily log-returns from GBM: r = (mu - 0.5*sigma^2)*dt + sigma*sqrt(dt)*Z
    z = rng.standard_normal(n_days)
    log_returns = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z

    closes = start_price * np.exp(np.cumsum(log_returns))

    # Open = previous close (overnight gap is small for liquid ETFs)
    opens = np.empty(n_days)
    opens[0] = start_price
    opens[1:] = closes[:-1]

    # Intraday range: simulate using a fraction of daily vol
    intraday_z = rng.standard_normal(n_days)
    half_range = closes * sigma * np.sqrt(dt) * (0.5 + 0.5 * np.abs(intraday_z))
    highs = np.maximum(opens, closes) + half_range
    lows = np.minimum(opens, closes) - half_range

    # Volume: log-normal around 80M shares/day (SPY-like)
    volume = rng.lognormal(mean=np.log(80_000_000), sigma=0.3, size=n_days).astype(int)

    dates = pd.bdate_range(start=start, periods=n_days)

    df = pd.DataFrame(
        {
            "Open": opens,
            "High": highs,
            "Low": lows,
            "Close": closes,
            "Volume": volume,
        },
        index=dates,
    )
    df.index.name = "Date"
    return df


def load_or_generate(
    ticker: str,
    start: str,
    end: str,
    *,
    n_days: int = 3650,
    seed: int = 42,
) -> tuple[pd.DataFrame, str]:
    """
    Try to load live data; fall back to synthetic GBM if network is unavailable.

    Returns (df, source) where source is 'live' or 'synthetic'.
    """
    try:
        df = load_ohlcv(ticker, start, end)
        return df, "live"
    except Exception:
        df = generate_synthetic_ohlcv(n_days=n_days, start=start, seed=seed)
        return df, "synthetic"
