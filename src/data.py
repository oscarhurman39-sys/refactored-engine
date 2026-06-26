"""
Data loading with disk caching.

Tries yfinance first; falls back to realistic synthetic data if the network
is unavailable (e.g. this sandboxed environment).  The synthetic generator
lives in src/synthetic.py.
"""
import os
import warnings
import pandas as pd
import yfinance as yf

CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".cache")


def _fix_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize yfinance column names (handles MultiIndex from v1.x)."""
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [col[0].lower() for col in df.columns]
    else:
        df.columns = [str(c).lower() for c in df.columns]
    return df


def load_prices(ticker: str, start: str = "2010-01-01",
                end: str = "2024-01-01") -> pd.DataFrame:
    """
    Return daily OHLCV DataFrame for `ticker`.
    Caches to .cache/ so subsequent calls are instant.
    Columns: open, high, low, close, volume (all lowercase).
    Falls back to synthetic data if yfinance download fails.
    """
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache_path = os.path.join(CACHE_DIR, f"{ticker}_{start}_{end}.parquet")

    if os.path.exists(cache_path):
        return pd.read_parquet(cache_path)

    df = _try_download(ticker, start, end)

    if df is not None and not df.empty:
        df.to_parquet(cache_path)
        return df

    # Network unavailable — use synthetic data and warn once
    warnings.warn(
        f"yfinance download failed for {ticker}. "
        "Using synthetic data (for research/testing only).",
        UserWarning,
        stacklevel=2,
    )
    from src.synthetic import generate_prices
    df = generate_prices(ticker, start=start, end=end)
    df.to_parquet(cache_path)
    return df


def _try_download(ticker: str, start: str, end: str) -> pd.DataFrame | None:
    """Attempt yfinance download; return None on any failure."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            raw = yf.download(ticker, start=start, end=end,
                              auto_adjust=True, progress=False)
        if raw is None or raw.empty:
            return None
        df = _fix_columns(raw.copy())
        df.index = pd.DatetimeIndex(df.index)
        df = df[~df.index.duplicated()].sort_index()
        df = df.dropna(subset=["close"])
        return df
    except Exception:
        return None


def load_pair(ticker_a: str, ticker_b: str,
              start: str = "2010-01-01",
              end: str = "2024-01-01") -> tuple[pd.Series, pd.Series]:
    """
    Return aligned close-price Series for two tickers.
    If either download fails, returns a synthetic cointegrated pair.
    """
    a_df = _try_download(ticker_a, start, end)
    b_df = _try_download(ticker_b, start, end)

    if a_df is not None and not a_df.empty and b_df is not None and not b_df.empty:
        a = a_df["close"].rename(ticker_a)
        b = b_df["close"].rename(ticker_b)
        a, b = a.align(b, join="inner")
        return a, b

    warnings.warn(
        f"yfinance download failed for pair {ticker_a}/{ticker_b}. "
        "Using synthetic cointegrated pair.",
        UserWarning,
        stacklevel=2,
    )
    from src.synthetic import generate_pair
    return generate_pair(ticker_a, ticker_b, start=start, end=end)
