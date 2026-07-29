"""
Data loading.

Two sources, deliberately separated:

  * `synthetic_ohlcv` — seeded, deterministic, offline. Every test uses this.
    Tests that depend on a live yfinance call are not tests; they are a
    network status check that fails on a train.
  * `load_ohlcv` — yfinance with an on-disk cache, for real research runs.

`normalise_ohlcv` exists because yfinance's column shape is not stable: it
returns a MultiIndex when given a list of tickers and a flat index when given
one, and auto-adjust defaults have changed between versions. Handling that in
one place stops it from becoming five subtly different bugs.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd

CACHE_DIR = Path(os.environ.get("ENGINE_CACHE_DIR", Path.home() / ".cache" / "refactored-engine"))
OHLCV_COLUMNS = ("Open", "High", "Low", "Close", "Volume")


def normalise_ohlcv(data: pd.DataFrame, ticker: str | None = None) -> pd.DataFrame:
    """Flatten yfinance output to plain Open/High/Low/Close/Volume columns."""
    if isinstance(data.columns, pd.MultiIndex):
        levels = data.columns.get_level_values(0)
        if ticker is not None and ticker in data.columns.get_level_values(-1):
            data = data.xs(ticker, axis=1, level=-1)
        elif set(OHLCV_COLUMNS).issubset(set(levels)):
            data = data.droplevel(-1, axis=1)
        else:
            data = data.droplevel(0, axis=1)

    data = data.rename(columns={c: str(c).title() for c in data.columns})
    missing = [c for c in OHLCV_COLUMNS if c not in data.columns]
    if missing:
        raise ValueError(f"missing OHLCV columns: {missing}; got {list(data.columns)}")

    data = data.loc[:, list(OHLCV_COLUMNS)].copy()
    data = data[~data.index.duplicated(keep="last")].sort_index()
    # ffill, not fillna(method=...): the method= keyword was removed in pandas 3.
    data[["Open", "High", "Low", "Close"]] = data[["Open", "High", "Low", "Close"]].ffill()
    data["Volume"] = data["Volume"].fillna(0.0)
    return data.dropna(subset=["Close"])


def synthetic_ohlcv(
    bars: int = 1000,
    seed: int = 7,
    start: str = "2019-01-02",
    initial_price: float = 100.0,
    annual_drift: float = 0.07,
    annual_vol: float = 0.18,
) -> pd.DataFrame:
    """
    Geometric Brownian motion OHLCV on business days.

    Deterministic for a given seed, so a test asserting an exact equity value
    stays valid forever. Not a market model — a plumbing fixture.
    """
    rng = np.random.default_rng(seed)
    dt = 1 / 252
    shocks = rng.normal(
        (annual_drift - 0.5 * annual_vol**2) * dt, annual_vol * np.sqrt(dt), bars
    )
    close = initial_price * np.exp(np.cumsum(shocks))

    intraday = np.abs(rng.normal(0, annual_vol * np.sqrt(dt) * 0.6, bars))
    high = close * (1 + intraday)
    low = close * (1 - intraday)
    open_ = np.concatenate([[initial_price], close[:-1]])
    high = np.maximum.reduce([high, open_, close])
    low = np.minimum.reduce([low, open_, close])
    volume = rng.integers(1_000_000, 5_000_000, bars).astype(float)

    index = pd.bdate_range(start=start, periods=bars, name="Date")
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume},
        index=index,
    )


def load_ohlcv(
    ticker: str,
    start: str = "2015-01-01",
    end: str | None = None,
    use_cache: bool = True,
) -> pd.DataFrame:
    """
    Real historical data via yfinance, cached to parquet.

    Raises rather than returning an empty frame: a silent empty DataFrame
    downstream becomes a backtest with zero trades and a Sharpe of 0, which
    reads as "no edge" instead of "no data".
    """
    key = hashlib.sha256(f"{ticker}|{start}|{end}".encode()).hexdigest()[:16]
    cache_path = CACHE_DIR / f"{ticker}_{key}.parquet"

    if use_cache and cache_path.exists():
        return pd.read_parquet(cache_path)

    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError("yfinance is required for live data: pip install yfinance") from exc

    raw = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
    if raw is None or raw.empty:
        raise ValueError(f"no data returned for {ticker} between {start} and {end}")

    data = normalise_ohlcv(raw, ticker=ticker)
    if len(data) < 100:
        raise ValueError(
            f"{ticker} returned only {len(data)} bars — possible delisting, recent "
            "IPO, or a wrong symbol. Refusing to backtest on it."
        )

    if use_cache:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        # pyarrow is optional; a cache miss is not worth failing a run over.
        with contextlib.suppress(Exception):  # pragma: no cover
            data.to_parquet(cache_path)

    return data
