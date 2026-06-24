"""
Feature store — compute technical indicators from OHLCV data.

All computations are look-ahead-free (no future data leaks).
latest_snapshot() returns the most recent bar's feature values as a
plain dict for use in the observe() stage of BaseAgent subclasses.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def compute_features(
    ohlcv: pd.DataFrame,
    *,
    fast: int  = 20,
    slow: int  = 50,
    long: int  = 200,
    rsi_period: int = 14,
    vol_window: int = 20,
) -> pd.DataFrame:
    """
    Compute a standard feature set aligned to ohlcv.index.

    Features:
      · Price / trend: log_ret, ma{fast/slow/long}, ma_gap_fs, ma_gap_sl
      · Momentum:      rsi, mom5, mom20
      · Volatility:    rvol (annualised), atr, bb_width
      · Breakout:      hi20, lo20, range_pct, above_hi20
      · Volume:        vol_ma20, vol_ratio
    """
    close  = ohlcv["Close"]
    high   = ohlcv["High"]
    low    = ohlcv["Low"]
    volume = ohlcv.get("Volume", pd.Series(0.0, index=ohlcv.index))

    f = pd.DataFrame(index=ohlcv.index)

    # ── Price / trend ─────────────────────────────────────────────────────────
    f["close"]   = close
    f["log_ret"] = np.log(close / close.shift(1))
    f[f"ma{fast}"]   = close.rolling(fast).mean()
    f[f"ma{slow}"]   = close.rolling(slow).mean()
    f[f"ma{long}"]   = close.rolling(long).mean()
    f["ma_gap_fs"] = (f[f"ma{fast}"] - f[f"ma{slow}"]) / f[f"ma{slow}"].replace(0, np.nan)
    f["ma_gap_sl"] = (f[f"ma{slow}"] - f[f"ma{long}"]) / f[f"ma{long}"].replace(0, np.nan)

    # ── Momentum ──────────────────────────────────────────────────────────────
    f["rsi"]   = _rsi(close, rsi_period)
    f["mom5"]  = close.pct_change(5)
    f["mom20"] = close.pct_change(20)

    # ── Volatility ────────────────────────────────────────────────────────────
    f["rvol"]     = f["log_ret"].rolling(vol_window).std() * (252 ** 0.5)
    f["atr"]      = _atr(high, low, close, vol_window)
    f["bb_width"] = _bb_width(close, vol_window)

    # ── Breakout / range ──────────────────────────────────────────────────────
    f["hi20"]       = high.rolling(20).max()
    f["lo20"]       = low.rolling(20).min()
    f["range_pct"]  = (f["hi20"] - f["lo20"]) / f["lo20"].replace(0, np.nan)
    f["above_hi20"] = (close >= f["hi20"].shift(1)).astype(float)

    # ── Volume ────────────────────────────────────────────────────────────────
    f["vol_ma20"]  = volume.rolling(20).mean()
    f["vol_ratio"] = volume / f["vol_ma20"].replace(0, np.nan)

    return f


def latest_snapshot(ohlcv: pd.DataFrame) -> dict:
    """Return the most recent bar's feature values as {name: float}."""
    feats = compute_features(ohlcv)
    row   = feats.iloc[-1]
    return {
        k: (None if pd.isna(v) else round(float(v), 6))
        for k, v in row.items()
    }


# ── Internal helpers ──────────────────────────────────────────────────────────

def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain  = delta.clip(lower=0).rolling(period).mean()
    loss  = (-delta.clip(upper=0)).rolling(period).mean()
    rs    = gain / loss.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def _atr(high: pd.Series, low: pd.Series, close: pd.Series, n: int = 14) -> pd.Series:
    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low  - close.shift()).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(n).mean()


def _bb_width(close: pd.Series, n: int = 20) -> pd.Series:
    mid = close.rolling(n).mean()
    std = close.rolling(n).std()
    return (2 * std) / mid.replace(0, np.nan)
