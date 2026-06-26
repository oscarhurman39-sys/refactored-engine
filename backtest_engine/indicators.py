"""
backtest_engine.indicators
==========================
Shared technical-indicator helpers.

All functions accept either pd.Series or raw numpy arrays (as passed by
backtesting.py's self.I()) and return pd.Series or np.ndarray as documented.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def rsi_series(close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder's RSI.  Returns Series on same index as *close*."""
    close = pd.Series(np.asarray(close, dtype=float))
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50)


def true_atr(high, low, close, period: int = 14) -> pd.Series:
    """Wilder's ATR (rolling mean of true range)."""
    h = pd.Series(np.asarray(high, dtype=float))
    l = pd.Series(np.asarray(low, dtype=float))
    c = pd.Series(np.asarray(close, dtype=float))
    tr = pd.concat(
        [h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1
    ).max(axis=1)
    return tr.rolling(period).mean()


def adx_series(high, low, close, period: int = 14) -> pd.Series:
    """
    Wilder's ADX as a numeric Series — safe to use with ``self.I()``.

    backtesting.py passes raw ``_Array`` objects (numpy-like, no .diff/.index),
    so inputs are coerced to plain Series with integer index first.

    Returns numeric ADX values (not 'trending'/'choppy' strings).  Compare to
    25 in ``next()`` — O(n) total; calling detect_regime() in next() is O(n²).
    """
    h = pd.Series(np.asarray(high, dtype=float))
    l = pd.Series(np.asarray(low, dtype=float))
    c = pd.Series(np.asarray(close, dtype=float))

    up = h.diff()
    dn = -l.diff()
    plus_dm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0))
    minus_dm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0))

    tr = pd.concat(
        [h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1
    ).max(axis=1)

    alpha = 1.0 / period
    atr = tr.ewm(alpha=alpha, adjust=False).mean()
    plus_di = 100 * plus_dm.ewm(alpha=alpha, adjust=False).mean() / atr
    minus_di = 100 * minus_dm.ewm(alpha=alpha, adjust=False).mean() / atr
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-10)
    return dx.ewm(alpha=alpha, adjust=False).mean()


def detect_regime(
    close: pd.Series, high: pd.Series, low: pd.Series, period: int = 14
) -> pd.Series:
    """
    Classify each bar as ``'trending'`` or ``'choppy'`` via Wilder's ADX > 25.

    Uses DatetimeIndex-safe np.where wrapping to avoid silent all-NaN output.
    For use inside ``self.I()`` use ``adx_series()`` instead — this returns
    strings which backtesting.py cannot handle as an indicator array.
    """
    adx = adx_series(high, low, close, period=period)
    return pd.Series(
        np.where(adx.values > 25, "trending", "choppy"), index=close.index
    )


def trend_signal_series(close, n_fast: int = 50, n_slow: int = 200) -> np.ndarray:
    """Golden-cross signal: 1.0 when price above slow MA and fast > slow, else 0.0."""
    c = pd.Series(np.asarray(close, dtype=float))
    fast = c.rolling(n_fast).mean()
    slow = c.rolling(n_slow).mean()
    return np.where((c > slow) & (fast > slow), 1.0, 0.0)


def meanrev_signal_series(
    close, period: int = 14, entry: float = 30.0, exit_: float = 50.0
) -> np.ndarray:
    """
    Stateful RSI mean-reversion signal: 1.0 while in a long position triggered
    by RSI < entry; reverts to 0.0 after RSI > exit_.
    """
    rsi = rsi_series(pd.Series(np.asarray(close, dtype=float)), period).values
    sig = np.zeros(len(rsi))
    in_pos = False
    for i in range(len(rsi)):
        if not in_pos and rsi[i] < entry:
            in_pos = True
        elif in_pos and rsi[i] > exit_:
            in_pos = False
        sig[i] = 1.0 if in_pos else 0.0
    return sig
