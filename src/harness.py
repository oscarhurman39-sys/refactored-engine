"""
Core backtesting harness.

- No look-ahead: signals must already be lagged (shift(1) is applied here as a
  final safety net, but each bot is responsible for its own lagging too).
- Cost model: commission + slippage applied on each position change.
- walk_forward_split: temporal train/test splits for parameter tuning.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Generator


def run_backtest(
    close: pd.Series,
    signals: pd.Series,
    commission: float = 0.001,
    slippage_bps: float = 5.0,
    initial_capital: float = 10_000.0,
) -> dict:
    """
    Vectorized daily backtest.

    Parameters
    ----------
    close      : daily close prices (DatetimeIndex)
    signals    : desired position fraction in [-1, 1], same index as close.
                 A value of +1 means fully long, -1 fully short, 0 flat.
                 Signals should be lagged *before* passing in, but we apply
                 an extra shift(1) here as a final anti-look-ahead guard.
    commission : one-way commission as a fraction of trade value (default 0.1%)
    slippage_bps: one-way slippage in basis points (default 5 bps)
    initial_capital: starting portfolio value

    Returns
    -------
    dict with keys: equity, net_returns, position, close
    """
    close, signals = close.align(signals, join="inner")
    close = close.sort_index()
    signals = signals.sort_index()

    # Safety: shift signals by 1 so we trade at the *next* bar's open,
    # not at the bar where the signal was computed.
    position = signals.shift(1).fillna(0.0)

    # Daily gross return = position * price_return
    price_return = close.pct_change().fillna(0.0)
    gross_daily = position * price_return

    # Transaction cost fires on every bar where the position changes
    position_change = position.diff().abs().fillna(0.0)
    cost_per_bar = position_change * (commission + slippage_bps / 10_000)

    net_daily = gross_daily - cost_per_bar

    # Build equity by iterative multiplication so it never goes below 0.
    # A single day's loss is capped at -99% (prevents synthetic data extremes
    # from triggering ruin and making all subsequent bars meaningless).
    net_daily_clipped = net_daily.clip(lower=-0.99)
    equity = initial_capital * (1 + net_daily_clipped).cumprod()

    return {
        "equity": equity,
        "net_returns": net_daily,
        "position": position,
        "close": close,
    }


def walk_forward_split(
    prices: pd.DataFrame,
    n_splits: int = 5,
    train_frac: float = 0.7,
) -> Generator[tuple[pd.DataFrame, pd.DataFrame], None, None]:
    """
    Yield (train, test) DataFrame pairs using expanding walk-forward windows.

    The test window in each split does NOT overlap with any previous test window,
    and the train window always precedes the test window — no future data leaks in.
    """
    n = len(prices)
    test_size = int(n * (1 - train_frac) / n_splits)
    if test_size < 10:
        raise ValueError("Too few data points for the requested walk-forward split.")

    for i in range(n_splits):
        test_end = n - i * test_size
        test_start = test_end - test_size
        train_end = test_start
        train_start = max(0, train_end - int(n * train_frac))

        if train_start >= train_end or test_start >= test_end:
            continue

        yield prices.iloc[train_start:train_end], prices.iloc[test_start:test_end]


def spy_benchmark(
    start: str = "2010-01-01",
    end: str = "2024-01-01",
    initial_capital: float = 10_000.0,
) -> dict:
    """Run a buy-and-hold SPY benchmark through the same harness."""
    from src.data import load_prices

    prices = load_prices("SPY", start=start, end=end)
    close = prices["close"]
    signals = pd.Series(1.0, index=close.index, name="SPY_BnH")
    result = run_backtest(close, signals, commission=0.0, slippage_bps=0.0,
                          initial_capital=initial_capital)
    result["name"] = "SPY Buy & Hold"
    return result
