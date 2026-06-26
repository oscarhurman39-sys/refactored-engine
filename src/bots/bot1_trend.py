"""
Bot 1 — Trend Following (Golden/Death Cross)

Long when price > 200-day SMA AND 50-day SMA > 200-day SMA.
Exit (go flat) when either condition fails.
Signals are lagged one bar by the harness, but we also lag here explicitly
to show intent: the signal computed at close of day t executes at open of day t+1.

Wins in: sustained trending markets.
Dies in: choppy/range-bound markets (whipsaw).
"""
import pandas as pd


def generate_signals(prices: pd.DataFrame,
                     fast: int = 50,
                     slow: int = 200) -> pd.Series:
    """
    Returns a +1 / 0 position series (no short positions for trend following).
    Signal at time t uses only data available *at or before* close of t.
    The harness will shift this by one more bar before trading.
    """
    close = prices["close"]
    sma_fast = close.rolling(fast, min_periods=fast).mean()
    sma_slow = close.rolling(slow, min_periods=slow).mean()

    long_condition = (close > sma_slow) & (sma_fast > sma_slow)
    signal = long_condition.astype(float)

    # Explicit one-bar lag: signal generated at close of t, trade at open of t+1
    return signal.shift(1).rename("Bot1_Trend")


def sensitivity_sweep(prices: pd.DataFrame,
                      fast_range: list[int] | None = None,
                      slow_range: list[int] | None = None) -> pd.DataFrame:
    """
    Re-run the strategy across a parameter grid.
    Returns a DataFrame of (fast, slow) → Sharpe ratio.
    Used to check parameter fragility.
    """
    from src.harness import run_backtest
    from src.metrics import sharpe

    if fast_range is None:
        fast_range = [20, 30, 50, 75, 100]
    if slow_range is None:
        slow_range = [100, 150, 200, 250]

    close = prices["close"]
    rows = []
    for fast in fast_range:
        for slow in slow_range:
            if fast >= slow:
                continue
            sig = generate_signals(prices, fast=fast, slow=slow)
            result = run_backtest(close, sig)
            s = sharpe(result["net_returns"])
            rows.append({"fast": fast, "slow": slow, "sharpe": round(s, 3)})

    return pd.DataFrame(rows).pivot(index="fast", columns="slow", values="sharpe")
