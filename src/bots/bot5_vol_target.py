"""
Bot 5 — Volatility-Targeted Allocation (Risk-Based)

Hold SPY but scale exposure inversely to realized volatility.
Target annualized vol = 15%.  Exposure = min(target_vol / realized_vol, max_leverage).

Optional trend filter: only hold when price > 200-day SMA (reduces crash exposure).

Wins in: most regimes — smooths returns and reduces drawdowns vs buy-and-hold.
Dies in: calm bull markets (lag) and can de-risk right before a sharp recovery.
"""
import numpy as np
import pandas as pd


def generate_signals(prices: pd.DataFrame,
                     target_vol: float = 0.15,
                     vol_window: int = 20,
                     max_leverage: float = 1.5,
                     use_trend_filter: bool = True,
                     trend_window: int = 200) -> pd.Series:
    """
    Returns a continuous position size in [0, max_leverage].
    Position computed at close of t, executed at open of t+1.
    """
    close = prices["close"]
    daily_returns = close.pct_change()

    realized_vol = daily_returns.rolling(vol_window).std() * np.sqrt(252)
    realized_vol = realized_vol.replace(0, np.nan)

    raw_size = (target_vol / realized_vol).clip(upper=max_leverage)

    if use_trend_filter:
        sma = close.rolling(trend_window, min_periods=trend_window).mean()
        trend_on = (close > sma).astype(float)
        raw_size = raw_size * trend_on

    # Explicit one-bar lag: signal computed at close of t, trades at open of t+1
    signal = raw_size.shift(1).fillna(0.0).rename("Bot5_VolTarget")
    return signal
