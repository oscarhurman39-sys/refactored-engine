"""
Bot 3 — Breakout / Momentum (Donchian Channel + Volume Filter)

Enter long when price closes above the 20-day high AND volume is above its 20-day average.
Exit via a trailing stop at the 20-day low.

Wins in: volatility expansion, momentum continuation after news.
Dies in: quiet markets with many false breakouts ("death by a thousand cuts").
"""
import pandas as pd


def generate_signals(prices: pd.DataFrame,
                     channel_period: int = 20,
                     vol_multiplier: float = 1.0) -> pd.Series:
    """
    Returns a +1 / 0 position series.
    Signal at time t uses only data available *at or before* close of t.
    """
    close = prices["close"]
    volume = prices["volume"]

    # Donchian channel — use shift(1) so today's close is not in the lookback
    channel_high = close.shift(1).rolling(channel_period).max()
    channel_low = close.shift(1).rolling(channel_period).min()
    avg_volume = volume.shift(1).rolling(channel_period).mean()

    breakout_up = (close > channel_high) & (volume > vol_multiplier * avg_volume)
    trailing_stop = close < channel_low

    position = pd.Series(0.0, index=close.index)
    in_trade = False
    for i in range(len(close)):
        if in_trade:
            if trailing_stop.iloc[i]:
                in_trade = False
        else:
            if breakout_up.iloc[i]:
                in_trade = True
        position.iloc[i] = 1.0 if in_trade else 0.0

    # Explicit one-bar lag
    return position.shift(1).rename("Bot3_Breakout")


def sensitivity_sweep(prices: pd.DataFrame) -> pd.DataFrame:
    """Sweep channel period and volume multiplier."""
    from src.harness import run_backtest
    from src.metrics import sharpe

    close = prices["close"]
    rows = []
    for period in [10, 15, 20, 30, 40]:
        for vol_mult in [0.8, 1.0, 1.2, 1.5]:
            sig = generate_signals(prices, channel_period=period, vol_multiplier=vol_mult)
            result = run_backtest(close, sig)
            s = sharpe(result["net_returns"])
            rows.append({"channel_period": period, "vol_mult": vol_mult, "sharpe": round(s, 3)})

    return pd.DataFrame(rows).pivot(index="channel_period", columns="vol_mult", values="sharpe")
