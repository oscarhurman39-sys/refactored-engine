"""
Bot 2 — Mean Reversion (RSI + Bollinger Bands)

Buy when RSI(14) < 30 OR price is > 2 std below 20-day MA.
Exit (go flat) when RSI > 50 OR price returns above its 20-day MA.

Wins in: range-bound, low-volatility markets.
Dies in: strong trends — "oversold" keeps getting more oversold (falling knife).
"""
import pandas as pd
import numpy as np


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def generate_signals(prices: pd.DataFrame,
                     rsi_period: int = 14,
                     rsi_oversold: float = 30.0,
                     rsi_exit: float = 50.0,
                     bb_period: int = 20,
                     bb_entry_std: float = 2.0) -> pd.Series:
    """
    Returns a +1 / 0 position series.  No short-selling: only buy dips and wait
    for mean reversion; flat otherwise.
    Signal at time t uses only data available *at or before* close of t.
    """
    close = prices["close"]
    rsi = _rsi(close, rsi_period)

    ma = close.rolling(bb_period).mean()
    std = close.rolling(bb_period).std()
    lower_band = ma - bb_entry_std * std

    # Entry: RSI oversold OR price below lower Bollinger band
    entry_condition = (rsi < rsi_oversold) | (close < lower_band)
    # Exit: RSI recovered OR price back above MA
    exit_condition = (rsi > rsi_exit) | (close > ma)

    # State machine using numpy arrays (much faster than pandas .iloc loop)
    entry = entry_condition.values
    exit_ = exit_condition.values
    pos = np.zeros(len(close))
    in_trade = False
    for i in range(len(pos)):
        if in_trade:
            if exit_[i]:
                in_trade = False
        elif entry[i]:
            in_trade = True
        pos[i] = 1.0 if in_trade else 0.0
    position = pd.Series(pos, index=close.index)

    # Explicit one-bar lag
    return position.shift(1).rename("Bot2_MeanRev")


def sensitivity_sweep(prices: pd.DataFrame) -> pd.DataFrame:
    """Sweep RSI oversold threshold and Bollinger band multiplier."""
    from src.harness import run_backtest
    from src.metrics import sharpe

    close = prices["close"]
    rows = []
    for rsi_os in [20, 25, 30, 35]:
        for bb_std in [1.5, 2.0, 2.5, 3.0]:
            sig = generate_signals(prices, rsi_oversold=rsi_os, bb_entry_std=bb_std)
            result = run_backtest(close, sig)
            s = sharpe(result["net_returns"])
            rows.append({"rsi_oversold": rsi_os, "bb_std": bb_std, "sharpe": round(s, 3)})

    return pd.DataFrame(rows).pivot(index="rsi_oversold", columns="bb_std", values="sharpe")
