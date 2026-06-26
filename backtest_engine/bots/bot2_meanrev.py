"""Bot 2 — Mean Reversion (Wilder RSI oversold entry)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from backtesting import Strategy

from backtest_engine.indicators import rsi_series


class MeanReversion(Strategy):
    """
    Enter long when RSI drops below *oversold*; exit when RSI recovers to *exit_level*.
    Wilder's EWM smoothing (alpha = 1/period) matches TradingView / Bloomberg.
    """

    rsi_period: int = 14
    oversold: float = 30.0
    exit_level: float = 50.0

    def init(self) -> None:
        self.rsi = self.I(
            lambda x: rsi_series(pd.Series(x), self.rsi_period),
            self.data.Close,
            name="RSI",
        )

    def next(self) -> None:
        rsi_val = self.rsi[-1]
        if np.isnan(rsi_val):
            return
        if not self.position and rsi_val < self.oversold:
            self.buy()
        elif self.position and rsi_val > self.exit_level:
            self.position.close()
