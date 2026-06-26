"""Bot 1 — Trend Following (Golden Cross + price-above-MA exit)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from backtesting import Strategy


class BuyAndHold(Strategy):
    """Benchmark: buy once and hold forever."""

    def init(self) -> None:
        pass

    def next(self) -> None:
        if not self.position:
            self.buy()


class TrendFollowing(Strategy):
    """
    Enter long when price > slow MA and fast MA > slow MA (golden cross).
    Exit when fast MA crosses below slow MA or price drops under slow MA.
    """

    n_fast: int = 50
    n_slow: int = 200

    def init(self) -> None:
        self.sma_fast = self.I(
            lambda x: pd.Series(x).rolling(self.n_fast).mean(),
            self.data.Close,
            name="SMA_fast",
        )
        self.sma_slow = self.I(
            lambda x: pd.Series(x).rolling(self.n_slow).mean(),
            self.data.Close,
            name="SMA_slow",
        )

    def next(self) -> None:
        close = self.data.Close[-1]
        fast, slow = self.sma_fast[-1], self.sma_slow[-1]
        if np.isnan(fast) or np.isnan(slow):
            return
        if self.position:
            if fast < slow or close < slow:
                self.position.close()
        elif close > slow and fast > slow:
            self.buy()
