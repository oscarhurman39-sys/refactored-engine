"""Bot 5 — Volatility-Targeted Allocation (risk-parity sizing)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from backtesting import Strategy


class VolTarget(Strategy):
    """
    Rebalance monthly to hold a position sized so that annualised realised
    volatility equals *target_vol*.  Exposure is capped at 1.5× equity.

    Uses a close-and-reopen pattern rather than delta buy/sell — fractional
    share deltas round unpredictably when backtesting.py converts float sizes
    to integers, causing the position.size reference to go stale.
    """

    target_vol: float = 0.15
    vol_window: int = 20
    rebalance_freq: int = 21

    def init(self) -> None:
        rets = self.I(
            lambda x: pd.Series(x).pct_change(), self.data.Close, name="Returns"
        )
        self.realized_vol = self.I(
            lambda x: pd.Series(x).rolling(self.vol_window).std() * np.sqrt(252),
            rets,
            name="Realized_Vol",
        )
        self._day: int = 0

    def next(self) -> None:
        self._day += 1
        vol = self.realized_vol[-1]
        if np.isnan(vol) or vol == 0 or self._day % self.rebalance_freq != 0:
            return

        target_exposure = min(self.target_vol / vol, 1.5)
        target_shares = int(target_exposure * self.equity / self.data.Close[-1])

        if target_shares <= 0:
            if self.position:
                self.position.close()
            return

        if self.position.size != target_shares:
            if self.position:
                self.position.close()
            self.buy(size=target_shares)
