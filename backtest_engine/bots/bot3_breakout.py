"""Bot 3 — Donchian Breakout with volume confirm and ATR trailing stop."""
from __future__ import annotations

import numpy as np
import pandas as pd
from backtesting import Strategy

from backtest_engine.indicators import true_atr


class Breakout(Strategy):
    """
    Enter long on a *confirmed* Donchian breakout (close > prior-period high AND
    volume > average volume).  Trail a stop at ``atr_mult * ATR`` below the
    running session high.

    The Donchian high uses ``shift(1)`` before the rolling max so today's close
    is excluded — without this the condition compares today's close to a max that
    already contains it, making new-high breakouts fire on every single up-day.
    """

    lookback: int = 20
    atr_period: int = 14
    atr_mult: float = 2.0

    def init(self) -> None:
        self.donchian_high = self.I(
            lambda x: pd.Series(x).shift(1).rolling(self.lookback).max(),
            self.data.Close,
            name="Donchian_High",
        )
        self.avg_volume = self.I(
            lambda x: pd.Series(x).rolling(self.lookback).mean(),
            self.data.Volume,
            name="Avg_Volume",
        )
        self.atr = self.I(
            lambda h, l, c: true_atr(h, l, c, self.atr_period),
            self.data.High,
            self.data.Low,
            self.data.Close,
            name="ATR",
        )
        self._trailing_stop: float | None = None

    def next(self) -> None:
        close = self.data.Close[-1]
        high = self.data.High[-1]
        low = self.data.Low[-1]
        donchian = self.donchian_high[-1]
        avg_vol = self.avg_volume[-1]
        atr = self.atr[-1]

        if np.isnan(donchian) or np.isnan(atr):
            return

        if not self.position:
            if close > donchian and self.data.Volume[-1] > avg_vol:
                self.buy()
                self._trailing_stop = close - self.atr_mult * atr
        else:
            new_stop = high - self.atr_mult * atr
            if new_stop > (self._trailing_stop or 0.0):
                self._trailing_stop = new_stop
            if low < (self._trailing_stop or 0.0):
                self.position.close()
                self._trailing_stop = None
