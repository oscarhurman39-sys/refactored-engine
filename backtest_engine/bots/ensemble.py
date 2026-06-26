"""
Ensemble and risk-managed strategy wrappers.

RiskManagedStrategy  — base class: ATR-sized entries, max-exposure cap
RiskManagedTrend     — Bot 1 logic with ATR sizing + ADX regime filter
Ensemble             — majority-vote over Trend + MeanRev + ADX signals
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from backtesting import Strategy

from backtest_engine.indicators import adx_series, true_atr, trend_signal_series, meanrev_signal_series


class RiskManagedStrategy(Strategy):
    """
    Base class: size every entry so a 1×ATR adverse move = ``risk_per_trade``
    fraction of equity, capped at ``max_exposure``.

    Subclasses must call ``super().init()`` so the ATR indicator is registered
    before any ``risk_buy()`` call — forgetting this gives AttributeError at
    runtime with no obvious context.
    """

    risk_per_trade: float = 0.02
    atr_stop_mult: float = 2.0
    atr_period: int = 14
    max_exposure: float = 1.0

    def init(self) -> None:
        self.atr = self.I(
            lambda h, l, c: true_atr(h, l, c, self.atr_period),
            self.data.High,
            self.data.Low,
            self.data.Close,
            name="ATR",
        )

    def risk_buy(self) -> None:
        """
        Enter long with position size derived from:
            size = min(equity × risk_per_trade / (ATR × atr_stop_mult),
                       equity × max_exposure / price)
        Guards against sub-1-share orders and near-zero ATR on thin-trading days.
        """
        atr = self.atr[-1]
        if np.isnan(atr) or atr <= 0:
            return
        price = self.data.Close[-1]
        raw_shares = (self.equity * self.risk_per_trade) / (atr * self.atr_stop_mult)
        max_shares = (self.equity * self.max_exposure) / price
        size = int(min(raw_shares, max_shares))
        if size < 1:
            return
        self.buy(size=size)

    def next(self) -> None:
        raise NotImplementedError("Override next() in your subclass.")


class RiskManagedTrend(RiskManagedStrategy):
    """
    Bot 1 (Trend Following) wrapped in ATR risk-sizing and ADX regime gate.

    Entry is skipped unless ADX > adx_thresh (Wilder's 'strong trend').
    ADX pre-computed via self.I() — O(n) total; calling detect_regime() in
    next() would be O(n²) and returns strings incompatible with self.I().
    """

    n_fast: int = 50
    n_slow: int = 200
    adx_period: int = 14
    adx_thresh: float = 25.0

    def init(self) -> None:
        super().init()
        self.sma_fast = self.I(
            lambda x: pd.Series(x).rolling(self.n_fast).mean(),
            self.data.Close,
        )
        self.sma_slow = self.I(
            lambda x: pd.Series(x).rolling(self.n_slow).mean(),
            self.data.Close,
        )
        self.adx_ind = self.I(
            adx_series,
            self.data.High,
            self.data.Low,
            self.data.Close,
            name="ADX",
        )

    def next(self) -> None:
        close = self.data.Close[-1]
        fast, slow = self.sma_fast[-1], self.sma_slow[-1]
        if np.isnan(fast) or np.isnan(slow) or np.isnan(self.adx_ind[-1]):
            return
        if self.position:
            if fast < slow or close < slow:
                self.position.close()
        elif close > slow and fast > slow:
            if self.adx_ind[-1] > self.adx_thresh:
                self.risk_buy()


class Ensemble(Strategy):
    """
    Majority-vote over three constituent signals (Trend, MeanRev, ADX regime).
    Enters long when ``threshold`` or more signals are bullish.

    All signals are pre-computed via ``self.I()`` — O(n) total, no nested
    Strategy objects.  (Nested Strategy objects fail because backtesting.py's
    Backtest._run() sets up _data / _broker / _indicators before calling init();
    Strategy.__new__() + manual init() bypasses that, causing AttributeError on
    the first self.I() call inside any sub-bot's init().)
    """

    threshold: int = 2
    n_fast: int = 50
    n_slow: int = 200
    rsi_period: int = 14
    rsi_entry: float = 30.0
    rsi_exit: float = 50.0
    adx_period: int = 14
    adx_thresh: float = 25.0

    def init(self) -> None:
        self.sig_trend = self.I(
            trend_signal_series,
            self.data.Close,
            self.n_fast,
            self.n_slow,
            name="Sig_Trend",
        )
        self.sig_meanrev = self.I(
            meanrev_signal_series,
            self.data.Close,
            self.rsi_period,
            self.rsi_entry,
            self.rsi_exit,
            name="Sig_MeanRev",
        )
        self.adx_ind = self.I(
            adx_series,
            self.data.High,
            self.data.Low,
            self.data.Close,
            name="ADX",
        )

    def next(self) -> None:
        if np.isnan(self.sig_trend[-1]) or np.isnan(self.adx_ind[-1]):
            return
        bullish = (
            int(self.sig_trend[-1] > 0)
            + int(self.sig_meanrev[-1] > 0)
            + int(self.adx_ind[-1] > self.adx_thresh)
        )
        if not self.position and bullish >= self.threshold:
            self.buy()
        elif self.position and bullish < self.threshold:
            self.position.close()
