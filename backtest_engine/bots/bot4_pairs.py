"""Bot 4 — Pairs Trading (OLS hedge + ADF cointegration + Bollinger z-score)."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from backtesting import Strategy

logger = logging.getLogger(__name__)


def find_cointegrated_pair(
    prices1: pd.Series, prices2: pd.Series, window: int = 252
) -> tuple[float, float, bool]:
    """
    OLS hedge ratio + ADF stationarity test over the last *window* bars.

    Returns ``(hedge_ratio, half_life_bars, is_cointegrated)``.
    ``is_cointegrated`` is True when ADF p-value < 0.05.

    Fixed vs common implementations:
    - AR(1) series aligned with pd.concat/dropna before regression so lengths
      always match (shifted series alone may produce different lengths).
    - params indexed with ``.iloc[1]`` — avoids label-vs-position ambiguity.
    - ``np.log(ar1)`` guarded: ar1 ≤ 0 or ≥ 1 sets half_life to inf.
    """
    import statsmodels.api as sm
    from statsmodels.tsa.stattools import adfuller

    s1 = prices1.iloc[-window:].reset_index(drop=True)
    s2 = prices2.iloc[-window:].reset_index(drop=True)

    ols = sm.OLS(s2, sm.add_constant(s1)).fit()
    hedge = float(ols.params.iloc[1])

    spread = s2 - hedge * s1
    p_val = adfuller(spread.dropna(), maxlag=1)[1]

    lag = spread.shift(1)
    aligned = pd.concat([spread.rename("s"), lag.rename("lag")], axis=1).dropna()
    ar_fit = sm.OLS(aligned["s"], sm.add_constant(aligned["lag"])).fit()
    ar1 = float(ar_fit.params.iloc[1])
    half_life = -np.log(2) / np.log(ar1) if 0 < ar1 < 1 else np.inf

    return hedge, half_life, p_val < 0.05


class PairsTrading(Strategy):
    """
    SPY / IVV cointegration pairs trade.

    The backtest DataFrame must contain an ``IVV_Close`` column — build it with
    ``core.load_data_pair('SPY', 'IVV', ...)``.  Every ``recheck_freq`` bars the
    OLS hedge ratio and ADF test are recomputed; the strategy only trades when
    the pair is cointegrated (p < 0.05).  Spread entry/exit uses a Bollinger
    Band z-score.

    Why this beats a single-ticker spread: the original SPY−SPY.shift(5) spread
    is a guaranteed autocorrelation artifact — it always mean-reverts by
    construction, producing a fake edge with nothing real to discover.
    """

    window: int = 252
    band_window: int = 60
    z_entry: float = 2.0
    z_exit: float = 0.5
    recheck_freq: int = 63

    def init(self) -> None:
        self._day: int = 0
        self._hedge: float = 1.0
        self._cointegrated: bool = False
        self._last_recheck: int = -self.recheck_freq

    def next(self) -> None:
        self._day += 1
        if self._day < self.window:
            return

        if self._day - self._last_recheck >= self.recheck_freq:
            spy = pd.Series(list(self.data.Close[-self.window :]))
            ivv = pd.Series(list(self.data.IVV_Close[-self.window :]))
            try:
                self._hedge, _, self._cointegrated = find_cointegrated_pair(spy, ivv)
            except Exception as exc:
                logger.debug("Cointegration check failed: %s", exc)
                self._cointegrated = False
            self._last_recheck = self._day

        if not self._cointegrated:
            if self.position:
                self.position.close()
            return

        spy_w = np.array(self.data.Close[-self.band_window :])
        ivv_w = np.array(self.data.IVV_Close[-self.band_window :])
        spread = ivv_w - self._hedge * spy_w
        mean, std = spread.mean(), spread.std()
        if std == 0:
            return
        zscore = (spread[-1] - mean) / std

        if not self.position:
            if zscore < -self.z_entry:
                self.buy()
            elif zscore > self.z_entry:
                self.sell()
        elif abs(zscore) < self.z_exit:
            self.position.close()
