"""
Cost models: flat-slippage and ATR-proportional slippage.

CostModel   — flat basis-point slippage (original)
ATRCostModel — slippage proportional to ATR(14) / Close (volatility-scaled)

Both expose the same interface:
    .transaction_cost_series(positions) -> pd.Series of per-bar cost fractions

ATR rationale: on a volatile day the bid-ask spread is wider and market
impact is larger. Scaling by ATR/Close makes costs higher when the market
is moving fast — a more honest model than a fixed bps assumption.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Flat-slippage cost model (original)
# ---------------------------------------------------------------------------

@dataclass
class CostModel:
    commission_per_trade: float = 0.0   # dollars, irrelevant for pct-return math
    slippage_bps: float = 5.0           # one-way basis points (5bps ≈ typical retail)

    @property
    def one_way_cost(self) -> float:
        return self.slippage_bps / 10_000

    def transaction_cost_series(self, positions: pd.Series) -> pd.Series:
        """
        Return a series of per-bar cost fractions.

        cost_t = |Δposition_t| * one_way_cost
        |Δposition_t| ∈ {0, 1, 2} for {-1,0,1} position values.
        flat→long pays one_way; long→short pays 2*one_way.
        """
        delta = positions.diff().abs().fillna(0)
        return delta * self.one_way_cost


# ---------------------------------------------------------------------------
# ATR-proportional cost model
# ---------------------------------------------------------------------------

def _compute_atr(data: pd.DataFrame, period: int = 14) -> pd.Series:
    """
    ATR(period) using Wilder's exponential smoothing (alpha = 1/period).

    True range at bar t:
        TR_t = max(High_t - Low_t,
                   |High_t - Close_{t-1}|,
                   |Low_t  - Close_{t-1}|)

    ATR_t = EWM(TR, alpha=1/period, adjust=False)
    """
    high = data["High"]
    low = data["Low"]
    prev_close = data["Close"].shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # Wilder's smoothing = EWM with alpha = 1/period, no adjustment
    atr = tr.ewm(alpha=1.0 / period, adjust=False).mean()
    return atr


def compute_atr_frac(data: pd.DataFrame, period: int = 14) -> pd.Series:
    """ATR normalised by Close — a dimensionless fraction of price."""
    atr = _compute_atr(data, period)
    return atr / data["Close"]


class ATRCostModel:
    """
    Slippage = k * ATR(14) / Close, applied on every position change.

    k is a calibration constant. Default k=0.002 gives costs roughly
    comparable to 5bps flat in normal-vol regimes (ATR/Close ≈ 0.01 for
    a 1% daily move → cost = 0.002 * 0.01 = 0.00002 = 0.2bps per 1%
    vol, scaling up proportionally).

    Calibration: for SPY-like data (σ≈16%/yr) ATR/Close ≈ 0.026 on average.
    With k=0.02: cost per trade ≈ 0.02 * 0.026 ≈ 5bps — matching the flat
    DEFAULT_COST in normal-vol regimes. On high-vol days (σ≈50%/yr,
    ATR/Close ≈ 0.08) cost rises to ~16bps. The flat model ignores this.

    Parameters
    ----------
    data : pd.DataFrame
        Full OHLCV data (needed to pre-compute ATR).
    k : float
        Cost multiplier. Calibrated so k=0.02 ≈ 5bps on SPY-like vol.
    period : int
        ATR period (Wilder's, default 14).
    """

    def __init__(
        self,
        data: pd.DataFrame,
        k: float = 0.02,
        period: int = 14,
    ) -> None:
        self.k = k
        self.period = period
        self._atr_frac: pd.Series = compute_atr_frac(data, period)

    def transaction_cost_series(self, positions: pd.Series) -> pd.Series:
        """
        cost_t = |Δposition_t| * k * ATR_frac_t

        Re-indexes ATR to the positions index (handles slices).
        """
        delta = positions.diff().abs().fillna(0)
        atr_frac = self._atr_frac.reindex(positions.index).fillna(0.0)
        return delta * atr_frac * self.k


def make_atr_cost_model(data: pd.DataFrame, k: float = 0.002) -> ATRCostModel:
    """Convenience factory — same as ATRCostModel(data, k)."""
    return ATRCostModel(data, k=k)


# ---------------------------------------------------------------------------
# Pre-built instances (flat model only; ATR requires data)
# ---------------------------------------------------------------------------

ZERO_COST = CostModel(commission_per_trade=0.0, slippage_bps=0.0)
DEFAULT_COST = CostModel(commission_per_trade=0.0, slippage_bps=5.0)
