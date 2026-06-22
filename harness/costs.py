"""
Cost model: commission + slippage applied whenever a position changes.

Slippage is symmetric (applies on entry and exit). A round-trip therefore
costs 2 * slippage_bps. Commission is per-trade flat; for modern retail
brokers this is effectively $0, so the default is 0.
"""

from dataclasses import dataclass

import pandas as pd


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

        A cost fires on every bar where the position *changes* (entry or exit
        or reversal). Each such bar pays one-way slippage on both legs of the
        transition (i.e. 2 * one_way for a full reversal; the same 2 * one_way
        for a flat→long entry then long→flat exit counted across two separate
        events, each at one_way).

        Formally: cost_t = |Δposition_t| * one_way_cost
        where |Δposition_t| ∈ {0, 1, 2} for {-1,0,1} position values.
        This means a flat→long pays one_way; a long→short pays 2*one_way.
        """
        delta = positions.diff().abs().fillna(0)
        return delta * self.one_way_cost


ZERO_COST = CostModel(commission_per_trade=0.0, slippage_bps=0.0)
DEFAULT_COST = CostModel(commission_per_trade=0.0, slippage_bps=5.0)
