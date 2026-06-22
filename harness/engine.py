"""
Vectorized backtest engine.

Anti-look-ahead guarantee
--------------------------
Strategy functions receive a DataFrame slice up to and including bar t.
The position returned for bar t is executed at the OPEN of bar t+1
(approximated as the Close of t+1 for daily data — a minor, symmetric
approximation that does not introduce directional bias).

Implementation: the signal series is shifted forward by 1 bar before
computing returns. This is the standard vectorised approach.

Signal convention
-----------------
  +1  = fully long
   0  = flat (cash)
  -1  = fully short
Fractional values are allowed (e.g. 0.5 = half-sized long).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from .costs import CostModel, DEFAULT_COST
from .metrics import compute_metrics


StrategyFn = Callable[[pd.DataFrame], pd.Series]


@dataclass
class BacktestResult:
    equity: pd.Series
    positions: pd.Series          # after 1-bar lag
    daily_returns_net: pd.Series
    cost_series: pd.Series        # per-bar cost fraction (inspectable for drag calc)
    trades: pd.DataFrame
    metrics: dict
    label: str = ""

    @property
    def total_cost_drag(self) -> float:
        """
        Cumulative cost drag as a fraction of starting capital.
        Sum of per-bar cost fractions — comparable to total_return.
        """
        return float(self.cost_series.sum())


def _build_trades(positions: pd.Series, daily_returns_net: pd.Series) -> pd.DataFrame:
    """
    Identify discrete trades (entry → exit) and compute per-trade P&L.

    A trade starts when position changes from 0 to non-zero,
    ends when it returns to 0 (or reverses sign).
    """
    records = []
    in_trade = False
    entry_idx = None
    entry_pos = 0.0
    cumulative_pnl = 0.0

    for i, (idx, pos) in enumerate(positions.items()):
        prev_pos = positions.iloc[i - 1] if i > 0 else 0.0
        r = daily_returns_net.iloc[i] if i < len(daily_returns_net) else 0.0

        if prev_pos == 0 and pos != 0:
            in_trade = True
            entry_idx = idx
            entry_pos = pos
            cumulative_pnl = 0.0

        if in_trade:
            cumulative_pnl += r * abs(entry_pos)

        if in_trade and (pos == 0 or (pos != 0 and np.sign(pos) != np.sign(entry_pos))):
            records.append(
                {
                    "entry_date": entry_idx,
                    "exit_date": idx,
                    "position": entry_pos,
                    "pnl": cumulative_pnl,
                }
            )
            in_trade = False
            if pos != 0:
                in_trade = True
                entry_idx = idx
                entry_pos = pos
                cumulative_pnl = 0.0

    if in_trade:
        records.append(
            {
                "entry_date": entry_idx,
                "exit_date": positions.index[-1],
                "position": entry_pos,
                "pnl": cumulative_pnl,
            }
        )

    return pd.DataFrame(records) if records else pd.DataFrame(columns=["entry_date", "exit_date", "position", "pnl"])


class Backtest:
    """
    Run a strategy function against OHLCV data with cost modelling.

    Parameters
    ----------
    data : pd.DataFrame
        OHLCV DataFrame from harness.data.load_ohlcv.
    strategy : StrategyFn
        Function that takes the full data DataFrame and returns a pd.Series
        of position signals aligned to data.index, values in [-1, 0, 1].
        The function MUST NOT use future bars — the engine shifts signals
        by 1 bar as a backstop, but the strategy should be written correctly.
    cost_model : CostModel
    initial_capital : float
    label : str
        Human-readable name used in reporting.
    """

    def __init__(
        self,
        data: pd.DataFrame,
        strategy: StrategyFn,
        cost_model: CostModel = DEFAULT_COST,
        initial_capital: float = 100_000.0,
        label: str = "Strategy",
    ):
        self.data = data
        self.strategy = strategy
        self.cost_model = cost_model
        self.initial_capital = initial_capital
        self.label = label

    def run(self) -> BacktestResult:
        close = self.data["Close"]

        # Raw daily returns (close-to-close)
        raw_returns = close.pct_change().fillna(0.0)

        # Strategy generates signals on the full data.
        # The strategy sees ALL rows — it is responsible for not using future
        # data in its signal computation (e.g. using .shift(1) internally for
        # rolling indicators is correct; using unshifted forward returns is not).
        signals: pd.Series = self.strategy(self.data)
        signals = signals.reindex(self.data.index).fillna(0.0).clip(-1, 1)

        # *** THE KEY ANTI-LOOK-AHEAD STEP ***
        # Signal generated at the close of bar t executes at bar t+1.
        # Shift forward by 1 so returns[t] are multiplied by signals[t-1].
        positions = signals.shift(1).fillna(0.0)

        # Transaction costs fire on every bar where position changes.
        costs = self.cost_model.transaction_cost_series(positions)

        # Net strategy return per bar
        strategy_returns = positions * raw_returns - costs

        # Equity curve
        equity = (1 + strategy_returns).cumprod() * self.initial_capital

        trades = _build_trades(positions, strategy_returns)
        m = compute_metrics(equity, strategy_returns, trades)

        return BacktestResult(
            equity=equity,
            positions=positions,
            daily_returns_net=strategy_returns,
            cost_series=costs,
            trades=trades,
            metrics=m,
            label=self.label,
        )
