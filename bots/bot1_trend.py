"""
Bot 1 — Trend Following (SMA crossover).

Signal: +1 when SMA(fast) > SMA(slow), 0 (flat) otherwise.
Long-only, no leverage.

Thesis: when the short-term moving average is above the long-term one
(golden-cross regime) the underlying trend is up — hold. Exit to cash
on the death cross. Simple, transparent, widely traded.

Wins when: sustained directional moves (strong bull/bear runs).
Dies when: choppy range-bound markets — whipsawed on false crossovers.
"""

from __future__ import annotations

import pandas as pd

from harness.engine import Backtest
from harness.costs import CostModel, DEFAULT_COST


FAST_RANGE = [30, 40, 50, 60, 70]
SLOW_RANGE = [150, 175, 200, 225, 250]


def signal(data: pd.DataFrame, fast: int = 50, slow: int = 200) -> pd.Series:
    """
    SMA crossover signal.

    At bar t: long if SMA(fast)[t] > SMA(slow)[t], else flat.
    The engine shifts this by 1 bar — execution is at t+1.

    Parameters
    ----------
    fast : fast SMA lookback (bars)
    slow : slow SMA lookback (bars)

    Returns
    -------
    pd.Series in {0.0, 1.0}
    """
    close = data["Close"]
    sma_fast = close.rolling(fast).mean()
    sma_slow = close.rolling(slow).mean()
    return (sma_fast > sma_slow).astype(float)


def sweep(
    data: pd.DataFrame,
    cost_model: CostModel = DEFAULT_COST,
) -> pd.DataFrame:
    """
    Sensitivity sweep over the (fast, slow) parameter grid.

    Returns
    -------
    pd.DataFrame  columns: fast, slow, Sharpe, CAGR, MaxDD, NumTrades
    """
    rows = []
    for fast in FAST_RANGE:
        for slow in SLOW_RANGE:
            if fast >= slow:
                continue

            def _strat(d, f=fast, s=slow):
                return signal(d, fast=f, slow=s)

            result = Backtest(data, _strat, cost_model=cost_model,
                              label=f"SMA({fast},{slow})").run()
            m = result.metrics
            rows.append({
                "fast":      fast,
                "slow":      slow,
                "Sharpe":    round(m["sharpe"], 3),
                "CAGR":      round(m["cagr"], 4),
                "MaxDD":     round(m["max_drawdown"], 4),
                "NumTrades": int(m["num_trades"]),
            })

    return pd.DataFrame(rows)
