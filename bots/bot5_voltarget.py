"""
Bot 5 — Volatility Targeting.

Signal: long at a fraction = min(1.0, target_vol / realized_vol).
Never flat (always has some exposure), never leveraged (capped at 1.0).

Thesis: control risk, not direction. When volatility is low, hold a full
position. When volatility is high, reduce exposure proportionally to keep
portfolio vol near the target. No prediction of price direction is made.

Wins when: GARCH-like markets where high-vol periods persist (the
reduction in size during vol storms saves more than the missed upside).
On pure GBM (constant vol), it reduces return and vol in equal proportion
— Sharpe is identical to BAH, MaxDD is lower.

This is the 'humble' strategy from the spec — it makes fewer predictions
and is more robust by construction.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from harness.engine import Backtest
from harness.costs import CostModel, DEFAULT_COST


TARGET_VOL_RANGE = [0.05, 0.10, 0.15, 0.20]
WINDOW_RANGE = [10, 20, 30, 60]


def signal(
    data: pd.DataFrame,
    target_vol: float = 0.10,
    window: int = 20,
) -> pd.Series:
    """
    Volatility-targeting signal.

    Position = min(1.0, target_vol / realized_annual_vol).
    Where realized_vol is NaN or zero, default to full position (1.0).

    Parameters
    ----------
    target_vol : annualised target volatility (e.g. 0.10 = 10%)
    window     : lookback in bars for rolling realized vol estimate

    Returns
    -------
    pd.Series of fractional positions in (0.0, 1.0]
    """
    close = data["Close"]
    daily_returns = close.pct_change()
    realized_vol_daily = daily_returns.rolling(window).std()
    realized_vol_annual = realized_vol_daily * np.sqrt(252)
    # Position = target / realized, capped at 1.0 (no leverage)
    # Where realized_vol is NaN or zero, default to full position
    position = (target_vol / realized_vol_annual).clip(upper=1.0)
    position = position.fillna(1.0)
    return position


def sweep(
    data: pd.DataFrame,
    cost_model: CostModel = DEFAULT_COST,
) -> pd.DataFrame:
    """
    Sensitivity sweep over (target_vol, window) parameter grid.

    Returns
    -------
    pd.DataFrame  columns: target_vol, window, Sharpe, CAGR, MaxDD, NumTrades
    """
    rows = []
    for tv in TARGET_VOL_RANGE:
        for win in WINDOW_RANGE:

            def _strat(d, t=tv, w=win):
                return signal(d, target_vol=t, window=w)

            result = Backtest(data, _strat, cost_model=cost_model,
                              label=f"VT({tv},{win})").run()
            m = result.metrics
            rows.append({
                "target_vol": tv,
                "window":     win,
                "Sharpe":     round(m["sharpe"], 3),
                "CAGR":       round(m["cagr"], 4),
                "MaxDD":      round(m["max_drawdown"], 4),
                "NumTrades":  int(m["num_trades"]),
            })

    return pd.DataFrame(rows)
