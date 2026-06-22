"""
Bot 3 — Breakout / Momentum (Donchian channel + ATR trailing stop).

Signal: go long when today's close exceeds the 20-day Donchian high (the
highest close over the prior `lookback` bars). Exit via an ATR trailing stop:
if close falls more than `stop_atr_mult` × ATR below the highest close since
entry, exit to flat.

Long-only, no leverage.

Thesis: when price breaks a key resistance level it often continues in the
direction of the breakout — new information or momentum is carrying it higher.

Wins when: volatility expansion, trend continuation after breakout.
Dies when: false breakouts in quiet markets — buy the new high, it immediately
reverses, repeat for many small losses ("death by a thousand cuts").
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from harness.engine import Backtest
from harness.costs import CostModel, DEFAULT_COST, _compute_atr


LOOKBACK_RANGE   = [10, 15, 20, 25, 30]
STOP_MULT_RANGE  = [1.0, 1.5, 2.0, 2.5, 3.0]


def signal(
    data: pd.DataFrame,
    lookback: int = 20,
    stop_atr_mult: float = 2.0,
    atr_period: int = 14,
) -> pd.Series:
    """
    Donchian breakout signal with ATR trailing stop.

    Entry: close[t] > max(close[t-lookback : t])  (Donchian high of prior bars)
    Exit : close[t] <= highest_close_since_entry - stop_atr_mult * ATR[t]

    Parameters
    ----------
    lookback      : Donchian channel lookback in bars (default 20)
    stop_atr_mult : ATR multiples below peak before stop fires (default 2.0)
    atr_period    : ATR smoothing period (default 14)

    Returns
    -------
    pd.Series in {0.0, 1.0}
    """
    close = data["Close"].values
    # Donchian high: max of the prior `lookback` bars (shift by 1 to exclude today)
    donchian_high = (
        pd.Series(close, index=data.index)
        .shift(1)
        .rolling(lookback)
        .max()
        .values
    )
    atr = _compute_atr(data, atr_period).values

    n = len(close)
    sig = np.zeros(n)
    in_pos = False
    highest = -np.inf

    for i in range(n):
        if np.isnan(donchian_high[i]) or np.isnan(atr[i]):
            sig[i] = 0.0
            continue

        if not in_pos:
            if close[i] > donchian_high[i]:
                in_pos = True
                highest = close[i]
        else:
            if close[i] > highest:
                highest = close[i]
            stop_price = highest - stop_atr_mult * atr[i]
            if close[i] <= stop_price:
                in_pos = False
                highest = -np.inf

        sig[i] = 1.0 if in_pos else 0.0

    return pd.Series(sig, index=data.index)


def sweep(
    data: pd.DataFrame,
    cost_model: CostModel = DEFAULT_COST,
    atr_period: int = 14,
) -> pd.DataFrame:
    """
    Sensitivity sweep over (lookback, stop_atr_mult) parameter grid.

    Returns
    -------
    pd.DataFrame  columns: lookback, stop_atr_mult, Sharpe, CAGR, MaxDD, NumTrades
    """
    rows = []
    for lb in LOOKBACK_RANGE:
        for mult in STOP_MULT_RANGE:

            def _strat(d, l=lb, m=mult):
                return signal(d, lookback=l, stop_atr_mult=m, atr_period=atr_period)

            result = Backtest(data, _strat, cost_model=cost_model,
                              label=f"Breakout({lb},{mult})").run()
            m = result.metrics
            rows.append({
                "lookback":      lb,
                "stop_atr_mult": mult,
                "Sharpe":        round(m["sharpe"], 3),
                "CAGR":          round(m["cagr"], 4),
                "MaxDD":         round(m["max_drawdown"], 4),
                "NumTrades":     int(m["num_trades"]),
            })

    return pd.DataFrame(rows)
