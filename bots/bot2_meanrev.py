"""
Bot 2 — Mean Reversion (RSI).

Signal: go long when RSI(14) < entry_thresh (30), go flat when > exit_thresh (50).
Long-only, no leverage, no shorting.

Thesis: when price overshoots to the downside, it snaps back. RSI below 30
signals statistical exhaustion in selling pressure — buy the dip, hold until
momentum recovers above 50.

Wins when: stable range-bound markets where extremes revert.
Dies when: strong trends — "oversold" becomes more oversold and you catch a
falling knife. Exact opposite regime of Bot 1.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from harness.engine import Backtest
from harness.costs import CostModel, DEFAULT_COST


PERIOD_RANGE   = [7, 10, 14, 21]
ENTRY_RANGE    = [20, 25, 30, 35]
EXIT_RANGE     = [45, 50, 55, 60]


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """
    RSI via Wilder's exponential smoothing (same method as ATR).
    Values in [0, 100].
    """
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50.0)


def signal(
    data: pd.DataFrame,
    period: int = 14,
    entry_thresh: float = 30.0,
    exit_thresh: float = 50.0,
) -> pd.Series:
    """
    RSI-based mean-reversion signal.

    State machine (long-only):
      flat → long  when RSI < entry_thresh
      long → flat  when RSI > exit_thresh

    Parameters
    ----------
    period       : RSI lookback (bars)
    entry_thresh : RSI level that triggers a long entry (default 30)
    exit_thresh  : RSI level that triggers an exit (default 50)

    Returns
    -------
    pd.Series in {0.0, 1.0}
    """
    rsi_vals = _rsi(data["Close"], period).values
    n = len(rsi_vals)
    sig = np.zeros(n)
    in_pos = False

    for i in range(n):
        if not in_pos and rsi_vals[i] < entry_thresh:
            in_pos = True
        elif in_pos and rsi_vals[i] > exit_thresh:
            in_pos = False
        sig[i] = 1.0 if in_pos else 0.0

    return pd.Series(sig, index=data.index)


def sweep(
    data: pd.DataFrame,
    cost_model: CostModel = DEFAULT_COST,
    period: int = 14,
) -> pd.DataFrame:
    """
    Sensitivity sweep over (entry_thresh, exit_thresh) with a fixed RSI period.

    Returns
    -------
    pd.DataFrame  columns: entry_thresh, exit_thresh, Sharpe, CAGR, MaxDD, NumTrades
    """
    rows = []
    for entry in ENTRY_RANGE:
        for exit_ in EXIT_RANGE:
            if entry >= exit_:
                continue

            def _strat(d, e=entry, x=exit_):
                return signal(d, period=period, entry_thresh=e, exit_thresh=x)

            result = Backtest(data, _strat, cost_model=cost_model,
                              label=f"RSI({period},{entry},{exit_})").run()
            m = result.metrics
            rows.append({
                "entry_thresh": entry,
                "exit_thresh":  exit_,
                "Sharpe":       round(m["sharpe"], 3),
                "CAGR":         round(m["cagr"], 4),
                "MaxDD":        round(m["max_drawdown"], 4),
                "NumTrades":    int(m["num_trades"]),
            })

    return pd.DataFrame(rows)
