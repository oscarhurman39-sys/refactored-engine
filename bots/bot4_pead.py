"""
Bot 4 — Post-Earnings Announcement Drift (PEAD).

Direction: long on positive earnings surprises, short on negative.
Hold for `hold_days` trading days after the announcement bar.
ATR-based stop-loss closes the position early if the price moves sharply
against the thesis before the hold period expires.

Thesis: markets systematically under-react to earnings news (Ball &
Brown 1968; Bernard & Thomas 1989). Price continues drifting in the
direction of the surprise for days to weeks. Entry is at bar t+1 (the
engine's standard 1-bar lag) — i.e., the open of the trading day after
the announcement.

Wins when: earnings catalyst drives genuine directional follow-through.
Dies when: gap-and-reverse (the reaction bar absorbs all drift), or
when macro news overwhelms the micro catalyst.

IMPORTANT — synthetic data limitation:
  _synthetic_earnings() generates quarterly events with N(0.02, 0.08)
  surprises that have NO causal relationship to the GBM price path.
  PEAD can only show a real edge with actual earnings data (Compustat,
  Bloomberg, or a free source like EODHD). The gate result (noise) on
  synthetic data is correct and expected — this bot is the template, not
  the result. Swap in a real earnings Series to make it a real backtest.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from harness.engine import Backtest
from harness.costs import CostModel, DEFAULT_COST, _compute_atr


HOLD_DAYS_RANGE = [3, 5, 10, 20]
THRESHOLD_RANGE = [0.03, 0.05, 0.07, 0.10]
EVENTS_SEED = 100


# ---------------------------------------------------------------------------
# Synthetic earnings calendar (replace with real data to get a real backtest)
# ---------------------------------------------------------------------------

def _synthetic_earnings(data: pd.DataFrame, seed: int = EVENTS_SEED) -> pd.Series:
    """
    Generate synthetic quarterly earnings surprise events.

    Approximately 4 events per year, placed every ~63 bars with ±5-bar
    jitter to avoid perfect regularity. Surprise magnitudes are drawn from
    N(μ=0.02, σ=0.08) — the slight positive bias mirrors the long-run
    analyst optimism documented in the literature.

    Returns a pd.Series aligned to data.index with non-zero entries only
    on event bars. Values represent surprise as a fraction (0.07 = +7%).
    """
    rng = np.random.default_rng(seed)
    n_quarters = max(1, int(len(data) / 63))
    indices, surprises = [], []
    for q in range(n_quarters):
        base = q * 63 + 31
        jitter = int(rng.integers(-5, 6))
        idx = base + jitter
        if 0 < idx < len(data) - 30:      # leave room for max hold period
            indices.append(idx)
            surprises.append(float(rng.normal(0.02, 0.08)))

    earnings = pd.Series(0.0, index=data.index)
    for i, s in zip(indices, surprises):
        earnings.iloc[i] = s
    return earnings


# ---------------------------------------------------------------------------
# Signal
# ---------------------------------------------------------------------------

def signal(
    data: pd.DataFrame,
    hold_days: int = 5,
    threshold: float = 0.05,
    atr_period: int = 14,
    stop_atr_mult: float = 3.0,
    earnings_seed: int = EVENTS_SEED,
    earnings: pd.Series | None = None,
) -> pd.Series:
    """
    PEAD signal: long on beats, short on misses.

    Entry: signal=±1 on the event bar; engine shifts by 1, so the
    position opens at bar t+1 (the day after the announcement).

    Exit conditions (whichever comes first):
      a) Hold period expires (hold_days bars after entry).
      b) ATR trailing stop fires.

    Parameters
    ----------
    hold_days     : bars to hold after entry (default 5 ≈ one week)
    threshold     : minimum |surprise| to trigger a trade (default 5%)
    atr_period    : ATR smoothing window (default 14)
    stop_atr_mult : stop distance in ATR multiples (default 3.0)
    earnings_seed : RNG seed for synthetic events (ignored if earnings!=None)
    earnings      : optional real earnings series; if None uses synthetic

    Returns
    -------
    pd.Series in {-1.0, 0.0, 1.0}
    """
    if earnings is None:
        earnings = _synthetic_earnings(data, seed=earnings_seed)

    close = data["Close"].values
    atr = _compute_atr(data, atr_period).values
    earns = earnings.values

    n = len(data)
    sig = np.zeros(n)
    in_pos = False
    pos_dir = 0.0
    pos_end = 0
    entry_price = 0.0

    for i in range(n):
        # Check hold-period expiry (exit before processing new entries)
        if in_pos and i >= pos_end:
            in_pos = False
            pos_dir = 0.0

        # ATR stop: exit if price has moved stop_atr_mult * ATR against us
        if in_pos and not np.isnan(atr[i]) and atr[i] > 0:
            adverse = (close[i] - entry_price) * pos_dir
            if adverse < -stop_atr_mult * atr[i]:
                in_pos = False
                pos_dir = 0.0

        # New entry on earnings event (no pyramiding)
        if not in_pos:
            s = earns[i]
            if abs(s) > threshold:
                in_pos = True
                pos_dir = 1.0 if s > 0 else -1.0
                pos_end = i + hold_days
                entry_price = close[i]

        sig[i] = pos_dir

    return pd.Series(sig, index=data.index)


# ---------------------------------------------------------------------------
# Sensitivity sweep
# ---------------------------------------------------------------------------

def sweep(
    data: pd.DataFrame,
    cost_model: CostModel = DEFAULT_COST,
    earnings_seed: int = EVENTS_SEED,
) -> pd.DataFrame:
    """
    Sweep over (hold_days, threshold) grid with fixed synthetic earnings.

    Returns
    -------
    pd.DataFrame  columns: hold_days, threshold, Sharpe, CAGR, MaxDD, NumTrades
    """
    rows = []
    for hd in HOLD_DAYS_RANGE:
        for th in THRESHOLD_RANGE:

            def _strat(d, h=hd, t=th):
                return signal(d, hold_days=h, threshold=t, earnings_seed=earnings_seed)

            result = Backtest(data, _strat, cost_model=cost_model,
                              label=f"PEAD({hd}d,{th:.0%})").run()
            m = result.metrics
            rows.append({
                "hold_days":  hd,
                "threshold":  th,
                "Sharpe":     round(m["sharpe"], 3),
                "CAGR":       round(m["cagr"], 4),
                "MaxDD":      round(m["max_drawdown"], 4),
                "NumTrades":  int(m["num_trades"]),
            })

    return pd.DataFrame(rows)
