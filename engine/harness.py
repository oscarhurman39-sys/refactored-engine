"""
Vectorised backtest core.

Replaces the bar-by-bar loop in `backtest_harness.py`, which had three
defects this module exists to not have:

  * P&L was applied twice on any bar where the position changed (the trade
    block credited the old position's move, then the mark-to-market block
    credited the new position's move over the same bar).
  * Transaction costs were recomputed over the entire price history inside
    the loop, making it O(n^2).
  * `trades` never recorded a P&L, so `win_rate` was structurally always 0.

The contract is deliberately narrow: positions in, equity out. Anything that
needs to know about signals, indicators, or events lives upstream.

Sanity invariant (enforced in tests/test_harness.py): a constant always-long
position must reproduce buy-and-hold net of exactly one entry cost. If that
ever fails, the plumbing is wrong and no strategy result from this file means
anything.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .metrics import Metrics, compute_metrics, deflated_sharpe_ratio


@dataclass(frozen=True)
class CostModel:
    """
    Costs charged on *turnover*, not on bar count.

    commission: fraction of notional traded (0.001 == 10 bps)
    slippage_bps: additional bps of adverse fill per unit of turnover
    """

    commission: float = 0.0005
    slippage_bps: float = 5.0

    @property
    def per_unit_turnover(self) -> float:
        return self.commission + self.slippage_bps / 10_000.0

    def __post_init__(self) -> None:
        if self.commission < 0 or self.slippage_bps < 0:
            raise ValueError("costs cannot be negative")


ZERO_COST = CostModel(commission=0.0, slippage_bps=0.0)


@dataclass(frozen=True)
class BacktestResult:
    equity: pd.Series
    returns: pd.Series
    positions: pd.Series
    gross_returns: pd.Series
    costs: pd.Series
    trade_returns: tuple[float, ...]
    metrics: Metrics

    def summary(self) -> dict[str, Any]:
        out = self.metrics.to_dict()
        out["total_cost_drag"] = float(self.costs.sum())
        return out

    def deflated_sharpe(self, num_trials: int = 1) -> float:
        return deflated_sharpe_ratio(self.returns, num_trials=num_trials)


def _round_trip_returns(positions: pd.Series, gross: pd.Series) -> tuple[float, ...]:
    """
    Compound each contiguous non-flat holding period into one trade return.

    A "trade" is entry to exit, so 40 bars held long is one trade — not 40.
    That keeps `num_trades` an honest sample-size check.
    """
    trades: list[float] = []
    current: float | None = None
    prev_pos = 0.0

    for pos, ret in zip(positions.to_numpy(), gross.to_numpy(), strict=True):
        pos = 0.0 if not np.isfinite(pos) else float(pos)
        ret = 0.0 if not np.isfinite(ret) else float(ret)

        if pos != prev_pos and current is not None:
            trades.append(current)
            current = None
        if pos != 0.0:
            current = (1.0 + (current or 0.0)) * (1.0 + ret) - 1.0
        prev_pos = pos

    if current is not None:
        trades.append(current)
    return tuple(trades)


def run_backtest(
    prices: pd.Series,
    positions: pd.Series,
    costs: CostModel = CostModel(),
    initial_capital: float = 100_000.0,
    lag: int = 1,
) -> BacktestResult:
    """
    Args:
        prices:    close prices, datetime-indexed, ascending
        positions: target exposure per bar, typically in [-1, 1]. Fractional
                   weights are supported (vol targeting relies on this).
        lag:       bars to delay positions by. **1 is the anti-look-ahead
                   default** — a signal computed from bar t's close can only
                   be traded from bar t+1. Pass 0 only if the position series
                   is already lagged, and be sure that it is.

    Returns a BacktestResult whose `equity` starts at `initial_capital`, so
    total_return counts every bar including the first.
    """
    if lag < 0:
        raise ValueError("lag must be >= 0")

    prices = pd.Series(prices).astype(float)
    if prices.isna().any():
        prices = prices.ffill()
    if len(prices) < 2:
        raise ValueError("need at least 2 price bars to backtest")
    if not prices.index.is_monotonic_increasing:
        raise ValueError("price index must be sorted ascending")
    if (prices <= 0).any():
        raise ValueError("prices must be strictly positive")

    positions = pd.Series(positions).reindex(prices.index).astype(float)
    if lag:
        positions = positions.shift(lag)
    positions = positions.fillna(0.0)

    # Bar return of the underlying. First bar has no prior close, so 0.
    bar_returns = prices.pct_change().fillna(0.0)

    # Exposure held *through* bar t is the position decided at t.
    gross_returns = positions * bar_returns

    # Turnover: change in exposure. Bar 0 compares against flat, so opening a
    # position on bar 0 correctly charges one entry.
    turnover = positions.diff()
    turnover.iloc[0] = positions.iloc[0]
    turnover = turnover.abs().fillna(0.0)

    cost_series = turnover * costs.per_unit_turnover
    net_returns = gross_returns - cost_series

    # equity[t] is portfolio value at the close of bar t, so the bar-0 entry
    # cost is already deducted from equity[0]. `start_value` is passed
    # separately so total return is measured against money in, not against
    # money in minus the first commission.
    equity = initial_capital * (1.0 + net_returns).cumprod()

    trade_returns = _round_trip_returns(positions, gross_returns)

    metrics = compute_metrics(
        equity=equity,
        returns=net_returns,
        trade_returns=trade_returns,
        positions=positions,
        start_value=initial_capital,
    )

    return BacktestResult(
        equity=equity,
        returns=net_returns,
        positions=positions,
        gross_returns=gross_returns,
        costs=cost_series,
        trade_returns=trade_returns,
        metrics=metrics,
    )


def buy_and_hold(
    prices: pd.Series,
    costs: CostModel = CostModel(),
    initial_capital: float = 100_000.0,
) -> BacktestResult:
    """
    The honest benchmark: fully invested from bar 0, never trades again.

    Uses lag=0 because there is no signal to lag — the decision is made before
    the first bar, not derived from it.
    """
    positions = pd.Series(1.0, index=pd.Series(prices).index)
    return run_backtest(prices, positions, costs=costs, initial_capital=initial_capital, lag=0)


def walk_forward_splits(
    index: pd.Index, n_splits: int = 4, train_frac: float = 0.6, min_train: int = 100
) -> list[tuple[slice, slice]]:
    """
    Anchored walk-forward splits over positional slices.

    Train windows always start at 0 and grow; test windows are contiguous,
    non-overlapping, and strictly after their train window. Tune on train,
    evaluate ONCE on test.
    """
    n = len(index)
    if n_splits < 1:
        raise ValueError("n_splits must be >= 1")
    if not 0 < train_frac < 1:
        raise ValueError("train_frac must be in (0, 1)")

    first_train = max(int(n * train_frac), min_train)
    if first_train >= n:
        raise ValueError(
            f"not enough bars ({n}) for a {train_frac:.0%} train window with "
            f"min_train={min_train}"
        )

    remaining = n - first_train
    test_len = remaining // n_splits
    if test_len < 1:
        raise ValueError(f"not enough bars ({n}) for {n_splits} splits")

    splits: list[tuple[slice, slice]] = []
    for i in range(n_splits):
        train_end = first_train + i * test_len
        test_end = train_end + test_len if i < n_splits - 1 else n
        splits.append((slice(0, train_end), slice(train_end, test_end)))
    return splits


def average_true_range(
    high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14
) -> pd.Series:
    """
    Wilder's ATR, used to size the OSINT stop-loss.

    Uses only data at or before each bar, so the value at bar t is safe to use
    for a decision made at t's close.
    """
    prev_close = close.shift(1)
    true_range = pd.concat(
        [(high - low).abs(), (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return true_range.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
