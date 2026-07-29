"""
Harness plumbing tests.

The first test in this file is the one that matters most. If an always-long
position does not reproduce buy-and-hold net of exactly one entry cost, the
engine is miscounting P&L and every strategy result it produces is fiction.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from engine.data import synthetic_ohlcv
from engine.harness import (
    ZERO_COST,
    CostModel,
    average_true_range,
    buy_and_hold,
    run_backtest,
    walk_forward_splits,
)


@pytest.fixture
def bars() -> pd.DataFrame:
    return synthetic_ohlcv(bars=750, seed=11)


# --------------------------------------------------------------------------
# The sanity invariant
# --------------------------------------------------------------------------


def test_always_long_reproduces_buy_and_hold_with_zero_costs(bars):
    prices = bars["Close"]
    always_long = pd.Series(1.0, index=prices.index)

    strategy = run_backtest(prices, always_long, costs=ZERO_COST, lag=0)
    benchmark = buy_and_hold(prices, costs=ZERO_COST)

    pd.testing.assert_series_equal(strategy.equity, benchmark.equity)
    assert strategy.metrics.total_return == pytest.approx(
        prices.iloc[-1] / prices.iloc[0] - 1, rel=1e-12
    )


def test_always_long_costs_exactly_one_entry(bars):
    prices = bars["Close"]
    costs = CostModel(commission=0.001, slippage_bps=5.0)
    always_long = pd.Series(1.0, index=prices.index)

    net = run_backtest(prices, always_long, costs=costs, lag=0)
    gross = run_backtest(prices, always_long, costs=ZERO_COST, lag=0)

    # One entry, never rebalanced -> total turnover is exactly 1.0
    assert net.costs.sum() == pytest.approx(costs.per_unit_turnover, rel=1e-12)
    # ...and that is the only difference in terminal wealth.
    ratio = net.equity.iloc[-1] / gross.equity.iloc[-1]
    assert ratio == pytest.approx(1 - costs.per_unit_turnover, rel=1e-12)


def test_flat_strategy_never_moves_and_never_pays(bars):
    prices = bars["Close"]
    flat = pd.Series(0.0, index=prices.index)

    result = run_backtest(prices, flat, costs=CostModel(), lag=0)

    assert result.costs.sum() == 0.0
    assert result.metrics.total_return == pytest.approx(0.0, abs=1e-12)
    assert result.metrics.num_trades == 0
    assert result.metrics.exposure == 0.0


# --------------------------------------------------------------------------
# Look-ahead
# --------------------------------------------------------------------------


def test_lag_prevents_trading_on_the_signal_bar(bars):
    """
    A signal that is only ever true on the single best bar must NOT capture
    that bar's return once lagged. This is the look-ahead canary.
    """
    prices = bars["Close"]
    returns = prices.pct_change()
    best_bar = returns.idxmax()

    perfect = pd.Series(0.0, index=prices.index)
    perfect.loc[best_bar] = 1.0

    cheating = run_backtest(prices, perfect, costs=ZERO_COST, lag=0)
    honest = run_backtest(prices, perfect, costs=ZERO_COST, lag=1)

    assert cheating.metrics.total_return == pytest.approx(returns.max(), rel=1e-9)
    assert honest.metrics.total_return != pytest.approx(returns.max(), rel=1e-6)
    assert honest.metrics.total_return < cheating.metrics.total_return


def test_lag_is_one_by_default(bars):
    prices = bars["Close"]
    signal = pd.Series(1.0, index=prices.index)
    result = run_backtest(prices, signal)
    assert result.positions.iloc[0] == 0.0
    assert result.positions.iloc[1] == 1.0


# --------------------------------------------------------------------------
# Trade accounting (the old engine could never report a non-zero win rate)
# --------------------------------------------------------------------------


def test_round_trips_are_counted_as_trades_not_bars():
    index = pd.bdate_range("2022-01-03", periods=10)
    prices = pd.Series(
        [100, 101, 102, 103, 104, 103, 102, 101, 100, 99], index=index, dtype=float
    )
    # One contiguous 4-bar holding period == ONE trade.
    positions = pd.Series([0, 1, 1, 1, 1, 0, 0, 0, 0, 0], index=index, dtype=float)

    result = run_backtest(prices, positions, costs=ZERO_COST, lag=0)
    assert result.metrics.num_trades == 1


def test_win_rate_is_computable(bars):
    """The legacy engine hardcoded win_rate to 0 by never storing trade P&L."""
    prices = bars["Close"]
    positions = pd.Series(
        np.where(prices > prices.rolling(50).mean(), 1.0, 0.0), index=prices.index
    )
    result = run_backtest(prices, positions, costs=ZERO_COST)

    assert result.metrics.num_trades > 1
    assert 0.0 < result.metrics.win_rate < 1.0


def test_position_flip_does_not_double_count_pnl():
    """
    Regression guard for the legacy bug: on a bar where the position changed,
    the old loop credited the closing position's move AND the opening
    position's move over the same bar.
    """
    index = pd.bdate_range("2022-01-03", periods=4)
    prices = pd.Series([100.0, 110.0, 121.0, 133.1], index=index)
    positions = pd.Series([1.0, 1.0, -1.0, -1.0], index=index)

    result = run_backtest(prices, positions, costs=ZERO_COST, lag=0)

    # bar0: 0%, bar1: +10%, bar2: -10% (short into a rise), bar3: -10%
    expected = (1 + 0.0) * (1 + 0.10) * (1 - 0.10) * (1 - 0.10)
    assert result.equity.iloc[-1] / 100_000 == pytest.approx(expected, rel=1e-9)


# --------------------------------------------------------------------------
# Guards
# --------------------------------------------------------------------------


def test_rejects_unsorted_index():
    index = pd.to_datetime(["2022-01-05", "2022-01-03", "2022-01-04"])
    prices = pd.Series([100.0, 101.0, 102.0], index=index)
    with pytest.raises(ValueError, match="sorted ascending"):
        run_backtest(prices, pd.Series(1.0, index=index))


def test_rejects_non_positive_prices():
    index = pd.bdate_range("2022-01-03", periods=3)
    prices = pd.Series([100.0, 0.0, 102.0], index=index)
    with pytest.raises(ValueError, match="strictly positive"):
        run_backtest(prices, pd.Series(1.0, index=index))


def test_rejects_negative_lag(bars):
    with pytest.raises(ValueError, match="lag must be"):
        run_backtest(bars["Close"], pd.Series(1.0, index=bars.index), lag=-1)


def test_rejects_negative_costs():
    with pytest.raises(ValueError, match="negative"):
        CostModel(commission=-0.001)


# --------------------------------------------------------------------------
# Walk-forward
# --------------------------------------------------------------------------


def test_walk_forward_test_windows_never_overlap_train(bars):
    splits = walk_forward_splits(bars.index, n_splits=4, train_frac=0.5)
    assert len(splits) == 4
    for train, test in splits:
        assert train.stop <= test.start, "test window must start after train ends"
        assert test.stop > test.start
    # test windows are contiguous and non-overlapping
    for (_, a), (_, b) in zip(splits, splits[1:], strict=False):
        assert a.stop == b.start
    assert splits[-1][1].stop == len(bars)


def test_walk_forward_rejects_insufficient_data():
    index = pd.bdate_range("2022-01-03", periods=20)
    with pytest.raises(ValueError):
        walk_forward_splits(index, n_splits=4, train_frac=0.6, min_train=100)


# --------------------------------------------------------------------------
# ATR
# --------------------------------------------------------------------------


def test_atr_is_positive_and_warms_up(bars):
    atr = average_true_range(bars["High"], bars["Low"], bars["Close"], period=14)
    assert atr.iloc[:13].isna().all(), "ATR must not produce a value before warm-up"
    assert (atr.dropna() > 0).all()


def test_atr_uses_no_future_data(bars):
    """ATR at bar t must be identical whether or not later bars exist."""
    full = average_true_range(bars["High"], bars["Low"], bars["Close"], period=14)
    cut = bars.iloc[:200]
    partial = average_true_range(cut["High"], cut["Low"], cut["Close"], period=14)
    pd.testing.assert_series_equal(full.iloc[:200], partial)
