"""
Tests for ATRCostModel and BacktestResult.cost_series / .total_cost_drag.

Run: python tests/test_atr_costs.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

from harness.data import generate_synthetic_ohlcv
from harness.costs import (
    ATRCostModel, make_atr_cost_model, compute_atr_frac,
    CostModel, ZERO_COST, DEFAULT_COST,
)
from harness.engine import Backtest

PASS = "\033[92m✓ PASS\033[0m"
FAIL = "\033[91m✗ FAIL\033[0m"


def run_test(name, fn):
    try:
        fn()
        print(f"  {PASS}  {name}")
        return True
    except Exception as e:
        print(f"  {FAIL}  {name}: {e}")
        return False


def always_long(data):
    return pd.Series(1.0, index=data.index)


# ------------------------------------------------------------------

def test_atr_positive_after_warmup():
    """ATR/Close should be positive on every bar after the 14-bar warm-up."""
    data = generate_synthetic_ohlcv(n_days=500, seed=2)
    atr_frac = compute_atr_frac(data, period=14)
    after_warmup = atr_frac.iloc[14:]
    assert (after_warmup > 0).all(), "ATR/Close should be > 0 after warm-up"


def test_atr_higher_on_volatile_data():
    """ATR should be larger on a higher-vol series."""
    low_vol = generate_synthetic_ohlcv(n_days=500, annual_vol=0.05, seed=10)
    high_vol = generate_synthetic_ohlcv(n_days=500, annual_vol=0.40, seed=10)
    atr_low = compute_atr_frac(low_vol).mean()
    atr_high = compute_atr_frac(high_vol).mean()
    assert atr_high > atr_low, (
        f"High-vol ATR ({atr_high:.6f}) should exceed low-vol ATR ({atr_low:.6f})"
    )


def test_cost_zero_when_position_unchanged():
    """No cost should fire on bars where position does not change."""
    data = generate_synthetic_ohlcv(n_days=200, seed=3)
    model = ATRCostModel(data, k=0.02)
    # Constant position → no changes → costs all zero
    positions = pd.Series(1.0, index=data.index)
    costs = model.transaction_cost_series(positions)
    # First bar always NaN → 0 after fillna; remaining bars: no change
    assert costs.iloc[1:].sum() == 0.0, "Constant position should have zero cost"


def test_cost_fires_on_entry():
    """Cost must be nonzero on the bar where position switches from 0 to 1."""
    data = generate_synthetic_ohlcv(n_days=200, seed=4)
    model = ATRCostModel(data, k=0.02)
    positions = pd.Series(0.0, index=data.index)
    positions.iloc[10:] = 1.0   # enter at bar 10, hold to end (no exit → no second event)
    costs = model.transaction_cost_series(positions)
    assert costs.iloc[10] > 0.0, "Cost must fire on entry bar"
    # No other bar should have cost (position is flat before 10, 1.0 after)
    other_costs = costs.drop(costs.index[10])
    assert other_costs.sum() == 0.0, "Cost should only fire on the entry bar"


def test_atr_cost_exceeds_flat_on_high_vol_day():
    """
    On a high-vol dataset (σ=50%/yr), ATR cost with default k should exceed
    flat 5bps. ATR/Close ≈ 0.08 → cost = 0.02 * 0.08 ≈ 16bps per trade.
    """
    data = generate_synthetic_ohlcv(n_days=500, annual_vol=0.50, seed=5)
    atr_model = ATRCostModel(data, k=0.02)

    positions = pd.Series(0.0, index=data.index)
    positions.iloc[50:] = 1.0   # enter at bar 50

    atr_costs = atr_model.transaction_cost_series(positions)
    entry_atr_cost = atr_costs.iloc[50]

    flat_cost = DEFAULT_COST.one_way_cost  # 5bps = 0.0005
    assert entry_atr_cost > flat_cost, (
        f"ATR cost on high-vol day ({entry_atr_cost:.6f}) should exceed "
        f"flat 5bps ({flat_cost:.6f})"
    )


def test_result_exposes_cost_series():
    """BacktestResult must have a cost_series attribute that's a pd.Series."""
    data = generate_synthetic_ohlcv(n_days=300, seed=6)
    atr_model = ATRCostModel(data, k=0.02)
    result = Backtest(data, always_long, cost_model=atr_model).run()
    assert hasattr(result, "cost_series"), "BacktestResult missing cost_series"
    assert isinstance(result.cost_series, pd.Series)
    assert len(result.cost_series) == len(data)


def test_total_cost_drag_positive():
    """total_cost_drag must be > 0 for any strategy that trades."""
    data = generate_synthetic_ohlcv(n_days=300, seed=7)
    atr_model = ATRCostModel(data, k=0.02)
    result = Backtest(data, always_long, cost_model=atr_model).run()
    # always_long enters once at bar 1, so drag = entry cost only
    assert result.total_cost_drag > 0.0, "Cost drag should be positive"


def test_zero_cost_drag():
    """ZERO_COST model should produce zero total_cost_drag."""
    data = generate_synthetic_ohlcv(n_days=300, seed=8)
    result = Backtest(data, always_long, cost_model=ZERO_COST).run()
    assert result.total_cost_drag == 0.0, "Zero-cost model should have no drag"


def test_make_atr_cost_model_factory():
    """make_atr_cost_model convenience factory produces an ATRCostModel."""
    data = generate_synthetic_ohlcv(n_days=200, seed=9)
    model = make_atr_cost_model(data, k=0.003)
    assert isinstance(model, ATRCostModel)
    assert model.k == 0.003


# ------------------------------------------------------------------

if __name__ == "__main__":
    print("\nDefense 2: ATR-proportional costs")
    print("=" * 50)
    results = [
        run_test("ATR/Close > 0 after warm-up", test_atr_positive_after_warmup),
        run_test("ATR larger on high-vol data", test_atr_higher_on_volatile_data),
        run_test("No cost when position unchanged", test_cost_zero_when_position_unchanged),
        run_test("Cost fires on entry bar", test_cost_fires_on_entry),
        run_test("ATR cost exceeds flat 5bps on high-vol", test_atr_cost_exceeds_flat_on_high_vol_day),
        run_test("BacktestResult exposes cost_series", test_result_exposes_cost_series),
        run_test("total_cost_drag > 0 for trading strategy", test_total_cost_drag_positive),
        run_test("ZERO_COST model has zero drag", test_zero_cost_drag),
        run_test("make_atr_cost_model factory works", test_make_atr_cost_model_factory),
    ]
    print()
    n_pass = sum(results)
    n_fail = len(results) - n_pass
    print(f"  {n_pass}/{len(results)} passed" + (" — all green" if n_fail == 0 else f" — {n_fail} FAILED"))
    sys.exit(0 if n_fail == 0 else 1)
