"""
Tests for harness.multi_asset — multi-asset robustness runner.

Run: python tests/test_multi_asset.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

from harness.data import generate_synthetic_ohlcv
from harness.multi_asset import (
    build_asset_universe,
    run_multi_asset,
    flag_single_asset_edge,
    SYNTHETIC_ASSETS,
)
from harness.costs import ZERO_COST, DEFAULT_COST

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


def always_flat(data):
    return pd.Series(0.0, index=data.index)


def spy_only_strategy(assets):
    """Returns a strategy that only generates a signal for one known seed."""
    def strategy(data):
        # Only "works" on data generated with seed=42 (SPY)
        spy = generate_synthetic_ohlcv(n_days=len(data), seed=42)
        if data.index.equals(spy.index):
            return pd.Series(1.0, index=data.index)
        return pd.Series(0.0, index=data.index)
    return strategy


# ------------------------------------------------------------------

def test_build_universe_shape():
    """Universe must produce one DataFrame per asset, all same length."""
    universe = build_asset_universe(n_days=300)
    assert len(universe) == len(SYNTHETIC_ASSETS), (
        f"Expected {len(SYNTHETIC_ASSETS)} assets, got {len(universe)}"
    )
    lengths = [len(df) for df in universe.values()]
    assert len(set(lengths)) == 1, f"Not all DataFrames same length: {lengths}"


def test_result_indexed_by_asset():
    """run_multi_asset result DataFrame must be indexed by asset name."""
    universe = build_asset_universe(n_days=300)
    results = run_multi_asset(always_long, cost_model=ZERO_COST, assets=universe)
    assert list(results.index) == list(universe.keys()), "Index mismatch"


def test_required_columns_present():
    """Result must contain all expected metric columns."""
    universe = build_asset_universe(n_days=300)
    results = run_multi_asset(always_long, cost_model=ZERO_COST, assets=universe)
    required = {"CAGR", "Sharpe", "MaxDD", "NumTrades", "BAH_Sharpe", "Beats_BAH", "CostDrag"}
    missing = required - set(results.columns)
    assert not missing, f"Missing columns: {missing}"


def test_bah_reference_is_per_asset():
    """Each asset must have its own BAH_Sharpe (not a shared scalar)."""
    universe = build_asset_universe(n_days=500)
    results = run_multi_asset(always_long, cost_model=ZERO_COST, assets=universe)
    # BAH_Sharpe should differ across assets (different vol → different Sharpe)
    bah_sharpes = results["BAH_Sharpe"].values
    assert len(set(bah_sharpes)) > 1, (
        "All assets have identical BAH_Sharpe — per-asset computation not working"
    )


def test_always_long_beats_nothing():
    """Always-long == buy-and-hold (zero cost), so Beats_BAH should be False for all."""
    universe = build_asset_universe(n_days=400)
    results = run_multi_asset(always_long, cost_model=ZERO_COST, assets=universe)
    # With zero costs, always-long Sharpe == BAH Sharpe (small float diff allowed)
    diff = (results["Sharpe"] - results["BAH_Sharpe"]).abs()
    assert (diff < 1e-6).all(), (
        f"Zero-cost always-long should match BAH exactly; diffs: {diff.to_dict()}"
    )


def test_flagging_single_asset_edge():
    """Strategy that only wins on 1 asset must be flagged as suspicious."""
    # Construct a fake results DataFrame where only one asset has positive Sharpe
    results = pd.DataFrame({
        "Sharpe":    [0.5, -0.2, -0.1, -0.3, 0.0, -0.4, -0.1],
        "Beats_BAH": [True, False, False, False, False, False, False],
    }, index=list(SYNTHETIC_ASSETS.keys()))
    is_sus, msg = flag_single_asset_edge(results, sharpe_threshold=0.0)
    assert is_sus, f"Should be flagged as suspicious; msg: {msg}"
    assert "WARNING" in msg


def test_flagging_consistent_strategy():
    """Strategy that wins on most assets must NOT be flagged."""
    results = pd.DataFrame({
        "Sharpe":    [0.5, 0.4, 0.3, 0.2, 0.6, 0.1, 0.3],
        "Beats_BAH": [True, True, True, False, True, True, True],
    }, index=list(SYNTHETIC_ASSETS.keys()))
    is_sus, msg = flag_single_asset_edge(results, sharpe_threshold=0.0)
    assert not is_sus, f"Should not be flagged; msg: {msg}"
    assert "OK" in msg


def test_assets_have_different_vol_profiles():
    """TLT (low vol) should have lower ATR than XLE (high vol)."""
    universe = build_asset_universe(n_days=500)
    tlt_atr = (universe["TLT"]["High"] - universe["TLT"]["Low"]).mean()
    xle_atr = (universe["XLE"]["High"] - universe["XLE"]["Low"]).mean()
    # In fractional terms (divided by price)
    tlt_frac = tlt_atr / universe["TLT"]["Close"].mean()
    xle_frac = xle_atr / universe["XLE"]["Close"].mean()
    assert xle_frac > tlt_frac, (
        f"XLE (high-vol) ATR/price {xle_frac:.4f} should exceed "
        f"TLT (low-vol) {tlt_frac:.4f}"
    )


def test_cost_drag_column_populated():
    """CostDrag must be non-negative for all assets."""
    universe = build_asset_universe(n_days=300)
    results = run_multi_asset(always_long, cost_model=DEFAULT_COST, assets=universe)
    assert (results["CostDrag"] >= 0).all(), "CostDrag should be non-negative"


# ------------------------------------------------------------------

if __name__ == "__main__":
    print("\nDefense 4: Multi-asset robustness")
    print("=" * 50)
    results_list = [
        run_test("build_asset_universe: correct shape", test_build_universe_shape),
        run_test("run_multi_asset: indexed by asset name", test_result_indexed_by_asset),
        run_test("run_multi_asset: all required columns present", test_required_columns_present),
        run_test("BAH_Sharpe is per-asset (not shared scalar)", test_bah_reference_is_per_asset),
        run_test("Zero-cost always-long matches BAH exactly", test_always_long_beats_nothing),
        run_test("Single-asset edge is flagged as suspicious", test_flagging_single_asset_edge),
        run_test("Consistent strategy is not flagged", test_flagging_consistent_strategy),
        run_test("Assets have distinct vol profiles (XLE > TLT)", test_assets_have_different_vol_profiles),
        run_test("CostDrag column populated and non-negative", test_cost_drag_column_populated),
    ]
    print()
    n_pass = sum(results_list)
    n_fail = len(results_list) - n_pass
    print(f"  {n_pass}/{len(results_list)} passed" + (" — all green" if n_fail == 0 else f" — {n_fail} FAILED"))
    sys.exit(0 if n_fail == 0 else 1)
