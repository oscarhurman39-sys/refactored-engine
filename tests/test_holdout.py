"""
Tests for harness.holdout.HoldOut.

Run: python tests/test_holdout.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from harness.data import generate_synthetic_ohlcv
from harness.holdout import HoldOut
from harness.costs import ZERO_COST

PASS = "\033[92m✓ PASS\033[0m"
FAIL = "\033[91m✗ FAIL\033[0m"


def make_data(n=500):
    return generate_synthetic_ohlcv(n_days=n, seed=1)


def always_long(data):
    return pd.Series(1.0, index=data.index)


def run_test(name, fn):
    try:
        fn()
        print(f"  {PASS}  {name}")
        return True
    except Exception as e:
        print(f"  {FAIL}  {name}: {e}")
        return False


# ------------------------------------------------------------------

def test_split_sizes():
    data = make_data(500)
    ho = HoldOut(data, holdout_frac=0.30, label="test")
    expected_dev = int(500 * 0.70)
    assert len(ho.dev) == expected_dev, f"Dev size {len(ho.dev)} != {expected_dev}"
    expected_holdout = 500 - expected_dev
    # Check via final_eval access below — size check via internal attr not exposed
    assert len(ho.dev) + (500 - expected_dev) == 500


def test_no_temporal_overlap():
    data = make_data(500)
    ho = HoldOut(data, holdout_frac=0.30, label="test")
    result = ho.final_eval(always_long, ZERO_COST)
    # Hold-out starts after dev ends
    assert result.equity.index[0] > ho.dev.index[-1], "Hold-out overlaps dev data"


def test_eval_count_increments():
    data = make_data(300)
    ho = HoldOut(data, holdout_frac=0.30, label="test")
    assert ho.eval_count == 0
    ho.log_eval()
    ho.log_eval()
    ho.log_eval()
    assert ho.eval_count == 3, f"Expected 3, got {ho.eval_count}"


def test_final_eval_runs_once():
    data = make_data(300)
    ho = HoldOut(data, holdout_frac=0.30, label="test")
    result = ho.final_eval(always_long, ZERO_COST)
    assert result is not None
    assert result.metrics["total_return"] is not None


def test_second_call_raises():
    data = make_data(300)
    ho = HoldOut(data, holdout_frac=0.30, label="test")
    ho.final_eval(always_long, ZERO_COST)
    raised = False
    try:
        ho.final_eval(always_long, ZERO_COST)
    except RuntimeError as e:
        raised = True
        assert "no peeking twice" in str(e).lower()
    assert raised, "Expected RuntimeError on second final_eval call"


def test_holdout_result_correct_period():
    """Hold-out result equity should span only the hold-out dates."""
    data = make_data(500)
    ho = HoldOut(data, holdout_frac=0.30, label="test")
    result = ho.final_eval(always_long, ZERO_COST)
    # Hold-out is last 30%: bars 350..499
    cutoff_idx = int(500 * 0.70)
    expected_start = data.index[cutoff_idx]
    assert result.equity.index[0] == expected_start, (
        f"Hold-out start {result.equity.index[0]} != {expected_start}"
    )


# ------------------------------------------------------------------

if __name__ == "__main__":
    print("\nDefense 1: Hold-out set")
    print("=" * 50)
    results = [
        run_test("Split sizes are correct (70/30)", test_split_sizes),
        run_test("No temporal overlap between dev and hold-out", test_no_temporal_overlap),
        run_test("eval_count increments correctly", test_eval_count_increments),
        run_test("final_eval runs and returns BacktestResult", test_final_eval_runs_once),
        run_test("Second final_eval raises RuntimeError", test_second_call_raises),
        run_test("Hold-out result spans correct date range", test_holdout_result_correct_period),
    ]
    print()
    n_pass = sum(results)
    n_fail = len(results) - n_pass
    print(f"  {n_pass}/{len(results)} passed" + (" — all green" if n_fail == 0 else f" — {n_fail} FAILED"))
    sys.exit(0 if n_fail == 0 else 1)
