"""
Tests for harness.significance — permutation p-value and bootstrap CI.

Run: python tests/test_significance.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

from harness.significance import permutation_pvalue, bootstrap_sharpe_ci

PASS = "\033[92m✓ PASS\033[0m"
FAIL = "\033[91m✗ FAIL\033[0m"

N = 1000  # number of return observations


def run_test(name, fn):
    try:
        fn()
        print(f"  {PASS}  {name}")
        return True
    except Exception as e:
        print(f"  {FAIL}  {name}: {e}")
        return False


# ------------------------------------------------------------------
# Fixtures — produce (positions, market_returns) pairs
# ------------------------------------------------------------------

def perfect_timing_fixture():
    """Positions predict market direction perfectly → very high Sharpe."""
    rng = np.random.default_rng(1)
    mret = rng.standard_normal(N) * 0.01
    dates = pd.date_range("2010-01-01", periods=N, freq="B")
    market_returns = pd.Series(mret, index=dates)
    positions = pd.Series(np.sign(mret), index=dates)  # long when up, short when down
    return positions, market_returns


def random_positions_fixture():
    """Random {-1, 0, 1} positions — no predictive power."""
    rng = np.random.default_rng(2)
    mret = rng.standard_normal(N) * 0.01
    pos = rng.choice([-1.0, 0.0, 1.0], size=N)
    dates = pd.date_range("2010-01-01", periods=N, freq="B")
    market_returns = pd.Series(mret, index=dates)
    positions = pd.Series(pos, index=dates)
    return positions, market_returns


def always_wrong_fixture():
    """Positions always predict the wrong direction → negative Sharpe."""
    rng = np.random.default_rng(3)
    mret = rng.standard_normal(N) * 0.01
    dates = pd.date_range("2010-01-01", periods=N, freq="B")
    market_returns = pd.Series(mret, index=dates)
    positions = pd.Series(-np.sign(mret), index=dates)  # anti-timing
    return positions, market_returns


def strong_positive_returns():
    """Consistently positive returns with low noise → high Sharpe (for bootstrap tests)."""
    rng = np.random.default_rng(1)
    returns = 0.001 + rng.standard_normal(N) * 0.003
    return pd.Series(returns)


def iid_noise():
    """Pure iid Gaussian noise — no edge (for bootstrap tests)."""
    rng = np.random.default_rng(2)
    returns = rng.standard_normal(N) * 0.01
    return pd.Series(returns)


# ------------------------------------------------------------------
# permutation_pvalue tests
# ------------------------------------------------------------------

def test_perfect_timing_significant():
    """Perfect market timing should be significant (p < 0.05)."""
    positions, market_returns = perfect_timing_fixture()
    result = permutation_pvalue(positions, market_returns, n_iter=1000, seed=0)
    assert result["p_value"] < 0.05, (
        f"Perfect timing should be significant; p={result['p_value']:.4f}"
    )
    assert result["significant_at_05"] is True


def test_random_positions_not_significant():
    """Random positions should NOT be significant (p > 0.15)."""
    positions, market_returns = random_positions_fixture()
    result = permutation_pvalue(positions, market_returns, n_iter=1000, seed=0)
    assert result["p_value"] > 0.15, (
        f"Random positions should not be significant; p={result['p_value']:.4f}"
    )
    assert result["significant_at_05"] is False


def test_null_distribution_mean_near_zero():
    """Null Sharpe mean should be near 0 — shuffled positions carry no signal."""
    positions, market_returns = random_positions_fixture()
    result = permutation_pvalue(positions, market_returns, n_iter=1000, seed=0)
    assert abs(result["null_mean"]) < 0.5, (
        f"Null mean should be near 0; got {result['null_mean']:.4f}"
    )


def test_result_keys_present():
    """All expected keys must be in the result dict."""
    positions, market_returns = random_positions_fixture()
    result = permutation_pvalue(positions, market_returns, n_iter=100, seed=0)
    expected_keys = {
        "observed_sharpe", "null_mean", "null_std",
        "null_5th_pct", "null_95th_pct", "p_value",
        "significant_at_05", "n_iter",
    }
    missing = expected_keys - result.keys()
    assert not missing, f"Missing keys: {missing}"


def test_always_wrong_not_significant():
    """Strategy that always predicts the wrong direction should not be significant."""
    positions, market_returns = always_wrong_fixture()
    result = permutation_pvalue(positions, market_returns, n_iter=1000, seed=0)
    assert result["p_value"] > 0.50, (
        f"Always-wrong strategy p-value should be > 0.50; got {result['p_value']:.4f}"
    )


def test_n_iter_respected():
    """Result must reflect the exact n_iter requested."""
    positions, market_returns = random_positions_fixture()
    result = permutation_pvalue(positions, market_returns, n_iter=123, seed=0)
    assert result["n_iter"] == 123


def test_reproducible_with_same_seed():
    """Same seed must produce identical results across two calls."""
    positions, market_returns = random_positions_fixture()
    r1 = permutation_pvalue(positions, market_returns, n_iter=200, seed=42)
    r2 = permutation_pvalue(positions, market_returns, n_iter=200, seed=42)
    assert r1["p_value"] == r2["p_value"]
    assert r1["null_mean"] == r2["null_mean"]


def test_index_alignment():
    """Positions and market_returns with different indexes should be safely aligned."""
    rng = np.random.default_rng(4)
    dates = pd.date_range("2010-01-01", periods=N, freq="B")
    market_returns = pd.Series(rng.standard_normal(N) * 0.01, index=dates)
    positions = pd.Series(1.0, index=dates[:800])  # shorter index
    result = permutation_pvalue(positions, market_returns, n_iter=100, seed=0)
    assert "p_value" in result


# ------------------------------------------------------------------
# bootstrap_sharpe_ci tests
# ------------------------------------------------------------------

def test_ci_width_positive():
    """CI must have positive width (upper > lower)."""
    ret = strong_positive_returns()
    lo, hi = bootstrap_sharpe_ci(ret, n_iter=500, seed=1)
    assert hi > lo, f"CI upper ({hi:.4f}) must exceed lower ({lo:.4f})"


def test_strong_strategy_ci_excludes_zero():
    """For consistently positive returns, 95% CI lower bound should be > 0."""
    ret = strong_positive_returns()
    lo, hi = bootstrap_sharpe_ci(ret, n_iter=1000, ci=0.95, seed=1)
    assert lo > 0, (
        f"Strong strategy 95% CI lower bound should be > 0; got [{lo:.4f}, {hi:.4f}]"
    )


def test_noise_ci_crosses_zero():
    """For iid noise, 95% CI should straddle zero."""
    ret = iid_noise()
    lo, hi = bootstrap_sharpe_ci(ret, n_iter=1000, ci=0.95, seed=1)
    assert lo < 0 < hi, (
        f"Noise CI should cross zero; got [{lo:.4f}, {hi:.4f}]"
    )


def test_ci_width_shrinks_with_more_data():
    """Longer return series should give a narrower CI (more data = more certainty)."""
    rng = np.random.default_rng(7)
    short_ret = pd.Series(rng.standard_normal(200) * 0.01 + 0.0005)
    long_ret = pd.Series(rng.standard_normal(2000) * 0.01 + 0.0005)

    lo_s, hi_s = bootstrap_sharpe_ci(short_ret, n_iter=500, seed=1)
    lo_l, hi_l = bootstrap_sharpe_ci(long_ret, n_iter=500, seed=1)

    width_short = hi_s - lo_s
    width_long = hi_l - lo_l
    assert width_long < width_short, (
        f"Longer series should give narrower CI: short={width_short:.4f}, long={width_long:.4f}"
    )


# ------------------------------------------------------------------

if __name__ == "__main__":
    print("\nDefense 5: Statistical significance testing")
    print("=" * 50)
    results = [
        run_test("Perfect timing: p < 0.05 (significant)", test_perfect_timing_significant),
        run_test("Random positions: p > 0.15 (not significant)", test_random_positions_not_significant),
        run_test("Null distribution mean ≈ 0", test_null_distribution_mean_near_zero),
        run_test("All result keys present", test_result_keys_present),
        run_test("Always-wrong: p > 0.50 (not significant)", test_always_wrong_not_significant),
        run_test("n_iter respected in result", test_n_iter_respected),
        run_test("Reproducible with same seed", test_reproducible_with_same_seed),
        run_test("Index alignment handles different lengths", test_index_alignment),
        run_test("CI width is positive (upper > lower)", test_ci_width_positive),
        run_test("Strong strategy 95% CI excludes zero", test_strong_strategy_ci_excludes_zero),
        run_test("iid noise CI crosses zero", test_noise_ci_crosses_zero),
        run_test("CI narrows with more data", test_ci_width_shrinks_with_more_data),
    ]
    print()
    n_pass = sum(results)
    n_fail = len(results) - n_pass
    print(f"  {n_pass}/{len(results)} passed" + (" — all green" if n_fail == 0 else f" — {n_fail} FAILED"))
    sys.exit(0 if n_fail == 0 else 1)
