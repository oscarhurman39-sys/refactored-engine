"""
Tests for harness.realistic_data — GARCH, regime-switching, cointegrated pair.

Run: python tests/test_realistic_data.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

from harness.realistic_data import (
    generate_garch_ohlcv,
    generate_regime_switching_ohlcv,
    generate_cointegrated_pair,
)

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


# ---------------------------------------------------------------------------
# GARCH tests
# ---------------------------------------------------------------------------

def test_garch_returns_shape():
    """Output has correct number of rows and expected OHLCV columns."""
    n = 3650
    df = generate_garch_ohlcv(n_days=n, seed=42)
    assert len(df) == n, f"Expected {n} rows, got {len(df)}"
    expected_cols = {"Open", "High", "Low", "Close", "Volume"}
    missing = expected_cols - set(df.columns)
    assert not missing, f"Missing columns: {missing}"
    assert df.index.name == "Date", "Index should be named 'Date'"


def test_garch_vol_clustering():
    """Squared returns have positive autocorrelation at lag 1 (volatility clustering)."""
    df = generate_garch_ohlcv(n_days=3650, seed=42)
    log_ret = np.log(df["Close"] / df["Close"].shift(1)).dropna().values
    sq_ret = log_ret ** 2
    # Autocorrelation of squared returns at lag 1
    n = len(sq_ret)
    mean = sq_ret.mean()
    demeaned = sq_ret - mean
    ac_lag1 = (demeaned[:-1] * demeaned[1:]).sum() / (demeaned ** 2).sum()
    assert ac_lag1 > 0.05, (
        f"Squared returns autocorrelation at lag 1 should be > 0.05; got {ac_lag1:.4f}"
    )


def test_garch_fat_tails():
    """Returns have excess kurtosis > 1 (i.e. kurtosis > 4, fatter than Gaussian's 3)."""
    df = generate_garch_ohlcv(n_days=3650, seed=42)
    log_ret = np.log(df["Close"] / df["Close"].shift(1)).dropna().values
    n = len(log_ret)
    mean = log_ret.mean()
    std = log_ret.std(ddof=1)
    standardised = (log_ret - mean) / std
    # Fisher kurtosis (excess = 0 for Gaussian); scipy not required
    kurt = (standardised ** 4).mean() - 3.0
    assert kurt > 1.0, (
        f"Excess kurtosis should be > 1.0 (total kurtosis > 4); got excess={kurt:.4f}"
    )


def test_garch_invalid_params():
    """alpha + beta >= 1.0 must raise ValueError."""
    raised = False
    try:
        generate_garch_ohlcv(alpha=0.10, beta=0.93)  # sum = 1.03
    except ValueError:
        raised = True
    assert raised, "Expected ValueError when alpha + beta >= 1"


# ---------------------------------------------------------------------------
# Regime-switching tests
# ---------------------------------------------------------------------------

def test_regime_shape_and_column():
    """Output has correct shape, OHLCV columns, and a 'regime' column with values in {0, 1}."""
    n = 3650
    df = generate_regime_switching_ohlcv(n_days=n, seed=42)
    assert len(df) == n, f"Expected {n} rows, got {len(df)}"
    expected_cols = {"Open", "High", "Low", "Close", "Volume", "regime"}
    missing = expected_cols - set(df.columns)
    assert not missing, f"Missing columns: {missing}"
    unique_regimes = set(df["regime"].unique())
    invalid = unique_regimes - {0, 1}
    assert not invalid, f"Regime values must be 0 or 1; found {invalid}"


def test_regime_has_both_states():
    """Both regimes appear at least once in a 3650-day series."""
    df = generate_regime_switching_ohlcv(n_days=3650, seed=42)
    assert 0 in df["regime"].values, "Bull regime (0) never appeared"
    assert 1 in df["regime"].values, "Bear regime (1) never appeared"


def test_regime_bear_higher_vol():
    """Bear-regime bars have higher realized return volatility than bull-regime bars."""
    df = generate_regime_switching_ohlcv(n_days=3650, seed=42)
    log_ret = np.log(df["Close"] / df["Close"].shift(1)).dropna()
    # Align regimes (regime[t] labels the bar that produced Close[t])
    regimes = df["regime"].iloc[1:]  # drop first bar to match log_ret length
    log_ret = log_ret.values
    regimes = regimes.values

    bull_ret = log_ret[regimes == 0]
    bear_ret = log_ret[regimes == 1]

    assert len(bull_ret) > 50, "Not enough bull-regime bars for reliable vol estimate"
    assert len(bear_ret) > 10, "Not enough bear-regime bars for reliable vol estimate"

    bull_vol = bull_ret.std()
    bear_vol = bear_ret.std()
    assert bear_vol > bull_vol, (
        f"Bear-regime vol ({bear_vol:.6f}) should exceed bull-regime vol ({bull_vol:.6f})"
    )


# ---------------------------------------------------------------------------
# Cointegrated pair tests
# ---------------------------------------------------------------------------

_BETA = 0.5  # must match what we pass to generate_cointegrated_pair


def _get_pair_and_spread(n_days=3650, seed=42):
    df_A, df_B = generate_cointegrated_pair(n_days=n_days, beta=_BETA, seed=seed)
    log_A = np.log(df_A["Close"].values)
    log_B = np.log(df_B["Close"].values)
    spread = log_A - _BETA * log_B
    return log_A, log_B, spread


def test_pair_spread_stationary():
    """
    Spread variance does NOT grow proportionally with time.

    We check that no 500-bar rolling-window variance exceeds 5x the
    variance of the first 500-bar window.
    """
    _, _, spread = _get_pair_and_spread()
    window = 500
    first_var = np.var(spread[:window])
    assert first_var > 0, "Spread variance in first window is zero"

    n = len(spread)
    max_ratio = 0.0
    for start_idx in range(0, n - window + 1, window // 2):
        end_idx = start_idx + window
        if end_idx > n:
            break
        w_var = np.var(spread[start_idx:end_idx])
        ratio = w_var / first_var
        if ratio > max_ratio:
            max_ratio = ratio

    assert max_ratio < 5.0, (
        f"Spread variance grew by factor {max_ratio:.2f}x — expected < 5x for stationary spread"
    )


def test_pair_assets_nonstationary():
    """
    log(A) itself IS nonstationary: variance in the last 500 bars should
    exceed variance in the first 500 bars by a factor > 1.5.
    """
    log_A, _, _ = _get_pair_and_spread(n_days=3650)
    window = 500
    n = len(log_A)

    # Centre each window before computing variance to focus on spread, not level
    first_half = log_A[:window]
    last_half = log_A[n - window:]

    var_first = np.var(first_half - first_half.mean())
    var_last = np.var(last_half - last_half.mean())

    # For a random walk, variance grows linearly; over ~3150 more steps
    # the last window should show meaningfully higher local variation
    ratio = var_last / var_first if var_first > 0 else float("inf")
    assert ratio > 1.5, (
        f"log(A) should be non-stationary: last-window var / first-window var = {ratio:.3f}, "
        f"expected > 1.5"
    )


def test_pair_spread_mean_reverting():
    """
    Spread autocorrelation at lag 1 is positive (it reverts toward zero).

    A stationary mean-reverting process has lag-1 AC in (0, 1).
    """
    _, _, spread = _get_pair_and_spread()
    demeaned = spread - spread.mean()
    # Lag-1 autocorrelation
    ac_lag1 = (demeaned[:-1] * demeaned[1:]).sum() / (demeaned ** 2).sum()
    assert ac_lag1 > 0.0, (
        f"Spread lag-1 autocorrelation should be positive (mean-reverting); got {ac_lag1:.4f}"
    )


# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("\nRealistic data generators: GARCH, Regime-switching, Cointegrated pair")
    print("=" * 70)

    print("\n  -- GARCH(1,1) with Student-t innovations --")
    garch_results = [
        run_test("Correct shape and OHLCV columns", test_garch_returns_shape),
        run_test("Vol clustering: squared-return AC lag-1 > 0.05", test_garch_vol_clustering),
        run_test("Fat tails: excess kurtosis > 1.0 (total > 4.0)", test_garch_fat_tails),
        run_test("alpha+beta >= 1 raises ValueError", test_garch_invalid_params),
    ]

    print("\n  -- 2-state Markov regime-switching --")
    regime_results = [
        run_test("Correct shape and 'regime' column in {0,1}", test_regime_shape_and_column),
        run_test("Both regimes appear in 3650-day series", test_regime_has_both_states),
        run_test("Bear-regime vol > bull-regime vol", test_regime_bear_higher_vol),
    ]

    print("\n  -- Cointegrated pair --")
    pair_results = [
        run_test("Spread is stationary (variance bounded)", test_pair_spread_stationary),
        run_test("log(A) is non-stationary (variance grows)", test_pair_assets_nonstationary),
        run_test("Spread is mean-reverting (lag-1 AC > 0)", test_pair_spread_mean_reverting),
    ]

    print()
    all_results = garch_results + regime_results + pair_results
    n_pass = sum(all_results)
    n_fail = len(all_results) - n_pass
    print(
        f"  {n_pass}/{len(all_results)} passed"
        + (" — all green" if n_fail == 0 else f" — {n_fail} FAILED")
    )
    sys.exit(0 if n_fail == 0 else 1)
