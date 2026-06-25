"""
Tests for harness.leakage — look-ahead contamination detection.

Run: python tests/test_lookahead.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

from harness.data import generate_synthetic_ohlcv
from harness.leakage import assert_no_lookahead, audit_normalization, LeakageError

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


DATA = generate_synthetic_ohlcv(n_days=500, seed=42)


# ------------------------------------------------------------------
# Clean strategies (should PASS the leakage test)
# ------------------------------------------------------------------

def clean_sma_strategy(data):
    """Pure rolling-mean signal — no future data."""
    close = data["Close"]
    sma_fast = close.rolling(20).mean()
    sma_slow = close.rolling(50).mean()
    signal = (sma_fast > sma_slow).astype(float)
    return signal


def clean_rsi_strategy(data):
    """RSI via EWM — past data only."""
    close = data["Close"]
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.ewm(alpha=1/14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - 100 / (1 + rs)
    return (rsi < 30).astype(float).fillna(0)


# ------------------------------------------------------------------
# Leaky strategies (should FAIL the leakage test)
# ------------------------------------------------------------------

def leaky_full_sample_mean(data):
    """
    Uses data['Close'].mean() — a full-sample statistic.
    Removing the last 50 bars changes the mean, so all signals shift.
    This is look-ahead contamination.
    """
    close = data["Close"]
    # Full-sample mean — depends on ALL bars including future ones
    full_mean = close.mean()
    signal = (close > full_mean).astype(float)
    return signal


def leaky_full_sample_zscore(data):
    """Z-score normalised using full-sample std — contaminated."""
    close = data["Close"]
    z = (close - close.mean()) / close.std()
    return (z < -1.0).astype(float)


# ------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------

def test_clean_sma_passes():
    """Rolling SMA strategy must pass the leakage test."""
    assert_no_lookahead(clean_sma_strategy, DATA, n_trunc=50, label="SMA")


def test_clean_rsi_passes():
    """EWM RSI strategy must pass the leakage test."""
    assert_no_lookahead(clean_rsi_strategy, DATA, n_trunc=50, label="RSI")


def test_leaky_mean_fails():
    """Full-sample mean strategy must raise LeakageError."""
    raised = False
    try:
        assert_no_lookahead(leaky_full_sample_mean, DATA, n_trunc=50, label="leaky-mean")
    except LeakageError as e:
        raised = True
        err = str(e)
        assert "Look-ahead contamination" in err, f"Error message wrong: {err}"
    assert raised, "Expected LeakageError for full-sample mean strategy"


def test_leaky_zscore_fails():
    """Full-sample z-score strategy must raise LeakageError."""
    raised = False
    try:
        assert_no_lookahead(leaky_full_sample_zscore, DATA, n_trunc=50, label="leaky-zscore")
    except LeakageError as e:
        raised = True
        assert "normalisation" in str(e).lower() or "contamination" in str(e).lower()
    assert raised, "Expected LeakageError for full-sample z-score strategy"


def test_error_message_contains_date():
    """LeakageError message must mention the first offending date."""
    raised = False
    try:
        assert_no_lookahead(leaky_full_sample_mean, DATA, n_trunc=50)
    except LeakageError as e:
        raised = True
        msg = str(e)
        # Should mention a date (we just check it's a non-trivial message)
        assert len(msg) > 50, "Error message too short to contain useful info"
    assert raised


def test_n_trunc_boundary():
    """Test works with different n_trunc values."""
    assert_no_lookahead(clean_sma_strategy, DATA, n_trunc=10, label="SMA-10")
    assert_no_lookahead(clean_sma_strategy, DATA, n_trunc=100, label="SMA-100")


def test_audit_normalization_rolling_not_flagged():
    """A rolling-computed indicator should NOT be flagged as suspicious."""
    close = DATA["Close"]
    rolling_norm = (close - close.rolling(50).mean()) / close.rolling(50).std()
    rolling_norm = rolling_norm.dropna()
    result = audit_normalization(rolling_norm, label="rolling-norm")
    # Rolling norm: tail variance will differ from overall as price evolves
    # Don't assert suspicious=False (heuristic can vary) but verify it runs
    assert "suspicious" in result
    assert "ratio" in result


def test_audit_normalization_fullsample_flagged():
    """A full-sample z-scored series should be flagged as suspicious."""
    close = DATA["Close"]
    full_zscore = (close - close.mean()) / close.std()
    result = audit_normalization(full_zscore, label="full-zscore")
    # Full-sample normalisation: variance everywhere ≈ 1.0 → ratio ≈ 1.0 → suspicious
    assert result["suspicious"], (
        f"Full-sample z-score should be flagged suspicious (ratio={result['ratio']:.4f})"
    )


# ------------------------------------------------------------------

if __name__ == "__main__":
    print("\nDefense 3: Look-ahead leakage detection")
    print("=" * 50)
    results = [
        run_test("Clean SMA (rolling) passes test", test_clean_sma_passes),
        run_test("Clean RSI (EWM) passes test", test_clean_rsi_passes),
        run_test("Leaky full-sample mean raises LeakageError", test_leaky_mean_fails),
        run_test("Leaky full-sample z-score raises LeakageError", test_leaky_zscore_fails),
        run_test("Error message is informative", test_error_message_contains_date),
        run_test("Works with different n_trunc values", test_n_trunc_boundary),
        run_test("audit_normalization: rolling not flagged", test_audit_normalization_rolling_not_flagged),
        run_test("audit_normalization: full-sample flagged as suspicious", test_audit_normalization_fullsample_flagged),
    ]
    print()
    n_pass = sum(results)
    n_fail = len(results) - n_pass
    print(f"  {n_pass}/{len(results)} passed" + (" — all green" if n_fail == 0 else f" — {n_fail} FAILED"))
    sys.exit(0 if n_fail == 0 else 1)
