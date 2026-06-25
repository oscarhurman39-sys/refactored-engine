"""
Tests for harness.real_data — CSV loaders, validation, alignment, and summary.

All tests use in-memory StringIO objects so no real CSV files are required.

Run: python tests/test_real_data.py
"""

from __future__ import annotations

import io
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

from harness.real_data import (
    align_data_and_earnings,
    load_earnings_csv,
    load_ohlcv_csv,
    quick_summary,
    validate_ohlcv,
)

PASS = "\033[92m✓ PASS\033[0m"
FAIL = "\033[91m✗ FAIL\033[0m"


def run_test(name: str, fn) -> bool:
    try:
        fn()
        print(f"  {PASS}  {name}")
        return True
    except Exception as e:
        print(f"  {FAIL}  {name}: {e}")
        return False


# ---------------------------------------------------------------------------
# Fixture CSV strings
# ---------------------------------------------------------------------------

STOOQ_CSV = """Date,Open,High,Low,Close,Volume
2020-01-02,300.35,300.60,298.50,299.80,1234567
2020-01-03,299.80,302.10,299.20,301.50,2345678
2020-01-06,301.50,303.80,300.90,303.20,1876543
2020-01-07,303.20,303.50,299.80,300.40,2100000
2020-01-08,300.40,303.00,299.50,302.80,1654321
"""

YAHOO_CSV = """Date,Open,High,Low,Close,Adj Close,Volume
2020-01-02,300.35,300.60,298.50,299.80,298.10,1234567
2020-01-03,299.80,302.10,299.20,301.50,299.75,2345678
2020-01-06,301.50,303.80,300.90,303.20,301.44,1876543
2020-01-07,303.20,303.50,299.80,300.40,298.67,2100000
2020-01-08,300.40,303.00,299.50,302.80,301.04,1654321
"""

INVESTING_CSV = """Date,"Price","Open","High","Low","Change %"
Jan 02 2020,"299.80","300.35","300.60","298.50","-0.18%"
Jan 03 2020,"301.50","299.80","302.10","299.20","0.57%"
Jan 06 2020,"303.20","301.50","303.80","300.90","0.56%"
Jan 07 2020,"300.40","303.20","303.50","299.80","-0.92%"
Jan 08 2020,"302.80","300.40","303.00","299.50","0.80%"
"""

EARNINGS_CSV = """Date,EPS_Actual,EPS_Estimate,Ticker
2020-01-28,4.99,4.54,AAPL
2020-04-30,2.55,2.26,AAPL
2020-07-30,2.58,2.07,AAPL
2020-10-29,0.73,0.70,AAPL
2021-01-27,1.68,1.41,AAPL
"""


# ---------------------------------------------------------------------------
# Test 1: load Stooq format
# ---------------------------------------------------------------------------

def test_load_stooq_format():
    """load_ohlcv_csv handles standard Stooq column names."""
    df = load_ohlcv_csv(io.StringIO(STOOQ_CSV))

    # Correct columns
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        assert col in df.columns, f"Missing column: {col}"

    # DatetimeIndex
    assert isinstance(df.index, pd.DatetimeIndex), "Index must be DatetimeIndex"
    assert df.index.name == "Date"

    # Sorted ascending
    assert df.index.is_monotonic_increasing, "Index must be ascending"

    # Correct row count
    assert len(df) == 5, f"Expected 5 rows, got {len(df)}"

    # Spot-check a value
    assert abs(df["Close"].iloc[0] - 299.80) < 1e-6


# ---------------------------------------------------------------------------
# Test 2: load Yahoo Finance format (Adj Close should be ignored)
# ---------------------------------------------------------------------------

def test_load_yahoo_format():
    """load_ohlcv_csv ignores the 'Adj Close' column from Yahoo exports."""
    df = load_ohlcv_csv(io.StringIO(YAHOO_CSV))

    # Adj Close must NOT appear in output
    assert "Adj Close" not in df.columns, "Adj Close should be dropped"

    # Standard columns must be present
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        assert col in df.columns

    assert isinstance(df.index, pd.DatetimeIndex)
    assert len(df) == 5

    # Values should match the non-adjusted close
    assert abs(df["Close"].iloc[2] - 303.20) < 1e-6


# ---------------------------------------------------------------------------
# Test 3: load Investing.com format (Price=Close, no Volume)
# ---------------------------------------------------------------------------

def test_load_investing_format():
    """load_ohlcv_csv maps Price→Close and handles missing Volume."""
    df = load_ohlcv_csv(
        io.StringIO(INVESTING_CSV),
        close_col="Price",
        volume_col=None,
        date_format="%b %d %Y",
    )

    assert "Close" in df.columns
    assert "Volume" in df.columns  # synthetic zero column
    assert isinstance(df.index, pd.DatetimeIndex)
    assert len(df) == 5

    # Check quoted numeric parsing (Investing.com wraps in quotes)
    assert abs(df["Close"].iloc[0] - 299.80) < 1e-6
    assert abs(df["Open"].iloc[0] - 300.35) < 1e-6
    assert abs(df["High"].iloc[0] - 300.60) < 1e-6
    assert abs(df["Low"].iloc[0] - 298.50) < 1e-6


# ---------------------------------------------------------------------------
# Test 4: validate catches High < Close
# ---------------------------------------------------------------------------

def test_validate_catches_high_below_close():
    """validate_ohlcv raises ValueError when High < Close on any bar."""
    df = load_ohlcv_csv(io.StringIO(STOOQ_CSV))
    # Make the first bar's High lower than Close — internal inconsistency
    df = df.copy()
    df.iloc[0, df.columns.get_loc("High")] = df["Close"].iloc[0] - 5.0

    try:
        validate_ohlcv(df, label="test")
        raise AssertionError("Expected ValueError for High < Close")
    except ValueError as e:
        assert "High" in str(e), f"Error message should mention 'High': {e}"


# ---------------------------------------------------------------------------
# Test 5: validate catches short series (< 252 bars)
# ---------------------------------------------------------------------------

def test_validate_catches_short_series():
    """validate_ohlcv raises ValueError when fewer than 252 bars are present."""
    # Build a 10-row DataFrame that is internally consistent
    n = 10
    dates = pd.bdate_range("2020-01-02", periods=n)
    closes = np.linspace(100.0, 110.0, n)
    df = pd.DataFrame({
        "Open":   closes - 0.5,
        "High":   closes + 1.0,
        "Low":    closes - 1.0,
        "Close":  closes,
        "Volume": np.ones(n) * 1_000_000,
    }, index=dates)
    df.index.name = "Date"

    try:
        validate_ohlcv(df, label="short_test")
        raise AssertionError("Expected ValueError for short series")
    except ValueError as e:
        assert "252" in str(e) or "bars" in str(e).lower(), (
            f"Error should mention minimum bar count: {e}"
        )


# ---------------------------------------------------------------------------
# Test 6: load_earnings_csv computes surprise correctly
# ---------------------------------------------------------------------------

def test_load_earnings_computes_surprise():
    """load_earnings_csv returns correct EPS surprise fractions."""
    earnings = load_earnings_csv(io.StringIO(EARNINGS_CSV))

    assert isinstance(earnings, pd.Series)
    assert isinstance(earnings.index, pd.DatetimeIndex)

    # First row: actual=4.99, estimate=4.54 → surprise = (4.99-4.54)/4.54
    expected_surprise = (4.99 - 4.54) / 4.54
    actual_surprise = earnings.iloc[0]
    assert abs(actual_surprise - expected_surprise) < 1e-6, (
        f"Surprise mismatch: expected {expected_surprise:.6f}, got {actual_surprise:.6f}"
    )

    # All surprises should be positive for these AAPL beats
    assert all(earnings > 0), "All AAPL beats should yield positive surprises"

    # Check second row: actual=2.55, estimate=2.26
    expected2 = (2.55 - 2.26) / 2.26
    assert abs(earnings.iloc[1] - expected2) < 1e-6


# ---------------------------------------------------------------------------
# Test 7: align_data_and_earnings shifts non-trading dates to next bar
# ---------------------------------------------------------------------------

def test_align_shifts_earnings_to_next_bar():
    """Earnings on a non-trading day are mapped to the next available trading day."""
    # Build a simple OHLCV with known trading days (Mon–Fri, no holidays)
    dates = pd.bdate_range("2020-01-02", periods=20)
    n = len(dates)
    df = pd.DataFrame({
        "Open":   np.ones(n) * 100,
        "High":   np.ones(n) * 101,
        "Low":    np.ones(n) * 99,
        "Close":  np.ones(n) * 100,
        "Volume": np.ones(n) * 1_000_000,
    }, index=dates)
    df.index.name = "Date"

    # Earnings announced on a Saturday (2020-01-04) — a non-trading day.
    # The next trading day is 2020-01-06 (Monday).
    saturday = pd.Timestamp("2020-01-04")
    earnings = pd.Series({saturday: 0.10}, name="earnings_surprise")

    _, aligned = align_data_and_earnings(df, earnings)

    # Saturday should NOT be in the aligned index
    assert saturday not in aligned.index, "Saturday must not appear in trading-day index"

    # Signal must land on 2020-01-06 (next Monday)
    monday = pd.Timestamp("2020-01-06")
    assert monday in aligned.index, "Monday 2020-01-06 must be in trading days"
    assert abs(aligned[monday] - 0.10) < 1e-9, (
        f"Surprise should be 0.10 on Monday, got {aligned[monday]}"
    )

    # Non-event days should be exactly 0.0
    non_event_days = aligned[aligned.index != monday]
    assert (non_event_days == 0.0).all(), "Non-event trading days must be 0.0"


# ---------------------------------------------------------------------------
# Test 8: quick_summary runs without error
# ---------------------------------------------------------------------------

def test_quick_summary_runs_without_error():
    """quick_summary prints to stdout without raising any exception."""
    df = load_ohlcv_csv(io.StringIO(STOOQ_CSV))
    # Should not raise — output goes to stdout which we don't capture here
    quick_summary(df, label="test_summary")


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("\nReal Data Ingestion: CSV loaders and validation")
    print("=" * 55)

    results = [
        run_test("load Stooq format (columns + DatetimeIndex)", test_load_stooq_format),
        run_test("load Yahoo format (Adj Close ignored)", test_load_yahoo_format),
        run_test("load Investing.com format (Price=Close, no Vol)", test_load_investing_format),
        run_test("validate catches High < Close", test_validate_catches_high_below_close),
        run_test("validate catches short series (< 252 bars)", test_validate_catches_short_series),
        run_test("earnings CSV: surprise fraction computed correctly", test_load_earnings_computes_surprise),
        run_test("align shifts weekend announcement to next trading day", test_align_shifts_earnings_to_next_bar),
        run_test("quick_summary runs without error", test_quick_summary_runs_without_error),
    ]

    print()
    n_pass = sum(results)
    n_fail = len(results) - n_pass
    print(
        f"  {n_pass}/{len(results)} passed"
        + (" — all green" if n_fail == 0 else f" — {n_fail} FAILED")
    )
    sys.exit(0 if n_fail == 0 else 1)
