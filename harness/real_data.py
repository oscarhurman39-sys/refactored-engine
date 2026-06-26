"""
Real data ingestion — bringing actual market data into the harness.

Yahoo Finance is blocked in this execution environment. This module
provides the bridge: standardized CSV loaders that accept data from any
free source and return DataFrames compatible with every bot and the
backtest engine.

FREE SOURCES FOR OHLCV DATA (no API key required):
  Stooq (stooq.com/q/d/l/?s=AAPL.US&d1=20100101&d2=20241231&i=d)
    — downloadable CSV, works for stocks and ETFs
  Yahoo Finance (finance.yahoo.com → History → Download)
    — manual export to CSV (no Python API needed, just download)
  Investing.com → download historical data → CSV
    — works for forex, commodities, indices, stocks

FREE SOURCES FOR EARNINGS DATA:
  Macrotrends (macrotrends.net/stocks/charts/AAPL/apple/eps-earnings-per-share-diluted)
    — copy-paste quarterly EPS actuals into a spreadsheet
  EODHD free tier (eodhd.com)
    — fundamentals API, 20 API calls/day free, includes EPS estimates vs actuals
  Wisesheets / Simplywall.st (manual export)

RECOMMENDED PATH FOR GOLD (XAU/USD) SPECIFICALLY:
  OHLCV: stooq.com/q/d/l/?s=xauusd&d1=20100101&d2=20241231&i=d
    (gold/USD spot, daily, free download)
  Or: investing.com search "Gold Futures" → Historical Data → Download CSV
  Surprises: World Gold Council publishes quarterly demand/supply data;
    treat large supply-demand imbalances as "earnings surprises" for gold.

RECOMMENDED PATH FOR AUD/USD:
  OHLCV: stooq.com/q/d/l/?s=audusd&d1=20100101&d2=20241231&i=d
  Surprises: RBA interest rate decisions (surprise = actual - expected),
    Australian employment data surprises. Source: investing.com → calendar.
"""

from __future__ import annotations

import io
import math
import sys
from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# OHLCV loader
# ---------------------------------------------------------------------------

def load_ohlcv_csv(
    path: Union[str, Path, io.StringIO],
    date_col: str = "Date",
    open_col: str = "Open",
    high_col: str = "High",
    low_col: str = "Low",
    close_col: str = "Close",
    volume_col: Union[str, None] = "Volume",
    date_format: Union[str, None] = None,
) -> pd.DataFrame:
    """
    Load OHLCV from any CSV file and return a harness-compatible DataFrame.

    Handles:
    - Stooq format (Date, Open, High, Low, Close, Volume)
    - Yahoo Finance download format (Date, Open, High, Low, Close, Adj Close, Volume)
    - Investing.com format (Date, Price, Open, High, Low, Change, Change %)
      [for investing.com: Price=Close, no standard Volume column]
    - Custom column names via parameters

    The function strips leading/trailing whitespace and commas from all string
    values (Investing.com wraps numbers in quotes), then casts to float.

    Parameters
    ----------
    path : str, Path, or io.StringIO
        Path to the CSV file, or an in-memory StringIO object (useful for
        testing or piping data without writing to disk).
    date_col : str
        Name of the date column in the CSV. Default "Date".
    open_col : str
        Name of the Open column. Default "Open".
    high_col : str
        Name of the High column. Default "High".
    low_col : str
        Name of the Low column. Default "Low".
    close_col : str
        Name of the Close column. Default "Close".
        For Investing.com data where the close price is labelled "Price",
        pass close_col="Price".
    volume_col : str or None
        Name of the Volume column. Pass None if the source has no volume
        (e.g. some Investing.com pages). A synthetic zero column is added
        so downstream code that references df["Volume"] does not break.
    date_format : str or None
        strftime format string for parsing dates (e.g. "%b %d %Y" for
        Investing.com's "Jan 02 2020" format). If None, pandas infers the
        format automatically — which works for ISO dates from Stooq/Yahoo.

    Returns
    -------
    pd.DataFrame
        Columns: Open, High, Low, Close, Volume
        Index: DatetimeIndex named "Date", sorted ascending.

    Raises
    ------
    ValueError
        With a clear message if any required column is missing from the CSV.

    Examples
    --------
    Load a Stooq CSV (default column names):

        df = load_ohlcv_csv("xauusd_daily.csv")

    Load an Investing.com CSV (Price = Close, no Volume, date needs format):

        df = load_ohlcv_csv(
            "gold_futures_investing.csv",
            close_col="Price",
            volume_col=None,
            date_format="%b %d %Y",
        )
    """
    if isinstance(path, (str, Path)):
        raw = pd.read_csv(path)
    else:
        # io.StringIO or file-like — read directly
        raw = pd.read_csv(path)

    # Strip column name whitespace (some CSV exports add leading spaces)
    raw.columns = [c.strip() for c in raw.columns]

    # --- Validate required columns are present ---------------------------------
    required = {date_col: "date", open_col: "Open", high_col: "High",
                low_col: "Low", close_col: "Close"}
    missing = [v for k, v in required.items() if k not in raw.columns]
    if missing:
        raise ValueError(
            f"Required columns not found in CSV: {missing}. "
            f"CSV has columns: {list(raw.columns)}. "
            f"Use the col parameters to map your column names."
        )

    # --- Parse dates -----------------------------------------------------------
    if date_format is not None:
        dates = pd.to_datetime(raw[date_col].astype(str).str.strip(),
                               format=date_format)
    else:
        dates = pd.to_datetime(raw[date_col].astype(str).str.strip())

    # --- Helper: clean a column that may be a quoted string -------------------
    def _clean_numeric(col_name: str) -> pd.Series:
        """Strip quotes, commas, percent signs, then cast to float."""
        s = raw[col_name].astype(str).str.strip().str.replace(r'[",]', '', regex=True)
        # Investing.com sometimes appends a percent sign; remove it
        s = s.str.replace('%', '', regex=False)
        return pd.to_numeric(s, errors='coerce')

    df = pd.DataFrame({
        "Open":  _clean_numeric(open_col).values,
        "High":  _clean_numeric(high_col).values,
        "Low":   _clean_numeric(low_col).values,
        "Close": _clean_numeric(close_col).values,
    }, index=dates)

    # --- Volume (optional) ----------------------------------------------------
    if volume_col is not None and volume_col in raw.columns:
        df["Volume"] = _clean_numeric(volume_col).values
    else:
        # Fill with zeros so downstream code referencing df["Volume"] works
        df["Volume"] = 0.0

    df.index.name = "Date"
    df = df.sort_index()

    return df


# ---------------------------------------------------------------------------
# Earnings loader
# ---------------------------------------------------------------------------

def load_earnings_csv(
    path: Union[str, Path, io.StringIO],
    date_col: str = "Date",
    actual_col: str = "EPS_Actual",
    estimate_col: str = "EPS_Estimate",
    date_format: Union[str, None] = None,
) -> pd.Series:
    """
    Load earnings surprise data and return a pd.Series of surprise fractions.

    The surprise fraction is defined as:

        surprise = (actual - estimate) / abs(estimate)

    This is the standard normalisation used in PEAD research (e.g. Bernard &
    Thomas 1989). A +10% surprise means the company beat estimates by 10% of
    the absolute estimate value.

    Edge cases:
    - Where estimate is zero or NaN, surprise is set to 0.0.
    - Where actual is NaN, the row is dropped.

    Parameters
    ----------
    path : str, Path, or io.StringIO
        Path to the CSV file, or an in-memory StringIO object.
    date_col : str
        Name of the date column. Default "Date".
    actual_col : str
        Name of the actual EPS column. Default "EPS_Actual".
    estimate_col : str
        Name of the estimate EPS column. Default "EPS_Estimate".
    date_format : str or None
        strftime format string for parsing dates. None = auto-infer.

    Returns
    -------
    pd.Series
        Index: DatetimeIndex of announcement dates (quarterly cadence).
        Values: surprise fractions, e.g. 0.10 = beat by 10%.
        Name: "earnings_surprise".

    Notes
    -----
    This Series can be passed directly to bot4_pead.signal() as the
    `earnings` parameter, replacing the synthetic events:

        from harness.real_data import load_earnings_csv, align_data_and_earnings
        from bots import bot4_pead

        earnings_raw = load_earnings_csv("aapl_earnings.csv")
        ohlcv, earnings = align_data_and_earnings(ohlcv, earnings_raw)
        signals = bot4_pead.signal(ohlcv, earnings=earnings)

    Raises
    ------
    ValueError
        If required columns are missing from the CSV.
    """
    if isinstance(path, (str, Path)):
        raw = pd.read_csv(path)
    else:
        raw = pd.read_csv(path)

    raw.columns = [c.strip() for c in raw.columns]

    missing = [c for c in [date_col, actual_col, estimate_col] if c not in raw.columns]
    if missing:
        raise ValueError(
            f"Required columns not found: {missing}. "
            f"CSV has columns: {list(raw.columns)}."
        )

    if date_format is not None:
        dates = pd.to_datetime(raw[date_col].astype(str).str.strip(),
                               format=date_format)
    else:
        dates = pd.to_datetime(raw[date_col].astype(str).str.strip())

    actual   = pd.to_numeric(raw[actual_col],   errors='coerce')
    estimate = pd.to_numeric(raw[estimate_col], errors='coerce')

    # Surprise fraction — safe division (use .values to avoid index misalignment)
    actual_vals   = actual.values
    estimate_vals = estimate.values
    denom = np.abs(estimate_vals)
    surprise = np.where(
        (denom == 0) | np.isnan(denom) | np.isnan(actual_vals),
        0.0,
        (actual_vals - estimate_vals) / denom,
    )

    s = pd.Series(surprise, index=dates.values, name="earnings_surprise", dtype=float)
    # Drop rows where actual was NaN (unknown result)
    s = s[~np.isnan(actual_vals)]
    s = s.sort_index()
    return s


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_ohlcv(df: pd.DataFrame, label: str = "data") -> None:
    """
    Sanity-check an OHLCV DataFrame. Raises ValueError with a clear message if:

    - Any of Open, High, Low, Close has NaN values.
      (Suggestion: use df.ffill(limit=5) to forward-fill small gaps first.)
    - High < max(Open, Close) for any bar — internal inconsistency.
    - Low > min(Open, Close) for any bar — internal inconsistency.
    - Close <= 0 for any bar — likely a data error or stock halting.
    - Fewer than 252 bars — less than one full trading year of data; results
      will be unreliable and Gate 4 will reject the backtest anyway.
    - Index is not monotonically increasing — suggests duplicate or
      out-of-order dates (e.g. from concatenating two downloads).

    Parameters
    ----------
    df : pd.DataFrame
        OHLCV DataFrame, typically from load_ohlcv_csv().
    label : str
        Descriptive name used in error messages (e.g. the file path).

    Raises
    ------
    ValueError
        On any failed check. The message explains what failed and, where
        applicable, suggests a fix.

    Notes
    -----
    All checks are independent; the function raises on the first failure
    encountered so the message is focused and actionable.
    """
    required_cols = ["Open", "High", "Low", "Close"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(
                f"[{label}] Missing required column '{col}'. "
                f"Found columns: {list(df.columns)}"
            )

    # NaN check
    nan_counts = {c: int(df[c].isna().sum()) for c in required_cols}
    bad_nan = {c: n for c, n in nan_counts.items() if n > 0}
    if bad_nan:
        raise ValueError(
            f"[{label}] NaN values found in OHLC columns: {bad_nan}. "
            f"Tip: forward-fill small gaps with df.ffill(limit=5) before validation."
        )

    # High/Low internal consistency
    ohlc = df[["Open", "High", "Low", "Close"]]
    high_violations = (df["High"] < df[["Open", "Close"]].max(axis=1)).sum()
    if high_violations > 0:
        raise ValueError(
            f"[{label}] {high_violations} bar(s) where High < max(Open, Close). "
            f"This indicates corrupted or mis-mapped data."
        )

    low_violations = (df["Low"] > df[["Open", "Close"]].min(axis=1)).sum()
    if low_violations > 0:
        raise ValueError(
            f"[{label}] {low_violations} bar(s) where Low > min(Open, Close). "
            f"This indicates corrupted or mis-mapped data."
        )

    # Non-positive close
    non_positive = (df["Close"] <= 0).sum()
    if non_positive > 0:
        raise ValueError(
            f"[{label}] {non_positive} bar(s) with Close <= 0. "
            f"Check for delisted or halted periods."
        )

    # Minimum length (~1 year of trading days)
    min_bars = 252
    if len(df) < min_bars:
        raise ValueError(
            f"[{label}] Only {len(df)} bars — need at least {min_bars} (~1 year). "
            f"The honesty gate requires at least 2 years; extend your date range."
        )

    # Monotonically increasing index
    if not df.index.is_monotonic_increasing:
        raise ValueError(
            f"[{label}] DatetimeIndex is not monotonically increasing. "
            f"Sort with df.sort_index() and remove duplicates with "
            f"df[~df.index.duplicated(keep='first')]."
        )


# ---------------------------------------------------------------------------
# Alignment
# ---------------------------------------------------------------------------

def align_data_and_earnings(
    ohlcv: pd.DataFrame,
    earnings: pd.Series,
    forward_fill_limit: int = 3,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Align OHLCV and earnings Series to the same DatetimeIndex.

    Earnings announcements often happen after market close — the price reaction
    appears the next morning. This function shifts each announcement date to the
    next available trading day so the PEAD signal fires at the open of the day
    *after* the announcement, matching how bot4_pead.signal() works.

    Algorithm:
    1. For each earnings date, find the next date in ohlcv.index that is
       >= the earnings date. If the earnings date falls on a trading day, it
       maps to itself (same day signal, engine lags by 1 → next open).
    2. Re-index earnings onto ohlcv.index; fill NaN with 0.0 (no event).
    3. If two announcements map to the same trading day (rare), sum the
       surprises (both events fire on the same bar).

    Parameters
    ----------
    ohlcv : pd.DataFrame
        OHLCV DataFrame from load_ohlcv_csv(). Must have a DatetimeIndex.
    earnings : pd.Series
        Earnings surprise Series from load_earnings_csv(). DatetimeIndex.
    forward_fill_limit : int
        Not used for filling (earnings gaps stay 0.0). Kept as a parameter
        for API consistency and potential future use.

    Returns
    -------
    (ohlcv_aligned, earnings_aligned) : tuple of (pd.DataFrame, pd.Series)
        ohlcv_aligned  — same OHLCV, unchanged.
        earnings_aligned — pd.Series reindexed to ohlcv.index, NaN → 0.0.
                           Values on non-announcement days are exactly 0.0.

    Notes
    -----
    After alignment, pass both to bot4_pead.signal():

        signals = bot4_pead.signal(ohlcv_aligned, earnings=earnings_aligned)
    """
    trading_days = ohlcv.index

    # Map each earnings date to the nearest trading day >= that date
    shifted_earnings: dict[pd.Timestamp, float] = {}
    for date, surprise in earnings.items():
        # Find index of first trading day >= date
        pos = trading_days.searchsorted(date, side='left')
        if pos < len(trading_days):
            mapped_date = trading_days[pos]
            # If two announcements map to the same day, sum them
            shifted_earnings[mapped_date] = shifted_earnings.get(mapped_date, 0.0) + surprise

    # Build aligned series
    earnings_aligned = pd.Series(0.0, index=trading_days, name="earnings_surprise")
    for date, surprise in shifted_earnings.items():
        earnings_aligned[date] = surprise

    return ohlcv, earnings_aligned


# ---------------------------------------------------------------------------
# Quick summary
# ---------------------------------------------------------------------------

def quick_summary(df: pd.DataFrame, label: str = "data") -> None:
    """
    Print a one-screen summary of an OHLCV DataFrame.

    Output covers:
    - Date range and bar count
    - Price range (min and max of Close)
    - Annualized return and annualized volatility (from daily close pct_change)
    - Number of NaN bars across all OHLC columns
    - Whether the DataFrame passes validate_ohlcv()

    Parameters
    ----------
    df : pd.DataFrame
        OHLCV DataFrame, typically from load_ohlcv_csv().
    label : str
        Descriptive name printed in the header (e.g. the file path).
    """
    print(f"\n{'=' * 60}")
    print(f"  Summary: {label}")
    print(f"{'=' * 60}")

    if df.empty:
        print("  (empty DataFrame)")
        return

    n_bars = len(df)
    date_start = df.index[0].date()
    date_end   = df.index[-1].date()
    years = n_bars / 252.0

    print(f"  Date range : {date_start} → {date_end}  ({n_bars} bars, {years:.1f}y)")

    if "Close" in df.columns:
        close = df["Close"].dropna()
        if len(close) > 0:
            price_min = close.min()
            price_max = close.max()
            print(f"  Price range: {price_min:.4g} – {price_max:.4g}")

            daily_ret = close.pct_change().dropna()
            if len(daily_ret) > 1:
                ann_return = (close.iloc[-1] / close.iloc[0]) ** (252 / max(n_bars, 1)) - 1
                ann_vol    = daily_ret.std() * math.sqrt(252)
                print(f"  Ann. return: {ann_return:+.1%}")
                print(f"  Ann. vol   : {ann_vol:.1%}")

    ohlc_cols = [c for c in ["Open", "High", "Low", "Close"] if c in df.columns]
    total_nan = int(df[ohlc_cols].isna().sum().sum())
    print(f"  NaN bars   : {total_nan}")

    try:
        validate_ohlcv(df, label=label)
        print(f"  Validation : PASSED")
    except ValueError as e:
        print(f"  Validation : FAILED — {e}")

    print(f"{'=' * 60}")


# ---------------------------------------------------------------------------
# Usage example (run as a script to test your CSV files)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python -m harness.real_data path/to/ohlcv.csv [path/to/earnings.csv]")
        print("\nThis will validate your data and print a summary.")
        sys.exit(0)

    ohlcv = load_ohlcv_csv(sys.argv[1])
    validate_ohlcv(ohlcv, label=sys.argv[1])
    quick_summary(ohlcv, label=sys.argv[1])

    if len(sys.argv) >= 3:
        earnings = load_earnings_csv(sys.argv[2])
        ohlcv, earnings = align_data_and_earnings(ohlcv, earnings)
        n_events = int((earnings != 0).sum())
        print(f"\n  Earnings events: {n_events} ({n_events/len(ohlcv)*252:.1f}/year)")
        non_zero = earnings[earnings != 0]
        if len(non_zero) > 0:
            print(f"  Surprise range:  {non_zero.min():.1%} to {non_zero.max():.1%}")
        print("\n  Ready for bot4_pead.signal(ohlcv, earnings=earnings)")
