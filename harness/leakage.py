"""
Look-ahead leakage detection.

assert_no_lookahead(strategy_fn, data, n_trunc=50)
------------------------------------------------------
Runs the strategy twice:
  1. On the full dataset
  2. On the dataset with the last `n_trunc` bars removed

If the strategy is clean (uses only rolling/past-anchored computations),
the signals for the overlapping bars must be bit-for-bit identical.

If the strategy uses any full-sample statistic (e.g. data['Close'].mean(),
data['Close'].std(), sklearn scalers fit on the full window, etc.) the
second run will produce different values for early bars — because removing
future bars changes the full-sample statistic. This test catches that.

Failure mode it does NOT catch
--------------------------------
Strategies that use future-bar PRICES directly (e.g. referencing index t+1
inside the strategy function). The engine's 1-bar signal shift is a backstop
for that case. This test is orthogonal — it targets normalisation leakage.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd


class LeakageError(AssertionError):
    """Raised when look-ahead contamination is detected in a signal series."""


def assert_no_lookahead(
    strategy_fn: Callable[[pd.DataFrame], pd.Series],
    data: pd.DataFrame,
    n_trunc: int = 50,
    tol: float = 1e-9,
    label: str = "",
) -> None:
    """
    Assert that strategy_fn produces identical signals for early bars
    regardless of whether future bars are present in the input.

    Parameters
    ----------
    strategy_fn : callable
        A strategy function data → pd.Series of signals.
    data : pd.DataFrame
        Full OHLCV dataset. Must have at least n_trunc + 50 rows.
    n_trunc : int
        Number of bars to remove from the end for the second run.
    tol : float
        Max allowed absolute difference (floating-point tolerance).
    label : str
        Name used in the error message.

    Raises
    ------
    LeakageError
        If any overlapping signal differs by more than `tol`.
    """
    if len(data) <= n_trunc + 1:
        raise ValueError(
            f"Dataset too short ({len(data)} rows) for leakage test "
            f"(n_trunc={n_trunc})."
        )

    signals_full = strategy_fn(data)
    signals_trunc = strategy_fn(data.iloc[:-n_trunc])

    overlap_index = signals_trunc.index
    full_overlap = signals_full.reindex(overlap_index)

    diff = (full_overlap - signals_trunc).abs()
    max_diff = diff.max()

    if np.isnan(max_diff):
        nan_locs = diff[diff.isna()]
        if len(nan_locs) > 0:
            # NaN differences are acceptable only if BOTH are NaN at the same bar
            both_nan = full_overlap[overlap_index].isna() & signals_trunc.isna()
            unexpected_nan = diff.isna() & ~both_nan
            if unexpected_nan.any():
                raise LeakageError(
                    f"[{label or 'strategy'}] NaN mismatch in signal overlap — "
                    f"possible normalisation issue at: {unexpected_nan[unexpected_nan].index[:3].tolist()}"
                )
        return

    if max_diff > tol:
        leaky_bars = diff[diff > tol].sort_values(ascending=False)
        first_date = leaky_bars.index[0]
        raise LeakageError(
            f"[{label or 'strategy'}] Look-ahead contamination detected.\n"
            f"  {len(leaky_bars)} bar(s) differ when future data is removed.\n"
            f"  Worst offender: {first_date} | diff = {leaky_bars.iloc[0]:.2e}\n"
            f"  Likely cause: full-sample normalisation (mean/std over entire "
            f"series) or a fit on all data before signal generation.\n"
            f"  Fix: use rolling statistics or fit only on a training window."
        )


# ---------------------------------------------------------------------------
# Normalisation auditor (heuristic helper)
# ---------------------------------------------------------------------------

def audit_normalization(
    series: pd.Series,
    label: str = "indicator",
    tail_frac: float = 0.10,
) -> dict:
    """
    Heuristic check: does this series look like it was normalised with
    full-sample statistics?

    Compares the variance of the last `tail_frac` of the series to the
    overall variance. If they are suspiciously close, the series may have
    been centred/scaled using the whole dataset (which includes future bars
    for any bar in the first portion).

    This is a heuristic, not a proof. Use assert_no_lookahead for a
    definitive check.

    Returns
    -------
    dict with keys: label, tail_var, full_var, ratio, suspicious
    """
    n = len(series)
    tail_n = max(1, int(n * tail_frac))
    tail_var = float(series.iloc[-tail_n:].var())
    full_var = float(series.var())

    # A rolling-normalised indicator's tail variance should differ from the
    # overall variance. If tail_var ≈ full_var, the whole series has a
    # stationary spread — consistent with full-sample normalisation.
    ratio = tail_var / full_var if full_var > 0 else float("nan")

    # Full-sample z-score normalization always produces std == 1.0 (to
    # floating-point precision) because it divides by the full-dataset std.
    # Rolling z-scores produce std != 1.0 overall (each window is unit-std
    # within itself, but across windows the distribution differs).
    # Flag if the series std is suspiciously close to 1.0.
    full_std = float(series.std())
    suspicious = abs(full_std - 1.0) < 0.05

    return {
        "label": label,
        "tail_var": tail_var,
        "full_var": full_var,
        "ratio": ratio,
        "full_std": full_std,
        "suspicious": suspicious,
    }
