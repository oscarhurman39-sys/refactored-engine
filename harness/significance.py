"""
Statistical significance testing for strategy returns.

Two complementary tests:

1. permutation_pvalue(positions, market_returns, n_iter=1000)
   -------------------------------------------------------
   The CORRECT permutation test for a trading strategy.

   Null hypothesis: the strategy's timing of positions is irrelevant —
   random position timing applied to the same market returns would produce
   the same or better Sharpe.

   Method: shuffle the POSITIONS series (not returns) n_iter times,
   apply each shuffled position sequence to the actual market returns,
   compute Sharpe on each, build a null distribution. p-value = fraction
   of null Sharpes ≥ the observed Sharpe.

   Why position permutation (not return permutation)?
   --------------------------------------------------
   Shuffling returns preserves the mean and standard deviation exactly,
   so the Sharpe is IDENTICAL for every permutation — a degenerate test.
   Shuffling positions while keeping market returns fixed tests the actual
   question: does the *timing* of the strategy's entries and exits add
   value, or would random timing do just as well?

2. bootstrap_sharpe_ci(strategy_returns, n_iter=1000, ci=0.95)
   --------------------------------------------------------------
   Resamples daily returns WITH REPLACEMENT (changing sample composition,
   not just order). Returns the (lower, upper) confidence interval on Sharpe.
   Useful for quantifying uncertainty: Sharpe=0.4 with CI [0.1, 0.7] is very
   different from Sharpe=0.4 with CI [0.35, 0.45].
"""

from __future__ import annotations

import numpy as np
import pandas as pd


TRADING_DAYS = 252


def _sharpe(returns: np.ndarray, risk_free_rate: float = 0.05) -> float:
    """Annualised Sharpe from a daily-return array."""
    rf_daily = (1 + risk_free_rate) ** (1 / TRADING_DAYS) - 1
    excess = returns - rf_daily
    std = excess.std()
    if std == 0 or np.isnan(std):
        return float("nan")
    return float(excess.mean() / std * np.sqrt(TRADING_DAYS))


# ---------------------------------------------------------------------------
# Position permutation test
# ---------------------------------------------------------------------------

def permutation_pvalue(
    positions: pd.Series,
    market_returns: pd.Series,
    n_iter: int = 1000,
    risk_free_rate: float = 0.05,
    seed: int = 0,
) -> dict:
    """
    Permutation test: does position TIMING produce better Sharpe than chance?

    Shuffles the strategy positions n_iter times and applies each shuffled
    sequence to the actual market returns. Tests whether the observed Sharpe
    is distinguishable from a random-timing null.

    Parameters
    ----------
    positions : pd.Series
        Strategy positions (already 1-bar-lagged by the engine). Values in
        {-1, 0, 1}. Pass result.positions from a BacktestResult.
    market_returns : pd.Series
        Raw close-to-close returns of the underlying asset (no strategy
        applied). Pass close.pct_change() for the same data used in the
        backtest. Must overlap with positions.index.
    n_iter : int
        Number of position shuffles. 1000 is standard.
    risk_free_rate : float
        Annual risk-free rate for Sharpe.
    seed : int
        RNG seed for reproducibility.

    Returns
    -------
    dict with keys:
        observed_sharpe, null_mean, null_std, null_5th_pct,
        null_95th_pct, p_value, significant_at_05, n_iter
    """
    # Align positions and market returns on the common index
    idx = positions.index.intersection(market_returns.index)
    pos = positions.loc[idx].values.copy().astype(float)
    mret = market_returns.loc[idx].values.copy().astype(float)

    # Observed strategy returns: positions applied to market returns
    observed_strategy_rets = pos * mret
    observed_sharpe = _sharpe(observed_strategy_rets, risk_free_rate)

    # Null distribution: shuffle positions, re-apply to market returns
    rng = np.random.default_rng(seed)
    null_sharpes = np.empty(n_iter)
    for i in range(n_iter):
        shuffled_pos = rng.permutation(pos)
        null_rets = shuffled_pos * mret
        null_sharpes[i] = _sharpe(null_rets, risk_free_rate)

    p_value = float((null_sharpes >= observed_sharpe).mean())

    return {
        "observed_sharpe":   observed_sharpe,
        "null_mean":         float(np.nanmean(null_sharpes)),
        "null_std":          float(np.nanstd(null_sharpes)),
        "null_5th_pct":      float(np.nanpercentile(null_sharpes, 5)),
        "null_95th_pct":     float(np.nanpercentile(null_sharpes, 95)),
        "p_value":           p_value,
        "significant_at_05": p_value < 0.05,
        "n_iter":            n_iter,
    }


# ---------------------------------------------------------------------------
# Bootstrap confidence interval on Sharpe
# ---------------------------------------------------------------------------

def bootstrap_sharpe_ci(
    strategy_returns: pd.Series,
    n_iter: int = 1000,
    ci: float = 0.95,
    risk_free_rate: float = 0.05,
    seed: int = 1,
) -> tuple[float, float]:
    """
    Bootstrap confidence interval on the Sharpe ratio.

    Resamples daily returns WITH REPLACEMENT `n_iter` times. Each resample
    has a different composition (some days appear multiple times, others
    not at all), producing a distribution of Sharpe estimates.

    Parameters
    ----------
    strategy_returns : pd.Series
        Daily net returns.
    n_iter : int
        Bootstrap iterations.
    ci : float
        Confidence level (0.95 → 95% CI).
    risk_free_rate : float
    seed : int

    Returns
    -------
    (lower, upper) : tuple of float
    """
    rng = np.random.default_rng(seed)
    ret = strategy_returns.values

    boot_sharpes = np.empty(n_iter)
    for i in range(n_iter):
        sample = rng.choice(ret, size=len(ret), replace=True)
        boot_sharpes[i] = _sharpe(sample, risk_free_rate)

    alpha = (1 - ci) / 2
    lower = float(np.nanpercentile(boot_sharpes, alpha * 100))
    upper = float(np.nanpercentile(boot_sharpes, (1 - alpha) * 100))
    return lower, upper


# ---------------------------------------------------------------------------
# Report printer
# ---------------------------------------------------------------------------

def print_significance_report(
    label: str,
    pvalue_result: dict,
    ci: tuple[float, float] | None = None,
) -> None:
    sig = "SIGNIFICANT" if pvalue_result["significant_at_05"] else "not significant"
    print(f"\n  Permutation test ({pvalue_result['n_iter']} shuffles, position-based):")
    print(f"    Observed Sharpe : {pvalue_result['observed_sharpe']:>8.4f}")
    print(f"    Null mean       : {pvalue_result['null_mean']:>8.4f}  ±  {pvalue_result['null_std']:.4f}")
    print(f"    Null 5th–95th   : [{pvalue_result['null_5th_pct']:.4f}, {pvalue_result['null_95th_pct']:.4f}]")
    print(f"    p-value         : {pvalue_result['p_value']:>8.4f}  →  {sig} at α=0.05")
    if ci is not None:
        print(f"    95% CI on Sharpe: [{ci[0]:.4f}, {ci[1]:.4f}]")
