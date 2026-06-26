"""
Bot 6 — Statistical Arbitrage (pairs / spread trading).

Takes two OHLCV DataFrames and trades the mean-reverting spread between them.

Spread = log(price_A) - hedge_ratio * log(price_B) - intercept
Z-score = (spread - rolling_mean) / rolling_std

Entry: long spread (long A, short B) when z < -entry_z
        short spread (short A, long B) when z > +entry_z
Exit:  when |z| < exit_z

Signal returned is for asset A only (the 'lead' leg). The caller must run
two separate backtests (one per leg) or use the helper run_pairs_backtest().

This strategy only has edge when A and B are genuinely co-integrated.
On independent GBM assets it will lose to transaction costs. On
generate_cointegrated_pair() assets it has genuine mean-reverting spread
to exploit.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from harness.engine import Backtest, BacktestResult
from harness.costs import CostModel, DEFAULT_COST


WINDOW_RANGE = [30, 60, 120]
ENTRY_Z_RANGE = [1.5, 2.0, 2.5]

_RISK_FREE = 0.05  # 5% annual — matches harness/metrics.py

# Number of bars used to fit the OLS hedge ratio (walk-forward guard)
_OLS_TRAIN_BARS = 252


def spread_zscore(
    data_a: pd.DataFrame,
    data_b: pd.DataFrame,
    window: int = 60,
) -> tuple[pd.Series, float]:
    """
    Compute z-scored spread and OLS hedge ratio.

    Hedge ratio estimated by OLS on the first _OLS_TRAIN_BARS bars:
        log(A) ~ slope * log(B) + intercept
    Spread on all bars:
        S_t = log(A_t) - slope * log(B_t) - intercept
    Z-score:
        z_t = (S_t - rolling_mean(window)) / rolling_std(window)

    Using a fixed OLS on the first 252 bars avoids lookahead in the hedge
    ratio itself; the rolling z-score uses only past spread values.

    Returns
    -------
    (zscore_series, hedge_ratio)
        zscore_series : pd.Series aligned to the intersection of both indexes
        hedge_ratio   : float (OLS slope)
    """
    # Align to common index
    idx = data_a.index.intersection(data_b.index)
    log_a = np.log(data_a.loc[idx, "Close"])
    log_b = np.log(data_b.loc[idx, "Close"])

    # Fit OLS on first _OLS_TRAIN_BARS bars only
    n_train = min(_OLS_TRAIN_BARS, len(log_a) // 2)
    log_a_train = log_a.iloc[:n_train].values
    log_b_train = log_b.iloc[:n_train].values

    # np.polyfit(x, y, 1) → [slope, intercept] for y = slope*x + intercept
    coeffs = np.polyfit(log_b_train, log_a_train, 1)
    slope, intercept = float(coeffs[0]), float(coeffs[1])

    # Spread on all bars using fixed coefficients
    spread = log_a - slope * log_b - intercept

    # Rolling z-score (no lookahead — rolling uses only past values)
    roll_mean = spread.rolling(window).mean()
    roll_std = spread.rolling(window).std()
    zscore = (spread - roll_mean) / roll_std.replace(0.0, np.nan)

    return zscore, slope


def signal_a(
    data_a: pd.DataFrame,
    data_b: pd.DataFrame,
    window: int = 60,
    entry_z: float = 2.0,
    exit_z: float = 0.5,
) -> pd.Series:
    """
    Signal for the A leg of the pair.

    State machine:
        FLAT → LONG_SPREAD  when z < -entry_z  (long A, short B)
        FLAT → SHORT_SPREAD when z > +entry_z  (short A, long B)
        LONG_SPREAD  → FLAT when z > -exit_z   (spread reverted)
        SHORT_SPREAD → FLAT when z < +exit_z   (spread reverted)

    Returns
    -------
    pd.Series in {-1.0, 0.0, +1.0} for the A leg.
        +1 = long spread  (buy A, sell B — spread expected to rise)
        -1 = short spread (sell A, buy B — spread expected to fall)
         0 = flat
    """
    zscore, _ = spread_zscore(data_a, data_b, window=window)

    idx = zscore.index
    n = len(idx)
    sig = np.zeros(n)

    # States
    FLAT = 0
    LONG_SPREAD = 1
    SHORT_SPREAD = -1

    state = FLAT

    for i in range(n):
        z = zscore.iloc[i]
        if np.isnan(z):
            sig[i] = 0.0
            continue

        if state == FLAT:
            if z < -entry_z:
                state = LONG_SPREAD
            elif z > entry_z:
                state = SHORT_SPREAD
        elif state == LONG_SPREAD:
            # Exit when spread has sufficiently reverted toward zero
            if z > -exit_z:
                state = FLAT
        elif state == SHORT_SPREAD:
            # Exit when spread has sufficiently reverted toward zero
            if z < exit_z:
                state = FLAT

        sig[i] = float(state)

    return pd.Series(sig, index=idx)


def signal_b(
    data_a: pd.DataFrame,
    data_b: pd.DataFrame,
    window: int = 60,
    entry_z: float = 2.0,
    exit_z: float = 0.5,
) -> pd.Series:
    """Signal for B leg — opposite of A leg."""
    return -signal_a(data_a, data_b, window, entry_z, exit_z)


def _combined_metrics(ret_a: pd.Series, ret_b: pd.Series) -> dict:
    """
    Compute combined metrics from the average of two leg daily returns.
    """
    # Align indexes
    idx = ret_a.index.intersection(ret_b.index)
    combined = (ret_a.loc[idx] + ret_b.loc[idx]) / 2.0

    ann_factor = 252
    rf_daily = (1 + _RISK_FREE) ** (1.0 / ann_factor) - 1
    excess = combined - rf_daily
    std_r = combined.std()
    sharpe = (excess.mean() / std_r * np.sqrt(ann_factor)) if std_r > 0 else 0.0

    # CAGR from equity curve — divide by starting value, not 1.0
    equity = (1 + combined).cumprod()
    n_years = len(combined) / ann_factor
    cagr = float((equity.iloc[-1] / equity.iloc[0]) ** (1.0 / n_years) - 1) if n_years > 0 else 0.0

    # Max drawdown
    roll_max = equity.cummax()
    drawdown = (equity - roll_max) / roll_max
    max_dd = float(drawdown.min())

    return {
        "sharpe": float(sharpe),
        "cagr": float(cagr),
        "max_drawdown": float(max_dd),
    }


def run_pairs_backtest(
    data_a: pd.DataFrame,
    data_b: pd.DataFrame,
    cost_model: CostModel = DEFAULT_COST,
    window: int = 60,
    entry_z: float = 2.0,
    exit_z: float = 0.5,
    label: str = "Pairs",
) -> tuple[BacktestResult, BacktestResult, dict]:
    """
    Run both legs and return (result_a, result_b, combined_metrics_dict).

    Combined PnL = (result_a.daily_returns_net + result_b.daily_returns_net) / 2.
    Combined Sharpe computed from combined daily returns.

    Returns
    -------
    (result_a, result_b, combined_metrics)
        result_a        : BacktestResult for the A leg
        result_b        : BacktestResult for the B leg
        combined_metrics: dict with keys sharpe, cagr, max_drawdown
    """
    # Align both DataFrames to the same index before running
    idx = data_a.index.intersection(data_b.index)
    data_a_aligned = data_a.loc[idx]
    data_b_aligned = data_b.loc[idx]

    def _strat_a(d):
        return signal_a(data_a_aligned, data_b_aligned, window=window,
                        entry_z=entry_z, exit_z=exit_z)

    def _strat_b(d):
        return signal_b(data_a_aligned, data_b_aligned, window=window,
                        entry_z=entry_z, exit_z=exit_z)

    result_a = Backtest(data_a_aligned, _strat_a, cost_model=cost_model,
                        label=f"{label}_A").run()
    result_b = Backtest(data_b_aligned, _strat_b, cost_model=cost_model,
                        label=f"{label}_B").run()

    comb = _combined_metrics(result_a.daily_returns_net, result_b.daily_returns_net)

    return result_a, result_b, comb


def sweep(
    data_a: pd.DataFrame,
    data_b: pd.DataFrame,
    cost_model: CostModel = DEFAULT_COST,
) -> pd.DataFrame:
    """
    Sweep over (window, entry_z) grid.

    window in [30, 60, 120], entry_z in [1.5, 2.0, 2.5].
    exit_z is fixed at 0.5 throughout.

    Returns
    -------
    pd.DataFrame  columns: window, entry_z, Sharpe, CAGR, MaxDD, NumTrades
        Sharpe and other metrics are the COMBINED (averaged) metrics.
        NumTrades is from leg A (representative).
    """
    rows = []
    for win in WINDOW_RANGE:
        for ez in ENTRY_Z_RANGE:
            result_a, _, comb = run_pairs_backtest(
                data_a, data_b,
                cost_model=cost_model,
                window=win,
                entry_z=ez,
                exit_z=0.5,
                label=f"Pairs({win},{ez})",
            )
            rows.append({
                "window":    win,
                "entry_z":   ez,
                "Sharpe":    round(comb["sharpe"], 3),
                "CAGR":      round(comb["cagr"], 4),
                "MaxDD":     round(comb["max_drawdown"], 4),
                "NumTrades": int(result_a.metrics["num_trades"]),
            })

    return pd.DataFrame(rows)
