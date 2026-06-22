"""
Multi-asset robustness runner.

A strategy that only "works" on one asset is almost certainly overfit to
that asset's specific noise path. A genuine edge should appear (to varying
degrees) across assets with different return and volatility characteristics.

Since Yahoo Finance is blocked by network policy, each asset is modelled as
a synthetic GBM series with parameters reflecting the asset class. The
labels are illustrative — results should not be treated as real SPY/QQQ/etc.
data. All outputs are labelled SYNTHETIC.

Asset parameters chosen to reflect rough long-run empirical characteristics:
  SPY  — US large-cap equities: moderate drift, moderate vol
  QQQ  — US tech: higher drift, higher vol
  TLT  — Long Treasury bonds: low drift, low vol
  GLD  — Gold: low drift, moderate vol
  XLF  — Financials: moderate drift, higher vol (cyclical)
  XLE  — Energy: moderate drift, high vol (commodity-driven)
  XLV  — Healthcare: moderate drift, lower vol (defensive)
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from .costs import CostModel, DEFAULT_COST
from .data import generate_synthetic_ohlcv
from .engine import Backtest
from .metrics import compute_metrics, TRADING_DAYS


# ---------------------------------------------------------------------------
# Default asset universe (synthetic GBM parameters)
# ---------------------------------------------------------------------------

SYNTHETIC_ASSETS: dict[str, dict] = {
    "SPY": {"annual_return": 0.10, "annual_vol": 0.16, "seed": 42},
    "QQQ": {"annual_return": 0.12, "annual_vol": 0.20, "seed": 43},
    "TLT": {"annual_return": 0.02, "annual_vol": 0.10, "seed": 44},
    "GLD": {"annual_return": 0.05, "annual_vol": 0.15, "seed": 45},
    "XLF": {"annual_return": 0.08, "annual_vol": 0.18, "seed": 46},
    "XLE": {"annual_return": 0.07, "annual_vol": 0.22, "seed": 47},
    "XLV": {"annual_return": 0.11, "annual_vol": 0.14, "seed": 48},
}


def build_asset_universe(
    n_days: int = 3650,
    start: str = "2010-01-01",
    assets: dict[str, dict] | None = None,
) -> dict[str, pd.DataFrame]:
    """
    Build a dict of {asset_name: OHLCV DataFrame} using synthetic GBM.

    Returns
    -------
    dict[str, pd.DataFrame]
        All DataFrames share the same date index and length.
    """
    spec = assets if assets is not None else SYNTHETIC_ASSETS
    return {
        name: generate_synthetic_ohlcv(
            n_days=n_days,
            start=start,
            annual_return=params["annual_return"],
            annual_vol=params["annual_vol"],
            seed=params["seed"],
        )
        for name, params in spec.items()
    }


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def _always_long(data: pd.DataFrame) -> pd.Series:
    return pd.Series(1.0, index=data.index)


def run_multi_asset(
    strategy: Callable[[pd.DataFrame], pd.Series],
    cost_model: CostModel = DEFAULT_COST,
    assets: dict[str, pd.DataFrame] | None = None,
    initial_capital: float = 100_000.0,
    risk_free_rate: float = 0.05,
) -> pd.DataFrame:
    """
    Run a strategy across all assets and return a per-asset metrics table.

    Parameters
    ----------
    strategy : callable
        Strategy function: data → pd.Series of signals.
    cost_model : CostModel
        Applied uniformly across all assets.
    assets : dict of {name: OHLCV DataFrame}, optional
        Defaults to the 7-asset synthetic universe.
    initial_capital : float
    risk_free_rate : float

    Returns
    -------
    pd.DataFrame
        Indexed by asset name. Columns:
        CAGR, Sharpe, MaxDD, NumTrades, WinRate, BAH_Sharpe, Beats_BAH
    """
    if assets is None:
        assets = build_asset_universe()

    rows = []
    for name, data in assets.items():
        # Strategy
        bt = Backtest(data, strategy, cost_model=cost_model,
                      initial_capital=initial_capital, label=name)
        result = bt.run()
        m = result.metrics

        # Buy-and-hold benchmark on the same data
        bah_bt = Backtest(data, _always_long, cost_model=cost_model,
                          initial_capital=initial_capital, label=f"{name}_BAH")
        bah_result = bah_bt.run()
        bah_sharpe = bah_result.metrics["sharpe"]

        rows.append({
            "asset":       name,
            "CAGR":        m["cagr"],
            "Sharpe":      m["sharpe"],
            "MaxDD":       m["max_drawdown"],
            "NumTrades":   m["num_trades"],
            "WinRate":     m["win_rate"],
            "BAH_Sharpe":  bah_sharpe,
            "Beats_BAH":   m["sharpe"] > bah_sharpe,
            "CostDrag":    result.total_cost_drag,
        })

    df = pd.DataFrame(rows).set_index("asset")
    return df


# ---------------------------------------------------------------------------
# Overfitting flag
# ---------------------------------------------------------------------------

def flag_single_asset_edge(
    results: pd.DataFrame,
    sharpe_threshold: float = 0.0,
) -> tuple[bool, str]:
    """
    Check whether a strategy's apparent edge is concentrated on a single asset.

    Parameters
    ----------
    results : pd.DataFrame
        Output of run_multi_asset.
    sharpe_threshold : float
        Minimum Sharpe to count as "working." Default 0.0 (above noise).

    Returns
    -------
    (is_suspicious, message)
    is_suspicious : bool
        True if the strategy only beats the threshold on 1 of N assets.
    message : str
        Human-readable verdict.
    """
    n_assets = len(results)
    n_positive = int((results["Sharpe"] > sharpe_threshold).sum())
    n_beats_bah = int(results["Beats_BAH"].sum())

    if n_positive <= 1:
        msg = (
            f"WARNING: Sharpe > {sharpe_threshold} on only {n_positive}/{n_assets} assets. "
            f"Edge likely specific to one asset's noise path — treat as overfit."
        )
        return True, msg

    if n_beats_bah <= 1:
        msg = (
            f"WARNING: Beats buy-and-hold on only {n_beats_bah}/{n_assets} assets. "
            f"Multi-asset case for the strategy is weak."
        )
        return True, msg

    msg = (
        f"OK: Sharpe > {sharpe_threshold} on {n_positive}/{n_assets} assets; "
        f"beats buy-and-hold on {n_beats_bah}/{n_assets}."
    )
    return False, msg


def print_multi_asset_report(
    results: pd.DataFrame,
    strategy_label: str = "Strategy",
) -> None:
    """Print a formatted multi-asset report table."""
    print(f"\n{'='*70}")
    print(f"  Multi-asset report [SYNTHETIC DATA] — {strategy_label}")
    print(f"{'='*70}")
    header = f"  {'Asset':<6}  {'CAGR':>7}  {'Sharpe':>7}  {'MaxDD':>7}  "
    header += f"{'Trades':>6}  {'BAH_Sh':>7}  {'Beats?':>6}  {'CostDrag':>9}"
    print(header)
    print("  " + "-" * 66)
    for asset, row in results.iterrows():
        beats = "YES" if row["Beats_BAH"] else "no"
        wr = f"{row['WinRate']:.1%}" if not np.isnan(row["WinRate"]) else "  n/a"
        print(
            f"  {asset:<6}  {row['CAGR']:>7.2%}  {row['Sharpe']:>7.3f}  "
            f"{row['MaxDD']:>7.2%}  {int(row['NumTrades']):>6}  "
            f"{row['BAH_Sharpe']:>7.3f}  {beats:>6}  {row['CostDrag']:>9.4%}"
        )

    is_sus, msg = flag_single_asset_edge(results)
    print(f"\n  Overfitting check: {msg}")
    print(f"{'='*70}")
