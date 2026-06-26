"""
backtest_engine.reports
=======================
Metrics computation, comparison tables, cross-examination report, equity plots.
"""
from __future__ import annotations

import math
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from backtest_engine.core import INITIAL_CASH


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(
    results: Any, initial_cash: float = INITIAL_CASH
) -> dict[str, float]:
    """Return a standard metrics dict from a backtesting.py result object."""
    equity = results["_equity_curve"]["Equity"]
    returns = equity.pct_change().dropna()
    years = (equity.index[-1] - equity.index[0]).days / 365.25
    cagr = (equity.iloc[-1] / initial_cash) ** (1 / years) - 1 if years > 0 else 0.0
    sharpe = (
        (returns.mean() / returns.std()) * math.sqrt(252)
        if returns.std() != 0
        else 0.0
    )
    return {
        "Total Return [%]": (equity.iloc[-1] / initial_cash - 1) * 100,
        "CAGR [%]": cagr * 100,
        "Sharpe Ratio": sharpe,
        "Max Drawdown [%]": results["Max. Drawdown [%]"],
        "Win Rate [%]": results.get("Win Rate [%]", float("nan")),
        "# Trades": results["# Trades"],
    }


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------

def print_comparison_table(
    bot_name: str,
    bot_metrics: dict[str, float],
    bench_metrics: dict[str, float],
) -> None:
    """Print a side-by-side comparison of bot vs buy-and-hold benchmark."""
    width = 55
    print(f"\n{'=' * width}")
    print(f"  {bot_name} vs Buy & Hold SPY")
    print(f"{'=' * width}")
    print(f"  {'Metric':<22} {bot_name:<16} {'SPY B&H':<10}")
    print(f"  {'-' * 50}")
    beat = bot_metrics["Sharpe Ratio"] > bench_metrics["Sharpe Ratio"]
    for key in bot_metrics:
        bv = bot_metrics[key]
        bmv = bench_metrics[key]
        if isinstance(bv, float) and not np.isnan(bv):
            print(f"  {key:<22} {bv:<16.2f} {bmv:<10.2f}")
        else:
            print(f"  {key:<22} {str(bv):<16} {str(bmv):<10}")
    verdict = "BEATS SPY on Sharpe ✓" if beat else "Below SPY on Sharpe ✗"
    print(f"  {'':22} {verdict}")


def generate_report(
    all_metrics: dict[str, dict[str, float]],
    bench_metrics: dict[str, float],
    period_label: str = "TEST SET",
) -> None:
    """Print the full cross-examination accountability report."""
    REGIMES: dict[str, tuple[str, str, str]] = {
        "TrendFollowing": ("Trending", "Choppy", "Whipsaw / multiple small losses"),
        "MeanReversion": ("Range-bound", "Trending", "Falling knife — oversold gets worse"),
        "Breakout": ("Vol expand", "Quiet/choppy", "False breakouts, death by 1000 cuts"),
        "PairsTrading": ("Stable corr", "Regime break", "Pair decouples, spread never reverts"),
        "VolTarget": ("Most", "Calm bull", "De-risks at bottom, lags re-entry"),
        "MLSignal": ("In-sample", "OOS reality", "~80% train accuracy, ~50% test accuracy"),
        "MLSignal_WalkForward": ("Varies", "Reality", "Walk-fwd noise; IS/OOS decay expected"),
        "Ensemble": ("Mixed", "One-regime", "Votes cancel in trending-only or ranging-only markets"),
    }

    print("\n" + "=" * 90)
    print(f"CROSS-EXAMINATION REPORT  [{period_label} — numbers locked before eval]")
    print("=" * 90)
    header = f"  {'Bot':<20} {'Best Regime':<16} {'Worst Regime':<16} {'Failure Mode':<30} {'Sharpe':>7} {'MaxDD%':>7} {'#Trades':>8}"
    print(header)
    print("  " + "-" * 104)

    bench_sharpe = bench_metrics["Sharpe Ratio"]
    for name, metrics in all_metrics.items():
        if name == "SPY B&H":
            continue
        best, worst, failure = REGIMES.get(name, ("?", "?", "?"))
        sharpe = metrics.get("Sharpe Ratio", float("nan"))
        maxdd = metrics.get("Max Drawdown [%]", float("nan"))
        trades = metrics.get("# Trades", "?")
        print(
            f"  {name:<20} {best:<16} {worst:<16} {failure:<30} "
            f"{sharpe:>7.2f} {maxdd:>7.1f} {str(trades):>8}"
        )

    print("\n  Honest verdict:")
    for name, metrics in all_metrics.items():
        if name == "SPY B&H":
            continue
        s = metrics.get("Sharpe Ratio", -999)
        if s > bench_sharpe:
            status = f"PASS — Sharpe {s:.2f} > benchmark {bench_sharpe:.2f}"
        else:
            status = f"FAIL — Sharpe {s:.2f} ≤ benchmark {bench_sharpe:.2f}"
        print(f"    {name:<20}: {status}")


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

_COLORS: dict[str, str] = {
    "SPY B&H": "black",
    "TrendFollowing": "steelblue",
    "MeanReversion": "crimson",
    "Breakout": "seagreen",
    "PairsTrading": "mediumpurple",
    "VolTarget": "darkorange",
    "MLSignal": "sienna",
    "MLSignal_WalkForward": "teal",
    "Ensemble": "deeppink",
}


def plot_equity_curves(
    stored_results: dict[str, Any],
    title: str = "All Strategies",
    show: bool = True,
) -> plt.Figure:
    """Plot normalised equity curves for all strategies on a single axis."""
    fig, ax = plt.subplots(figsize=(14, 7))
    for name, res in stored_results.items():
        if res is None:
            continue
        lw = 2.5 if name == "SPY B&H" else 1.2
        color = _COLORS.get(name, "gray")
        ax.plot(
            res["_equity_curve"]["Equity"],
            label=name,
            color=color,
            linewidth=lw,
            alpha=0.85,
        )
    ax.set_title(title)
    ax.set_xlabel("Date")
    ax.set_ylabel("Equity ($)")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    if show:
        plt.show()
    return fig
