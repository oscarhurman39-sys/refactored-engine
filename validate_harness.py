"""
Harness validation: always-long strategy must reproduce buy-and-hold.

Three checks:
  1. Always-long with ZERO costs → matches SPY buy-and-hold exactly
     (max allowed deviation: 0.01% total return, from floating-point only)
  2. Always-long with DEFAULT costs → slightly lower return (cost drag visible)
  3. Walk-forward splitter produces non-overlapping, correctly-ordered folds
  4. Metrics are internally consistent (Sharpe sign matches return sign, etc.)

If all checks pass, the harness is trustworthy enough to run real strategies on.
"""

import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for headless runs
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from harness import (
    load_or_generate,
    Backtest,
    ZERO_COST,
    DEFAULT_COST,
    train_test_split,
    WalkForwardSplitter,
    print_metrics,
)

# ── Configuration ────────────────────────────────────────────────────────────
TICKER = "SPY"
START = "2010-01-01"
END = "2024-12-31"
INITIAL_CAPITAL = 100_000.0
PLOT_PATH = "harness_validation.png"
TOLERANCE = 1e-4   # 0.01% max deviation for zero-cost check

PASS = "\033[92m✓ PASS\033[0m"
FAIL = "\033[91m✗ FAIL\033[0m"


# ── Strategy definitions ─────────────────────────────────────────────────────

def always_long(data: pd.DataFrame) -> pd.Series:
    """Always fully invested. Should replicate buy-and-hold."""
    return pd.Series(1.0, index=data.index)


def buy_and_hold_equity(close: pd.Series, capital: float) -> pd.Series:
    """Pure buy-and-hold reference: buy on day 1, hold forever, zero costs."""
    returns = close.pct_change().fillna(0.0)
    # Shift by 1 to match engine (signal at t-1 executes at t)
    # For buy-and-hold we buy on day 0, so we get returns from day 1 onward.
    # The engine shifts always_long by 1 bar, so position[0]=0, position[1:]=1.
    # This means we miss returns[0] (first day), which is correct behaviour:
    # you can't trade before the market opens on the first bar.
    shifted_returns = returns.shift(-1).shift(1).fillna(0.0)
    # Simpler: reproduce exactly what the engine does.
    positions = pd.Series(1.0, index=close.index).shift(1).fillna(0.0)
    strategy_returns = positions * returns
    return (1 + strategy_returns).cumprod() * capital


# ── Checks ───────────────────────────────────────────────────────────────────

def check_zero_cost_matches_bah(data: pd.DataFrame) -> tuple[bool, dict, dict]:
    """Always-long + zero cost must equal buy-and-hold to within tolerance."""
    bt = Backtest(data, always_long, cost_model=ZERO_COST,
                  initial_capital=INITIAL_CAPITAL, label="Always-Long (zero cost)")
    result = bt.run()

    bah_equity = buy_and_hold_equity(data["Close"], INITIAL_CAPITAL)
    bah_total_return = float((bah_equity.iloc[-1] / bah_equity.iloc[0]) - 1)
    strategy_total_return = result.metrics["total_return"]

    deviation = abs(strategy_total_return - bah_total_return)
    passed = deviation < TOLERANCE

    return passed, result.metrics, {
        "bah_total_return": bah_total_return,
        "strategy_total_return": strategy_total_return,
        "deviation": deviation,
        "equity": result.equity,
        "bah_equity": bah_equity,
    }


def check_costs_reduce_return(data: pd.DataFrame) -> tuple[bool, dict]:
    """With costs, always-long return must be strictly less than zero-cost."""
    bt_zero = Backtest(data, always_long, cost_model=ZERO_COST,
                       initial_capital=INITIAL_CAPITAL, label="Always-Long (zero cost)")
    bt_cost = Backtest(data, always_long, cost_model=DEFAULT_COST,
                       initial_capital=INITIAL_CAPITAL, label="Always-Long (with cost)")
    r_zero = bt_zero.run()
    r_cost = bt_cost.run()

    passed = r_cost.metrics["total_return"] < r_zero.metrics["total_return"]
    return passed, {
        "zero_cost_return": r_zero.metrics["total_return"],
        "with_cost_return": r_cost.metrics["total_return"],
        "cost_drag": r_zero.metrics["total_return"] - r_cost.metrics["total_return"],
        "zero_cost_metrics": r_zero.metrics,
        "with_cost_metrics": r_cost.metrics,
    }


def check_walk_forward(data: pd.DataFrame) -> tuple[bool, str]:
    """Walk-forward folds must be non-overlapping, ordered, and cover the data."""
    splitter = WalkForwardSplitter(n_splits=5, min_train_frac=0.50)
    folds = splitter.split(data)

    issues = []
    prev_test_end = None
    for i, (train, test) in enumerate(folds):
        if train.index[-1] >= test.index[0]:
            issues.append(f"Fold {i}: train end overlaps test start")
        if prev_test_end is not None and test.index[0] <= prev_test_end:
            issues.append(f"Fold {i}: test start not after previous test end")
        if len(train) < len(test):
            issues.append(f"Fold {i}: train ({len(train)}) < test ({len(test)})")
        prev_test_end = test.index[-1]

    if issues:
        return False, "; ".join(issues)
    return True, f"{len(folds)} folds, test periods non-overlapping and ordered"


def check_metrics_consistency(data: pd.DataFrame) -> tuple[bool, str]:
    """Basic consistency: positive total return → positive Sharpe (roughly)."""
    bt = Backtest(data, always_long, cost_model=ZERO_COST,
                  initial_capital=INITIAL_CAPITAL)
    result = bt.run()
    m = result.metrics

    issues = []
    if m["total_return"] > 0 and m["sharpe"] < 0:
        issues.append("Positive return but negative Sharpe")
    if not (0 < m["max_drawdown"] < 1):
        issues.append(f"Max drawdown {m['max_drawdown']:.4f} out of (0,1)")
    if m["cagr"] == float("nan"):
        issues.append("CAGR is NaN")

    if issues:
        return False, "; ".join(issues)
    return True, f"CAGR={m['cagr']:.2%}, Sharpe={m['sharpe']:.3f}, MaxDD={m['max_drawdown']:.2%}"


# ── Plotting ─────────────────────────────────────────────────────────────────

def plot_validation(equity_strategy: pd.Series, equity_bah: pd.Series,
                    zero_cost_metrics: dict, with_cost_metrics: dict) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    fig.suptitle(
        "Harness Validation — Always-Long on SPY\n"
        "(Zero-cost line must overlay buy-and-hold exactly)",
        fontsize=13,
    )

    # Equity curves
    ax1 = axes[0]
    ax1.plot(equity_bah.index, equity_bah / 1000, label="Buy-and-Hold (reference)",
             color="steelblue", linewidth=2)
    ax1.plot(equity_strategy.index, equity_strategy / 1000,
             label="Always-Long zero-cost (harness)", color="orange",
             linestyle="--", linewidth=1.5)
    ax1.set_ylabel("Portfolio Value ($k)")
    ax1.legend(loc="upper left")
    ax1.grid(True, alpha=0.3)

    # Drawdown
    ax2 = axes[1]
    peak = equity_strategy.cummax()
    dd = (equity_strategy - peak) / peak * 100
    ax2.fill_between(dd.index, dd, 0, color="crimson", alpha=0.4, label="Drawdown")
    ax2.set_ylabel("Drawdown (%)")
    ax2.set_xlabel("Date")
    ax2.legend(loc="lower left")
    ax2.grid(True, alpha=0.3)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    # Metrics box
    txt = (
        f"Zero-cost  → CAGR {zero_cost_metrics['cagr']:.2%}  "
        f"Sharpe {zero_cost_metrics['sharpe']:.2f}  "
        f"MaxDD {zero_cost_metrics['max_drawdown']:.2%}\n"
        f"With-cost  → CAGR {with_cost_metrics['cagr']:.2%}  "
        f"Sharpe {with_cost_metrics['sharpe']:.2f}  "
        f"MaxDD {with_cost_metrics['max_drawdown']:.2%}"
    )
    fig.text(0.5, 0.01, txt, ha="center", fontsize=10,
             bbox=dict(facecolor="lightyellow", alpha=0.8, boxstyle="round"))

    plt.tight_layout(rect=[0, 0.07, 1, 1])
    plt.savefig(PLOT_PATH, dpi=120, bbox_inches="tight")
    print(f"\n  Plot saved → {PLOT_PATH}")


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    print(f"\nLoading {TICKER} {START} → {END} ...")
    data, source = load_or_generate(TICKER, START, END, n_days=3650)
    if source == "synthetic":
        print(f"  ⚠  Network unavailable — using synthetic GBM data (seed=42, SPY-like params)")
    print(f"  {len(data)} trading days loaded ({source}).")

    train, test = train_test_split(data, train_frac=0.70)
    print(f"  Train: {train.index[0].date()} → {train.index[-1].date()} ({len(train)} days)")
    print(f"  Test : {test.index[0].date()} → {test.index[-1].date()} ({len(test)} days)")

    all_passed = True

    # Check 1: zero-cost == buy-and-hold
    passed, metrics, details = check_zero_cost_matches_bah(data)
    status = PASS if passed else FAIL
    print(f"\n[1] Zero-cost always-long ≈ buy-and-hold  {status}")
    print(f"    Strategy return : {details['strategy_total_return']:.6f}")
    print(f"    B&H return      : {details['bah_total_return']:.6f}")
    print(f"    Deviation       : {details['deviation']:.2e}  (tolerance {TOLERANCE:.0e})")
    if not passed:
        all_passed = False

    # Check 2: costs reduce return
    passed2, det2 = check_costs_reduce_return(data)
    status2 = PASS if passed2 else FAIL
    print(f"\n[2] Transaction costs reduce return        {status2}")
    print(f"    Zero-cost return : {det2['zero_cost_return']:.4%}")
    print(f"    With-cost return : {det2['with_cost_return']:.4%}")
    print(f"    Cost drag        : {det2['cost_drag']:.4%}")
    if not passed2:
        all_passed = False

    # Check 3: walk-forward
    passed3, msg3 = check_walk_forward(data)
    status3 = PASS if passed3 else FAIL
    print(f"\n[3] Walk-forward splitter                  {status3}")
    print(f"    {msg3}")
    if not passed3:
        all_passed = False

    # Check 4: metrics consistency
    passed4, msg4 = check_metrics_consistency(data)
    status4 = PASS if passed4 else FAIL
    print(f"\n[4] Metrics internal consistency           {status4}")
    print(f"    {msg4}")
    if not passed4:
        all_passed = False

    # Print full metric tables
    print_metrics("Always-Long SPY (zero cost)", metrics)
    print_metrics("Always-Long SPY (5bps slippage)", det2["with_cost_metrics"])

    # Plot
    plot_validation(
        details["equity"],
        details["bah_equity"],
        det2["zero_cost_metrics"],
        det2["with_cost_metrics"],
    )

    # Final verdict
    print(f"\n{'='*50}")
    if all_passed:
        print("  ALL CHECKS PASSED — harness is ready.")
    else:
        print("  ONE OR MORE CHECKS FAILED — fix before trusting results.")
    print(f"{'='*50}\n")

    sys.exit(0 if all_passed else 1)


if __name__ == "__main__":
    main()
