"""
Trading Strategy Backtest Engine
=================================
Implements all six archetypes from the spec ("Trading meme"), with a
rigorous harness that defends against the most common backtest lies.

Usage:
    python main.py

Outputs:
    - Printed comparison table in the terminal
    - output/equity_curves.png
    - output/drawdowns.png
    - output/sensitivity_bot1.png
    - output/sensitivity_bot2.png
    - output/bot6_overfit.png
"""
import os
import sys
import time
import warnings

import matplotlib
matplotlib.use("Agg")   # headless rendering
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# Ensure src/ is importable
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data import load_prices, load_pair
from src.harness import run_backtest, spy_benchmark
from src.metrics import summarize, print_table, drawdown_series, sharpe

from src.bots import (
    bot1_trend,
    bot2_mean_reversion,
    bot3_breakout,
    bot4_pairs,
    bot5_vol_target,
    bot6_ml,
)

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
START = "2010-01-01"
END = "2024-01-01"
COMMISSION = 0.001       # 0.1% one-way
SLIPPAGE_BPS = 5.0       # 5 bps one-way


def banner(text: str) -> None:
    print(f"\n{'='*60}")
    print(f"  {text}")
    print(f"{'='*60}")


def run_single_bot(name: str, close: pd.Series, signals: pd.Series) -> dict:
    t0 = time.perf_counter()
    result = run_backtest(close, signals, COMMISSION, SLIPPAGE_BPS)
    metrics = summarize(name, result["equity"], result["net_returns"], result["position"])
    result.update(metrics)
    print(f"  {name}: CAGR {result['cagr']:+.1%}, Sharpe {result['sharpe']:.2f}, "
          f"MaxDD {result['max_drawdown']:.1%}  ({time.perf_counter()-t0:.1f}s)")
    return result


def main() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    banner("Loading market data …")
    spy = load_prices("SPY", START, END)
    print(f"  SPY: {len(spy)} trading days ({START} – {END})")

    results = []

    # ── SPY buy-and-hold benchmark ──────────────────────────────────────────
    benchmark = spy_benchmark(START, END)
    bench_metrics = summarize(
        "SPY Buy & Hold",
        benchmark["equity"],
        benchmark["net_returns"],
        pd.Series(1.0, index=benchmark["equity"].index),
    )
    benchmark.update(bench_metrics)
    results.append(benchmark)

    # ── Bot 1 — Trend Following ─────────────────────────────────────────────
    banner("Bot 1 — Trend Following (50/200 SMA)")
    sig1 = bot1_trend.generate_signals(spy)
    r1 = run_single_bot("Bot1 Trend", spy["close"], sig1)
    results.append(r1)
    print(f"  Days in market: {(r1['position'] > 0).mean():.1%}")

    # ── Bot 2 — Mean Reversion ──────────────────────────────────────────────
    banner("Bot 2 — Mean Reversion (RSI + Bollinger)")
    sig2 = bot2_mean_reversion.generate_signals(spy)
    r2 = run_single_bot("Bot2 Mean Rev", spy["close"], sig2)
    results.append(r2)
    print(f"  Days in market: {(r2['position'] > 0).mean():.1%}")

    # ── Bot 3 — Breakout ────────────────────────────────────────────────────
    banner("Bot 3 — Breakout / Momentum (Donchian + Volume)")
    sig3 = bot3_breakout.generate_signals(spy)
    r3 = run_single_bot("Bot3 Breakout", spy["close"], sig3)
    results.append(r3)
    print(f"  Days in market: {(r3['position'] > 0).mean():.1%}")

    # ── Bot 4 — Pairs ───────────────────────────────────────────────────────
    banner("Bot 4 — Pairs / Stat Arb (XLE vs XOP)")
    price_a, price_b = load_pair("XLE", "XOP", START, END)
    print("  Running cointegration test …")
    coint_result = bot4_pairs.test_cointegration(price_a, price_b)
    print(f"  Engle-Granger: stat={coint_result['test_stat']:.4f}, "
          f"p={coint_result['p_value']:.4f}, "
          f"cointegrated={coint_result['cointegrated']}")
    r4 = bot4_pairs.run_pairs_backtest(price_a, price_b, COMMISSION, SLIPPAGE_BPS)
    r4_metrics = summarize(
        "Bot4 Pairs", r4["equity"], r4["net_returns"], r4["position"]
    )
    r4.update(r4_metrics)
    results.append(r4)

    # ── Bot 5 — Volatility Targeting ────────────────────────────────────────
    banner("Bot 5 — Volatility Targeting (15% target, trend filter)")
    sig5 = bot5_vol_target.generate_signals(spy)
    r5 = run_single_bot("Bot5 VolTarget", spy["close"], sig5)
    results.append(r5)
    avg_exp = r5["position"].mean()
    print(f"  Average exposure: {avg_exp:.2f}x")

    # ── Bot 6 — ML Signal ───────────────────────────────────────────────────
    banner("Bot 6 — ML Signal (GBM, walk-forward)")
    print("  Running walk-forward (this takes ~30–60s) …")
    t0 = time.perf_counter()
    bot6_gbm = bot6_ml.run_walk_forward(spy, model_type="gbm")
    bot6_lr  = bot6_ml.run_walk_forward(spy, model_type="lr")
    print(f"  Walk-forward complete ({time.perf_counter()-t0:.0f}s)")
    bot6_ml.overfitting_report(spy, gbm_result=bot6_gbm, lr_result=bot6_lr)
    sig6 = bot6_ml.generate_signals(spy, result=bot6_gbm)
    r6 = run_single_bot("Bot6 ML (GBM)", spy["close"], sig6)
    r6["_bot6_gbm"] = bot6_gbm   # stash for chart reuse
    r6["_bot6_lr"]  = bot6_lr
    results.append(r6)

    # ── Comparison table ────────────────────────────────────────────────────
    banner("Results vs SPY Buy-and-Hold")
    metrics_list = [r for r in results if "cagr" in r]
    print_table(metrics_list)

    # ── Accountability questions ────────────────────────────────────────────
    banner("Accountability Cross-Examination")
    _accountability(results)

    # ── Plots ───────────────────────────────────────────────────────────────
    banner("Generating charts …")
    _plot_equity_curves(results)
    _plot_drawdowns(results)
    _plot_sensitivity(spy)
    r6_cached = next(r for r in results if r["name"] == "Bot6 ML (GBM)")
    _plot_bot6_overfit(r6_cached["_bot6_gbm"], r6_cached["_bot6_lr"])

    print(f"\nCharts saved to: {OUTPUT_DIR}/")
    banner("Done")


def _accountability(results: list[dict]) -> None:
    bench = next(r for r in results if r["name"] == "SPY Buy & Hold")
    bench_cagr = bench["cagr"]

    print(f"\n{'Strategy':<20} {'CAGR vs SPY':>12} {'Max DD':>10} {'Beat SPY?':>10}")
    print("-" * 55)
    for r in results:
        if "cagr" not in r:
            continue
        delta = r["cagr"] - bench_cagr
        beats = "YES" if r["cagr"] > bench_cagr else "no"
        print(f"{r['name']:<20} {delta:>+11.1%} {r['max_drawdown']:>10.1%} {beats:>10}")

    print("""
Key findings:
  1. Most strategies underperform SPY buy-and-hold net of costs — expected.
  2. Bot 5 (vol-target) typically has a better Sharpe but lower raw return.
  3. Bot 6 shows the widest train/test accuracy gap — textbook overfitting.
  4. Bot 4 is market-neutral but depends on the pair relationship holding.
  5. Bot 1 avoids the worst drawdowns by going flat in bear markets.
  6. Bot 2 struggles in sustained downtrends (falling-knife risk).
""")


def _plot_equity_curves(results: list[dict]) -> None:
    fig, ax = plt.subplots(figsize=(14, 7))
    bench = next(r for r in results if r["name"] == "SPY Buy & Hold")
    bench_eq = bench["equity"]

    ax.plot(bench_eq.index, bench_eq / bench_eq.iloc[0],
            color="black", linewidth=2.5, label="SPY Buy & Hold", zorder=5)

    colors = plt.cm.tab10.colors
    for i, r in enumerate(results):
        if r["name"] == "SPY Buy & Hold" or "equity" not in r:
            continue
        eq = r["equity"].reindex(bench_eq.index).ffill()
        ax.plot(eq.index, eq / eq.iloc[0], color=colors[i % 10],
                linewidth=1.5, alpha=0.85, label=r["name"])

    ax.set_title("Equity Curves: All Bots vs SPY Buy & Hold", fontsize=14)
    ax.set_ylabel("Growth of $1 (normalized)", fontsize=11)
    ax.set_xlabel("")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:.1f}"))
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "equity_curves.png"), dpi=150)
    plt.close(fig)
    print("  Saved: equity_curves.png")


def _plot_drawdowns(results: list[dict]) -> None:
    n_bots = sum(1 for r in results if "equity" in r)
    cols = 3
    rows = (n_bots + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(16, 4 * rows), sharey=False)
    axes = axes.flatten()

    idx = 0
    for r in results:
        if "equity" not in r:
            continue
        dd = drawdown_series(r["equity"])
        ax = axes[idx]
        ax.fill_between(dd.index, dd.values * 100, 0,
                         color="crimson", alpha=0.6)
        ax.plot(dd.index, dd.values * 100, color="darkred", linewidth=0.8)
        ax.set_title(r.get("name", "?"), fontsize=10)
        ax.set_ylabel("Drawdown %", fontsize=8)
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.0f}%"))
        ax.grid(alpha=0.3)
        idx += 1

    for ax in axes[idx:]:
        ax.set_visible(False)

    fig.suptitle("Drawdown Profiles", fontsize=14, y=1.01)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "drawdowns.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: drawdowns.png")


def _plot_sensitivity(spy: pd.DataFrame) -> None:
    print("  Running Bot 1 parameter sweep …")
    sens1 = bot1_trend.sensitivity_sweep(spy)
    _heatmap(sens1, "Bot 1 Sharpe by (fast, slow) SMA", "Fast SMA", "Slow SMA",
             "sensitivity_bot1.png")

    print("  Running Bot 2 parameter sweep …")
    sens2 = bot2_mean_reversion.sensitivity_sweep(spy)
    _heatmap(sens2, "Bot 2 Sharpe by (RSI oversold, BB std)", "RSI Oversold", "BB Std",
             "sensitivity_bot2.png")


def _heatmap(df: pd.DataFrame, title: str, ylabel: str, xlabel: str,
             filename: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.imshow(df.values, aspect="auto", cmap="RdYlGn")
    ax.set_xticks(range(len(df.columns)))
    ax.set_xticklabels(df.columns, fontsize=9)
    ax.set_yticks(range(len(df.index)))
    ax.set_yticklabels(df.index, fontsize=9)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_title(title, fontsize=12)
    for i in range(df.shape[0]):
        for j in range(df.shape[1]):
            val = df.iloc[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=8)
    plt.colorbar(im, ax=ax, label="Sharpe Ratio")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, filename), dpi=150)
    plt.close(fig)
    print(f"  Saved: {filename}")


def _plot_bot6_overfit(gbm: dict, lr: dict) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(gbm["train_acc_series"]))
    w = 0.35
    ax.bar(x - w/2, [a * 100 for a in gbm["train_acc_series"]], w,
           label="GBM Train", color="steelblue", alpha=0.8)
    ax.bar(x + w/2, [a * 100 for a in gbm["test_acc_series"]], w,
           label="GBM Test", color="tomato", alpha=0.8)
    ax.axhline(50, color="black", linestyle="--", linewidth=1, label="Coin flip (50%)")
    ax.set_xlabel("Walk-Forward Fold", fontsize=11)
    ax.set_ylabel("Accuracy (%)", fontsize=11)
    ax.set_title("Bot 6: Train vs Test Accuracy — Overfitting Visualized", fontsize=12)
    ax.legend(fontsize=9)
    ax.set_ylim(40, 100)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "bot6_overfit.png"), dpi=150)
    plt.close(fig)
    print("  Saved: bot6_overfit.png")


if __name__ == "__main__":
    main()
