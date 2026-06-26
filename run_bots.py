"""
run_bots.py — Run all 6 bots locally against the hardened harness.

Usage:
    python run_bots.py                           # synthetic data (default, no keys needed)
    python run_bots.py --feed yfinance           # live historical data via yfinance
    python run_bots.py --feed alpaca             # live historical data via Alpaca Data API
    python run_bots.py --feed alpaca --ticker QQQ --start 2015-01-01
    python run_bots.py --bot bot1                # run a single bot only
    python run_bots.py --csv results/            # save per-bot CSV metrics to a folder

Data sources:
    synthetic   GBM simulation (no network, fully reproducible)  ← default
    yfinance    yfinance historical download (free, no API key)
    alpaca      Alpaca Data API v2 IEX feed (needs ALPACA_API_KEY in .env)
    etoro       eToro public demo API (needs ETORO_API_KEY in .env)

Feed credentials go in .env — see .env.example.  Never hardcode keys.
"""

from __future__ import annotations

import argparse
import sys
import os
import numpy as np
import pandas as pd

from harness import (
    load_or_generate,
    Backtest,
    DEFAULT_COST,
    ZERO_COST,
    print_metrics,
)
from harness.leakage import assert_no_lookahead, LeakageError
from harness.multi_asset import build_asset_universe, run_multi_asset, flag_single_asset_edge
from harness.significance import permutation_pvalue, bootstrap_sharpe_ci, print_significance_report
from harness.gate import honesty_gate, print_gate_report
from harness.feeds import get_feed

from bots import bot1_trend, bot2_meanrev, bot3_breakout, bot4_pead, bot5_voltarget, bot6_pairs


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _always_long(data: pd.DataFrame) -> pd.Series:
    return pd.Series(1.0, index=data.index)


def _print_header(title: str) -> None:
    bar = "=" * 70
    print(f"\n{bar}")
    print(f"  {title}")
    print(bar)


def _print_metrics_vs_bah(label: str, result, bah_result) -> None:
    m = result.metrics
    bm = bah_result.metrics
    beats = m["sharpe"] > bm["sharpe"]
    n_trades = int(m["num_trades"])
    low_trades_warn = " ← <30 trades: edge may be noise" if n_trades < 30 else ""

    print(f"\n  {'Metric':<22}  {'Strategy':>10}  {'BAH':>10}")
    print(f"  {'-'*44}")
    print(f"  {'CAGR':<22}  {m['cagr']:>10.2%}  {bm['cagr']:>10.2%}")
    print(f"  {'Sharpe':<22}  {m['sharpe']:>10.3f}  {bm['sharpe']:>10.3f}")
    print(f"  {'Max Drawdown':<22}  {m['max_drawdown']:>10.2%}  {bm['max_drawdown']:>10.2%}")
    print(f"  {'Win Rate':<22}  {m['win_rate']:>10.1%}  {bm['win_rate']:>10.1%}")
    print(f"  {'Avg Win/Loss':<22}  {m['avg_win_loss_ratio']:>10.3f}  {bm['avg_win_loss_ratio']:>10.3f}")
    print(f"  {'Num Trades':<22}  {n_trades:>10d}  {int(bm['num_trades']):>10d}{low_trades_warn}")
    print(f"  {'Beats BAH?':<22}  {'YES' if beats else 'no':>10}")


def _print_sweep_grid(sweep_df: pd.DataFrame, row_col: str, col_col: str, val_col: str = "Sharpe") -> None:
    pivot = sweep_df.pivot(index=row_col, columns=col_col, values=val_col)
    col_width = 9
    header = f"  {row_col:<14}" + "".join(f"  {str(c):>{col_width}}" for c in pivot.columns)
    print(f"\n  Sensitivity sweep — Sharpe by ({row_col}, {col_col}):")
    print(header)
    print("  " + "-" * (len(header) - 2))
    for idx, row in pivot.iterrows():
        vals = "".join(f"  {v:>{col_width}.3f}" if not np.isnan(v) else f"  {'n/a':>{col_width}}" for v in row)
        print(f"  {str(idx):<14}{vals}")


def _save_result_csv(result, label: str, csv_dir) -> None:
    """Write key metrics for one bot to a CSV file in csv_dir."""
    import pathlib
    m = result.metrics
    row = {k: v for k, v in m.items()}
    row["label"] = label
    df = pd.DataFrame([row])
    safe = label.replace(" ", "_").replace("/", "-").replace("(", "").replace(")", "")
    path = pathlib.Path(csv_dir) / f"{safe}.csv"
    df.to_csv(path, index=False)
    print(f"  CSV saved → {path}")


def _run_one_bot(
    label: str,
    strategy_fn,
    data: pd.DataFrame,
    bah_result,
    sweep_fn,
    leakage_label: str,
    csv_dir=None,
) -> None:
    _print_header(label)

    # 1. Look-ahead leakage check
    print(f"\n  Leakage check ... ", end="", flush=True)
    try:
        assert_no_lookahead(strategy_fn, data, label=leakage_label)
        print("CLEAN")
    except LeakageError as e:
        print(f"LEAKED!\n  {e}")
        return

    # 2. Main backtest
    result = Backtest(data, strategy_fn, cost_model=DEFAULT_COST, label=label).run()
    _print_metrics_vs_bah(label, result, bah_result)

    # 3. Significance test
    market_returns = data["Close"].pct_change().fillna(0.0)
    pval = permutation_pvalue(result.positions, market_returns, n_iter=1000, seed=0)
    ci = bootstrap_sharpe_ci(result.daily_returns_net, n_iter=1000, seed=1)
    print_significance_report(label, pval, ci=ci)

    # 4. Parameter sensitivity
    print(f"\n  Running sensitivity sweep ...")
    sw = sweep_fn(data)
    _print_sweep_grid(sw, *_sweep_axes(sw))

    # 5. Multi-asset robustness (quick — 500 bars per asset)
    print(f"\n  Multi-asset robustness (7 synthetic assets, 500 bars) ...")
    universe = build_asset_universe(n_days=500)
    ma_results = run_multi_asset(strategy_fn, cost_model=DEFAULT_COST, assets=universe)
    is_sus, msg = flag_single_asset_edge(ma_results)
    n_beats = int(ma_results["Beats_BAH"].sum())
    n_assets = len(ma_results)
    print(f"  Beats BAH on {n_beats}/{n_assets} synthetic assets.")
    print(f"  {msg}")

    # 6. Honesty gate — the final cross-examination (uses the sweep above)
    report = honesty_gate(result, data, strategy_fn,
                          cost_model=DEFAULT_COST, sweep_df=sw)
    print_gate_report(label, report)

    if csv_dir is not None:
        _save_result_csv(result, label, csv_dir)

    return report.verdict


def _sweep_axes(sw: pd.DataFrame) -> tuple[str, str]:
    """Return (row_col, col_col) for the sensitivity grid."""
    cols = sw.columns.tolist()
    param_cols = [c for c in cols if c not in ("Sharpe", "CAGR", "MaxDD", "NumTrades")]
    return param_cols[0], param_cols[1]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run all 6 TradeLab bots locally.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--feed", default="synthetic",
        choices=["synthetic", "yfinance", "alpaca", "etoro"],
        help="Data source (default: synthetic)",
    )
    p.add_argument("--ticker",  default="SPY",       help="Ticker symbol (default: SPY)")
    p.add_argument("--start",   default="2010-01-01", help="Start date YYYY-MM-DD")
    p.add_argument("--end",     default="2024-01-01", help="End date YYYY-MM-DD")
    p.add_argument("--bot",     default=None,
        choices=["bot1","bot2","bot3","bot4","bot5","bot6"],
        help="Run a single bot only (default: all)")
    p.add_argument("--csv",     default=None,
        metavar="DIR",
        help="Directory to write per-bot CSV metrics (created if needed)")
    return p.parse_args()


def _load_data(args: argparse.Namespace) -> tuple[pd.DataFrame, str]:
    """Load OHLCV data from the requested feed."""
    if args.feed == "synthetic":
        data, source = load_or_generate(
            ticker=args.ticker, start=args.start, end=args.end,
            n_days=3650, seed=42,
        )
        return data, source

    if args.feed == "yfinance":
        from harness.data import load_ohlcv
        try:
            data = load_ohlcv(args.ticker, start=args.start, end=args.end)
            return data, "yfinance"
        except Exception as exc:
            print(f"  [yfinance] download failed: {exc}")
            print("  Falling back to synthetic data.")
            data, source = load_or_generate(
                ticker=args.ticker, start=args.start, end=args.end,
                n_days=3650, seed=42,
            )
            return data, f"synthetic (yfinance failed)"

    # alpaca or etoro — use the feed abstraction
    feed_name = "replay" if args.feed == "yfinance" else args.feed
    try:
        feed = get_feed(args.feed)
        data = feed.fetch(args.ticker, start=args.start, end=args.end)
        return data, args.feed
    except EnvironmentError as exc:
        print(f"\n  [feed={args.feed}] Missing credentials: {exc}")
        print("  Add keys to .env (see .env.example) then retry.")
        print("  Falling back to synthetic data.\n")
        data, source = load_or_generate(
            ticker=args.ticker, start=args.start, end=args.end,
            n_days=3650, seed=42,
        )
        return data, f"synthetic ({args.feed} keys missing)"
    except Exception as exc:
        print(f"\n  [feed={args.feed}] Error: {exc}")
        print("  Falling back to synthetic data.\n")
        data, source = load_or_generate(
            ticker=args.ticker, start=args.start, end=args.end,
            n_days=3650, seed=42,
        )
        return data, f"synthetic ({args.feed} failed)"


def main() -> None:
    args = _parse_args()

    print(f"\n  Loading data ... (feed={args.feed}, ticker={args.ticker})")
    data, source = _load_data(args)
    print(f"  Source: {source.upper()}  |  {len(data)} bars  |  "
          f"{data.index[0].date()} → {data.index[-1].date()}")

    csv_dir = None
    if args.csv:
        import pathlib
        csv_dir = pathlib.Path(args.csv)
        csv_dir.mkdir(parents=True, exist_ok=True)
        print(f"  CSV output: {csv_dir.resolve()}")

    # Buy-and-hold benchmark
    bah_result = Backtest(data, _always_long, cost_model=DEFAULT_COST, label="BAH").run()

    verdicts: dict[str, str] = {}

    only = args.bot  # None = run all

    # -----------------------------------------------------------------------
    # Bot 1 — Trend Following
    # -----------------------------------------------------------------------
    if only is None or only == "bot1":
        verdicts["Bot 1 SMA 50/200"] = _run_one_bot(
            label        = "Bot 1 — Trend Following (SMA 50/200 crossover)",
            strategy_fn  = lambda d: bot1_trend.signal(d, fast=50, slow=200),
            data         = data,
            bah_result   = bah_result,
            sweep_fn     = bot1_trend.sweep,
            leakage_label= "Bot1",
            csv_dir      = csv_dir,
        )

    # -----------------------------------------------------------------------
    # Bot 2 — Mean Reversion
    # -----------------------------------------------------------------------
    if only is None or only == "bot2":
        verdicts["Bot 2 RSI(14,30,50)"] = _run_one_bot(
            label        = "Bot 2 — Mean Reversion (RSI 14, entry<30, exit>50)",
            strategy_fn  = lambda d: bot2_meanrev.signal(d, period=14, entry_thresh=30, exit_thresh=50),
            data         = data,
            bah_result   = bah_result,
            sweep_fn     = bot2_meanrev.sweep,
            leakage_label= "Bot2",
            csv_dir      = csv_dir,
        )

    # -----------------------------------------------------------------------
    # Bot 3 — Breakout
    # -----------------------------------------------------------------------
    if only is None or only == "bot3":
        verdicts["Bot 3 Donchian(20)"] = _run_one_bot(
            label        = "Bot 3 — Breakout (20-day Donchian + 2× ATR trailing stop)",
            strategy_fn  = lambda d: bot3_breakout.signal(d, lookback=20, stop_atr_mult=2.0),
            data         = data,
            bah_result   = bah_result,
            sweep_fn     = bot3_breakout.sweep,
            leakage_label= "Bot3",
            csv_dir      = csv_dir,
        )

    # -----------------------------------------------------------------------
    # Bot 4 — PEAD (earnings surprise drift)
    # -----------------------------------------------------------------------
    if only is None or only == "bot4":
        verdicts["Bot 4 PEAD(5d,5%)"] = _run_one_bot(
            label        = "Bot 4 — PEAD (earnings drift, 5-day hold, 5% threshold)",
            strategy_fn  = lambda d: bot4_pead.signal(d, hold_days=5, threshold=0.05),
            data         = data,
            bah_result   = bah_result,
            sweep_fn     = bot4_pead.sweep,
            leakage_label= "Bot4",
            csv_dir      = csv_dir,
        )

    # -----------------------------------------------------------------------
    # Bot 5 — Volatility Targeting
    # -----------------------------------------------------------------------
    if only is None or only == "bot5":
        verdicts["Bot 5 VT(10%,20d)"] = _run_one_bot(
            label        = "Bot 5 — Volatility Targeting (target=10%, window=20)",
            strategy_fn  = lambda d: bot5_voltarget.signal(d, target_vol=0.10, window=20),
            data         = data,
            bah_result   = bah_result,
            sweep_fn     = bot5_voltarget.sweep,
            leakage_label= "Bot5",
            csv_dir      = csv_dir,
        )

    # -----------------------------------------------------------------------
    # Bot 6 — Statistical Arbitrage (pairs on synthetic co-integrated assets)
    # -----------------------------------------------------------------------
    if only is not None and only != "bot6":
        return

    _print_header("Bot 6 — Statistical Arbitrage (pairs, synthetic co-integrated data)")

    # NOTE: This bot requires co-integrated data. We generate a synthetic
    # co-integrated pair here. If harness/realistic_data.py exists and has
    # generate_cointegrated_pair(), use it. Otherwise fall back to two
    # independent GBM assets (which will show no edge — that's honest).
    try:
        from harness.realistic_data import generate_cointegrated_pair
        pair_a, pair_b = generate_cointegrated_pair(n_days=2000, seed=99)
        pair_label = "co-integrated pair (SYNTHETIC)"
    except ImportError:
        from harness.data import generate_synthetic_ohlcv
        pair_a = generate_synthetic_ohlcv(n_days=2000, seed=200)
        pair_b = generate_synthetic_ohlcv(n_days=2000, seed=201)
        pair_label = "INDEPENDENT GBM pair (no real edge — realistic_data.py missing)"

    print(f"\n  Pair data: {pair_label}")
    print(f"  {len(pair_a)} bars  {pair_a.index[0].date()} → {pair_a.index[-1].date()}")

    result_a, result_b, comb = bot6_pairs.run_pairs_backtest(
        pair_a, pair_b, cost_model=DEFAULT_COST, label="Pairs"
    )

    print(f"\n  {'Metric':<22}  {'Leg A':>10}  {'Leg B':>10}  {'Combined':>10}")
    print(f"  {'-'*56}")
    for key, label_str in [("sharpe", "Sharpe"), ("cagr", "CAGR"), ("max_drawdown", "MaxDD")]:
        print(f"  {label_str:<22}  {result_a.metrics[key]:>10.3f}  {result_b.metrics[key]:>10.3f}  {comb[key]:>10.3f}")
    print(f"  {'Num Trades (A)':<22}  {result_a.metrics['num_trades']:>10.0f}")

    sw6 = bot6_pairs.sweep(pair_a, pair_b)
    _print_sweep_grid(sw6, "window", "entry_z")

    # -----------------------------------------------------------------------
    # Summary comparison
    # -----------------------------------------------------------------------
    _print_header(f"Summary — all bots vs Buy-and-Hold [{source.upper()}  {args.ticker}]")
    bah_sharpe = bah_result.metrics["sharpe"]

    bots = [
        ("BAH (benchmark)",    lambda d: _always_long(d)),
        ("Bot 1 SMA 50/200",   lambda d: bot1_trend.signal(d, fast=50, slow=200)),
        ("Bot 2 RSI(14,30,50)",lambda d: bot2_meanrev.signal(d, period=14, entry_thresh=30, exit_thresh=50)),
        ("Bot 3 Donchian(20)", lambda d: bot3_breakout.signal(d, lookback=20, stop_atr_mult=2.0)),
        ("Bot 4 PEAD(5d,5%)",  lambda d: bot4_pead.signal(d, hold_days=5, threshold=0.05)),
        ("Bot 5 VT(10%,20d)",  lambda d: bot5_voltarget.signal(d, target_vol=0.10, window=20)),
    ]

    print(f"\n  {'Strategy':<22}  {'CAGR':>7}  {'Sharpe':>7}  {'MaxDD':>7}  "
          f"{'Trades':>7}  {'vs BAH':>7}  {'Verdict':<20}")
    print("  " + "-" * 86)
    for name, fn in bots:
        r = Backtest(data, fn, cost_model=DEFAULT_COST, label=name).run()
        m = r.metrics
        delta = m["sharpe"] - bah_sharpe
        sign = "+" if delta >= 0 else ""
        verdict = verdicts.get(name, "—")
        print(
            f"  {name:<22}  {m['cagr']:>7.2%}  {m['sharpe']:>7.3f}  "
            f"{m['max_drawdown']:>7.2%}  {int(m['num_trades']):>7d}  "
            f"{sign}{delta:>6.3f}  {verdict:<20}"
        )

    print(f"\n  Bot 6 (Pairs / Stat-Arb): see dedicated section above — uses separate co-integrated data.")
    print(f"\n  Verdict scale (harshest wins): "
          f"insufficient-sample > cost-fragile > noise > promising")
    print(f"  [Data: {source}  |  Ticker: {args.ticker}  |  for research/education only]\n")


if __name__ == "__main__":
    main()
