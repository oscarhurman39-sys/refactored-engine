"""
backtest_engine.cli
===================
Entry point: ``python -m backtest_engine`` or ``backtest-run`` after pip install.

Usage
-----
    backtest-run                        # full run with defaults
    backtest-run --ticker QQQ --no-plot
    backtest-run --train-end 2020-12-31 --test-start 2021-01-01
    backtest-run --sweep --walk-forward
"""
from __future__ import annotations

import argparse
import logging
import sys
import warnings

warnings.filterwarnings("ignore")


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="backtest-run",
        description="Honest backtesting harness — every strategy is guilty until proven innocent.",
    )
    p.add_argument("--ticker", default="SPY", help="Primary ticker (default: SPY)")
    p.add_argument("--pair", default="IVV", help="Pairs-trading ticker (default: IVV)")
    p.add_argument("--start", default="2005-01-01", help="Data start date")
    p.add_argument("--end", default="2023-12-31", help="Data end date")
    p.add_argument("--train-end", default="2018-12-31", help="Train/test split (train end)")
    p.add_argument("--test-start", default="2019-01-01", help="Train/test split (test start)")
    p.add_argument("--cash", type=float, default=10_000.0, help="Starting cash")
    p.add_argument("--sweep", action="store_true", help="Run parameter sensitivity sweep")
    p.add_argument("--walk-forward", action="store_true", help="Run walk-forward validation")
    p.add_argument("--no-plot", action="store_true", help="Skip equity curve plot")
    p.add_argument("--verbose", "-v", action="store_true", help="Enable INFO logging")
    return p


def main(argv: list[str] | None = None) -> None:
    import numpy as np
    from backtesting import Backtest

    from backtest_engine import core
    from backtest_engine.bots import (
        BuyAndHold, TrendFollowing, MeanReversion, Breakout,
        PairsTrading, VolTarget, MLSignal, MLSignal_WalkForward,
    )
    from backtest_engine.reports import (
        compute_metrics, print_comparison_table, generate_report, plot_equity_curves,
    )
    from backtest_engine.analysis import (
        sensitivity_sweep, walk_forward_validation, print_walk_forward_results,
    )

    args = _build_parser().parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s — %(message)s",
    )

    # ── override module-level config with CLI flags ───────────────────────────
    core.TICKER = args.ticker
    core.PAIRS_TICKER = args.pair
    core.START_DATE = args.start
    core.END_DATE = args.end
    core.TRAIN_END = args.train_end
    core.TEST_START = args.test_start
    core.INITIAL_CASH = args.cash

    # ── Data ─────────────────────────────────────────────────────────────────
    print(f"\nLoading data for {args.ticker} ({args.start} → {args.end}) …")
    data = core.load_data(args.ticker, args.start, args.end)
    pairs_data = core.load_data_pair(args.ticker, args.pair, args.start, args.end)

    train_data = data.loc[: args.train_end]
    test_data = data.loc[args.test_start :]
    test_pairs = pairs_data.loc[args.test_start :]

    print(f"  Full   : {data.index[0].date()} → {data.index[-1].date()}  ({len(data)} bars)")
    print(f"  Train  : {train_data.index[0].date()} → {train_data.index[-1].date()}  ({len(train_data)} bars)  ← dev only")
    print(f"  Test   : {test_data.index[0].date()} → {test_data.index[-1].date()}  ({len(test_data)} bars)  ← locked until eval")

    # ── Development on TRAIN only ─────────────────────────────────────────────
    if args.sweep:
        sensitivity_sweep(
            train_data, TrendFollowing,
            param_grid={"n_fast": [20, 50, 70], "n_slow": [100, 200, 300]},
            label="Bot 1 SMA lengths (train set)",
        )

    if args.walk_forward:
        print("\n[TRAIN] Walk-forward validation (Bot 1) …")
        wf_eq, wf_res = walk_forward_validation(
            train_data, TrendFollowing,
            param_grid={"n_fast": [30, 50, 70], "n_slow": [150, 200, 250]},
            train_years=5, step_years=1,
        )
        print_walk_forward_results("TrendFollowing", wf_eq, wf_res)

    # ── Final evaluation on UNTOUCHED test set ────────────────────────────────
    print(f"\n{'─' * 60}")
    print(f"[TEST]  Evaluating all bots on held-out {args.test_start} → {args.end} …")
    print("        *** Parameters locked — no tuning after this line ***\n")

    cash = args.cash
    comm = core.EFFECTIVE_COMMISSION

    bench_res = Backtest(test_data, BuyAndHold, cash=cash, commission=comm).run()
    bench_metrics = compute_metrics(bench_res, cash)

    strategies: dict[str, tuple] = {
        "TrendFollowing": (TrendFollowing, test_data),
        "MeanReversion": (MeanReversion, test_data),
        "Breakout": (Breakout, test_data),
        "PairsTrading": (PairsTrading, test_pairs),
        "VolTarget": (VolTarget, test_data),
        "MLSignal": (MLSignal, test_data),
        "MLSignal_WalkForward": (MLSignal_WalkForward, test_data),
    }

    all_metrics: dict[str, dict] = {"SPY B&H": bench_metrics}
    stored_results: dict[str, object] = {"SPY B&H": bench_res}

    for name, (strat_cls, df) in strategies.items():
        print(f"  Running {name} …")
        try:
            res = Backtest(df, strat_cls, cash=cash, commission=comm).run()
            stored_results[name] = res
            all_metrics[name] = compute_metrics(res, cash)
            print_comparison_table(name, all_metrics[name], bench_metrics)
        except Exception as exc:
            print(f"    ERROR in {name}: {exc}")
            stored_results[name] = None
            all_metrics[name] = {k: 0.0 for k in bench_metrics}

    generate_report(all_metrics, bench_metrics, period_label=f"TEST {args.test_start}→{args.end}")

    if not args.no_plot:
        plot_equity_curves(
            stored_results,
            title=f"{args.ticker} — All Bots vs Benchmark  TEST ONLY ({args.test_start} → {args.end})",
        )


if __name__ == "__main__":
    main(sys.argv[1:])
