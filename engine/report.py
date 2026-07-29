"""
Accountability report: strategy vs buy-and-hold, with the multiple-testing
correction attached.

Run offline against synthetic data (no API key, no network):

    python -m engine.report

Or against real data once yfinance is installed:

    python -m engine.report --ticker SPY --start 2018-01-01
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import UTC

import pandas as pd

from .harness import BacktestResult, CostModel, buy_and_hold, run_backtest
from .metrics import deflated_sharpe_ratio


@dataclass(frozen=True)
class Comparison:
    strategy: BacktestResult
    benchmark: BacktestResult
    num_trials: int = 1

    @property
    def excess_return(self) -> float:
        return self.strategy.metrics.total_return - self.benchmark.metrics.total_return

    @property
    def beats_benchmark(self) -> bool:
        return self.excess_return > 0

    @property
    def deflated_sharpe(self) -> float:
        return deflated_sharpe_ratio(self.strategy.returns, num_trials=self.num_trials)

    def verdict(self) -> str:
        """
        The honest one-liner. Beating buy-and-hold on total return is not
        enough on its own — a deflated Sharpe below 0.95 means the result is
        not distinguishable from the luckiest of however many things we tried.
        """
        if not self.beats_benchmark:
            return "NO EDGE — underperforms buy-and-hold net of costs."
        if self.strategy.metrics.num_trades < 30:
            return (
                f"NOT PROVEN — beats buy-and-hold but on only "
                f"{self.strategy.metrics.num_trades} trades. That is a sample size, "
                "not an edge."
            )
        if self.deflated_sharpe < 0.95:
            return (
                f"NOT PROVEN — deflated Sharpe {self.deflated_sharpe:.3f} < 0.95 across "
                f"{self.num_trials} trial(s). Consistent with luck."
            )
        return (
            f"SURVIVES — beats buy-and-hold, {self.strategy.metrics.num_trades} trades, "
            f"deflated Sharpe {self.deflated_sharpe:.3f}. Still only a hypothesis."
        )

    def to_table(self) -> str:
        s, b = self.strategy.metrics, self.benchmark.metrics
        rows = [
            ("Total return", f"{s.total_return:>10.2%}", f"{b.total_return:>10.2%}"),
            ("CAGR", f"{s.cagr:>10.2%}", f"{b.cagr:>10.2%}"),
            ("Sharpe", f"{s.sharpe:>10.2f}", f"{b.sharpe:>10.2f}"),
            ("Sortino", f"{s.sortino:>10.2f}", f"{b.sortino:>10.2f}"),
            ("Max drawdown", f"{s.max_drawdown:>10.2%}", f"{b.max_drawdown:>10.2%}"),
            ("Volatility", f"{s.volatility:>10.2%}", f"{b.volatility:>10.2%}"),
            ("Win rate", f"{s.win_rate:>10.2%}", f"{b.win_rate:>10.2%}"),
            ("Trades", f"{s.num_trades:>10d}", f"{b.num_trades:>10d}"),
            ("Time in market", f"{s.exposure:>10.2%}", f"{b.exposure:>10.2%}"),
            ("Cost drag", f"{self.strategy.costs.sum():>10.4f}", f"{self.benchmark.costs.sum():>10.4f}"),
        ]
        width = max(len(r[0]) for r in rows)
        lines = [
            f"{'Metric'.ljust(width)}  {'Strategy':>10}  {'Buy & hold':>10}",
            "-" * (width + 24),
        ]
        lines += [f"{name.ljust(width)}  {a}  {c}" for name, a, c in rows]
        lines.append("-" * (width + 24))
        lines.append(f"Deflated Sharpe ({self.num_trials} trial(s)): {self.deflated_sharpe:.4f}")
        lines.append(f"VERDICT: {self.verdict()}")
        return "\n".join(lines)


def compare(
    prices: pd.Series,
    positions: pd.Series,
    costs: CostModel = CostModel(),
    lag: int = 1,
    num_trials: int = 1,
) -> Comparison:
    return Comparison(
        strategy=run_backtest(prices, positions, costs=costs, lag=lag),
        benchmark=buy_and_hold(prices, costs=costs),
        num_trials=num_trials,
    )


def _synthetic_events(bars: pd.DataFrame, every: int, origins: int):
    """
    Fabricated events on a fixed schedule, for exercising the plumbing only.

    These are NOT real alerts and the resulting numbers say nothing about
    whether OSINT trading works — they only prove the chain runs end to end.
    """
    from .osint.schema import OsintEvent

    labels = ("news", "military", "siren", "keyword_velocity", "official", "ais")
    return [
        OsintEvent(
            event_id=f"synthetic-{i}",
            timestamp=ts.to_pydatetime().replace(hour=15, tzinfo=UTC),
            headline=f"Synthetic event {i}",
            origins=tuple(labels[:origins]),
            severity=0.8,
        )
        for i, ts in enumerate(bars.index[50::every])
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ticker", default=None, help="fetch real data (needs yfinance)")
    parser.add_argument("--start", default="2018-01-01")
    parser.add_argument("--bars", type=int, default=1000, help="synthetic bar count")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--hold-bars", type=int, default=5)
    parser.add_argument("--every", type=int, default=25, help="synthetic event spacing")
    parser.add_argument("--origins", type=int, default=5, help="corroboration depth 0-6")
    parser.add_argument("--trials", type=int, default=1, help="strategies/params tried")
    args = parser.parse_args(argv)

    from .data import load_ohlcv, synthetic_ohlcv
    from .osint.replay import replay_events
    from .osint.schema import AssetClass, Direction

    if args.ticker:
        bars = load_ohlcv(args.ticker, start=args.start)
        label = args.ticker
    else:
        bars = synthetic_ohlcv(bars=args.bars, seed=args.seed)
        label = f"SYNTHETIC(seed={args.seed})"

    events = _synthetic_events(bars, every=args.every, origins=args.origins)
    replay = replay_events(
        bars,
        events,
        symbol=label,
        asset_class=AssetClass.EQUITY,
        direction=Direction.LONG,
        hold_bars=args.hold_bars,
    )

    print(f"\n=== OSINT event archetype on {label} ({len(bars)} bars) ===")
    print(f"Events fed:  {len(events)}")
    print(f"  accepted:  {replay.accepted}")
    print(f"  queued:    {replay.queued}")
    print(f"  rejected:  {replay.rejected}  {replay.rejection_reasons}")

    if replay.accepted + replay.queued == 0:
        print("\nNo signals passed the gates. Nothing to backtest — which is a result.")
        return 0

    # lag=0: replay already enters on the bar AFTER the event.
    result = compare(bars["Close"], replay.positions, lag=0, num_trials=args.trials)
    print()
    print(result.to_table())
    print(
        "\nSynthetic events are a plumbing exercise, not evidence. Real archived "
        "alerts are required before any of this means anything.\n"
        if not args.ticker
        else ""
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
