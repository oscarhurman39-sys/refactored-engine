from __future__ import annotations

from decimal import Decimal
from typing import Any

from refactored_engine.config.models import AppConfig
from refactored_engine.strategies.base import StrategyFactory
from refactored_engine.strategies.cautious_gold import Bar
from .experiments import isolated_replay


class LookAheadError(AssertionError):
    """Raised when truncating the future changes the past."""


def lookahead_report(
    config: AppConfig,
    bars: list[Bar],
    *,
    truncations: tuple[int, ...] = (100, 300),
    spread_points: Decimal = Decimal("10"),
    strategy_factory: StrategyFactory | None = None,
    data_aware_factory: Any | None = None,
) -> dict[str, Any]:
    """Truncate the future and require the past to be unchanged.

    A decision taken at bar *t* can only use information available at *t*, so
    deleting bars after *t* must not change it. This runs the replay on the
    full series and on shortened copies, then compares every trade that closed
    before the cut. Any difference means something reached forward, and no
    performance number from that pair is meaningful.

    Pass `data_aware_factory(config, bars) -> strategy` for any strategy that
    derives state from the dataset it is given — full-sample means, standard
    deviations, fitted scalers, trained models. Those are the most common real
    leaks, and they are only detectable if the factory is rebuilt from each
    truncated series, which is what this argument enables.

    Two limits, stated so the check is not over-trusted. It cannot see a
    strategy that holds its own private reference to the complete history,
    because such a strategy behaves identically no matter what the engine
    hands it. And it cannot see misuse of a price it was legitimately given;
    the engine's next-open execution rule is the backstop for that.
    """
    if not truncations:
        raise ValueError("at least one truncation length is required")

    def factory_for(series: list[Bar]) -> StrategyFactory | None:
        if data_aware_factory is None:
            return strategy_factory
        return lambda candidate: data_aware_factory(candidate, series)

    baseline = isolated_replay(
        config, bars, spread_points=spread_points, strategy_factory=factory_for(bars),
    )
    checks: list[dict[str, Any]] = []
    for truncation in truncations:
        if truncation < 1 or truncation >= len(bars):
            raise ValueError(f"truncation {truncation} is outside the available bars")
        shortened = bars[:-truncation]
        cut_at = shortened[-1].completed_at_utc
        candidate = isolated_replay(
            config, shortened, spread_points=spread_points,
            strategy_factory=factory_for(shortened),
        )
        expected = _trades_before(baseline, cut_at)
        actual = _trades_before(candidate, cut_at)
        differences = _differences(expected, actual)
        checks.append({
            "truncated_bars": truncation,
            "cut_at_utc": cut_at.isoformat(),
            "compared_trades": len(expected),
            "matches": not differences,
            "differences": differences[:5],
        })

    leaked = [item for item in checks if not item["matches"]]
    compared = sum(int(item["compared_trades"]) for item in checks)
    return {
        "type": "lookahead_check",
        "clean": not leaked,
        "checks": checks,
        "compared_trades": compared,
        "inconclusive": compared == 0,
        "plain_english": (
            "Truncating the future changed a past decision; this result is not "
            "trustworthy."
            if leaked else
            "No trades were produced before the cut, so nothing was actually "
            "compared and this check proves nothing."
            if compared == 0 else
            "Deleting future bars left every earlier trade unchanged."
        ),
    }


def assert_no_lookahead(
    config: AppConfig,
    bars: list[Bar],
    *,
    truncations: tuple[int, ...] = (100, 300),
    spread_points: Decimal = Decimal("10"),
    strategy_factory: StrategyFactory | None = None,
    data_aware_factory: Any | None = None,
) -> dict[str, Any]:
    """`lookahead_report`, but raising so a caller cannot ignore the result."""
    report = lookahead_report(
        config, bars, truncations=truncations, spread_points=spread_points,
        strategy_factory=strategy_factory, data_aware_factory=data_aware_factory,
    )
    if not report["clean"]:
        raise LookAheadError(report["plain_english"])
    return report


def _trades_before(result: dict[str, Any], cut_at) -> list[dict[str, Any]]:
    """Trades that both opened and closed strictly before the cut.

    A position still open at the cut is excluded: the shortened run has no
    later bars to close it on, so a difference there reflects the missing
    future rather than a leak.
    """
    boundary = cut_at.isoformat()
    return [
        trade for trade in result["trades"]
        if trade.get("closed_at") and str(trade["closed_at"]) < boundary
    ]


def _differences(
    expected: list[dict[str, Any]], actual: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    differences: list[dict[str, Any]] = []
    if len(expected) != len(actual):
        differences.append({
            "reason": "TRADE_COUNT_CHANGED",
            "with_future": len(expected),
            "without_future": len(actual),
        })
    for index, (left, right) in enumerate(zip(expected, actual)):
        for field in ("entry_price", "exit_price", "quantity", "side", "exit_reason"):
            if str(left.get(field)) != str(right.get(field)):
                differences.append({
                    "reason": "TRADE_CHANGED",
                    "index": index,
                    "field": field,
                    "with_future": str(left.get(field)),
                    "without_future": str(right.get(field)),
                })
    return differences
