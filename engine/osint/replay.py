"""
Historical replay: turn a timestamped event log into a position series that
the standard harness can backtest.

This is the point of the whole exercise. The architecture doc asserts that a
5/5-corroborated geopolitical alert is tradeable. That is a *hypothesis*, and
an expensive one to test with live capital. Replaying archived events through
the same gates and the same harness that every other archetype runs through
turns it into a measurable claim: does it beat buy-and-hold net of costs, or
not?

Look-ahead discipline: at event time t, the market context is built strictly
from bars at or before t, and the resulting position is applied from the NEXT
bar. There is no path by which tomorrow's price informs today's entry.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from ..harness import average_true_range
from .gates import GateConfig
from .pipeline import AgentDecision, AgentState, MarketContext, ResearchAgent
from .schema import AssetClass, Decision, Direction, OsintEvent


@dataclass(frozen=True)
class ReplayResult:
    positions: pd.Series
    decisions: tuple[AgentDecision, ...]
    accepted: int
    rejected: int
    queued: int

    @property
    def rejection_reasons(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for d in self.decisions:
            name = d.rejected_by
            if name:
                counts[name] = counts.get(name, 0) + 1
        return dict(sorted(counts.items(), key=lambda kv: -kv[1]))


def build_market_context(
    bars: pd.DataFrame,
    as_of: datetime,
    symbol: str,
    asset_class: AssetClass,
    atr_period: int = 14,
    chokepoint_baseline: Sequence[float] = (),
) -> MarketContext | None:
    """
    Market state as it was knowable at `as_of`.

    Returns None when there is not enough history for a valid ATR — which the
    stop-loss gate then turns into a rejection. Silently substituting a
    default ATR here would be exactly the kind of quiet fudge that makes a
    backtest lie.
    """
    if bars.empty:
        return None

    index = bars.index
    if getattr(index, "tz", None) is None:
        cutoff = as_of.astimezone(UTC).replace(tzinfo=None)
    else:
        cutoff = as_of

    visible = bars.loc[index <= cutoff]
    if len(visible) < atr_period + 1:
        return None

    atr_series = average_true_range(
        visible["High"], visible["Low"], visible["Close"], period=atr_period
    )
    atr = float(atr_series.iloc[-1])
    price = float(visible["Close"].iloc[-1])

    if not np.isfinite(atr) or not np.isfinite(price):
        return None

    return MarketContext(
        symbol=symbol,
        asset_class=asset_class,
        price=price,
        atr=atr,
        chokepoint_baseline=tuple(chokepoint_baseline),
    )


def replay_events(
    bars: pd.DataFrame,
    events: Iterable[OsintEvent],
    symbol: str,
    asset_class: AssetClass,
    direction: Direction = Direction.LONG,
    hold_bars: int = 5,
    agent: ResearchAgent | None = None,
    config: GateConfig | None = None,
    chokepoint_baseline: Sequence[float] = (),
) -> ReplayResult:
    """
    Run archived events through the live gate chain and emit positions.

    Args:
        bars:       OHLCV, datetime-indexed ascending
        hold_bars:  how many bars to stay in after an accepted signal. Event
                    theses decay fast; holding for weeks turns an event trade
                    into an accidental trend trade and measures the wrong thing.

    A QUEUE decision (market shut) is entered at the first bar at or after the
    release time, which is the honest simulation of "wait for the open".
    """
    agent = agent or ResearchAgent(config=config or GateConfig())
    state = AgentState()

    positions = pd.Series(0.0, index=bars.index)
    decisions: list[AgentDecision] = []
    accepted = rejected = queued = 0

    index_is_naive = getattr(bars.index, "tz", None) is None

    for event in sorted(events, key=lambda e: e.timestamp):
        context = build_market_context(
            bars, event.timestamp, symbol, asset_class, chokepoint_baseline=chokepoint_baseline
        )
        if context is None:
            continue

        decision = agent.evaluate(
            event, context, direction, now=event.timestamp, state=state
        )
        decisions.append(decision)

        if decision.decision is Decision.REJECT or decision.signal is None:
            rejected += 1
            continue

        if decision.decision is Decision.QUEUE:
            queued += 1
            entry_time = decision.signal.release_at or event.timestamp
        else:
            accepted += 1
            entry_time = event.timestamp

        cutoff = (
            entry_time.astimezone(UTC).replace(tzinfo=None)
            if index_is_naive
            else entry_time
        )

        # Enter on the NEXT bar strictly after the decision. searchsorted with
        # side="right" is what enforces that; using the concurrent bar would
        # be trading on a close we could not have reached.
        start = int(bars.index.searchsorted(cutoff, side="right"))
        if start >= len(bars):
            continue
        end = min(start + hold_bars, len(bars))

        exposure = 1.0 if direction is Direction.LONG else -1.0
        positions.iloc[start:end] = exposure

    return ReplayResult(
        positions=positions,
        decisions=tuple(decisions),
        accepted=accepted,
        rejected=rejected,
        queued=queued,
    )
