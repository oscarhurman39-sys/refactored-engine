"""
The Research Agent: OsintEvent in, TradeSignal (or a documented rejection) out.

Deterministic and side-effect free by design — the same event and the same
clock always produce the same decision. That is what makes it replayable over
history, which is what makes the whole premise falsifiable rather than
merely plausible.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime

from .gates import (
    GateConfig,
    SessionWindow,
    compute_atr_stop,
    gate_budget,
    gate_chokepoint,
    gate_corroboration,
    gate_dedupe,
    gate_session,
    gate_staleness,
    gate_stop_loss,
)
from .schema import (
    AssetClass,
    Decision,
    Direction,
    GateResult,
    OsintEvent,
    TradeSignal,
)


@dataclass(frozen=True)
class MarketContext:
    """
    Everything the agent needs to know about the instrument at decision time.

    `atr` and `price` must be computed from data available at or before the
    event timestamp. In backtest this is enforced by the replay layer; in live
    trading it is true by construction.
    """

    symbol: str
    asset_class: AssetClass
    price: float | None
    atr: float | None
    chokepoint_baseline: Sequence[float] = ()


@dataclass
class AgentState:
    """Mutable run state: what's been seen, what's been fired."""

    seen_event_ids: set[str] = field(default_factory=set)
    signals_today: int = 0
    open_signals: int = 0
    _current_day: str | None = None

    def roll_day(self, now: datetime) -> None:
        day = now.astimezone(UTC).strftime("%Y-%m-%d")
        if day != self._current_day:
            self._current_day = day
            self.signals_today = 0


@dataclass(frozen=True)
class AgentDecision:
    """Full audit record. A rejection is a first-class result, not a `None`."""

    event_id: str
    decision: Decision
    gate_log: tuple[GateResult, ...]
    signal: TradeSignal | None = None

    @property
    def rejected_by(self) -> str | None:
        for g in self.gate_log:
            if g.blocking:
                return g.name
        return None


def _signal_id(event_id: str, symbol: str) -> str:
    return hashlib.sha256(f"{event_id}:{symbol}".encode()).hexdigest()[:16]


class ResearchAgent:
    """
    Runs the gate chain. Gates are evaluated in order and the chain stops at
    the first REJECT, so the audit log tells you exactly what killed a signal
    instead of a wall of independent failures.
    """

    def __init__(
        self,
        config: GateConfig | None = None,
        sessions: Mapping[AssetClass, SessionWindow] | None = None,
    ) -> None:
        self.config = config or GateConfig()
        self.sessions = dict(sessions) if sessions else None

    def evaluate(
        self,
        event: OsintEvent,
        context: MarketContext,
        direction: Direction,
        now: datetime | None = None,
        state: AgentState | None = None,
    ) -> AgentDecision:
        now = now or datetime.now(UTC)
        if now.tzinfo is None:
            raise ValueError("now must be timezone-aware (use UTC)")
        state = state if state is not None else AgentState()
        state.roll_day(now)

        log: list[GateResult] = []

        def run(gate: GateResult) -> AgentDecision | None:
            log.append(gate)
            if gate.blocking:
                return AgentDecision(event.event_id, Decision.REJECT, tuple(log))
            return None

        for gate in (
            gate_staleness(event, now, self.config),
            gate_dedupe(event, state.seen_event_ids),
            gate_corroboration(event, self.config),
        ):
            early = run(gate)
            if early:
                return early

        # Chokepoint delta applies to commodity theses only — it is the
        # evidence that the story has a physical supply mechanism behind it.
        if context.asset_class is AssetClass.COMMODITY:
            early = run(
                gate_chokepoint(
                    event.transit_count, context.chokepoint_baseline, self.config
                )
            )
            if early:
                return early

        early = run(gate_stop_loss(context.atr, context.price, self.config))
        if early:
            return early

        early = run(gate_budget(state.signals_today, state.open_signals, self.config))
        if early:
            return early

        session = gate_session(context.asset_class, now, self.sessions)
        log.append(session)
        if session.blocking:
            return AgentDecision(event.event_id, Decision.REJECT, tuple(log))

        stop = compute_atr_stop(context.atr, context.price, self.config)
        if stop is None:  # unreachable via gate_stop_loss, belt-and-braces
            return AgentDecision(event.event_id, Decision.REJECT, tuple(log))

        release_at = session.detail.get("release_at") if session.decision is Decision.QUEUE else None

        signal = TradeSignal(
            signal_id=_signal_id(event.event_id, context.symbol),
            asset_class=context.asset_class,
            symbol=context.symbol,
            direction=direction,
            confidence_score=self._confidence(event),
            recommended_stop=stop,
            decision=session.decision,
            issued_at=now,
            source_event_id=event.event_id,
            release_at=release_at,
            gate_log=tuple(log),
        )

        state.seen_event_ids.add(event.event_id)
        state.signals_today += 1

        return AgentDecision(event.event_id, session.decision, tuple(log), signal)

    def _confidence(self, event: OsintEvent) -> float:
        """
        Confidence blends corroboration depth with upstream severity.

        Capped at 0.95: nothing derived from a news feed deserves to be called
        near-certain, and leaving headroom stops downstream position sizing
        from ever seeing a 1.0.
        """
        depth = min(event.origin_count / max(self.config.min_origins, 1), 1.0)
        return round(min(0.5 * depth + 0.5 * event.severity, 0.95), 4)
