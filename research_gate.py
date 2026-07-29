"""Deterministic, risk-reducing use of research signals."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

import pandas as pd

from research_models import ResearchSignal, parse_utc


@dataclass(frozen=True)
class GateConfig:
    minimum_confidence: float = 0.60
    conflict_multiplier: float = 0.25
    neutral_multiplier: float = 0.75
    stale_multiplier: float = 0.0


class ResearchRiskGate:
    """Scale or veto a strategy; never create exposure by itself."""

    def __init__(self, config: Optional[GateConfig] = None) -> None:
        self.config = config or GateConfig()

    def apply(
        self,
        positions: pd.Series,
        signals: Iterable[ResearchSignal],
        ticker: str,
    ) -> pd.Series:
        gated = positions.astype(float).copy()
        relevant = sorted(
            (item for item in signals if item.ticker.upper() == ticker.upper()),
            key=lambda item: parse_utc(item.as_of),
        )
        if not relevant:
            return gated

        for timestamp in gated.index:
            when = pd.Timestamp(timestamp)
            if when.tzinfo is None:
                when = when.tz_localize("UTC")
            else:
                when = when.tz_convert("UTC")
            active = [
                item for item in relevant
                if parse_utc(item.as_of) <= when.to_pydatetime() < parse_utc(item.expires_at)
            ]
            if not active:
                continue
            signal = active[-1]
            multiplier = self._multiplier(float(gated.loc[timestamp]), signal)
            gated.loc[timestamp] *= multiplier
        return gated

    def _multiplier(self, position: float, signal: ResearchSignal) -> float:
        if signal.confidence < self.config.minimum_confidence:
            return 1.0
        if any(item.stale for item in signal.evidence):
            return self.config.stale_multiplier
        multiplier = signal.risk_multiplier
        if signal.direction == "neutral":
            return min(multiplier, self.config.neutral_multiplier)
        conflicts = (position > 0 and signal.direction == "bearish") or (
            position < 0 and signal.direction == "bullish"
        )
        if conflicts:
            return min(multiplier, self.config.conflict_multiplier)
        return multiplier

