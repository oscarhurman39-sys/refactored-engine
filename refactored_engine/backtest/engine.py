from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from refactored_engine.app.lifecycle import SafetyPipeline
from refactored_engine.risk.controller import RiskContext
from refactored_engine.strategies.cautious_gold import Bar, CautiousGoldStrategy


@dataclass(frozen=True)
class ReplayResult:
    proposals: int
    approved: int
    reduced: int
    blocked: int
    fills: int
    audit_records: int


class ReplayEngine:
    """Deterministic vertical replay through strategy, risk, audit, and simulator."""

    def __init__(self, strategy: CautiousGoldStrategy, pipeline: SafetyPipeline) -> None:
        self.strategy = strategy
        self.pipeline = pipeline

    def run_step(self, hourly: list[Bar], four_hourly: list[Bar], context: RiskContext) -> ReplayResult:
        proposal = self.strategy.propose(hourly, four_hourly, context.market)
        if proposal is None:
            return ReplayResult(0, 0, 0, 0, 0, len(self.pipeline.database.records()))
        decision, _, event = self.pipeline.process(proposal, context)
        status = decision.status.value
        return ReplayResult(
            proposals=1,
            approved=int(status == "APPROVED"),
            reduced=int(status == "REDUCED"),
            blocked=int(status not in ("APPROVED", "REDUCED")),
            fills=int(event is not None and event.event_type in ("FILLED", "PARTIAL_FILL")),
            audit_records=len(self.pipeline.database.records()),
        )
