from __future__ import annotations

from decimal import Decimal
from uuid import uuid4

from refactored_engine.domain.enums import DecisionStatus, Mode
from refactored_engine.domain.models import OrderIntent, TradeProposal
from refactored_engine.execution.base import ExecutionAdapter
from refactored_engine.persistence.database import Database
from refactored_engine.risk.controller import RiskContext, RiskController


class SafetyPipeline:
    """The only supported proposal-to-order path."""

    def __init__(self, risk: RiskController, execution: ExecutionAdapter,
                 database: Database, mode: Mode, maximum_slippage: Decimal) -> None:
        self.risk = risk
        self.execution = execution
        self.database = database
        self.mode = mode
        self.maximum_slippage = maximum_slippage

    def process(self, proposal: TradeProposal, context: RiskContext):
        if not self.database.has_record("market_observation", context.market.event_id):
            if not self.database.append(
                "market_observation",
                context.market.event_id,
                context.market,
                context.market.event_time_utc,
            ) and not self.database.has_record("market_observation", context.market.event_id):
                raise RuntimeError("market observation could not be persisted")
        if not self.database.has_record("account_snapshot", context.account.snapshot_id):
            if not self.database.append(
                "account_snapshot",
                context.account.snapshot_id,
                context.account,
                context.account.captured_at_utc,
            ) and not self.database.has_record("account_snapshot", context.account.snapshot_id):
                raise RuntimeError("account snapshot could not be persisted")
        missing_inputs = [
            event_id for event_id in proposal.market_event_ids
            if not self.database.has_record("market_observation", event_id)
            and not self.database.has_record("completed_bar", event_id)
        ]
        if missing_inputs:
            raise RuntimeError(
                f"trade proposal references market inputs that are not durable: {missing_inputs}"
            )
        if not self.database.append("trade_proposal", proposal.proposal_id, proposal):
            raise ValueError("duplicate proposal ID")
        decision = self.risk.evaluate(proposal, context)
        self.database.append("risk_decision", decision.decision_id, decision)
        if decision.status not in (DecisionStatus.APPROVED, DecisionStatus.REDUCED):
            return decision, None, None
        intent = OrderIntent(
            intent_id=f"intent-{uuid4().hex}", decision_id=decision.decision_id,
            instrument=proposal.instrument, side=proposal.side,
            quantity=decision.approved_quantity, order_type=proposal.entry_style,
            entry_price=(context.market.ask if proposal.side.value == "BUY" else context.market.bid),
            stop_price=proposal.mandatory_stop,
            target_price=proposal.optional_target, maximum_slippage=self.maximum_slippage,
            created_at_utc=context.now, expires_at_utc=proposal.expires_at_utc,
            mode=self.mode,
        )
        if not self.database.append("order_intent", intent.intent_id, intent):
            raise RuntimeError("order intent could not be persisted")
        event = self.execution.submit_order(intent)
        self.database.append("broker_order_event", event.event_id, event)
        return decision, intent, event
