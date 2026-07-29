from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from refactored_engine.app.lifecycle import SafetyPipeline
from refactored_engine.config.models import ClockConfig, RiskConfig
from refactored_engine.domain.enums import Mode, Side
from refactored_engine.domain.models import AccountSnapshot, InstrumentSpec, MarketObservation, TradeProposal
from refactored_engine.execution.simulator import SimulatorExecutionAdapter
from refactored_engine.persistence.database import Database
from refactored_engine.monitoring.audit import AuditChainBuilder
from refactored_engine.risk.controller import RiskContext, RiskController
from refactored_engine.risk.policy import RiskDayState


def test_approved_proposal_is_persisted_before_idempotent_simulated_fill(tmp_path):
    now = datetime.now(timezone.utc).replace(microsecond=0)
    db = Database(f"sqlite:///{tmp_path / 'pipeline.db'}")
    db.initialize()
    market = MarketObservation(event_id="m1", instrument="XAUUSD", bid=Decimal("2300"),
        ask=Decimal("2300.10"), event_time_utc=now, received_time_utc=now,
        source="test", source_sequence="1", is_stale=False)
    account = AccountSnapshot(snapshot_id="a1", balance=Decimal("100000"), equity=Decimal("100000"),
        floating_profit_loss=Decimal("0"), closed_profit_loss_for_risk_day=Decimal("0"),
        commission_for_risk_day=Decimal("0"), swap_for_risk_day=Decimal("0"), margin_used=Decimal("0"),
        free_margin=Decimal("100000"), open_cash_risk=Decimal("0"), broker_time=now,
        captured_at_utc=now, source="test")
    spec = InstrumentSpec(instrument="XAUUSD", contract_size=Decimal("100"), tick_size=Decimal("0.01"),
        tick_value=Decimal("1"), quantity_minimum=Decimal("0.01"), quantity_maximum=Decimal("10"),
        quantity_step=Decimal("0.01"))
    proposal = TradeProposal(proposal_id="p1", strategy_id="cautious_gold_v1", strategy_version="1",
        instrument="XAUUSD", side=Side.BUY, entry_style="MARKET", suggested_entry=Decimal("2300.10"),
        mandatory_stop=Decimal("2299.10"), optional_target=Decimal("2302.10"), proposal_time_utc=now,
        expires_at_utc=now + timedelta(hours=1), reason_codes=["TEST"], market_event_ids=["m1"])
    simulator = SimulatorExecutionAdapter()
    simulator.connect()
    simulator.set_market(market)
    pipeline = SafetyPipeline(RiskController(RiskConfig(), ClockConfig()), simulator, db, Mode.PAPER, Decimal("0.2"))
    context = RiskContext(now=now, market=market, account=account, instrument=spec,
        day=RiskDayState(Decimal("100000"), Decimal("100000")))
    decision, intent, event = pipeline.process(proposal, context)
    assert decision.status.value == "APPROVED"
    assert event.event_type == "FILLED"
    assert [row["record_type"] for row in db.records()] == [
        "market_observation", "account_snapshot", "trade_proposal",
        "risk_decision", "order_intent", "broker_order_event"]
    assert simulator.submit_order(intent).event_id == event.event_id
    chain = AuditChainBuilder(db).build(event.event_id)
    assert chain["complete"] is True
    assert chain["broker_event"]["event_id"] == event.event_id
    assert chain["order_intent"]["intent_id"] == intent.intent_id
    assert chain["risk_decision"]["decision_id"] == decision.decision_id
    assert chain["trade_proposal"]["proposal_id"] == proposal.proposal_id
    assert chain["market_inputs"][0]["record_id"] == market.event_id
    assert chain["versions"]["policy"] == "cautious-v1"

    missing_input = proposal.model_copy(update={
        "proposal_id": "p2",
        "market_event_ids": ["not-persisted"],
    })
    with pytest.raises(RuntimeError, match="not durable"):
        pipeline.process(missing_input, context)
    assert not any(
        row["record_type"] == "order_intent"
        and row["payload"]["decision_id"] != decision.decision_id
        for row in db.records()
    )
