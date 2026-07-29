from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from refactored_engine.config.models import ClockConfig, RiskConfig
from refactored_engine.domain.enums import DecisionStatus, Side
from refactored_engine.domain.models import (
    AccountSnapshot, InstrumentSpec, MarketObservation, ResearchEvidence,
    ResearchWarning, TradeProposal,
)
from refactored_engine.persistence.database import Database
from refactored_engine.research.warning_gate import WarningGate
from refactored_engine.risk.controller import RiskContext, RiskController
from refactored_engine.risk.emergency_stop import EmergencyStop
from refactored_engine.risk.policy import RiskDayState
from refactored_engine.risk.sizing import size_for_cash_risk


NOW = datetime.now(timezone.utc).replace(microsecond=0)


def market(**changes):
    values = dict(event_id="market-1", instrument="XAUUSD", bid=Decimal("2300.00"),
                  ask=Decimal("2300.10"), event_time_utc=NOW, received_time_utc=NOW,
                  source="fixture", source_sequence="1", is_stale=False)
    values.update(changes)
    return MarketObservation(**values)


def proposal(**changes):
    values = dict(proposal_id="proposal-1", strategy_id="cautious_gold_v1",
                  strategy_version="1.0", instrument="XAUUSD", side=Side.BUY,
                  entry_style="MARKET", suggested_entry=Decimal("2300.10"),
                  mandatory_stop=Decimal("2299.10"), optional_target=Decimal("2302.10"),
                  proposal_time_utc=NOW, expires_at_utc=NOW + timedelta(hours=1),
                  reason_codes=["TEST"], market_event_ids=["market-1"])
    values.update(changes)
    return TradeProposal(**values)


def account(**changes):
    values = dict(snapshot_id="account-1", balance=Decimal("100000"), equity=Decimal("100000"),
                  floating_profit_loss=Decimal("0"), closed_profit_loss_for_risk_day=Decimal("0"),
                  commission_for_risk_day=Decimal("0"), swap_for_risk_day=Decimal("0"),
                  margin_used=Decimal("0"), free_margin=Decimal("100000"),
                  open_cash_risk=Decimal("0"), broker_time=NOW, captured_at_utc=NOW, source="fixture")
    values.update(changes)
    return AccountSnapshot(**values)


SPEC = InstrumentSpec(instrument="XAUUSD", contract_size=Decimal("100"),
                      tick_size=Decimal("0.01"), tick_value=Decimal("1"),
                      quantity_minimum=Decimal("0.01"), quantity_maximum=Decimal("10"),
                      quantity_step=Decimal("0.01"))


def context(**changes):
    values = dict(now=NOW, market=market(), account=account(), instrument=SPEC,
                  day=RiskDayState(Decimal("100000"), Decimal("100000")))
    values.update(changes)
    return RiskContext(**values)


def controller():
    return RiskController(RiskConfig(), ClockConfig())


def test_strategy_cannot_supply_quantity_and_valid_proposal_is_sized_by_risk():
    assert "quantity" not in TradeProposal.model_fields
    decision = controller().evaluate(proposal(), context())
    assert decision.status == DecisionStatus.APPROVED
    assert decision.approved_quantity == Decimal("2.00")
    assert decision.approved_cash_risk == Decimal("200.00")


def test_wider_stop_produces_smaller_size_and_rounds_down():
    narrow, _ = size_for_cash_risk(Decimal("200"), Decimal("2300"), Decimal("2299"), SPEC)
    wide, _ = size_for_cash_risk(Decimal("200"), Decimal("2300"), Decimal("2298.7"), SPEC)
    assert wide < narrow
    assert wide == Decimal("1.53")


@pytest.mark.parametrize("change,code", [
    ({"emergency_stop_active": True}, "EMERGENCY_STOP_ACTIVE"),
    ({"broker_known": False}, "BROKER_STATE_UNKNOWN"),
    ({"positions_reconciled": False}, "POSITION_MISMATCH"),
    ({"database_writable": False}, "DATABASE_UNAVAILABLE"),
])
def test_uncertain_state_blocks(change, code):
    decision = controller().evaluate(proposal(), context(**change))
    assert decision.status == DecisionStatus.SYSTEM_BLOCKED
    assert code in decision.rejection_codes


def test_floating_costs_and_swaps_count_toward_daily_stop():
    losing = account(floating_profit_loss=Decimal("-700"), commission_for_risk_day=Decimal("-200"),
                     swap_for_risk_day=Decimal("-100"))
    decision = controller().evaluate(proposal(), context(account=losing))
    assert "DAILY_LOSS_LIMIT_REACHED" in decision.rejection_codes


def test_trade_and_consecutive_loss_limits_persist_in_supplied_day_state():
    day = RiskDayState(Decimal("100000"), Decimal("100000"), trades=2, consecutive_losses=2)
    decision = controller().evaluate(proposal(), context(day=day))
    assert "TRADE_LIMIT_REACHED" in decision.rejection_codes
    assert "LOSS_LIMIT_REACHED" in decision.rejection_codes


def test_research_never_increases_and_missing_or_stale_evidence_vetoes():
    evidence = ResearchEvidence(
        evidence_id="e-1", provider="worldmonitor", provider_record_id="wm-1",
        tool_name="get_market_data", request_arguments={}, observed_at_utc=NOW,
        collected_at_utc=NOW, expires_at_utc=NOW + timedelta(hours=1), is_stale=False,
        raw_payload_hash="abc", raw_payload_location="fixture", summary="fixture")
    warning = ResearchWarning(
        warning_id="w-1", instrument="XAUUSD", as_of_utc=NOW,
        expires_at_utc=NOW + timedelta(hours=1), severity="CAUTION", confidence=Decimal("0.8"),
        maximum_risk_multiplier=Decimal("0.25"), direction="BEARISH",
        reason_codes=["CONFLICT"], evidence_ids=["e-1"],
        generator_name="test", generator_version="1")
    gate = WarningGate()
    assert gate.active_multiplier([warning], [evidence], NOW) == Decimal("0.25")
    assert gate.active_multiplier([warning], [], NOW) == Decimal("0")
    stale = evidence.model_copy(update={"is_stale": True})
    assert gate.active_multiplier([warning], [stale], NOW) == Decimal("0")

    reduced = controller().evaluate(proposal(), context(warnings=[warning], research_evidence=[evidence]))
    assert reduced.status == DecisionStatus.REDUCED
    assert reduced.risk_multiplier == Decimal("0.25")
    blocked = controller().evaluate(proposal(), context(warnings=[warning], research_evidence=[]))
    assert "RESEARCH_VETO" in blocked.rejection_codes


def test_required_research_fails_closed_when_unavailable():
    decision = controller().evaluate(
        proposal(), context(research_required=True, research_fresh=False))
    assert "RESEARCH_UNAVAILABLE_OR_OLD" in decision.rejection_codes


def test_emergency_stop_survives_database_restart(tmp_path):
    url = f"sqlite:///{tmp_path / 'state.db'}"
    first = Database(url)
    first.initialize()
    EmergencyStop(first, "v1").activate("test", "drill")
    second = Database(url)
    second.initialize()
    assert EmergencyStop(second, "v1").state().active


def test_market_contract_rejects_crossed_prices():
    with pytest.raises(ValueError):
        market(bid=Decimal("2301"), ask=Decimal("2300"))
