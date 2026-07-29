from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .enums import DecisionStatus, Mode, Side


UTC = timezone.utc


def utc_now() -> datetime:
    return datetime.now(UTC)


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    schema_version: str = "1.0"


class MarketObservation(Contract):
    event_id: str
    instrument: str
    bid: Decimal = Field(gt=0)
    ask: Decimal = Field(gt=0)
    event_time_utc: datetime
    received_time_utc: datetime
    source: str
    source_sequence: str
    is_stale: bool = False

    @model_validator(mode="after")
    def validate_market(self) -> "MarketObservation":
        if self.ask < self.bid:
            raise ValueError("ask must be greater than or equal to bid")
        if self.event_time_utc > self.received_time_utc + timedelta(minutes=5):
            raise ValueError("market event is unreasonably ahead of receipt time")
        return self


class TradeProposal(Contract):
    proposal_id: str
    strategy_id: str
    strategy_version: str
    instrument: str
    side: Side
    entry_style: Literal["MARKET", "LIMIT", "STOP"]
    suggested_entry: Decimal = Field(gt=0)
    mandatory_stop: Decimal = Field(gt=0)
    optional_target: Decimal | None = Field(default=None, gt=0)
    proposal_time_utc: datetime
    expires_at_utc: datetime
    reason_codes: list[str]
    market_event_ids: list[str]

    @model_validator(mode="after")
    def validate_proposal(self) -> "TradeProposal":
        if self.instrument.upper() != "XAUUSD":
            raise ValueError("version one execution permits XAUUSD only")
        if self.expires_at_utc <= self.proposal_time_utc:
            raise ValueError("proposal expiry must be after proposal time")
        if self.side == Side.BUY and self.mandatory_stop >= self.suggested_entry:
            raise ValueError("buy stop must be below entry")
        if self.side == Side.SELL and self.mandatory_stop <= self.suggested_entry:
            raise ValueError("sell stop must be above entry")
        return self


class ResearchEvidence(Contract):
    evidence_id: str
    provider: str
    provider_record_id: str
    tool_name: str
    request_arguments: dict[str, Any]
    observed_at_utc: datetime
    collected_at_utc: datetime
    expires_at_utc: datetime
    is_stale: bool
    raw_payload_hash: str
    raw_payload_location: str
    summary: str
    request_time_utc: datetime | None = None
    response_time_utc: datetime | None = None
    retry_count: int = Field(default=0, ge=0)
    error: str | None = None


class ResearchToolDefinition(Contract):
    name: str
    description: str = ""
    input_schema: dict[str, Any]
    discovered_at_utc: datetime
    catalog_hash: str


class ResearchCollectionEvent(Contract):
    event_id: str
    provider: str
    tool_name: str
    request_arguments: dict[str, Any]
    request_time_utc: datetime
    response_time_utc: datetime
    status: Literal["SUCCESS", "ERROR", "SKIPPED_NOT_DUE"]
    retry_count: int = Field(default=0, ge=0)
    evidence_id: str | None = None
    response_hash: str | None = None
    error_type: str | None = None
    error_message: str | None = None

    @model_validator(mode="after")
    def validate_collection_event(self) -> "ResearchCollectionEvent":
        if self.status == "SUCCESS" and (not self.evidence_id or not self.response_hash):
            raise ValueError("successful research collection requires evidence and response hash")
        if self.status == "ERROR" and not self.error_message:
            raise ValueError("failed research collection requires an error message")
        return self


class ResearchWarning(Contract):
    warning_id: str
    instrument: str
    as_of_utc: datetime
    expires_at_utc: datetime
    severity: Literal["INFO", "CAUTION", "HIGH", "VETO"]
    confidence: Decimal = Field(ge=0, le=1)
    maximum_risk_multiplier: Decimal = Field(ge=0, le=1)
    direction: Literal["BULLISH", "BEARISH", "NEUTRAL"]
    reason_codes: list[str]
    evidence_ids: list[str]
    generator_name: str
    generator_version: str

    @model_validator(mode="after")
    def validate_warning(self) -> "ResearchWarning":
        if not self.evidence_ids:
            raise ValueError("a warning requires evidence")
        if self.expires_at_utc <= self.as_of_utc:
            raise ValueError("warning expiry must be after its as-of time")
        return self


class AccountSnapshot(Contract):
    snapshot_id: str
    balance: Decimal
    equity: Decimal = Field(gt=0)
    floating_profit_loss: Decimal
    closed_profit_loss_for_risk_day: Decimal
    commission_for_risk_day: Decimal
    swap_for_risk_day: Decimal
    margin_used: Decimal = Field(ge=0)
    free_margin: Decimal
    open_cash_risk: Decimal = Field(ge=0)
    broker_time: datetime
    captured_at_utc: datetime
    source: str


class InstrumentSpec(Contract):
    instrument: str = "XAUUSD"
    contract_size: Decimal = Field(gt=0)
    tick_size: Decimal = Field(gt=0)
    tick_value: Decimal = Field(gt=0)
    quantity_minimum: Decimal = Field(gt=0)
    quantity_maximum: Decimal = Field(gt=0)
    quantity_step: Decimal = Field(gt=0)


class RiskDecision(Contract):
    decision_id: str
    proposal_id: str
    decision_time_utc: datetime
    status: DecisionStatus
    approved_quantity: Decimal = Field(ge=0)
    approved_cash_risk: Decimal = Field(ge=0)
    risk_multiplier: Decimal = Field(ge=0, le=1)
    rejection_codes: list[str]
    policy_version: str
    account_snapshot_id: str
    research_warning_ids: list[str]


class OrderIntent(Contract):
    intent_id: str
    decision_id: str
    instrument: str
    side: Side
    quantity: Decimal = Field(gt=0)
    order_type: Literal["MARKET", "LIMIT", "STOP"]
    entry_price: Decimal = Field(gt=0)
    stop_price: Decimal = Field(gt=0)
    target_price: Decimal | None = Field(default=None, gt=0)
    maximum_slippage: Decimal = Field(ge=0)
    created_at_utc: datetime
    expires_at_utc: datetime
    mode: Mode


class BrokerOrderEvent(Contract):
    event_id: str
    intent_id: str
    event_type: Literal[
        "SUBMITTED", "ACCEPTED", "REJECTED", "PARTIAL_FILL", "FILLED",
        "CANCELLED", "MODIFIED", "ERROR"
    ]
    occurred_at_utc: datetime
    broker_order_id: str | None = None
    filled_quantity: Decimal = Field(default=Decimal("0"), ge=0)
    fill_price: Decimal | None = Field(default=None, gt=0)
    message: str = ""


class PositionState(Contract):
    position_id: str
    intent_id: str
    instrument: str
    side: Side
    quantity: Decimal = Field(gt=0)
    entry_price: Decimal = Field(gt=0)
    stop_price: Decimal = Field(gt=0)
    target_price: Decimal | None = Field(default=None, gt=0)
    opened_at_utc: datetime
    updated_at_utc: datetime
    broker_position_id: str
    source: Literal["SIMULATOR", "MT5"]


class BrokerPositionSnapshot(Contract):
    broker_position_id: str
    instrument: str
    broker_symbol: str
    side: Side
    quantity: Decimal = Field(gt=0)
    entry_price: Decimal = Field(gt=0)
    stop_price: Decimal | None = Field(default=None, gt=0)
    target_price: Decimal | None = Field(default=None, gt=0)
    opened_at_utc: datetime | None = None
    magic_number: int
    comment: str
    owned_by_system: bool
    intent_id: str | None = None
    intent_traced: bool
    protection_valid: bool
    protection_matches_approval: bool
    quantity_within_approval: bool


class BrokerPendingOrderSnapshot(Contract):
    broker_order_id: str
    instrument: str
    broker_symbol: str
    side: Side
    quantity: Decimal = Field(gt=0)
    order_type: str
    requested_price: Decimal | None = Field(default=None, gt=0)
    stop_price: Decimal | None = Field(default=None, gt=0)
    target_price: Decimal | None = Field(default=None, gt=0)
    created_at_utc: datetime | None = None
    magic_number: int
    comment: str
    owned_by_system: bool
    intent_id: str | None = None
    intent_traced: bool


class ReconciliationReport(Contract):
    matched: bool
    checked_at_utc: datetime
    owned_open_orders: int = Field(ge=0)
    owned_positions: int = Field(ge=0)
    unowned_open_orders: int = Field(ge=0)
    unowned_positions: int = Field(ge=0)
    duplicate_intent_comments: list[str] = Field(default_factory=list)
    unresolved_intent_ids: list[str] = Field(default_factory=list)
    untraceable_owned_tickets: list[str] = Field(default_factory=list)
    unprotected_owned_tickets: list[str] = Field(default_factory=list)
    widened_stop_tickets: list[str] = Field(default_factory=list)
    oversized_position_tickets: list[str] = Field(default_factory=list)
    blocking_reasons: list[str] = Field(default_factory=list)
    blocked_reason: str | None = None

    @model_validator(mode="after")
    def matched_report_has_no_blockers(self) -> "ReconciliationReport":
        if self.matched and (self.blocking_reasons or self.blocked_reason):
            raise ValueError("a matched reconciliation cannot contain blocking reasons")
        return self


class RuntimeHealthSnapshot(Contract):
    state: Literal["CONNECTED", "RECONNECTING", "BLOCKED", "DISCONNECTED"]
    connected: bool
    demo_verified: bool
    account_matches: bool
    symbol_confirmed: bool
    new_entries_enabled: bool
    checked_at_utc: datetime
    blocked_reason: str | None = None
    reconnect_attempt: int = Field(default=0, ge=0)


class EmergencyStopState(Contract):
    active: bool
    activated_at_utc: datetime | None
    activated_by: str
    reason: str
    manual_reset_required: bool = True
    policy_version: str

    @model_validator(mode="after")
    def validate_stop(self) -> "EmergencyStopState":
        if self.active and self.activated_at_utc is None:
            raise ValueError("active emergency stop requires activation time")
        return self


class HealthState(Contract):
    component: str
    level: Literal["HEALTHY", "DEGRADED", "BLOCKED"]
    message: str
    checked_at_utc: datetime
