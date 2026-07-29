from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from uuid import uuid4

from refactored_engine.config.models import ClockConfig, RiskConfig
from refactored_engine.domain.enums import DecisionStatus, Side
from refactored_engine.domain.models import (
    AccountSnapshot, InstrumentSpec, MarketObservation, ResearchEvidence, ResearchWarning,
    RiskDecision, TradeProposal,
)
from refactored_engine.research.warning_gate import WarningGate
from .policy import RiskDayState, daily_limit_reached, effective_day_result, total_drawdown_reached
from .sizing import size_for_cash_risk


@dataclass(frozen=True)
class RiskContext:
    now: datetime
    market: MarketObservation
    account: AccountSnapshot
    instrument: InstrumentSpec
    day: RiskDayState
    warnings: list[ResearchWarning] = field(default_factory=list)
    research_evidence: list[ResearchEvidence] = field(default_factory=list)
    research_required: bool = False
    research_fresh: bool = True
    emergency_stop_active: bool = False
    broker_known: bool = True
    positions_reconciled: bool = True
    database_writable: bool = True
    execution_lock_satisfied: bool = True
    live_lock_satisfied: bool = True
    open_positions_for_instrument: int = 0


class RiskController:
    def __init__(self, config: RiskConfig, clock: ClockConfig) -> None:
        self.config = config
        self.clock = clock

    def evaluate(self, proposal: TradeProposal, context: RiskContext) -> RiskDecision:
        reasons: list[str] = []
        now = context.now.astimezone(timezone.utc)
        if context.emergency_stop_active:
            reasons.append("EMERGENCY_STOP_ACTIVE")
        if not context.database_writable:
            reasons.append("DATABASE_UNAVAILABLE")
        if not context.broker_known:
            reasons.append("BROKER_STATE_UNKNOWN")
        if not context.positions_reconciled:
            reasons.append("POSITION_MISMATCH")
        if not context.execution_lock_satisfied:
            reasons.append("EXECUTION_LOCK_NOT_SATISFIED")
        if not context.live_lock_satisfied:
            reasons.append("LIVE_LOCK_NOT_SATISFIED")
        if context.research_required and not context.research_fresh:
            reasons.append("RESEARCH_UNAVAILABLE_OR_OLD")
        if context.market.is_stale or now - context.market.received_time_utc > timedelta(seconds=self.clock.market_max_age_seconds):
            reasons.append("MARKET_DATA_OLD")
        if now - context.account.captured_at_utc > timedelta(seconds=self.clock.account_max_age_seconds):
            reasons.append("ACCOUNT_DATA_OLD")
        if proposal.expires_at_utc <= now:
            reasons.append("PROPOSAL_EXPIRED")
        if proposal.instrument != context.instrument.instrument:
            reasons.append("INSTRUMENT_NOT_PERMITTED")
        spread_points = (context.market.ask - context.market.bid) / context.instrument.tick_size
        if spread_points > self.config.maximum_spread_points:
            reasons.append("SPREAD_TOO_WIDE")
        executable_entry = context.market.ask if proposal.side == Side.BUY else context.market.bid
        if proposal.side == Side.BUY and proposal.mandatory_stop >= executable_entry:
            reasons.append("STOP_INVALID_AT_EXECUTABLE_PRICE")
        if proposal.side == Side.SELL and proposal.mandatory_stop <= executable_entry:
            reasons.append("STOP_INVALID_AT_EXECUTABLE_PRICE")
        stop_points = abs(executable_entry - proposal.mandatory_stop) / context.instrument.tick_size
        if stop_points < self.config.minimum_stop_distance_points:
            reasons.append("STOP_TOO_CLOSE")
        if stop_points > self.config.maximum_stop_distance_points:
            reasons.append("STOP_TOO_FAR")
        if self.config.one_position_per_instrument and context.open_positions_for_instrument:
            reasons.append("POSITION_ALREADY_OPEN")
        if context.day.trades >= self.config.maximum_trades_per_risk_day:
            reasons.append("TRADE_LIMIT_REACHED")
        if context.day.consecutive_losses >= self.config.maximum_consecutive_losses:
            reasons.append("LOSS_LIMIT_REACHED")
        if context.day.last_loss_at and now < context.day.last_loss_at + timedelta(minutes=self.config.cooldown_after_loss_minutes):
            reasons.append("LOSS_COOLDOWN_ACTIVE")
        day_result = effective_day_result(
            context.account.closed_profit_loss_for_risk_day,
            context.account.floating_profit_loss,
            context.account.commission_for_risk_day,
            context.account.swap_for_risk_day,
        )
        if daily_limit_reached(context.day, day_result, self.config):
            reasons.append("DAILY_LOSS_LIMIT_REACHED")
        if total_drawdown_reached(context.day, context.account.equity, self.config):
            reasons.append("TOTAL_DRAWDOWN_LIMIT_REACHED")

        active_warnings = [w for w in context.warnings if w.as_of_utc <= now < w.expires_at_utc]
        multiplier = WarningGate().active_multiplier(
            active_warnings, context.research_evidence, now,
        ) if active_warnings else Decimal("1")
        if multiplier == 0:
            reasons.append("RESEARCH_VETO")
        status = DecisionStatus.SYSTEM_BLOCKED if reasons else DecisionStatus.APPROVED
        quantity = Decimal("0")
        approved_cash = Decimal("0")
        if not reasons:
            base_cash = context.account.equity * self.config.risk_per_trade_pct / Decimal("100")
            open_limit = context.account.equity * self.config.maximum_open_risk_pct / Decimal("100")
            available = max(Decimal("0"), open_limit - context.account.open_cash_risk)
            requested_cash = min(base_cash * multiplier, available)
            quantity, approved_cash = size_for_cash_risk(
                requested_cash, executable_entry, proposal.mandatory_stop, context.instrument,
            )
            if quantity == 0:
                reasons.append("QUANTITY_BELOW_BROKER_MINIMUM")
                status = DecisionStatus.REJECTED
            elif multiplier < 1 or approved_cash < base_cash:
                status = DecisionStatus.REDUCED
        return RiskDecision(
            decision_id=f"risk-{uuid4().hex}", proposal_id=proposal.proposal_id,
            decision_time_utc=now, status=status, approved_quantity=quantity,
            approved_cash_risk=approved_cash, risk_multiplier=multiplier,
            rejection_codes=reasons, policy_version=self.config.policy_version,
            account_snapshot_id=context.account.snapshot_id,
            research_warning_ids=[w.warning_id for w in active_warnings],
        )
