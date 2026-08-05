from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from uuid import uuid4

from refactored_engine.app.lifecycle import SafetyPipeline
from refactored_engine.config.models import AppConfig
from refactored_engine.data.historical import IncrementalAggregator
from refactored_engine.domain.enums import DecisionStatus, Side
from refactored_engine.domain.models import AccountSnapshot, InstrumentSpec, MarketObservation
from refactored_engine.execution.simulator import SimulatorExecutionAdapter
from refactored_engine.persistence.database import Database
from refactored_engine.risk.controller import RiskContext, RiskController
from refactored_engine.risk.daily_limits import DailyRiskLedger
from refactored_engine.risk.emergency_stop import EmergencyStop
from refactored_engine.research.repository import ResearchRepository
from refactored_engine.strategies.base import StrategyFactory, default_strategy_factory
from refactored_engine.strategies.cautious_gold import Bar
from .metrics import calculate_metrics
from .manifest import current_git_commit, hash_bars, hash_config, sha256_json


@dataclass
class OpenPosition:
    side: Side
    quantity: Decimal
    entry_price: Decimal
    stop_price: Decimal
    target_price: Decimal | None
    opened_at: datetime
    entry_cost: Decimal
    entry_spread_cost: Decimal
    entry_slippage_cost: Decimal
    signal_time: datetime
    signal_entry: Decimal
    swap_cost: Decimal = Decimal("0")


class HistoricalReplayEngine:
    """Chronological, deterministic XAUUSD replay through the production safety path."""

    def __init__(
        self,
        config: AppConfig,
        database: Database,
        *,
        strategy_factory: StrategyFactory | None = None,
    ) -> None:
        self.config = config
        self.database = database
        self.strategy = (strategy_factory or default_strategy_factory)(config)
        self.risk = RiskController(config.risk, config.clock)
        self.simulator = SimulatorExecutionAdapter(
            slippage_points=config.execution.slippage_points,
            tick_size=config.instrument.tick_size,
            partial_fill_ratio=config.execution.partial_fill_ratio,
        )
        self.simulator.connect()
        self.pipeline = SafetyPipeline(
            self.risk, self.simulator, database, config.mode,
            config.risk.maximum_slippage_points * config.instrument.tick_size,
        )
        self.ledger = DailyRiskLedger(database, config.clock.risk_timezone, config.clock.reset_hour)
        self.emergency = EmergencyStop(database, config.risk.policy_version)
        self.research = ResearchRepository(database)
        self.spec = InstrumentSpec(
            instrument=config.instrument.canonical_symbol,
            contract_size=config.instrument.contract_size,
            tick_size=config.instrument.tick_size,
            tick_value=config.instrument.tick_value,
            quantity_minimum=config.instrument.quantity_minimum,
            quantity_maximum=config.instrument.quantity_maximum,
            quantity_step=config.instrument.quantity_step,
        )

    def run(self, hourly: list[Bar], starting_balance: Decimal = Decimal("100000"),
            spread_points: Decimal = Decimal("10"),
            trading_start_at: datetime | None = None,
            information_delay_bars: int = 0) -> dict[str, object]:
        if information_delay_bars < 0:
            raise ValueError("information_delay_bars cannot be negative")
        minimum_bars = self.strategy.required_hourly_bars + 1
        if len(hourly) < minimum_bars:
            raise ValueError(
                f"Replay needs at least {minimum_bars} hourly bars to warm "
                f"{self.strategy.strategy_id} and act on one; received {len(hourly)}"
            )
        balance = starting_balance
        position: OpenPosition | None = None
        trades: list[dict[str, object]] = []
        equity_curve: list[tuple[datetime, Decimal]] = []
        closed_by_day: dict[str, Decimal] = {}
        total_commission = Decimal("0")
        total_spread_cost = Decimal("0")
        total_slippage_cost = Decimal("0")
        total_swap_cost = Decimal("0")
        risk_rejections = 0
        research_reductions = 0
        research_vetoes = 0
        research_unavailable_blocks = 0
        position_bars = 0
        turnover = Decimal("0")
        half_spread = spread_points * self.spec.tick_size / Decimal("2")
        exit_slippage = self.config.execution.slippage_points * self.spec.tick_size
        pending_proposal = None
        four_hour = IncrementalAggregator(4)

        for index, bar in enumerate(hourly):
            traded_this_bar = False
            execution_time = hourly[index - 1].completed_at_utc if index else bar.completed_at_utc
            open_market = MarketObservation(
                event_id=f"replay-open-{bar.event_id}", instrument=self.config.instrument.canonical_symbol,
                bid=bar.open - half_spread, ask=bar.open + half_spread,
                event_time_utc=execution_time, received_time_utc=execution_time,
                source="historical-replay-open", source_sequence=f"{index}:open", is_stale=False,
            )
            self.simulator.set_market(open_market)
            open_day_id = self.ledger.risk_day_id(execution_time)
            closed_at_open = closed_by_day.get(open_day_id, Decimal("0"))
            open_floating = (
                self._position_pnl(
                    position,
                    open_market.bid if position and position.side == Side.BUY else open_market.ask,
                )
                if position else Decimal("0")
            )
            open_equity = balance + open_floating
            open_snapshot = self._account(
                balance, open_equity, closed_at_open, open_floating, execution_time,
                self._cash_risk(position) if position else Decimal("0"),
            )
            open_day_state = self.ledger.update_peak(open_snapshot, execution_time)

            if pending_proposal is not None and position is None:
                if trading_start_at is None or execution_time >= trading_start_at:
                    self.database.append(
                        "market_observation", open_market.event_id, open_market, execution_time,
                    )
                    self.database.append(
                        "account_snapshot", open_snapshot.snapshot_id, open_snapshot, execution_time,
                    )
                    warnings = []
                    evidence = []
                    research_fresh = True
                    if self.config.research.enabled:
                        try:
                            research_snapshot = self.research.snapshot(
                                execution_time, self.config.research,
                            )
                            warnings = research_snapshot.warnings
                            evidence = research_snapshot.evidence
                            research_fresh = research_snapshot.required_tools_fresh
                        except Exception as error:
                            research_fresh = False
                            self.database.append(
                                "research_snapshot_error",
                                f"replay-research-error-{uuid4().hex}",
                                {
                                    "at_utc": execution_time.isoformat(),
                                    "error_type": type(error).__name__,
                                    "message": "Replay research state failed validation",
                                },
                                execution_time,
                            )
                    context = RiskContext(
                        now=execution_time, market=open_market, account=open_snapshot,
                        instrument=self.spec, day=open_day_state,
                        warnings=warnings,
                        research_evidence=evidence,
                        research_required=self.config.research.enabled,
                        research_fresh=research_fresh,
                        emergency_stop_active=self.emergency.state().active,
                        broker_known=True, positions_reconciled=True,
                        database_writable=self.database.writable(), live_lock_satisfied=True,
                    )
                    decision, intent, event = self.pipeline.process(pending_proposal, context)
                    if (
                        decision.status == DecisionStatus.REDUCED
                        and decision.research_warning_ids
                    ):
                        research_reductions += 1
                    if "RESEARCH_VETO" in decision.rejection_codes:
                        research_vetoes += 1
                    if "RESEARCH_UNAVAILABLE_OR_OLD" in decision.rejection_codes:
                        research_unavailable_blocks += 1
                    if (
                        decision.status in (DecisionStatus.APPROVED, DecisionStatus.REDUCED)
                        and event and event.filled_quantity > 0
                    ):
                        entry_cost = self.config.execution.commission_per_lot * event.filled_quantity
                        entry_spread_cost = (
                            half_spread / self.spec.tick_size
                            * self.spec.tick_value * event.filled_quantity
                        )
                        entry_slippage_cost = (
                            self.config.execution.slippage_points
                            * self.spec.tick_value * event.filled_quantity
                        )
                        position = OpenPosition(
                            side=pending_proposal.side, quantity=event.filled_quantity,
                            entry_price=event.fill_price, stop_price=pending_proposal.mandatory_stop,
                            target_price=pending_proposal.optional_target, opened_at=execution_time,
                            entry_cost=entry_cost,
                            entry_spread_cost=entry_spread_cost,
                            entry_slippage_cost=entry_slippage_cost,
                            signal_time=pending_proposal.proposal_time_utc,
                            signal_entry=pending_proposal.suggested_entry,
                        )
                        balance -= entry_cost
                        closed_at_open -= entry_cost
                        closed_by_day[open_day_id] = closed_at_open
                        total_commission += entry_cost
                        total_spread_cost += entry_spread_cost
                        total_slippage_cost += entry_slippage_cost
                        turnover += event.filled_quantity
                        self.ledger.record_entry(
                            open_snapshot,
                            execution_time,
                            intent.intent_id,
                        )
                        traded_this_bar = True
                    else:
                        risk_rejections += 1
                pending_proposal = None

            market = MarketObservation(
                event_id=f"replay-market-{bar.event_id}", instrument=self.config.instrument.canonical_symbol,
                bid=bar.close - half_spread, ask=bar.close + half_spread,
                event_time_utc=bar.completed_at_utc, received_time_utc=bar.completed_at_utc,
                source="historical-replay", source_sequence=str(index), is_stale=False,
            )
            self.simulator.set_market(market)
            day_id = self.ledger.risk_day_id(bar.completed_at_utc)
            closed_today = closed_by_day.get(day_id, Decimal("0"))

            if position is not None:
                position_bars += 1
                financing = self._financing_charge(position, bar)
                if financing:
                    position.swap_cost += financing
                    balance -= financing
                    closed_today -= financing
                    closed_by_day[day_id] = closed_today
                    total_swap_cost += financing
                exit_price, exit_reason = self._exit_for_bar(
                    position, bar, half_spread, exit_slippage,
                )
                if exit_price is not None:
                    gross = self._position_pnl(position, exit_price)
                    exit_cost = self.config.execution.commission_per_lot * position.quantity
                    net = gross - position.entry_cost - exit_cost - position.swap_cost
                    # Entry commission was charged from balance at submission;
                    # only gross P/L and the exit commission settle here.
                    balance += gross - exit_cost
                    exit_spread_cost = (
                        half_spread / self.spec.tick_size
                        * self.spec.tick_value * position.quantity
                    )
                    exit_slippage_cost = (
                        self.config.execution.slippage_points
                        * self.spec.tick_value * position.quantity
                    )
                    total_commission += exit_cost
                    total_spread_cost += exit_spread_cost
                    total_slippage_cost += exit_slippage_cost
                    turnover += position.quantity
                    closed_today += gross - exit_cost
                    closed_by_day[day_id] = closed_today
                    trade_identity = sha256_json({
                        "signal_time": position.signal_time.isoformat(),
                        "opened_at": position.opened_at.isoformat(),
                        "closed_at": bar.completed_at_utc.isoformat(),
                        "side": position.side.value,
                        "quantity": str(position.quantity),
                    })[:16]
                    trade = {
                        "trade_id": f"trade-{trade_identity}", "side": position.side.value,
                        "signal_time": position.signal_time.isoformat(),
                        "signal_suggested_entry": str(position.signal_entry),
                        "opened_at": position.opened_at.isoformat(), "closed_at": bar.completed_at_utc.isoformat(),
                        "entry_price": str(position.entry_price), "exit_price": str(exit_price),
                        "quantity": str(position.quantity), "exit_reason": exit_reason,
                        "gross_profit_loss": str(gross), "net_profit_loss": str(net),
                        "commission_cost": str(position.entry_cost + exit_cost),
                        "spread_cost": str(position.entry_spread_cost + exit_spread_cost),
                        "slippage_cost": str(
                            position.entry_slippage_cost + exit_slippage_cost
                        ),
                        "swap_cost": str(position.swap_cost),
                    }
                    trades.append(trade)
                    self.database.append("closed_trade", trade["trade_id"], trade, bar.completed_at_utc)
                    snapshot = self._account(balance, balance, closed_today, Decimal("0"), bar.completed_at_utc)
                    self.ledger.record_outcome(
                        snapshot,
                        bar.completed_at_utc,
                        net,
                        trade["trade_id"],
                    )
                    position = None
                    traded_this_bar = True

            floating = self._position_pnl(position, market.bid if position and position.side == Side.BUY else market.ask) if position else Decimal("0")
            equity = balance + floating
            snapshot = self._account(balance, equity, closed_today, floating, bar.completed_at_utc,
                                     self._cash_risk(position) if position else Decimal("0"))
            day_state = self.ledger.update_peak(snapshot, bar.completed_at_utc)
            if trading_start_at is None or bar.completed_at_utc >= trading_start_at:
                equity_curve.append((bar.completed_at_utc, equity))

            if (
                position is None
                and not traded_this_bar
                and (trading_start_at is None or bar.completed_at_utc >= trading_start_at)
            ):
                visible_end = index + 1 - information_delay_bars
                seen = hourly[:max(visible_end, 0)]
                h4 = four_hour.extend(seen)
                if seen:
                    pending_proposal = self.strategy.propose(seen, h4, market)
                    if pending_proposal is not None:
                        signal_bar = seen[-1]
                        self.database.append(
                            "completed_bar",
                            signal_bar.event_id,
                            {
                                "event_id": signal_bar.event_id,
                                "completed_at_utc": signal_bar.completed_at_utc.isoformat(),
                                "open": str(signal_bar.open),
                                "high": str(signal_bar.high),
                                "low": str(signal_bar.low),
                                "close": str(signal_bar.close),
                            },
                            signal_bar.completed_at_utc,
                        )
                        self.database.append(
                            "market_observation",
                            market.event_id,
                            market,
                            market.event_time_utc,
                        )

        evaluation_bars = sum(trading_start_at is None or item.completed_at_utc >= trading_start_at for item in hourly)
        metrics = calculate_metrics(
            equity_curve, trades, starting_balance,
            total_commission + total_spread_cost + total_slippage_cost + total_swap_cost,
            risk_rejections,
            total_bars=evaluation_bars, position_bars=position_bars, turnover=turnover,
            benchmark_start=next((item.close for item in hourly if trading_start_at is None or item.completed_at_utc >= trading_start_at), hourly[0].close),
            benchmark_end=hourly[-1].close,
            benchmark_closes=[
                (item.completed_at_utc, item.close) for item in hourly
                if trading_start_at is None or item.completed_at_utc >= trading_start_at
            ],
            cost_breakdown={
                "spread": total_spread_cost,
                "commission": total_commission,
                "slippage": total_slippage_cost,
                "swap": total_swap_cost,
            },
        )
        metrics.update({
            "worldmonitor_reductions": research_reductions,
            "worldmonitor_vetoes": research_vetoes,
            "worldmonitor_unavailable_blocks": research_unavailable_blocks,
        })
        deterministic_manifest = {
            "engine": "historical-replay-v3-next-open", "strategy": self.strategy.strategy_id,
            "strategy_version": self.strategy.strategy_version,
            "policy_version": self.config.risk.policy_version,
            "bars": len(hourly), "input_sha256": hash_bars(hourly),
            "config_sha256": hash_config(self.config), "code_commit": current_git_commit(),
            "data_start_utc": hourly[0].completed_at_utc.isoformat(),
            "data_end_utc": hourly[-1].completed_at_utc.isoformat(),
            "evaluation_start_utc": trading_start_at.isoformat() if trading_start_at else hourly[0].completed_at_utc.isoformat(),
            "spread_points": str(spread_points),
            "slippage_points": str(self.config.execution.slippage_points),
            "information_delay_bars": information_delay_bars,
            "random_seed": self.config.execution.random_seed,
            "research_enabled": self.config.research.enabled,
            "research_policy_version": self.config.research.warning_policy_version,
        }
        deterministic_manifest["manifest_sha256"] = sha256_json(deterministic_manifest)
        result = {
            "manifest": deterministic_manifest,
            "metrics": metrics,
            "trades": trades,
        }
        self.database.append("replay_result", f"replay-{uuid4().hex}", result)
        return result

    def _account(self, balance: Decimal, equity: Decimal, closed: Decimal, floating: Decimal,
                 when: datetime, open_risk: Decimal = Decimal("0")) -> AccountSnapshot:
        return AccountSnapshot(
            snapshot_id=f"account-{uuid4().hex}", balance=balance, equity=max(equity, Decimal("0.01")),
            floating_profit_loss=floating, closed_profit_loss_for_risk_day=closed,
            commission_for_risk_day=Decimal("0"), swap_for_risk_day=Decimal("0"),
            margin_used=Decimal("0"), free_margin=equity, open_cash_risk=open_risk,
            broker_time=when, captured_at_utc=when, source="historical-replay",
        )

    def _exit_for_bar(self, position: OpenPosition, bar: Bar,
                      half_spread: Decimal,
                      slippage: Decimal = Decimal("0")) -> tuple[Decimal | None, str | None]:
        if position.side == Side.BUY:
            executable_open, executable_low, executable_high = bar.open - half_spread, bar.low - half_spread, bar.high - half_spread
            if executable_low <= position.stop_price:
                return min(executable_open, position.stop_price) - slippage, "STOP"
            if position.target_price is not None and executable_high >= position.target_price:
                return max(executable_open, position.target_price) - slippage, "TARGET"
        else:
            executable_open, executable_low, executable_high = bar.open + half_spread, bar.low + half_spread, bar.high + half_spread
            if executable_high >= position.stop_price:
                return max(executable_open, position.stop_price) + slippage, "STOP"
            if position.target_price is not None and executable_low <= position.target_price:
                return min(executable_open, position.target_price) + slippage, "TARGET"
        return None, None

    def _position_pnl(self, position: OpenPosition | None, exit_price: Decimal) -> Decimal:
        if position is None:
            return Decimal("0")
        direction = Decimal("1") if position.side == Side.BUY else Decimal("-1")
        ticks = (exit_price - position.entry_price) / self.spec.tick_size * direction
        return ticks * self.spec.tick_value * position.quantity

    def _cash_risk(self, position: OpenPosition) -> Decimal:
        ticks = abs(position.entry_price - position.stop_price) / self.spec.tick_size
        return ticks * self.spec.tick_value * position.quantity

    def _financing_charge(self, position: OpenPosition, bar: Bar) -> Decimal:
        per_lot = self.config.execution.overnight_financing_per_lot
        if per_lot == 0:
            return Decimal("0")
        if bar.completed_at_utc.hour != self.config.execution.financing_rollover_hour_utc:
            return Decimal("0")
        if bar.completed_at_utc <= position.opened_at:
            return Decimal("0")
        multiplier = (
            Decimal("3")
            if bar.completed_at_utc.weekday() == self.config.execution.triple_financing_weekday
            else Decimal("1")
        )
        return per_lot * position.quantity * multiplier
