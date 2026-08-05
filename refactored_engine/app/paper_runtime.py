from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Any
from uuid import uuid4
from collections.abc import Callable

from refactored_engine.app.lifecycle import SafetyPipeline
from refactored_engine.config.models import AppConfig
from refactored_engine.data.historical import aggregate_completed
from refactored_engine.domain.enums import DecisionStatus, Mode, Side
from refactored_engine.domain.models import (
    AccountSnapshot, InstrumentSpec, MarketObservation, ResearchEvidence,
    ResearchWarning,
)
from refactored_engine.execution.simulator import SimulatorExecutionAdapter
from refactored_engine.persistence.database import Database
from refactored_engine.risk.controller import RiskContext, RiskController
from refactored_engine.risk.daily_limits import DailyRiskLedger
from refactored_engine.risk.emergency_stop import EmergencyStop
from refactored_engine.risk.policy import effective_day_result
from refactored_engine.research.repository import ResearchRepository, ResearchSnapshot
from refactored_engine.strategies.cautious_gold import Bar, CautiousGoldStrategy


class PaperRuntime:
    """Restart-safe completed-bar loop for simulated PAPER trading."""

    STATE_KEY = "paper_runtime"

    def __init__(self, config: AppConfig, database: Database,
                 strategy: Any | None = None,
                 research_repository: ResearchRepository | None = None,
                 now: Callable[[], datetime] | None = None) -> None:
        if config.mode != Mode.PAPER:
            raise ValueError("PaperRuntime requires mode PAPER")
        if config.execution.adapter != "SIMULATOR":
            raise ValueError("PaperRuntime currently requires the simulator adapter")
        self.config = config
        self.database = database
        self._now = now or (lambda: datetime.now(timezone.utc))
        self.strategy = strategy or CautiousGoldStrategy(config.strategy)
        self.risk = RiskController(config.risk, config.clock)
        self.simulator = SimulatorExecutionAdapter(
            slippage_points=config.execution.slippage_points,
            tick_size=config.instrument.tick_size,
            partial_fill_ratio=config.execution.partial_fill_ratio,
            database=database, track_positions=True,
        )
        self.simulator.connect()
        self.pipeline = SafetyPipeline(
            self.risk, self.simulator, database, config.mode,
            config.risk.maximum_slippage_points * config.instrument.tick_size,
        )
        self.ledger = DailyRiskLedger(database, config.clock.risk_timezone, config.clock.reset_hour)
        self.emergency = EmergencyStop(database, config.risk.policy_version)
        self.research_repository = research_repository or ResearchRepository(database)
        self.spec = InstrumentSpec(
            instrument=config.instrument.canonical_symbol,
            contract_size=config.instrument.contract_size,
            tick_size=config.instrument.tick_size,
            tick_value=config.instrument.tick_value,
            quantity_minimum=config.instrument.quantity_minimum,
            quantity_maximum=config.instrument.quantity_maximum,
            quantity_step=config.instrument.quantity_step,
        )
        self.state = self._restore_state()

    def start(self) -> dict[str, object]:
        self.state["running"] = True
        self._persist_state()
        self.database.append(
            "runtime_started", f"runtime-start-{uuid4().hex}", self.status())
        return self.status()

    def shutdown(self) -> dict[str, object]:
        self.state["running"] = False
        self._persist_state()
        reconciliation = self.simulator.reconcile()
        self.database.append(
            "runtime_stopped", f"runtime-stop-{uuid4().hex}",
            {"status": self.status(), "reconciliation": reconciliation},
        )
        self.simulator.disconnect()
        return self.status()

    def reconcile(self, reason: str) -> dict[str, object]:
        if not reason.strip():
            raise ValueError("A reconciliation reason is required")
        result = self.simulator.reconcile()
        self.database.append(
            "manual_reconciliation",
            f"manual-reconciliation-{uuid4().hex}",
            {"reason": reason, "result": result},
        )
        return result

    def cancel_pending_system_orders(self, reason: str) -> dict[str, object]:
        if not reason.strip():
            raise ValueError("A cancellation reason is required")
        # Simulator market intents complete immediately, so this is normally
        # empty. The control is still audited and never reaches unowned orders.
        pending = self.simulator.get_open_orders()
        result = {
            "requested": len(pending),
            "cancelled": 0,
            "reason": reason,
            "message": "The simulator has no pending system orders",
        }
        self.database.append(
            "pending_order_cancellation_request",
            f"pending-cancel-{uuid4().hex}",
            result,
        )
        return result

    def close_system_positions(self, reason: str) -> dict[str, object]:
        if not reason.strip():
            raise ValueError("A closure reason is required")
        if not self.database.writable():
            raise RuntimeError("Database is unavailable; position closure was not attempted")
        if not self.simulator.health()["connected"]:
            raise RuntimeError("Simulator state is disconnected; position closure was not attempted")
        positions = list(self.simulator.get_positions())
        if not positions:
            result = {
                "requested": 0,
                "closed": 0,
                "reason": reason,
                "positions": [],
            }
            self.database.append(
                "position_closure_request",
                f"position-close-{uuid4().hex}",
                result,
                self._utc_now(),
            )
            return result
        market = self.simulator.market
        if market is None:
            raise RuntimeError("No current executable price; position closure was not attempted")
        now = self._utc_now()
        if (
            now - market.received_time_utc
            > timedelta(seconds=self.config.clock.market_max_age_seconds)
            or market.received_time_utc
            > now + timedelta(seconds=self.config.data.maximum_clock_drift_seconds)
        ):
            raise RuntimeError("Current executable price is old; position closure was not attempted")

        day_id = self.ledger.risk_day_id(now)
        closed_today = Decimal(str(self.state["closed_by_day"].get(day_id, "0")))
        commission_today = Decimal(str(self.state["commission_by_day"].get(day_id, "0")))
        swap_today = Decimal(str(self.state["swap_by_day"].get(day_id, "0")))
        closed_trades: list[dict[str, object]] = []
        for position in positions:
            close = self.simulator.close_position(position.position_id, reason)
            gross = self._position_pnl(position, close.event.fill_price)
            entry_cost = Decimal(str(
                self.state["entry_commissions"].pop(position.position_id, "0")
            ))
            swap_cost = Decimal(str(
                self.state["entry_swaps"].pop(position.position_id, "0")
            ))
            exit_cost = self.config.execution.commission_per_lot * position.quantity
            net = gross - entry_cost - exit_cost - swap_cost
            self.state["balance"] = str(
                Decimal(self.state["balance"]) + gross - exit_cost
            )
            closed_today += gross
            commission_today -= exit_cost
            self.state["closed_by_day"][day_id] = str(closed_today)
            self.state["commission_by_day"][day_id] = str(commission_today)
            trade = {
                "trade_id": f"paper-trade-{uuid4().hex}",
                "position_id": position.position_id,
                "side": position.side.value,
                "quantity": str(position.quantity),
                "entry_price": str(position.entry_price),
                "exit_price": str(close.event.fill_price),
                "opened_at": position.opened_at_utc.isoformat(),
                "closed_at": now.isoformat(),
                "exit_reason": "MANUAL_CLOSE",
                "control_reason": reason,
                "gross_profit_loss": str(gross),
                "net_profit_loss": str(net),
                "commission": str(entry_cost + exit_cost),
                "swap": str(swap_cost),
            }
            closed_trades.append(trade)
            self.database.append(
                "broker_order_event", close.event.event_id, close.event, now,
            )
            self.database.append("closed_trade", trade["trade_id"], trade, now)
            provisional = self._account(
                now, closed_today, commission_today, self._current_floating(), swap_today,
            )
            self.ledger.record_outcome(
                provisional, now, net, position.intent_id,
            )

        account = self._account(
            now, closed_today, commission_today, self._current_floating(), swap_today,
        )
        self.database.append("account_snapshot", account.snapshot_id, account, now)
        self.ledger.update_peak(account, now)
        result = {
            "requested": len(positions),
            "closed": len(closed_trades),
            "reason": reason,
            "positions": closed_trades,
        }
        self.database.append(
            "position_closure_request", f"position-close-{uuid4().hex}", result, now,
        )
        self._persist_state()
        return result

    def process_completed_bar(
        self,
        bar: Bar,
        market: MarketObservation,
        warnings: list[ResearchWarning] | None = None,
        evidence: list[ResearchEvidence] | None = None,
    ) -> dict[str, object]:
        if not self.state["running"]:
            return {"status": "IGNORED", "reason": "RUNTIME_NOT_RUNNING"}
        validation = self._validate_event(bar, market)
        if validation:
            self.database.append(
                "market_event_rejected", f"market-rejected-{uuid4().hex}",
                {"reason": validation, "bar_event_id": bar.event_id,
                 "market_event_id": market.event_id}, bar.completed_at_utc,
            )
            return {"status": "IGNORED", "reason": validation}

        self.database.append("market_observation", market.event_id, market, market.event_time_utc)
        self.database.append("completed_bar", bar.event_id, self._bar_payload(bar), bar.completed_at_utc)
        self.simulator.set_market(market)
        day_id = self.ledger.risk_day_id(bar.completed_at_utc)
        closed_by_day = self.state["closed_by_day"]
        commission_by_day = self.state["commission_by_day"]
        swap_by_day = self.state["swap_by_day"]
        closed_today = Decimal(str(closed_by_day.get(day_id, "0")))
        commission_today = Decimal(str(commission_by_day.get(day_id, "0")))
        swap_today = Decimal(str(swap_by_day.get(day_id, "0")))
        closed_trades: list[dict[str, object]] = []

        for position in self.simulator.get_positions():
            rollover_key = f"{position.position_id}:{bar.completed_at_utc.date().isoformat()}"
            financing = self._financing_charge(position, bar)
            if financing and rollover_key not in self.state["financing_rollovers"]:
                self.state["balance"] = str(Decimal(self.state["balance"]) - financing)
                swap_today -= financing
                swap_by_day[day_id] = str(swap_today)
                accumulated = Decimal(str(
                    self.state["entry_swaps"].get(position.position_id, "0")
                )) + financing
                self.state["entry_swaps"][position.position_id] = str(accumulated)
                self.state["financing_rollovers"] = (
                    self.state["financing_rollovers"] + [rollover_key]
                )[-2000:]
                self.database.append(
                    "financing_charge",
                    f"financing-{position.position_id}-{bar.completed_at_utc.date().isoformat()}",
                    {
                        "position_id": position.position_id,
                        "charged_at_utc": bar.completed_at_utc.isoformat(),
                        "cash_cost": str(financing),
                        "quantity": str(position.quantity),
                    },
                    bar.completed_at_utc,
                )

        for close in self.simulator.process_bar(bar):
            gross = self._position_pnl(close.position, close.event.fill_price)
            entry_cost = Decimal(str(self.state["entry_commissions"].pop(close.position.position_id, "0")))
            swap_cost = Decimal(str(self.state["entry_swaps"].pop(
                close.position.position_id, "0"
            )))
            exit_cost = self.config.execution.commission_per_lot * close.position.quantity
            net = gross - entry_cost - exit_cost - swap_cost
            self.state["balance"] = str(Decimal(self.state["balance"]) + gross - exit_cost)
            closed_today += gross
            commission_today -= exit_cost
            closed_by_day[day_id] = str(closed_today)
            commission_by_day[day_id] = str(commission_today)
            trade = {
                "trade_id": f"paper-trade-{uuid4().hex}",
                "position_id": close.position.position_id,
                "side": close.position.side.value,
                "quantity": str(close.position.quantity),
                "entry_price": str(close.position.entry_price),
                "exit_price": str(close.event.fill_price),
                "opened_at": close.position.opened_at_utc.isoformat(),
                "closed_at": bar.completed_at_utc.isoformat(),
                "exit_reason": close.reason,
                "gross_profit_loss": str(gross),
                "net_profit_loss": str(net),
                "commission": str(entry_cost + exit_cost),
                "swap": str(swap_cost),
            }
            closed_trades.append(trade)
            self.database.append("broker_order_event", close.event.event_id, close.event, bar.completed_at_utc)
            self.database.append("closed_trade", trade["trade_id"], trade, bar.completed_at_utc)
            provisional = self._account(
                bar.completed_at_utc, closed_today, commission_today, Decimal("0"), swap_today)
            self.ledger.record_outcome(
                provisional,
                bar.completed_at_utc,
                net,
                close.position.intent_id,
            )

        self.state["hourly_bars"].append(self._bar_payload(bar))
        history_limit = max(self.config.strategy.trend_ema_period * 4 + 20, 600)
        self.state["hourly_bars"] = self.state["hourly_bars"][-history_limit:]
        self.state["processed_event_ids"] = (
            self.state["processed_event_ids"] + [bar.event_id, market.event_id]
        )[-1000:]
        self.state["last_event_time_utc"] = bar.completed_at_utc.isoformat()
        self.state["last_market_received_time_utc"] = market.received_time_utc.isoformat()
        self.state["last_source_sequence"] = market.source_sequence

        positions = self.simulator.get_positions()
        floating = sum(
            (self._position_pnl(item, market.bid if item.side == Side.BUY else market.ask)
             for item in positions), Decimal("0"))
        account = self._account(
            bar.completed_at_utc, closed_today, commission_today, floating, swap_today,
        )
        self.database.append("account_snapshot", account.snapshot_id, account, bar.completed_at_utc)
        day_state = self.ledger.update_peak(account, bar.completed_at_utc)
        entry = None
        decision = None
        research_status: dict[str, object] = {"enabled": self.config.research.enabled}
        pause_state = self.database.get_state("new_entries_paused") or {"paused": False}

        if not positions and not pause_state.get("paused", False):
            hourly = [self._bar_from_payload(item) for item in self.state["hourly_bars"]]
            proposal = self.strategy.propose(hourly, aggregate_completed(hourly, 4), market)
            if proposal is not None:
                if self.config.research.enabled:
                    try:
                        snapshot = self.research_repository.snapshot(
                            bar.completed_at_utc, self.config.research,
                        )
                        evidence = snapshot.evidence
                        warnings = snapshot.warnings
                        research_fresh = snapshot.required_tools_fresh
                        research_status = self._research_status(snapshot)
                    except Exception as error:
                        evidence = []
                        warnings = []
                        research_fresh = False
                        research_status = {
                            "enabled": True,
                            "required_tools_fresh": False,
                            "error": type(error).__name__,
                        }
                        self.database.append(
                            "research_snapshot_error",
                            f"research-snapshot-error-{uuid4().hex}",
                            {
                                "at_utc": bar.completed_at_utc.isoformat(),
                                "error_type": type(error).__name__,
                                "message": "Research state could not be validated; entries blocked",
                            },
                            bar.completed_at_utc,
                        )
                else:
                    evidence = evidence or []
                    warnings = warnings or []
                    research_fresh = True
                context = RiskContext(
                    now=bar.completed_at_utc, market=market, account=account,
                    instrument=self.spec, day=day_state, warnings=warnings,
                    research_evidence=evidence,
                    research_required=self.config.research.enabled,
                    research_fresh=research_fresh if self.config.research.enabled else True,
                    emergency_stop_active=self.emergency.state().active,
                    broker_known=True, positions_reconciled=self.simulator.reconcile()["matched"],
                    database_writable=self.database.writable(), live_lock_satisfied=True,
                    open_positions_for_instrument=len(positions),
                )
                decision, intent, event = self.pipeline.process(proposal, context)
                if decision.status in (DecisionStatus.APPROVED, DecisionStatus.REDUCED) and event and event.filled_quantity > 0:
                    entry_cost = self.config.execution.commission_per_lot * event.filled_quantity
                    self.state["balance"] = str(Decimal(self.state["balance"]) - entry_cost)
                    commission_today -= entry_cost
                    commission_by_day[day_id] = str(commission_today)
                    position_id = f"SIM-POS-{intent.intent_id}"
                    self.state["entry_commissions"][position_id] = str(entry_cost)
                    self.state["entry_swaps"][position_id] = "0"
                    self.ledger.record_entry(
                        account,
                        bar.completed_at_utc,
                        intent.intent_id,
                    )
                    entry = event.model_dump(mode="json")

        self._persist_state()
        return {
            "status": "PROCESSED", "bar_event_id": bar.event_id,
            "closed_trades": closed_trades, "entry_event": entry,
            "risk_decision": decision.model_dump(mode="json") if decision else None,
            "research": research_status,
            "runtime": self.status(),
        }

    def status(self) -> dict[str, object]:
        paused = self.database.get_state("new_entries_paused") or {"paused": False}
        research: dict[str, object] = {"enabled": self.config.research.enabled}
        if self.config.research.enabled:
            as_of = (
                datetime.fromisoformat(self.state["last_event_time_utc"])
                if self.state["last_event_time_utc"]
                else datetime.now(timezone.utc)
            )
            try:
                research = self._research_status(
                    self.research_repository.snapshot(as_of, self.config.research)
                )
            except Exception as error:
                research = {
                    "enabled": True,
                    "required_tools_fresh": False,
                    "error": type(error).__name__,
                }
        now = self._utc_now()
        positions = self.simulator.get_positions()
        reconciliation = self.simulator.reconcile()
        latest_account = self._latest_payload("account_snapshot")
        balance = Decimal(str(self.state["balance"]))
        floating = (
            self._current_floating()
            if self.simulator.market is not None
            else Decimal(str((latest_account or {}).get("floating_profit_loss", "0")))
        )
        equity = balance + floating
        day_id = self.ledger.risk_day_id(now)
        closed_today = Decimal(str(self.state["closed_by_day"].get(day_id, "0")))
        commission_today = Decimal(str(self.state["commission_by_day"].get(day_id, "0")))
        swap_today = Decimal(str(self.state["swap_by_day"].get(day_id, "0")))
        day_result = effective_day_result(
            closed_today, floating, commission_today, swap_today,
        )
        daily_state = self.database.get_state(self.ledger.STATE_KEY) or {}
        if daily_state.get("risk_day_id") == day_id:
            starting_balance = Decimal(str(daily_state["starting_balance"]))
            trades_today = int(daily_state.get("trades", 0))
            consecutive_losses = int(daily_state.get("consecutive_losses", 0))
        else:
            starting_balance = balance
            trades_today = 0
            consecutive_losses = 0
        total_state = self.database.get_state(self.ledger.TOTAL_STATE_KEY) or {}
        peak_equity = Decimal(str(total_state.get("peak_equity", max(balance, equity))))
        daily_limit = (
            starting_balance * self.config.risk.internal_daily_loss_limit_pct
            / Decimal("100")
        )
        total_limit = (
            peak_equity * self.config.risk.internal_total_drawdown_limit_pct
            / Decimal("100")
        )
        open_cash_risk = sum((
            abs(item.entry_price - item.stop_price) / self.spec.tick_size
            * self.spec.tick_value * item.quantity for item in positions
        ), Decimal("0"))
        account_captured = (
            datetime.fromisoformat(latest_account["captured_at_utc"])
            if latest_account else None
        )
        market_received = (
            datetime.fromisoformat(self.state["last_market_received_time_utc"])
            if self.state.get("last_market_received_time_utc") else None
        )
        account_fresh = bool(
            account_captured
            and now - account_captured <= timedelta(seconds=self.config.clock.account_max_age_seconds)
            and account_captured <= now + timedelta(seconds=self.config.data.maximum_clock_drift_seconds)
        )
        market_fresh = bool(
            market_received
            and now - market_received <= timedelta(seconds=self.config.clock.market_max_age_seconds)
            and market_received <= now + timedelta(seconds=self.config.data.maximum_clock_drift_seconds)
        )
        return {
            "running": self.state["running"],
            "balance": self.state["balance"],
            "equity": str(equity),
            "closed_profit_loss_today": str(closed_today),
            "floating_profit_loss": str(floating),
            "commission_today": str(commission_today),
            "swap_today": str(swap_today),
            "effective_result_today": str(day_result),
            "remaining_daily_loss_room": str(max(Decimal("0"), daily_limit + day_result)),
            "remaining_total_drawdown_room": str(max(
                Decimal("0"), total_limit - max(Decimal("0"), peak_equity - equity)
            )),
            "open_cash_risk": str(open_cash_risk),
            "risk_day_id": day_id,
            "trades_today": trades_today,
            "consecutive_losses": consecutive_losses,
            "last_event_time_utc": self.state["last_event_time_utc"],
            "last_source_sequence": self.state["last_source_sequence"],
            "hourly_bars": len(self.state["hourly_bars"]),
            "open_positions": len(positions),
            "positions": [item.model_dump(mode="json") for item in positions],
            "market_data_fresh": market_fresh,
            "account_data_fresh": account_fresh,
            "broker_connection": self.simulator.health(),
            "paused": bool(paused.get("paused", False)),
            "emergency_stop": self.emergency.state().active,
            "reconciliation": reconciliation,
            "research": research,
            "latest_proposal": self._latest_payload("trade_proposal"),
            "latest_risk_decision": self._latest_payload("risk_decision"),
            "application_version": self.config.application.version,
            "policy_version": self.config.risk.policy_version,
            "strategy_version": getattr(self.strategy, "strategy_version", "unknown"),
        }

    @staticmethod
    def _research_status(snapshot: ResearchSnapshot) -> dict[str, object]:
        return {
            "enabled": True,
            "as_of_utc": snapshot.as_of_utc.isoformat(),
            "required_tools_fresh": snapshot.required_tools_fresh,
            "active_multiplier": snapshot.active_multiplier,
            "active_warning_count": len(snapshot.warnings),
            "tool_status": snapshot.tool_status,
        }

    def _validate_event(self, bar: Bar, market: MarketObservation) -> str | None:
        processed = set(self.state["processed_event_ids"])
        if bar.event_id in processed or market.event_id in processed:
            return "DUPLICATE_EVENT"
        if market.instrument != self.config.instrument.canonical_symbol:
            return "INSTRUMENT_NOT_PERMITTED"
        if market.event_time_utc < bar.completed_at_utc:
            return "MARKET_PRECEDES_COMPLETED_BAR"
        previous_time = self.state["last_event_time_utc"]
        if previous_time and bar.completed_at_utc <= datetime.fromisoformat(previous_time):
            return "OUT_OF_ORDER_EVENT"
        previous_sequence = self.state["last_source_sequence"]
        try:
            if previous_sequence is not None and int(market.source_sequence) <= int(previous_sequence):
                return "OUT_OF_ORDER_SEQUENCE"
        except ValueError:
            if previous_sequence == market.source_sequence:
                return "DUPLICATE_SEQUENCE"
        system_now = self._utc_now()
        if market.is_stale:
            return "MARKET_DATA_OLD"
        if (
            system_now - market.received_time_utc
            > timedelta(seconds=self.config.clock.market_max_age_seconds)
        ):
            return "MARKET_DATA_OLD"
        if (
            market.received_time_utc
            > system_now + timedelta(seconds=self.config.data.maximum_clock_drift_seconds)
        ):
            return "MARKET_CLOCK_DIFFERENCE"
        return None

    def _account(self, when: datetime, closed: Decimal, commission: Decimal,
                 floating: Decimal, swap: Decimal = Decimal("0")) -> AccountSnapshot:
        balance = Decimal(self.state["balance"])
        positions = self.simulator.get_positions()
        open_risk = sum((
            abs(item.entry_price - item.stop_price) / self.spec.tick_size
            * self.spec.tick_value * item.quantity for item in positions
        ), Decimal("0"))
        return AccountSnapshot(
            snapshot_id=f"paper-account-{uuid4().hex}", balance=balance,
            equity=max(balance + floating, Decimal("0.01")),
            floating_profit_loss=floating,
            closed_profit_loss_for_risk_day=closed,
            commission_for_risk_day=commission,
            swap_for_risk_day=swap, margin_used=Decimal("0"),
            free_margin=balance + floating, open_cash_risk=open_risk,
            broker_time=when, captured_at_utc=when, source="paper-simulator",
        )

    def _position_pnl(self, position, exit_price: Decimal) -> Decimal:
        direction = Decimal("1") if position.side == Side.BUY else Decimal("-1")
        ticks = (exit_price - position.entry_price) / self.spec.tick_size * direction
        return ticks * self.spec.tick_value * position.quantity

    def _financing_charge(self, position, bar: Bar) -> Decimal:
        per_lot = self.config.execution.overnight_financing_per_lot
        if per_lot == 0:
            return Decimal("0")
        if bar.completed_at_utc.hour != self.config.execution.financing_rollover_hour_utc:
            return Decimal("0")
        if bar.completed_at_utc <= position.opened_at_utc:
            return Decimal("0")
        multiplier = (
            Decimal("3")
            if bar.completed_at_utc.weekday() == self.config.execution.triple_financing_weekday
            else Decimal("1")
        )
        return per_lot * position.quantity * multiplier

    def _restore_state(self) -> dict[str, object]:
        stored = self.database.get_state(self.STATE_KEY)
        if stored:
            stored.setdefault("swap_by_day", {})
            stored.setdefault("entry_swaps", {})
            stored.setdefault("financing_rollovers", [])
            stored.setdefault("last_market_received_time_utc", None)
            return stored
        return {
            "running": False, "balance": str(self.config.execution.simulated_starting_balance),
            "last_event_time_utc": None, "last_source_sequence": None,
            "last_market_received_time_utc": None,
            "processed_event_ids": [], "hourly_bars": [],
            "closed_by_day": {}, "commission_by_day": {}, "swap_by_day": {},
            "entry_commissions": {}, "entry_swaps": {}, "financing_rollovers": [],
        }

    def _persist_state(self) -> None:
        self.database.put_state(self.STATE_KEY, self.state)

    def _current_floating(self) -> Decimal:
        market = self.simulator.market
        if market is None:
            return Decimal("0")
        return sum((
            self._position_pnl(
                item, market.bid if item.side == Side.BUY else market.ask,
            )
            for item in self.simulator.get_positions()
        ), Decimal("0"))

    def _latest_payload(self, record_type: str) -> dict[str, object] | None:
        rows = self.database.records(record_type)
        return rows[-1]["payload"] if rows else None

    def _utc_now(self) -> datetime:
        current = self._now()
        if current.tzinfo is None:
            raise RuntimeError("Paper runtime clock must include a timezone")
        return current.astimezone(timezone.utc)

    @staticmethod
    def _bar_payload(bar: Bar) -> dict[str, str]:
        return {
            "event_id": bar.event_id, "completed_at_utc": bar.completed_at_utc.isoformat(),
            "open": str(bar.open), "high": str(bar.high),
            "low": str(bar.low), "close": str(bar.close),
        }

    @staticmethod
    def _bar_from_payload(payload: dict[str, str]) -> Bar:
        return Bar(
            event_id=payload["event_id"],
            completed_at_utc=datetime.fromisoformat(payload["completed_at_utc"]),
            open=Decimal(payload["open"]), high=Decimal(payload["high"]),
            low=Decimal(payload["low"]), close=Decimal(payload["close"]),
        )
