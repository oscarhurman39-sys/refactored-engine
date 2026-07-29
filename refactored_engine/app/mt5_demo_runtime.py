from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Any
from uuid import uuid4
from zoneinfo import ZoneInfo

from refactored_engine.app.lifecycle import SafetyPipeline
from refactored_engine.config.models import AppConfig
from refactored_engine.data.historical import aggregate_completed
from refactored_engine.domain.enums import DecisionStatus, Mode
from refactored_engine.domain.models import (
    AccountSnapshot,
    MarketObservation,
    ResearchEvidence,
    ResearchWarning,
)
from refactored_engine.execution.base import ExecutionAdapter
from refactored_engine.persistence.database import Database
from refactored_engine.research.approval import PolicyApprovalVerifier
from refactored_engine.research.repository import ResearchRepository, ResearchSnapshot
from refactored_engine.risk.controller import RiskContext, RiskController
from refactored_engine.risk.daily_limits import DailyRiskLedger
from refactored_engine.risk.emergency_stop import EmergencyStop
from refactored_engine.risk.policy import (
    daily_limit_reached,
    effective_day_result,
    total_drawdown_reached,
)
from refactored_engine.strategies.cautious_gold import Bar, CautiousGoldStrategy


class MT5DemoRuntime:
    """Supervised PAPER loop for a verified MT5 demo account.

    The runtime never accepts LIVE configuration.  It reconciles before each
    proposal and after every submission, persists the exact broker account
    record used by risk, and never retries an uncertain broker operation.
    """

    STATE_KEY = "mt5_demo_runtime"

    def __init__(
        self,
        config: AppConfig,
        database: Database,
        execution: ExecutionAdapter,
        *,
        strategy: Any | None = None,
        research_repository: ResearchRepository | None = None,
        now: Callable[[], datetime] | None = None,
    ) -> None:
        if config.mode != Mode.PAPER:
            raise ValueError("MT5DemoRuntime requires PAPER mode")
        if config.execution.adapter != "MT5":
            raise ValueError("MT5DemoRuntime requires the MT5 execution adapter")
        if not config.broker.require_demo or not config.broker.expected_account_id:
            raise ValueError("MT5 demo runtime requires a bound demo account")
        self.config = config
        self.database = database
        self.execution = execution
        self.strategy = strategy or CautiousGoldStrategy(config.strategy)
        self.research_repository = research_repository or ResearchRepository(database)
        self.policy_approval = PolicyApprovalVerifier(config.research, database)
        self._now = now or (lambda: datetime.now(timezone.utc))
        self.risk = RiskController(config.risk, config.clock)
        self.ledger = DailyRiskLedger(
            database,
            config.clock.risk_timezone,
            config.clock.reset_hour,
        )
        self.emergency = EmergencyStop(database, config.risk.policy_version)
        self.pipeline = SafetyPipeline(
            self.risk,
            execution,
            database,
            config.mode,
            config.risk.maximum_slippage_points * config.instrument.tick_size,
        )
        self.spec = None
        self.state = self._restore_state()
        self._heartbeat_context: dict[str, Any] | None = None

    def start(self) -> dict[str, object]:
        if self.state["running"] and self._safe_health().get("connected"):
            return self.status()
        try:
            self.execution.connect()
            health = self._safe_health()
            required = {
                "connected": health.get("connected"),
                "demo_verified": health.get("demo_verified"),
                "account_matches": health.get("account_matches"),
                "symbol_confirmed": health.get("symbol_confirmed"),
                "new_entries_enabled": health.get("new_entries_enabled"),
            }
            missing = [name for name, passed in required.items() if not passed]
            if missing:
                raise RuntimeError(
                    "MT5 demo startup lock is incomplete: " + ", ".join(missing)
                )
            reconciliation = self.execution.reconcile()
            if not reconciliation.get("matched", False):
                raise RuntimeError("MT5 demo startup reconciliation did not match")
            self.spec = self.execution.get_instrument_spec()
            market = self.execution.get_market_observation()
            if not isinstance(market, MarketObservation):
                raise RuntimeError("MT5 adapter did not return a validated current quote")
            if not self.database.has_record("market_observation", market.event_id):
                if not self.database.append(
                    "market_observation",
                    market.event_id,
                    market,
                    market.event_time_utc,
                ):
                    raise RuntimeError("MT5 startup quote could not be persisted")
            account = self.execution.get_account_snapshot()
            if not isinstance(account, AccountSnapshot):
                raise RuntimeError("MT5 adapter did not return a validated account record")
            if not self.database.append(
                "account_snapshot",
                account.snapshot_id,
                account,
                account.captured_at_utc,
            ):
                raise RuntimeError("MT5 startup account record could not be persisted")
            self._sync_risk_ledger(account, account.captured_at_utc)
            research = self._status_research(account.captured_at_utc)
            if self.config.research.enabled and not research.get(
                "required_tools_fresh", False
            ):
                raise RuntimeError("Required World Monitor evidence is unavailable or old")
            if not research.get("policy_approved", True):
                raise RuntimeError(
                    "World Monitor policy approval is missing, expired, or does not "
                    "bind the discovered tool catalog"
                )
            if self.emergency.state().active:
                raise RuntimeError("Emergency stop is active")
            self.state.update({
                "running": True,
                "last_account_snapshot_id": account.snapshot_id,
                "last_account_captured_at_utc": account.captured_at_utc.isoformat(),
                "last_reconciliation": reconciliation,
                "last_broker_health": health,
                "last_market_event_id": market.event_id,
                "last_market_received_time_utc": market.received_time_utc.isoformat(),
                "last_heartbeat_at_utc": account.captured_at_utc.isoformat(),
                "last_research_status": research,
                "last_runtime_error": None,
            })
            self._persist_state()
            self.database.append(
                "mt5_demo_runtime_started",
                f"mt5-demo-start-{uuid4().hex}",
                {
                    "mode": "PAPER",
                    "account_verified": True,
                    "demo_verified": True,
                    "reconciliation": reconciliation,
                    "new_entries_enabled": True,
                },
                self._utc_now(),
            )
            return self.status()
        except Exception as error:
            self.state["running"] = False
            self.state["last_runtime_error"] = type(error).__name__
            self._persist_state()
            self.database.append(
                "mt5_demo_start_blocked",
                f"mt5-demo-start-blocked-{uuid4().hex}",
                {
                    "error_type": type(error).__name__,
                    "message": "Demo startup failed a safety check; no order was attempted",
                },
                self._utc_now(),
            )
            try:
                self.execution.disconnect()
            except Exception:
                pass
            raise

    def shutdown(self) -> dict[str, object]:
        # Persist the proposal stop before any external cleanup begins.
        self.state["running"] = False
        self._persist_state()
        reconciliation: dict[str, object]
        try:
            reconciliation = self.execution.reconcile()
        except Exception as error:
            reconciliation = {
                "matched": False,
                "blocked_reason": f"shutdown reconciliation failed: {type(error).__name__}",
            }
        self.state["last_reconciliation"] = reconciliation
        self.database.append(
            "mt5_demo_runtime_stopped",
            f"mt5-demo-stop-{uuid4().hex}",
            {
                "new_proposals_stopped_first": True,
                "reconciliation": reconciliation,
                "positions_were_not_closed_blindly": True,
            },
            self._utc_now(),
        )
        try:
            self.execution.disconnect()
        finally:
            self.state["last_broker_health"] = self._safe_health()
            self._persist_state()
        return self.status()

    def heartbeat(
        self,
        market: MarketObservation | None = None,
    ) -> dict[str, object]:
        """Refresh broker safety state without asking the strategy for a trade."""
        if not self.state["running"]:
            return {"status": "IGNORED", "reason": "RUNTIME_NOT_RUNNING"}
        checked_at = self._utc_now()
        try:
            current_market = market or self.execution.get_market_observation()
            if not isinstance(current_market, MarketObservation):
                raise RuntimeError("MT5 adapter returned an invalid quote")
            if current_market.instrument.upper() != self.config.instrument.canonical_symbol.upper():
                raise RuntimeError("MT5 quote instrument does not match XAUUSD configuration")
            if current_market.is_stale or (
                checked_at - current_market.event_time_utc
                > timedelta(seconds=self.config.data.maximum_tick_age_seconds)
            ):
                raise RuntimeError("MT5 quote is old")
            if current_market.event_time_utc > checked_at + timedelta(
                seconds=self.config.data.maximum_clock_drift_seconds
            ):
                raise RuntimeError("MT5 quote is ahead of the system clock")
            if not self.database.has_record("market_observation", current_market.event_id):
                if not self.database.append(
                    "market_observation",
                    current_market.event_id,
                    current_market,
                    current_market.event_time_utc,
                ):
                    raise RuntimeError("Current quote could not be persisted")
            health = self._safe_health()
            reconciliation = self.execution.reconcile()
            account = self.execution.get_account_snapshot()
            if not isinstance(account, AccountSnapshot):
                raise RuntimeError("MT5 adapter returned an invalid account record")
            if not self.database.append(
                "account_snapshot",
                account.snapshot_id,
                account,
                account.captured_at_utc,
            ):
                raise RuntimeError("Current account record could not be persisted")
            self._sync_risk_ledger(account, account.captured_at_utc)
            day_state = self.ledger.update_peak(account, account.captured_at_utc)
            positions = list(self.execution.get_position_snapshots())
            research = self._status_research(checked_at)
            pause = self.database.get_state("new_entries_paused") or {"paused": False}
            blocking_reasons: list[str] = []
            required_health = (
                "connected",
                "demo_verified",
                "account_matches",
                "symbol_confirmed",
                "new_entries_enabled",
            )
            blocking_reasons.extend(
                f"BROKER_{name.upper()}_FALSE"
                for name in required_health
                if not health.get(name, False)
            )
            if not reconciliation.get("matched", False):
                blocking_reasons.extend(
                    reconciliation.get("blocking_reasons") or ["POSITION_MISMATCH"]
                )
            if not self.database.writable():
                blocking_reasons.append("DATABASE_UNAVAILABLE")
            if self.emergency.state().active:
                blocking_reasons.append("EMERGENCY_STOP_ACTIVE")
            if pause.get("paused", False):
                blocking_reasons.append("NEW_ENTRIES_PAUSED")
            if self.config.research.enabled and not research.get(
                "required_tools_fresh", False
            ):
                blocking_reasons.append("RESEARCH_UNAVAILABLE_OR_OLD")
            if not research.get("policy_approved", True):
                blocking_reasons.append("RESEARCH_POLICY_UNAPPROVED")
            if any(item.owned_by_system for item in positions):
                blocking_reasons.append("POSITION_ALREADY_OPEN")
            if day_state.trades >= self.config.risk.maximum_trades_per_risk_day:
                blocking_reasons.append("TRADE_LIMIT_REACHED")
            if day_state.consecutive_losses >= self.config.risk.maximum_consecutive_losses:
                blocking_reasons.append("LOSS_LIMIT_REACHED")
            if day_state.last_loss_at and checked_at < day_state.last_loss_at + timedelta(
                minutes=self.config.risk.cooldown_after_loss_minutes
            ):
                blocking_reasons.append("LOSS_COOLDOWN_ACTIVE")
            day_result = effective_day_result(
                account.closed_profit_loss_for_risk_day,
                account.floating_profit_loss,
                account.commission_for_risk_day,
                account.swap_for_risk_day,
            )
            if daily_limit_reached(day_state, day_result, self.config.risk):
                blocking_reasons.append("DAILY_LOSS_LIMIT_REACHED")
            if total_drawdown_reached(day_state, account.equity, self.config.risk):
                blocking_reasons.append("TOTAL_DRAWDOWN_LIMIT_REACHED")
            if self.spec is not None:
                spread_points = (
                    current_market.ask - current_market.bid
                ) / self.spec.tick_size
                if spread_points > self.config.risk.maximum_spread_points:
                    blocking_reasons.append("SPREAD_TOO_WIDE")
            blocking_reasons = list(dict.fromkeys(blocking_reasons))
            signature = {
                "permitted": not blocking_reasons,
                "blocking_reasons": blocking_reasons,
                "reconciled": reconciliation.get("matched", False),
                "owned_positions": reconciliation.get("owned_positions", 0),
                "unowned_positions": reconciliation.get("unowned_positions", 0),
            }
            prior_signature = self.state.get("last_heartbeat_signature")
            if prior_signature != signature:
                self.database.append(
                    "health_transition",
                    f"mt5-health-transition-{uuid4().hex}",
                    {
                        "component": "mt5_demo_runtime",
                        "previous": prior_signature,
                        "current": signature,
                    },
                    checked_at,
                )
            self.state.update({
                "last_market_event_id": current_market.event_id,
                "last_market_received_time_utc": current_market.received_time_utc.isoformat(),
                "last_account_snapshot_id": account.snapshot_id,
                "last_account_captured_at_utc": account.captured_at_utc.isoformat(),
                "last_reconciliation": reconciliation,
                "last_broker_health": health,
                "last_research_status": research,
                "last_positions": [item.model_dump(mode="json") for item in positions],
                "last_heartbeat_at_utc": checked_at.isoformat(),
                "last_heartbeat_signature": signature,
                "last_runtime_error": None,
            })
            self._heartbeat_context = {
                "market": current_market,
                "health": health,
                "reconciliation": reconciliation,
                "account": account,
                "day_state": day_state,
                "positions": positions,
                "research": research,
                "blocking_reasons": blocking_reasons,
            }
            self._persist_state()
            return {
                "status": "HEALTHY" if not blocking_reasons else "BLOCKED",
                "checked_at_utc": checked_at.isoformat(),
                "new_entries_permitted": not blocking_reasons,
                "blocking_reasons": blocking_reasons,
                "reconciliation": reconciliation,
                "account_snapshot_id": account.snapshot_id,
                "market_event_id": current_market.event_id,
            }
        except Exception as error:
            reason = f"HEARTBEAT_{type(error).__name__.upper()}"
            self.state.update({
                "last_heartbeat_at_utc": checked_at.isoformat(),
                "last_runtime_error": type(error).__name__,
                "last_reconciliation": {
                    "matched": False,
                    "blocking_reasons": ["BROKER_OR_ACCOUNT_STATE_UNKNOWN"],
                    "blocked_reason": "Safety heartbeat could not prove broker state",
                },
                "last_heartbeat_signature": {
                    "permitted": False,
                    "blocking_reasons": [reason],
                    "reconciled": False,
                },
            })
            self._heartbeat_context = None
            self._persist_state()
            self.database.append(
                "mt5_demo_heartbeat_blocked",
                f"mt5-heartbeat-blocked-{uuid4().hex}",
                {
                    "error_type": type(error).__name__,
                    "reason": reason,
                    "message": "Broker safety state is unknown; entries remain blocked",
                },
                checked_at,
            )
            return {
                "status": "BLOCKED",
                "checked_at_utc": checked_at.isoformat(),
                "new_entries_permitted": False,
                "blocking_reasons": [reason],
            }

    def reconcile(self, reason: str) -> dict[str, object]:
        if not reason.strip():
            raise ValueError("A reconciliation reason is required")
        result = self.execution.reconcile()
        self.state["last_reconciliation"] = result
        self.state["last_broker_health"] = self._safe_health()
        self._persist_state()
        self.database.append(
            "manual_reconciliation",
            f"mt5-demo-reconciliation-{uuid4().hex}",
            {"reason": reason, "result": result},
            self._utc_now(),
        )
        return result

    def cancel_pending_system_orders(self, reason: str) -> dict[str, object]:
        if not reason.strip():
            raise ValueError("A cancellation reason is required")
        orders = list(self.execution.get_system_open_orders())
        events = []
        for order in orders:
            ticket = str(getattr(order, "ticket", ""))
            if not ticket:
                raise RuntimeError("A system pending order has no broker ticket")
            events.append(self.execution.cancel_order(ticket).model_dump(mode="json"))
        reconciliation = self.reconcile("after pending-order cancellation")
        result = {
            "requested": len(orders),
            "cancelled": sum(item["event_type"] == "CANCELLED" for item in events),
            "reason": reason,
            "events": events,
            "reconciliation": reconciliation,
        }
        self.database.append(
            "pending_order_cancellation_request",
            f"mt5-demo-pending-cancel-{uuid4().hex}",
            result,
            self._utc_now(),
        )
        return result

    def close_system_positions(self, reason: str) -> dict[str, object]:
        if not reason.strip():
            raise ValueError("A closure reason is required")
        positions = list(self.execution.get_system_positions())
        events = []
        for position in positions:
            ticket = str(getattr(position, "ticket", ""))
            if not ticket:
                raise RuntimeError("A system position has no broker ticket")
            events.append(
                self.execution.close_position(ticket, reason).model_dump(mode="json")
            )
        reconciliation = self.reconcile("after system-position closure")
        result = {
            "requested": len(positions),
            "closed": sum(item["event_type"] == "FILLED" for item in events),
            "reason": reason,
            "events": events,
            "reconciliation": reconciliation,
        }
        self.database.append(
            "position_closure_request",
            f"mt5-demo-position-close-{uuid4().hex}",
            result,
            self._utc_now(),
        )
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
        market_validation = self._validate_market(market)
        if market_validation:
            self.database.append(
                "market_event_rejected",
                f"mt5-market-rejected-{uuid4().hex}",
                {
                    "reason": market_validation,
                    "bar_event_id": bar.event_id,
                    "market_event_id": market.event_id,
                },
                self._utc_now(),
            )
            return {"status": "IGNORED", "reason": market_validation}
        heartbeat = self.heartbeat(market)
        validation = self._validate_event(bar, market)
        if validation:
            self.database.append(
                "market_event_rejected",
                f"mt5-market-rejected-{uuid4().hex}",
                {
                    "reason": validation,
                    "bar_event_id": bar.event_id,
                    "market_event_id": market.event_id,
                },
                self._utc_now(),
            )
            return {"status": "IGNORED", "reason": validation}
        if heartbeat.get("status") != "HEALTHY":
            return {
                "status": "SYSTEM_BLOCKED",
                "reason": "SAFETY_HEARTBEAT_BLOCKED",
                "heartbeat": heartbeat,
                "runtime": self.status(),
            }

        if not self.database.has_record("market_observation", market.event_id):
            if not self.database.append(
                "market_observation", market.event_id, market, market.event_time_utc,
            ):
                return self._blocked_result("MARKET_OBSERVATION_PERSISTENCE_FAILED")
        if not self.database.append(
            "completed_bar", bar.event_id, self._bar_payload(bar), bar.completed_at_utc,
        ):
            return self._blocked_result("COMPLETED_BAR_PERSISTENCE_FAILED")

        self._remember_event(bar, market)
        if self._heartbeat_context is None:
            return self._blocked_result("HEARTBEAT_CONTEXT_UNAVAILABLE")
        health = self._heartbeat_context["health"]
        reconciliation = self._heartbeat_context["reconciliation"]
        account = self._heartbeat_context["account"]
        day_state = self._heartbeat_context["day_state"]
        positions = self._heartbeat_context["positions"]

        self.state.update({
            "last_account_snapshot_id": account.snapshot_id,
            "last_account_captured_at_utc": account.captured_at_utc.isoformat(),
            "last_reconciliation": reconciliation,
            "last_broker_health": health,
            "last_runtime_error": None,
        })
        decision = None
        event = None
        research_status: dict[str, object] = {"enabled": self.config.research.enabled}
        pause = self.database.get_state("new_entries_paused") or {"paused": False}

        if not positions and not pause.get("paused", False):
            hourly = [self._bar_from_payload(item) for item in self.state["hourly_bars"]]
            try:
                proposal = self.strategy.propose(
                    hourly,
                    aggregate_completed(hourly, 4),
                    market,
                )
            except Exception as error:
                self.state["last_strategy_error"] = type(error).__name__
                self.database.append(
                    "strategy_cycle_error",
                    f"mt5-strategy-error-{uuid4().hex}",
                    {
                        "strategy_id": self.config.strategy.strategy_id,
                        "error_type": type(error).__name__,
                        "message": "Strategy failed; broker monitoring remained active",
                    },
                    self._utc_now(),
                )
                self._persist_state()
                return {
                    "status": "SYSTEM_BLOCKED",
                    "reason": "STRATEGY_ERROR",
                    "reconciliation": reconciliation,
                    "runtime": self.status(),
                }
            self.state["last_strategy_error"] = None
            if proposal is not None:
                warnings, evidence, research_fresh, research_status = self._research_inputs(
                    self._utc_now(), warnings, evidence,
                )
                health_ok = all((
                    health.get("connected"),
                    health.get("demo_verified"),
                    health.get("account_matches"),
                    health.get("symbol_confirmed"),
                ))
                context = RiskContext(
                    now=self._utc_now(),
                    market=market,
                    account=account,
                    instrument=self.spec,
                    day=day_state,
                    warnings=warnings,
                    research_evidence=evidence,
                    research_required=self.config.research.enabled,
                    research_fresh=research_fresh,
                    emergency_stop_active=self.emergency.state().active,
                    broker_known=health_ok,
                    positions_reconciled=bool(reconciliation.get("matched", False)),
                    database_writable=self.database.writable(),
                    execution_lock_satisfied=bool(health.get("new_entries_enabled")),
                    live_lock_satisfied=True,
                    open_positions_for_instrument=len(positions),
                )
                try:
                    decision, intent, event = self.pipeline.process(proposal, context)
                    if (
                        intent is not None
                        and event is not None
                        and event.event_type in {"FILLED", "PARTIAL_FILL"}
                        and event.filled_quantity > 0
                    ):
                        self.ledger.record_entry(
                            account,
                            context.now,
                            intent.intent_id,
                        )
                except Exception as error:
                    self.database.append(
                        "mt5_demo_submission_error",
                        f"mt5-demo-submit-error-{uuid4().hex}",
                        {
                            "error_type": type(error).__name__,
                            "message": "Submission outcome requires reconciliation; no retry was sent",
                            "proposal_id": proposal.proposal_id,
                        },
                        self._utc_now(),
                    )
                    try:
                        reconciliation = self.execution.reconcile()
                    except Exception as reconciliation_error:
                        reconciliation = {
                            "matched": False,
                            "blocked_reason": type(reconciliation_error).__name__,
                        }
                    self.state["last_reconciliation"] = reconciliation
                    self.state["last_runtime_error"] = type(error).__name__
                    self._persist_state()
                    return {
                        "status": "SYSTEM_BLOCKED",
                        "reason": "SUBMISSION_OR_RECONCILIATION_ERROR",
                        "reconciliation": reconciliation,
                        "runtime": self.status(),
                    }
                # Reconcile even a clean rejection: the broker is authoritative.
                reconciliation = self.execution.reconcile()
                self.state["last_reconciliation"] = reconciliation
                try:
                    refreshed_account = self.execution.get_account_snapshot()
                    if not isinstance(refreshed_account, AccountSnapshot):
                        raise RuntimeError("MT5 post-submission account record is invalid")
                    if not self.database.append(
                        "account_snapshot",
                        refreshed_account.snapshot_id,
                        refreshed_account,
                        refreshed_account.captured_at_utc,
                    ):
                        raise RuntimeError("Post-submission account record was not persisted")
                    self._sync_risk_ledger(
                        refreshed_account,
                        refreshed_account.captured_at_utc,
                    )
                    self.ledger.update_peak(
                        refreshed_account,
                        refreshed_account.captured_at_utc,
                    )
                    self.state["last_account_snapshot_id"] = refreshed_account.snapshot_id
                    self.state["last_account_captured_at_utc"] = (
                        refreshed_account.captured_at_utc.isoformat()
                    )
                except Exception as error:
                    self.state["last_runtime_error"] = type(error).__name__
                    self.state["last_reconciliation"] = {
                        **reconciliation,
                        "matched": False,
                        "blocked_reason": "post-submission account state is unknown",
                    }
                    self._persist_state()
                    return {
                        "status": "SYSTEM_BLOCKED",
                        "reason": "POST_SUBMISSION_ACCOUNT_STATE_UNKNOWN",
                        "runtime": self.status(),
                    }
                post_submission_heartbeat = self.heartbeat()
                reconciliation = self.state.get("last_reconciliation") or reconciliation
                expected_entry_blocks = {
                    "POSITION_ALREADY_OPEN",
                    "TRADE_LIMIT_REACHED",
                }
                unsafe_blocks = set(
                    post_submission_heartbeat.get("blocking_reasons", [])
                ) - expected_entry_blocks
                if unsafe_blocks:
                    return {
                        "status": "SYSTEM_BLOCKED",
                        "reason": "POST_SUBMISSION_SAFETY_STATE_BLOCKED",
                        "blocking_reasons": sorted(unsafe_blocks),
                        "entry_event": event.model_dump(mode="json") if event else None,
                        "risk_decision": (
                            decision.model_dump(mode="json") if decision else None
                        ),
                        "runtime": self.status(),
                    }

        self._persist_state()
        return {
            "status": "PROCESSED",
            "bar_event_id": bar.event_id,
            "entry_event": event.model_dump(mode="json") if event else None,
            "risk_decision": decision.model_dump(mode="json") if decision else None,
            "research": research_status,
            "reconciliation": reconciliation,
            "runtime": self.status(),
        }

    def status(self) -> dict[str, object]:
        now = self._utc_now()
        health = self._safe_health()
        reconciliation = self.state.get("last_reconciliation") or {"matched": False}
        account_payload = self._latest_account_payload()
        account_captured = self._parse_time(
            account_payload.get("captured_at_utc") if account_payload else None
        )
        market_received = self._parse_time(self.state.get("last_market_received_time_utc"))
        market_payload = self._latest_market_payload()
        market_event_time = self._parse_time(
            market_payload.get("event_time_utc") if market_payload else None
        )
        heartbeat_time = self._parse_time(self.state.get("last_heartbeat_at_utc"))
        account_age = (now - account_captured).total_seconds() if account_captured else None
        quote_age = (now - market_event_time).total_seconds() if market_event_time else None
        heartbeat_age = (now - heartbeat_time).total_seconds() if heartbeat_time else None
        heartbeat_fresh = bool(
            heartbeat_age is not None
            and heartbeat_age <= max(
                self.config.data.poll_seconds * 2,
                self.config.clock.account_max_age_seconds,
            )
        )
        account_fresh = bool(
            account_captured
            and now - account_captured
            <= timedelta(seconds=self.config.clock.account_max_age_seconds)
            and account_captured
            <= now + timedelta(seconds=self.config.data.maximum_clock_drift_seconds)
        )
        market_fresh = bool(
            market_received
            and market_event_time
            and now - market_received
            <= timedelta(seconds=self.config.clock.market_max_age_seconds)
            and now - market_event_time
            <= timedelta(seconds=self.config.data.maximum_tick_age_seconds)
            and market_received
            <= now + timedelta(seconds=self.config.data.maximum_clock_drift_seconds)
        )
        balance = Decimal(str((account_payload or {}).get("balance", "0")))
        equity = Decimal(str((account_payload or {}).get("equity", "0")))
        closed = Decimal(str((account_payload or {}).get(
            "closed_profit_loss_for_risk_day", "0"
        )))
        floating = Decimal(str((account_payload or {}).get("floating_profit_loss", "0")))
        commission = Decimal(str((account_payload or {}).get("commission_for_risk_day", "0")))
        swap = Decimal(str((account_payload or {}).get("swap_for_risk_day", "0")))
        day_result = effective_day_result(closed, floating, commission, swap)
        risk_state = self.database.get_state(self.ledger.STATE_KEY) or {}
        total_state = self.database.get_state(self.ledger.TOTAL_STATE_KEY) or {}
        current_day = self.ledger.risk_day_id(now)
        if risk_state.get("risk_day_id") == current_day:
            starting_balance = Decimal(str(risk_state.get("starting_balance", balance)))
            trades = int(risk_state.get("trades", 0))
            consecutive_losses = int(risk_state.get("consecutive_losses", 0))
        else:
            starting_balance = balance
            trades = 0
            consecutive_losses = 0
        peak = Decimal(str(total_state.get("peak_equity", max(balance, equity))))
        daily_limit = (
            starting_balance * self.config.risk.internal_daily_loss_limit_pct
            / Decimal("100")
        )
        total_limit = (
            peak * self.config.risk.internal_total_drawdown_limit_pct
            / Decimal("100")
        )
        research = self._status_research(now)
        paused = self.database.get_state("new_entries_paused") or {"paused": False}
        open_positions = int(reconciliation.get("owned_positions", 0)) + int(
            reconciliation.get("unowned_positions", 0)
        )
        position_payloads = list(self.state.get("last_positions", []))
        system_positions = [
            item for item in position_payloads if item.get("owned_by_system", False)
        ]
        foreign_positions = [
            item for item in position_payloads if not item.get("owned_by_system", False)
        ]
        blocking_reasons = list(
            (self.state.get("last_heartbeat_signature") or {}).get(
                "blocking_reasons", []
            )
        )
        if not heartbeat_fresh:
            blocking_reasons.append("SAFETY_HEARTBEAT_OLD_OR_MISSING")
        blocking_reasons = list(dict.fromkeys(blocking_reasons))
        return {
            "runtime_type": "MT5_DEMO",
            "running": bool(self.state["running"]),
            "balance": str(balance),
            "equity": str(equity),
            "closed_profit_loss_today": str(closed),
            "floating_profit_loss": str(floating),
            "commission_today": str(commission),
            "swap_today": str(swap),
            "effective_result_today": str(day_result),
            "remaining_daily_loss_room": str(max(Decimal("0"), daily_limit + day_result)),
            "remaining_total_drawdown_room": str(max(
                Decimal("0"), total_limit - max(Decimal("0"), peak - equity)
            )),
            "open_cash_risk": str((account_payload or {}).get("open_cash_risk", "0")),
            "risk_day_id": current_day,
            "trades_today": trades,
            "consecutive_losses": consecutive_losses,
            "last_event_time_utc": self.state.get("last_event_time_utc"),
            "last_source_sequence": self.state.get("last_source_sequence"),
            "market_data_fresh": market_fresh,
            "account_data_fresh": account_fresh,
            "safety_heartbeat_fresh": heartbeat_fresh,
            "last_heartbeat_at_utc": self.state.get("last_heartbeat_at_utc"),
            "quote_age_seconds": quote_age,
            "account_age_seconds": account_age,
            "heartbeat_age_seconds": heartbeat_age,
            "open_positions": open_positions,
            "system_positions": system_positions,
            "foreign_positions": foreign_positions,
            "blocking_reasons": blocking_reasons,
            "paused": bool(paused.get("paused", False)),
            "broker_connection": health,
            "reconciliation": reconciliation,
            "research": research,
            "latest_proposal": self._latest_payload("trade_proposal"),
            "latest_risk_decision": self._latest_payload("risk_decision"),
            "application_version": self.config.application.version,
            "policy_version": self.config.risk.policy_version,
            "strategy_version": getattr(self.strategy, "strategy_version", "unknown"),
            "last_strategy_error": self.state.get("last_strategy_error"),
            "last_runtime_error": self.state.get("last_runtime_error"),
            "new_entries_permitted": all((
                self.state["running"],
                market_fresh,
                account_fresh,
                heartbeat_fresh,
                reconciliation.get("matched", False),
                health.get("connected", False),
                health.get("new_entries_enabled", False),
                not self.emergency.state().active,
                not paused.get("paused", False),
                research.get("required_tools_fresh", True),
                research.get("policy_approved", True),
                not blocking_reasons,
            )),
        }

    def _policy_gate(self, as_of: datetime) -> tuple[bool, dict[str, object] | None]:
        """Fail-closed reviewed-policy binding. Only relevant when research can
        influence demo submissions; without an approved, unexpired policy that
        matches the discovered catalog, research never counts as usable."""
        if not (self.config.research.enabled and self.config.broker.demo_submission_enabled):
            return True, None
        verdict = self.policy_approval.verify(as_of)
        return verdict.approved, verdict.as_payload()

    def _research_inputs(
        self,
        as_of: datetime,
        warnings: list[ResearchWarning] | None,
        evidence: list[ResearchEvidence] | None,
    ) -> tuple[list[ResearchWarning], list[ResearchEvidence], bool, dict[str, object]]:
        if not self.config.research.enabled:
            return warnings or [], evidence or [], True, {"enabled": False}
        try:
            snapshot = self.research_repository.snapshot(as_of, self.config.research)
            status = self._research_status(snapshot)
            approved, payload = self._policy_gate(as_of)
            status["policy_approved"] = approved
            if payload is not None:
                status["policy_approval"] = payload
            if not approved:
                self.database.append(
                    "research_policy_blocked",
                    f"mt5-research-policy-{uuid4().hex}",
                    {
                        "at_utc": as_of.isoformat(),
                        "message": "Research policy approval failed; demo entries blocked",
                        "policy_approval": payload,
                    },
                    as_of,
                )
            return (
                snapshot.warnings,
                snapshot.evidence,
                snapshot.required_tools_fresh and approved,
                status,
            )
        except Exception as error:
            self.database.append(
                "research_snapshot_error",
                f"mt5-research-error-{uuid4().hex}",
                {
                    "at_utc": as_of.isoformat(),
                    "error_type": type(error).__name__,
                    "message": "Research could not be validated; demo entries blocked",
                },
                as_of,
            )
            return [], [], False, {
                "enabled": True,
                "required_tools_fresh": False,
                "error": type(error).__name__,
            }

    def _sync_risk_ledger(self, account: AccountSnapshot, now: datetime) -> None:
        day_id = self.ledger.risk_day_id(now)
        for row in self.database.records("broker_order_event"):
            payload = row["payload"]
            if payload.get("event_type") not in {"FILLED", "PARTIAL_FILL"}:
                continue
            if Decimal(str(payload.get("filled_quantity", "0"))) <= 0:
                continue
            occurred = datetime.fromisoformat(payload["occurred_at_utc"])
            if self.ledger.risk_day_id(occurred) != day_id:
                continue
            intent_id = payload.get("intent_id")
            if intent_id and self.database.has_record("order_intent", intent_id):
                self.ledger.record_entry(account, occurred, intent_id)
        start = self._risk_day_start(now)
        outcomes = self.execution.get_system_trade_outcomes(start)
        for outcome in outcomes:
            closed_at = outcome["closed_at_utc"]
            if self.ledger.risk_day_id(closed_at) != day_id:
                continue
            self.ledger.record_outcome(
                account,
                closed_at,
                Decimal(str(outcome["net_profit_loss"])),
                str(outcome["outcome_id"]),
            )

    def _risk_day_start(self, now: datetime) -> datetime:
        zone = ZoneInfo(self.config.clock.risk_timezone)
        local = now.astimezone(zone)
        start = local.replace(
            hour=self.config.clock.reset_hour,
            minute=0,
            second=0,
            microsecond=0,
        )
        if local < start:
            start -= timedelta(days=1)
        return start.astimezone(timezone.utc)

    def _validate_event(self, bar: Bar, market: MarketObservation) -> str | None:
        market_validation = self._validate_market(market)
        if market_validation:
            return market_validation
        if self.database.has_record("completed_bar", bar.event_id):
            return "DUPLICATE_EVENT"
        if market.event_time_utc < bar.completed_at_utc:
            return "MARKET_PRECEDES_COMPLETED_BAR"
        previous_time = self.state.get("last_event_time_utc")
        if previous_time and bar.completed_at_utc <= datetime.fromisoformat(previous_time):
            return "OUT_OF_ORDER_EVENT"
        previous_sequence = self.state.get("last_source_sequence")
        try:
            if previous_sequence is not None and int(market.source_sequence) <= int(previous_sequence):
                return "OUT_OF_ORDER_SEQUENCE"
        except ValueError:
            if previous_sequence == market.source_sequence:
                return "DUPLICATE_SEQUENCE"
        return None

    def _validate_market(self, market: MarketObservation) -> str | None:
        if market.instrument.upper() != self.config.instrument.canonical_symbol.upper():
            return "INSTRUMENT_NOT_PERMITTED"
        now = self._utc_now()
        if market.is_stale or (
            now - market.received_time_utc
            > timedelta(seconds=self.config.clock.market_max_age_seconds)
        ):
            return "MARKET_DATA_OLD"
        if (
            market.received_time_utc
            > now + timedelta(seconds=self.config.data.maximum_clock_drift_seconds)
        ):
            return "MARKET_CLOCK_DIFFERENCE"
        return None

    def _remember_event(self, bar: Bar, market: MarketObservation) -> None:
        self.state["hourly_bars"].append(self._bar_payload(bar))
        history_limit = max(self.config.strategy.trend_ema_period * 4 + 20, 600)
        self.state["hourly_bars"] = self.state["hourly_bars"][-history_limit:]
        self.state["processed_event_ids"] = (
            self.state["processed_event_ids"] + [bar.event_id, market.event_id]
        )[-1000:]
        self.state["last_event_time_utc"] = bar.completed_at_utc.isoformat()
        self.state["last_market_received_time_utc"] = market.received_time_utc.isoformat()
        self.state["last_source_sequence"] = market.source_sequence
        self._persist_state()

    def _blocked_result(self, reason: str) -> dict[str, object]:
        return {
            "status": "SYSTEM_BLOCKED",
            "reason": reason,
            "runtime": self.status(),
        }

    def _safe_health(self) -> dict[str, Any]:
        try:
            return dict(self.execution.health())
        except Exception as error:
            return {
                "connected": False,
                "new_entries_enabled": False,
                "blocked_reason": f"health unavailable: {type(error).__name__}",
            }

    def _status_research(self, as_of: datetime) -> dict[str, object]:
        if not self.config.research.enabled:
            return {"enabled": False, "required_tools_fresh": True}
        try:
            status = self._research_status(
                self.research_repository.snapshot(as_of, self.config.research)
            )
            approved, payload = self._policy_gate(as_of)
            status["policy_approved"] = approved
            if payload is not None:
                status["policy_approval"] = payload
            return status
        except Exception as error:
            return {
                "enabled": True,
                "required_tools_fresh": False,
                "error": type(error).__name__,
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

    def _latest_account_payload(self) -> dict[str, Any] | None:
        snapshot_id = self.state.get("last_account_snapshot_id")
        if not snapshot_id:
            return None
        row = self.database.record("account_snapshot", snapshot_id)
        return row["payload"] if row else None

    def _latest_market_payload(self) -> dict[str, Any] | None:
        market_id = self.state.get("last_market_event_id")
        if not market_id:
            return None
        row = self.database.record("market_observation", market_id)
        return row["payload"] if row else None

    def _latest_payload(self, record_type: str) -> dict[str, Any] | None:
        rows = self.database.records(record_type)
        return rows[-1]["payload"] if rows else None

    def _restore_state(self) -> dict[str, Any]:
        stored = self.database.get_state(self.STATE_KEY)
        if stored:
            stored["running"] = False
            stored.setdefault("hourly_bars", [])
            stored.setdefault("processed_event_ids", [])
            stored.setdefault("last_strategy_error", None)
            stored.setdefault("last_runtime_error", None)
            stored.setdefault("last_heartbeat_at_utc", None)
            stored.setdefault("last_heartbeat_signature", None)
            stored.setdefault("last_market_event_id", None)
            stored.setdefault("last_research_status", {"enabled": False})
            stored.setdefault("last_positions", [])
            return stored
        return {
            "running": False,
            "hourly_bars": [],
            "processed_event_ids": [],
            "last_event_time_utc": None,
            "last_market_received_time_utc": None,
            "last_source_sequence": None,
            "last_account_snapshot_id": None,
            "last_account_captured_at_utc": None,
            "last_reconciliation": {"matched": False},
            "last_broker_health": {"connected": False},
            "last_strategy_error": None,
            "last_runtime_error": None,
            "last_heartbeat_at_utc": None,
            "last_heartbeat_signature": None,
            "last_market_event_id": None,
            "last_research_status": {"enabled": False},
            "last_positions": [],
        }

    def _persist_state(self) -> None:
        self.database.put_state(self.STATE_KEY, self.state)

    def _utc_now(self) -> datetime:
        current = self._now()
        if current.tzinfo is None:
            raise RuntimeError("MT5 demo runtime clock must include a timezone")
        return current.astimezone(timezone.utc)

    @staticmethod
    def _parse_time(value: object) -> datetime | None:
        if not value:
            return None
        parsed = datetime.fromisoformat(str(value))
        return parsed.astimezone(timezone.utc)

    @staticmethod
    def _bar_payload(bar: Bar) -> dict[str, str]:
        return {
            "event_id": bar.event_id,
            "completed_at_utc": bar.completed_at_utc.isoformat(),
            "open": str(bar.open),
            "high": str(bar.high),
            "low": str(bar.low),
            "close": str(bar.close),
        }

    @staticmethod
    def _bar_from_payload(payload: dict[str, str]) -> Bar:
        return Bar(
            event_id=payload["event_id"],
            completed_at_utc=datetime.fromisoformat(payload["completed_at_utc"]),
            open=Decimal(payload["open"]),
            high=Decimal(payload["high"]),
            low=Decimal(payload["low"]),
            close=Decimal(payload["close"]),
        )
