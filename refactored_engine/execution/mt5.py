from __future__ import annotations

import hashlib
import os
import time
from collections.abc import Callable, Mapping
from datetime import datetime, timedelta, timezone
from decimal import Decimal, ROUND_DOWN
from typing import Any
from uuid import uuid4
from zoneinfo import ZoneInfo

from refactored_engine.domain.enums import Mode, Side
from refactored_engine.domain.models import (
    AccountSnapshot,
    BrokerPendingOrderSnapshot,
    BrokerOrderEvent,
    BrokerPositionSnapshot,
    InstrumentSpec,
    MarketObservation,
    OrderIntent,
    ReconciliationReport,
    RuntimeHealthSnapshot,
)
from refactored_engine.persistence.database import Database
from .base import ExecutionAdapter
from .mt5_session import MT5TerminalSession


DEMO_ENABLE_ENV = "REFACTORED_ENGINE_ENABLE_MT5_DEMO"
DEMO_ENABLE_VALUE = "I_ACCEPT_DEMO_ORDERS"


class MT5ExecutionAdapter(ExecutionAdapter):
    """Account-bound MT5 demo execution with fail-closed recovery.

    The adapter can observe an account without enabling orders. New exposure is
    possible only for a persisted PAPER intent, on the configured demo account,
    when both the configuration switch and exact environment acknowledgement
    are present. A send is never repeated when its outcome is uncertain.
    """

    _CHECK_OK = 0
    _DONE = 10009
    _DONE_PARTIAL = 10010
    _PLACED = 10008
    _UNCERTAIN_RETCODES = {10011, 10012, 10023, 10028, 10031}

    def __init__(
        self,
        expected_account_id: str | None,
        *,
        database: Database,
        require_demo: bool = True,
        canonical_symbol: str = "XAUUSD",
        broker_symbol: str = "XAUUSD",
        magic_number: int = 390073,
        comment_prefix: str = "REFACTORED",
        order_filling: str = "IOC",
        demo_submission_enabled: bool = False,
        maximum_tick_age_seconds: int = 120,
        environment: Mapping[str, str] | None = None,
        mt5_module: Any | None = None,
        now: Callable[[], datetime] | None = None,
        sleep: Callable[[float], None] = time.sleep,
        reconciliation_attempts: int = 3,
        risk_timezone: str = "Europe/Prague",
        risk_reset_hour: int = 0,
        session: MT5TerminalSession | None = None,
    ) -> None:
        if session is not None and mt5_module is not None:
            raise ValueError("Pass either an MT5 terminal session or mt5_module, not both")
        if session is None and mt5_module is None:
            try:
                import MetaTrader5 as mt5_module
            except ImportError as error:
                raise RuntimeError(
                    "Install MetaTrader5 only on the machine used for an MT5 demo connection"
                ) from error
        if order_filling not in {"FOK", "IOC"}:
            raise ValueError("order_filling must be FOK or IOC")
        if not comment_prefix or len(comment_prefix) > 18:
            raise ValueError("MT5 comment_prefix must contain 1 to 18 characters")
        if reconciliation_attempts < 1:
            raise ValueError("reconciliation_attempts must be at least one")
        if not 0 <= risk_reset_hour <= 23:
            raise ValueError("risk_reset_hour must be between zero and 23")

        self.session = session or MT5TerminalSession(
            expected_account_id,
            broker_symbol=broker_symbol,
            require_demo=require_demo,
            mt5_module=mt5_module,
            now=now,
            sleep=sleep,
            reconnect_attempts=reconciliation_attempts,
        )
        self.mt5 = self.session.mt5
        self.database = database
        self.expected_account_id = expected_account_id
        self.require_demo = require_demo
        self.canonical_symbol = canonical_symbol.upper()
        self.broker_symbol = broker_symbol
        self.magic_number = magic_number
        self.comment_prefix = comment_prefix
        self.order_filling = order_filling
        self.demo_submission_enabled = demo_submission_enabled
        self.maximum_tick_age_seconds = maximum_tick_age_seconds
        self.environment = environment if environment is not None else os.environ
        self._now = now or (lambda: datetime.now(timezone.utc))
        self._sleep = sleep
        self.reconciliation_attempts = reconciliation_attempts
        self.risk_zone = ZoneInfo(risk_timezone)
        self.risk_reset_hour = risk_reset_hour
        self.connected = False
        self.demo_verified = False
        self.account_id: str | None = None
        self.symbol_info: Any | None = None
        self._blocked_reason: str | None = None

    def connect(self) -> None:
        if not self.database.writable():
            raise RuntimeError("MT5 connection refused because the audit database is unavailable")
        self.session.connect()
        self.account_id = self.session.account_id
        self.demo_verified = self.session.demo_verified
        self.symbol_info = self.session.symbol_info
        self.connected = True
        self._blocked_reason = self.session.blocked_reason

    def disconnect(self) -> None:
        self.session.disconnect()
        self.connected = False
        self.demo_verified = False
        self.symbol_info = None

    def health(self) -> dict[str, Any]:
        return self.health_snapshot().model_dump(mode="json")

    def health_snapshot(self) -> RuntimeHealthSnapshot:
        if self._blocked_reason and not self.session.blocked_reason:
            self.session.block(self._blocked_reason)
        return self.session.health_snapshot(
            new_entries_enabled=self._entry_switch_enabled() and not self._blocked_reason,
        )

    def get_account_snapshot(self) -> AccountSnapshot:
        """Return one account-wide, risk-day-aware record.

        MT5's account summary contains floating profit but not the components of
        the configured risk day.  Those are reconstructed from broker deals so
        commissions and swaps cannot disappear after an application restart.
        """
        self._require_connected()
        captured_at = self._utc_now()
        info = self.mt5.account_info()
        if info is None:
            self._block("MT5 account state became unknown")
            raise RuntimeError(self._blocked_reason)
        positions = self.get_positions()
        start = self._risk_day_start(captured_at)
        deals = self.mt5.history_deals_get(start, captured_at)
        if deals is None:
            self._block(f"MT5 risk-day deal history is unknown: {self._last_error()}")
            raise RuntimeError(self._blocked_reason)
        closed, commission, swap = self._deal_totals(list(deals))
        balance = self._decimal(getattr(info, "balance", 0))
        equity = self._decimal(getattr(info, "equity", 0))
        floating = self._decimal(getattr(info, "profit", 0))
        margin = max(Decimal("0"), self._decimal(getattr(info, "margin", 0)))
        free_margin = self._decimal(getattr(info, "margin_free", 0))
        if balance <= 0 or equity <= 0:
            self._block("MT5 account balance or equity is not valid for risk calculation")
            raise RuntimeError(self._blocked_reason)
        broker_time = self._broker_time(captured_at)
        return AccountSnapshot(
            snapshot_id=f"mt5-account-{uuid4().hex}",
            balance=balance,
            equity=equity,
            floating_profit_loss=floating,
            closed_profit_loss_for_risk_day=closed,
            commission_for_risk_day=commission,
            swap_for_risk_day=swap,
            margin_used=margin,
            free_margin=free_margin,
            open_cash_risk=self._open_cash_risk(positions, equity),
            broker_time=broker_time,
            captured_at_utc=captured_at,
            source="mt5-demo",
        )

    def get_instrument_spec(self) -> InstrumentSpec:
        self._require_connected()
        info = self.symbol_info or self.mt5.symbol_info(self.broker_symbol)
        if info is None:
            self._block("MT5 instrument metadata became unknown")
            raise RuntimeError(self._blocked_reason)
        tick_size = self._decimal(getattr(info, "trade_tick_size", 0))
        if tick_size <= 0:
            tick_size = self._decimal(getattr(info, "point", 0))
        tick_value = self._decimal(getattr(info, "trade_tick_value_loss", 0))
        if tick_value <= 0:
            tick_value = self._decimal(getattr(info, "trade_tick_value", 0))
        return InstrumentSpec(
            instrument=self.canonical_symbol,
            contract_size=self._decimal(getattr(info, "trade_contract_size", 0)),
            tick_size=tick_size,
            tick_value=tick_value,
            quantity_minimum=self._decimal(getattr(info, "volume_min", 0)),
            quantity_maximum=self._decimal(getattr(info, "volume_max", 0)),
            quantity_step=self._decimal(getattr(info, "volume_step", 0)),
        )

    def get_market_observation(self) -> MarketObservation:
        self._require_connected()
        tick = self.mt5.symbol_info_tick(self.broker_symbol)
        if tick is None:
            self._block(f"MT5 has no current quote for {self.broker_symbol}")
            raise RuntimeError(self._blocked_reason)
        self._validate_tick_freshness(tick)
        received_at = self._utc_now()
        milliseconds = getattr(tick, "time_msc", 0)
        epoch = (
            float(milliseconds) / 1000
            if milliseconds
            else float(getattr(tick, "time", 0))
        )
        event_time = datetime.fromtimestamp(epoch, timezone.utc)
        sequence = str(int(milliseconds or epoch * 1000))
        return MarketObservation(
            event_id=f"mt5-{self.broker_symbol}-tick-{sequence}",
            instrument=self.canonical_symbol,
            bid=self._decimal(getattr(tick, "bid", 0)),
            ask=self._decimal(getattr(tick, "ask", 0)),
            event_time_utc=event_time,
            received_time_utc=received_at,
            source="mt5-demo",
            source_sequence=sequence,
            is_stale=False,
        )

    def get_open_orders(self) -> list[Any]:
        self._require_connected()
        orders = self.mt5.orders_get()
        if orders is None:
            self._block(f"MT5 open-order state is unknown: {self._last_error()}")
            raise RuntimeError(self._blocked_reason)
        return list(orders)

    def get_positions(self) -> list[Any]:
        self._require_connected()
        positions = self.mt5.positions_get()
        if positions is None:
            self._block(f"MT5 position state is unknown: {self._last_error()}")
            raise RuntimeError(self._blocked_reason)
        return list(positions)

    def get_system_open_orders(self) -> list[Any]:
        return [item for item in self.get_open_orders() if self._owned(item)]

    def get_system_positions(self) -> list[Any]:
        return [item for item in self.get_positions() if self._owned(item)]

    def get_position_snapshots(self) -> list[BrokerPositionSnapshot]:
        snapshots: list[BrokerPositionSnapshot] = []
        buy_type = self._constant("POSITION_TYPE_BUY", 0)
        for item in self.get_positions():
            broker_id = str(getattr(item, "ticket", ""))
            if not broker_id:
                self._block("MT5 returned a position without a broker ticket")
                raise RuntimeError(self._blocked_reason)
            owned = self._owned(item)
            intent_id = self._intent_id_for_broker_item(item) if owned else None
            intent = self._intent(intent_id)
            side = Side.BUY if getattr(item, "type", None) == buy_type else Side.SELL
            entry = self._decimal(getattr(item, "price_open", 0))
            quantity = self._decimal(getattr(item, "volume", 0))
            raw_stop = self._decimal(getattr(item, "sl", 0))
            raw_target = self._decimal(getattr(item, "tp", 0))
            stop = raw_stop if raw_stop > 0 else None
            target = raw_target if raw_target > 0 else None
            protection_valid = bool(
                stop is not None
                and entry > 0
                and (
                    (side == Side.BUY and stop < entry)
                    or (side == Side.SELL and stop > entry)
                )
            )
            protection_matches = bool(
                intent
                and stop is not None
                and (
                    (side == Side.BUY and stop >= intent.stop_price)
                    or (side == Side.SELL and stop <= intent.stop_price)
                )
            )
            confirmed = self._confirmed_filled_quantity(intent_id)
            snapshots.append(BrokerPositionSnapshot(
                broker_position_id=broker_id,
                instrument=(
                    self.canonical_symbol
                    if getattr(item, "symbol", "") == self.broker_symbol
                    else str(getattr(item, "symbol", ""))
                ),
                broker_symbol=str(getattr(item, "symbol", "")),
                side=side,
                quantity=quantity,
                entry_price=entry,
                stop_price=stop,
                target_price=target,
                opened_at_utc=self._item_time(item),
                magic_number=int(getattr(item, "magic", 0)),
                comment=str(getattr(item, "comment", "")),
                owned_by_system=owned,
                intent_id=intent_id,
                intent_traced=intent is not None,
                protection_valid=protection_valid,
                protection_matches_approval=protection_matches,
                quantity_within_approval=bool(
                    intent is not None
                    and confirmed > 0
                    and quantity <= min(intent.quantity, confirmed)
                ),
            ))
        return snapshots

    def get_pending_order_snapshots(self) -> list[BrokerPendingOrderSnapshot]:
        snapshots: list[BrokerPendingOrderSnapshot] = []
        for item in self.get_open_orders():
            broker_id = str(getattr(item, "ticket", ""))
            if not broker_id:
                self._block("MT5 returned a pending order without a broker ticket")
                raise RuntimeError(self._blocked_reason)
            owned = self._owned(item)
            intent_id = self._intent_id_for_broker_item(item) if owned else None
            intent = self._intent(intent_id)
            volume = self._decimal(
                getattr(item, "volume_current", getattr(item, "volume_initial", 0))
            )
            if volume <= 0 and intent is not None:
                volume = intent.quantity
            raw_price = self._decimal(getattr(item, "price_open", 0))
            raw_stop = self._decimal(getattr(item, "sl", 0))
            raw_target = self._decimal(getattr(item, "tp", 0))
            snapshots.append(BrokerPendingOrderSnapshot(
                broker_order_id=broker_id,
                instrument=(
                    self.canonical_symbol
                    if getattr(item, "symbol", "") == self.broker_symbol
                    else str(getattr(item, "symbol", ""))
                ),
                broker_symbol=str(getattr(item, "symbol", "")),
                side=self._order_side(item),
                quantity=volume,
                order_type=str(getattr(item, "type", "UNKNOWN")),
                requested_price=raw_price if raw_price > 0 else None,
                stop_price=raw_stop if raw_stop > 0 else None,
                target_price=raw_target if raw_target > 0 else None,
                created_at_utc=self._item_time(item),
                magic_number=int(getattr(item, "magic", 0)),
                comment=str(getattr(item, "comment", "")),
                owned_by_system=owned,
                intent_id=intent_id,
                intent_traced=intent is not None,
            ))
        return snapshots

    def get_system_trade_outcomes(self, since: datetime) -> list[dict[str, Any]]:
        """Return completed system position outcomes for loss-streak recovery."""
        self._require_connected()
        if since.tzinfo is None:
            raise ValueError("Trade-outcome start must include a timezone")
        now = self._utc_now()
        deals = self.mt5.history_deals_get(since.astimezone(timezone.utc), now)
        if deals is None:
            self._block(f"MT5 system trade history is unknown: {self._last_error()}")
            raise RuntimeError(self._blocked_reason)
        open_position_ids = {
            str(getattr(item, "identifier", getattr(item, "ticket", "")))
            for item in self.get_positions()
        }
        exit_types = {
            self._constant("DEAL_ENTRY_OUT", 1),
            self._constant("DEAL_ENTRY_OUT_BY", 3),
        }
        completed_ids = {
            str(getattr(item, "position_id", ""))
            for item in deals
            if (
                getattr(item, "magic", None) == self.magic_number
                and getattr(item, "entry", None) in exit_types
                and str(getattr(item, "position_id", "")) not in open_position_ids
            )
        }
        outcomes: list[dict[str, Any]] = []
        for position_id in sorted(item for item in completed_ids if item):
            history = self.mt5.history_deals_get(position=int(position_id))
            if history is None:
                self._block(
                    f"MT5 history for system position {position_id} is unknown: {self._last_error()}"
                )
                raise RuntimeError(self._blocked_reason)
            system_deals = [
                item for item in history
                if getattr(item, "magic", None) == self.magic_number
            ]
            if not system_deals:
                continue
            net = sum((
                self._decimal(getattr(item, "profit", 0))
                + self._decimal(getattr(item, "commission", 0))
                + self._decimal(getattr(item, "swap", 0))
                + self._decimal(getattr(item, "fee", 0))
                for item in system_deals
            ), Decimal("0"))
            latest_epoch = max(
                (
                    float(getattr(item, "time_msc", 0)) / 1000
                    if getattr(item, "time_msc", 0)
                    else float(getattr(item, "time", 0))
                )
                for item in system_deals
            )
            outcomes.append({
                "outcome_id": f"mt5-position-{position_id}",
                "broker_position_id": position_id,
                "closed_at_utc": datetime.fromtimestamp(latest_epoch, timezone.utc),
                "net_profit_loss": net,
            })
        return sorted(outcomes, key=lambda item: item["closed_at_utc"])

    def submit_order(self, intent: OrderIntent) -> BrokerOrderEvent:
        self._require_connected()
        stored = self.database.get_state(self._intent_state_key(intent.intent_id))
        if stored:
            if stored.get("event"):
                return BrokerOrderEvent.model_validate(stored["event"])
            return self._recover_uncertain_intent(intent)

        self._validate_entry_gate(intent)
        request = self._entry_request(intent)
        check = self.mt5.order_check(request)
        if check is None or getattr(check, "retcode", None) != self._CHECK_OK:
            event = self._event(
                intent.intent_id,
                "REJECTED",
                message=(
                    "MT5 order_check rejected the request: "
                    f"{getattr(check, 'retcode', None)} {getattr(check, 'comment', self._last_error())}"
                ),
            )
            return self._finish_intent(intent, event, "REJECTED")

        submitted = self._event(
            intent.intent_id,
            "SUBMITTED",
            message="Persisted demo order passed MT5 order_check; submitting once",
        )
        state = {
            "status": "SUBMITTING",
            "intent": intent.model_dump(mode="json"),
            "request": self._serializable_request(request),
        }
        self.database.put_state(self._intent_state_key(intent.intent_id), state)
        if not self.database.append(
            "broker_order_event", submitted.event_id, submitted, submitted.occurred_at_utc
        ):
            self._block("A prior MT5 submission marker exists; automatic retry is forbidden")
            return self._recover_uncertain_intent(intent)

        try:
            result = self.mt5.order_send(request)
        except Exception as error:
            return self._uncertain_after_send(intent, f"MT5 order_send raised {type(error).__name__}")
        if result is None:
            return self._uncertain_after_send(
                intent, f"MT5 order_send returned no result: {self._last_error()}"
            )
        return self._interpret_entry_result(intent, result)

    def cancel_order(self, broker_order_id: str) -> BrokerOrderEvent:
        self._validate_demo_management_gate()
        key = f"mt5_cancel:{self._account_token()}:{broker_order_id}"
        stored = self.database.get_state(key)
        if stored and stored.get("event"):
            return BrokerOrderEvent.model_validate(stored["event"])
        order = self._owned_order(broker_order_id)
        intent_id = self._intent_id_for_broker_item(order)
        if not intent_id:
            raise RuntimeError("Pending order is not traceable to a persisted system intent")
        request = {
            "action": self._constant("TRADE_ACTION_REMOVE", 8),
            "order": int(broker_order_id),
            "magic": self.magic_number,
            "comment": self._comment(intent_id, "CANCEL"),
        }
        return self._send_management_request(
            key, intent_id, broker_order_id, request, "CANCELLED", "pending order cancelled"
        )

    def modify_protection(
        self, broker_order_id: str, stop: str, target: str | None
    ) -> BrokerOrderEvent:
        self._validate_demo_management_gate()
        position = self._owned_position(broker_order_id)
        intent_id = self._intent_id_for_broker_item(position)
        if not intent_id:
            raise RuntimeError("Position is not traceable to a persisted system intent")
        new_stop = Decimal(stop)
        if new_stop <= 0:
            raise ValueError("A protective stop cannot be removed")
        old_stop = self._decimal(getattr(position, "sl", 0))
        position_type = getattr(position, "type", None)
        buy_type = self._constant("POSITION_TYPE_BUY", 0)
        if old_stop > 0 and (
            (position_type == buy_type and new_stop < old_stop)
            or (position_type != buy_type and new_stop > old_stop)
        ):
            raise ValueError("protection may be tightened but never widened")
        new_target = (
            Decimal(target) if target is not None else self._decimal(getattr(position, "tp", 0))
        )
        key_material = f"{broker_order_id}:{new_stop}:{new_target}"
        operation_id = hashlib.sha256(key_material.encode("utf-8")).hexdigest()[:12]
        key = f"mt5_protection:{self._account_token()}:{operation_id}"
        stored = self.database.get_state(key)
        if stored and stored.get("event"):
            return BrokerOrderEvent.model_validate(stored["event"])
        request = {
            "action": self._constant("TRADE_ACTION_SLTP", 6),
            "symbol": self.broker_symbol,
            "position": int(broker_order_id),
            "sl": self._price_float(new_stop),
            "tp": self._price_float(new_target) if new_target > 0 else 0.0,
            "magic": self.magic_number,
            "comment": self._comment(intent_id, "PROTECT"),
        }
        event = self._send_management_request(
            key, intent_id, broker_order_id, request, "MODIFIED", "protection tightened"
        )
        if event.event_type == "MODIFIED":
            refreshed = self._owned_position(broker_order_id)
            if not self._price_matches(getattr(refreshed, "sl", 0), new_stop):
                self._block("MT5 accepted a protection change that could not be confirmed")
                error = self._event(
                    intent_id,
                    "ERROR",
                    broker_order_id=broker_order_id,
                    message=self._blocked_reason or "protection could not be confirmed",
                )
                self.database.append("broker_order_event", error.event_id, error)
                return error
        return event

    def reconcile(self) -> dict[str, Any]:
        return self.reconciliation_report().model_dump(mode="json")

    def reconciliation_report(self) -> ReconciliationReport:
        checked_at = self._utc_now()
        try:
            orders = self.get_pending_order_snapshots()
            positions = self.get_position_snapshots()
        except Exception as error:
            if not self._blocked_reason:
                self._block(f"MT5 broker state failed validation: {type(error).__name__}")
            return ReconciliationReport(
                matched=False,
                checked_at_utc=checked_at,
                owned_open_orders=0,
                owned_positions=0,
                unowned_open_orders=0,
                unowned_positions=0,
                blocking_reasons=["BROKER_STATE_UNKNOWN"],
                blocked_reason=self._blocked_reason or str(error),
            )
        owned_orders = [item for item in orders if item.owned_by_system]
        owned_positions = [item for item in positions if item.owned_by_system]
        unowned_orders = [item for item in orders if not item.owned_by_system]
        unowned_positions = [item for item in positions if not item.owned_by_system]
        comments = [item.comment for item in owned_orders + owned_positions]
        duplicate_comments = sorted({comment for comment in comments if comments.count(comment) > 1})
        untraceable_owned = [
            item.broker_order_id
            for item in owned_orders
            if not item.intent_traced
        ] + [
            item.broker_position_id
            for item in owned_positions
            if not item.intent_traced
        ]
        unprotected_owned = [
            item.broker_position_id
            for item in owned_positions
            if not item.protection_valid
        ]
        widened_stops = [
            item.broker_position_id
            for item in owned_positions
            if item.protection_valid and not item.protection_matches_approval
        ]
        oversized_positions = [
            item.broker_position_id
            for item in owned_orders + owned_positions
            if isinstance(item, BrokerPositionSnapshot)
            and not item.quantity_within_approval
        ]
        unresolved: list[str] = []
        for row in self.database.records("order_intent"):
            intent_id = row["record_id"]
            state = self.database.get_state(self._intent_state_key(intent_id))
            if state and state.get("status") in {"SUBMITTING", "UNCERTAIN"}:
                unresolved.append(intent_id)
        blocking_reasons: list[str] = []
        checks = (
            (duplicate_comments, "DUPLICATE_INTENT_COMMENT"),
            (unresolved, "UNCERTAIN_ORDER_OUTCOME"),
            (untraceable_owned, "UNTRACEABLE_SYSTEM_BROKER_ITEM"),
            (unprotected_owned, "SYSTEM_POSITION_UNPROTECTED"),
            (widened_stops, "SYSTEM_STOP_WIDENED"),
            (oversized_positions, "SYSTEM_POSITION_EXCEEDS_CONFIRMED_FILL"),
            (unowned_orders, "FOREIGN_PENDING_ORDER_PRESENT"),
            (unowned_positions, "FOREIGN_POSITION_PRESENT"),
        )
        for values, reason in checks:
            if values:
                blocking_reasons.append(reason)
        if self._blocked_reason:
            blocking_reasons.append("ADAPTER_BLOCKED")
        matched = not any((
            blocking_reasons,
        ))
        return ReconciliationReport(
            matched=matched,
            checked_at_utc=checked_at,
            owned_open_orders=len(owned_orders),
            owned_positions=len(owned_positions),
            unowned_open_orders=len(unowned_orders),
            unowned_positions=len(unowned_positions),
            duplicate_intent_comments=duplicate_comments,
            unresolved_intent_ids=unresolved,
            untraceable_owned_tickets=untraceable_owned,
            unprotected_owned_tickets=unprotected_owned,
            widened_stop_tickets=widened_stops,
            oversized_position_tickets=oversized_positions,
            blocking_reasons=blocking_reasons,
            blocked_reason=self._blocked_reason,
        )

    def close_position(self, broker_order_id: str, reason: str) -> BrokerOrderEvent:
        """Close one system-owned demo position once, with durable intent lineage."""
        self._validate_demo_management_gate()
        if not reason.strip():
            raise ValueError("A position-closure reason is required")
        key = f"mt5_close:{self._account_token()}:{broker_order_id}"
        stored = self.database.get_state(key)
        if stored and stored.get("event"):
            return BrokerOrderEvent.model_validate(stored["event"])
        position = self._owned_position(broker_order_id)
        intent_id = self._intent_id_for_broker_item(position)
        if not intent_id:
            raise RuntimeError("Position is not traceable to a persisted system intent")
        intent_row = self.database.record("order_intent", intent_id)
        if intent_row is None:
            raise RuntimeError("Position intent is missing from the audit database")
        intent = OrderIntent.model_validate(intent_row["payload"])
        tick = self.mt5.symbol_info_tick(self.broker_symbol)
        if tick is None:
            raise RuntimeError(f"MT5 has no current quote for {self.broker_symbol}")
        self._validate_tick_freshness(tick)
        buy_position = getattr(position, "type", None) == self._constant("POSITION_TYPE_BUY", 0)
        price = self._decimal(tick.bid if buy_position else tick.ask)
        close_type = (
            self._constant("ORDER_TYPE_SELL", 1)
            if buy_position
            else self._constant("ORDER_TYPE_BUY", 0)
        )
        point = self._decimal(getattr(self.symbol_info, "point", 0))
        deviation = int((intent.maximum_slippage / point).to_integral_value(rounding=ROUND_DOWN))
        request = {
            "action": self._constant("TRADE_ACTION_DEAL", 1),
            "symbol": self.broker_symbol,
            "position": int(broker_order_id),
            "volume": float(self._decimal(getattr(position, "volume", 0))),
            "type": close_type,
            "price": self._price_float(price),
            "deviation": deviation,
            "magic": self.magic_number,
            "comment": self._comment(intent_id, "MANUALCLOSE"),
            "type_time": self._constant("ORDER_TIME_GTC", 0),
            "type_filling": (
                self._constant("ORDER_FILLING_FOK", 0)
                if self.order_filling == "FOK"
                else self._constant("ORDER_FILLING_IOC", 1)
            ),
        }
        check = self.mt5.order_check(request)
        if check is None or getattr(check, "retcode", None) != self._CHECK_OK:
            event = self._event(
                intent_id,
                "REJECTED",
                broker_order_id=broker_order_id,
                message=f"MT5 close check rejected: {getattr(check, 'retcode', None)}",
            )
            self.database.append("broker_order_event", event.event_id, event)
            self.database.put_state(key, {"status": event.event_type, "event": event.model_dump(mode="json")})
            return event
        marker = self._event(
            intent_id,
            "SUBMITTED",
            broker_order_id=broker_order_id,
            message=f"Submitting one risk-reduction close: {reason[:120]}",
        )
        self.database.put_state(key, {"status": "SUBMITTING"})
        if not self.database.append("broker_order_event", marker.event_id, marker):
            self._block("Duplicate close marker; automatic retry refused")
            raise RuntimeError(self._blocked_reason)
        try:
            result = self.mt5.order_send(request)
        except Exception as error:
            self._block(f"MT5 close result is uncertain: {type(error).__name__}")
            result = None
        retcode = getattr(result, "retcode", None) if result is not None else None
        remaining = self.mt5.positions_get(ticket=int(broker_order_id))
        confirmed = remaining is not None and not list(remaining)
        success = retcode == self._DONE and confirmed
        if not success:
            self._block(
                "MT5 close could not be confirmed; reconcile before any further broker action"
            )
        event = self._event(
            intent_id,
            "FILLED" if success else "ERROR",
            broker_order_id=broker_order_id,
            filled_quantity=(
                self._decimal(getattr(result, "volume", 0))
                if result is not None else Decimal("0")
            ),
            fill_price=(
                self._decimal(getattr(result, "price", 0))
                if result is not None else None
            ),
            message=(
                "System-owned demo position closure confirmed"
                if success else self._blocked_reason or "MT5 close failed"
            ),
        )
        self.database.append("broker_order_event", event.event_id, event)
        self.database.put_state(
            key,
            {"status": event.event_type, "event": event.model_dump(mode="json")},
        )
        return event

    def _validate_entry_gate(self, intent: OrderIntent) -> None:
        self._require_connected()
        if self._blocked_reason:
            raise RuntimeError(f"MT5 entries are blocked: {self._blocked_reason}")
        if intent.mode != Mode.PAPER:
            raise RuntimeError("The demo execution boundary accepts PAPER intents only")
        if not self.require_demo or not self.demo_verified:
            raise RuntimeError("MT5 demo-account verification is required for submission")
        if not self.expected_account_id or self.account_id != str(self.expected_account_id):
            raise RuntimeError("A matching expected demo account ID is required for submission")
        if not self._entry_switch_enabled():
            raise RuntimeError(
                f"Demo orders remain locked; set configuration and {DEMO_ENABLE_ENV}="
                f"{DEMO_ENABLE_VALUE} explicitly"
            )
        if intent.instrument.upper() != self.canonical_symbol or self.canonical_symbol != "XAUUSD":
            raise RuntimeError("Version one MT5 execution permits canonical XAUUSD only")
        if intent.order_type != "MARKET":
            raise RuntimeError("Version one MT5 demo execution accepts market intents only")
        now = self._utc_now()
        if intent.expires_at_utc.tzinfo is None or intent.expires_at_utc <= now:
            raise RuntimeError("MT5 order intent is expired or has no UTC-aware expiry")
        if not self.database.writable():
            raise RuntimeError("MT5 submission blocked because the audit database is unavailable")
        if not self.database.has_record("order_intent", intent.intent_id):
            raise RuntimeError("MT5 submission requires the exact order intent to be persisted first")

    def _validate_demo_management_gate(self) -> None:
        self._require_connected()
        if not self.require_demo or not self.demo_verified:
            raise RuntimeError("This adapter may modify broker state only on a verified demo account")
        if not self.expected_account_id or self.account_id != str(self.expected_account_id):
            raise RuntimeError("A matching expected demo account ID is required for broker changes")
        if not self.database.writable():
            raise RuntimeError("Broker change blocked because the audit database is unavailable")

    def _entry_request(self, intent: OrderIntent) -> dict[str, Any]:
        spec = self.get_instrument_spec()
        self._validate_quantity(intent.quantity, spec)
        tick = self.mt5.symbol_info_tick(self.broker_symbol)
        if tick is None:
            raise RuntimeError(f"MT5 has no current quote for {self.broker_symbol}")
        self._validate_tick_freshness(tick)
        price = self._decimal(tick.ask if intent.side == Side.BUY else tick.bid)
        if abs(price - intent.entry_price) > intent.maximum_slippage:
            raise RuntimeError("Current MT5 price moved beyond the approved slippage limit")
        if intent.side == Side.BUY and (
            intent.stop_price >= price
            or (intent.target_price is not None and intent.target_price <= price)
        ):
            raise RuntimeError("Buy protection is invalid at the current MT5 price")
        if intent.side == Side.SELL and (
            intent.stop_price <= price
            or (intent.target_price is not None and intent.target_price >= price)
        ):
            raise RuntimeError("Sell protection is invalid at the current MT5 price")
        point = self._decimal(getattr(self.symbol_info, "point", spec.tick_size))
        deviation = int((intent.maximum_slippage / point).to_integral_value(rounding=ROUND_DOWN))
        order_type = (
            self._constant("ORDER_TYPE_BUY", 0)
            if intent.side == Side.BUY
            else self._constant("ORDER_TYPE_SELL", 1)
        )
        filling = (
            self._constant("ORDER_FILLING_FOK", 0)
            if self.order_filling == "FOK"
            else self._constant("ORDER_FILLING_IOC", 1)
        )
        return {
            "action": self._constant("TRADE_ACTION_DEAL", 1),
            "symbol": self.broker_symbol,
            "volume": float(intent.quantity),
            "type": order_type,
            "price": self._price_float(price),
            "sl": self._price_float(intent.stop_price),
            "tp": self._price_float(intent.target_price) if intent.target_price else 0.0,
            "deviation": deviation,
            "magic": self.magic_number,
            "comment": self._comment(intent.intent_id),
            "type_time": self._constant("ORDER_TIME_GTC", 0),
            "type_filling": filling,
        }

    def _interpret_entry_result(self, intent: OrderIntent, result: Any) -> BrokerOrderEvent:
        retcode = int(getattr(result, "retcode", -1))
        broker_id = self._result_broker_id(result)
        if retcode in {self._DONE, self._DONE_PARTIAL}:
            position = self._find_intent_position(intent, result)
            if position is None:
                self._block("MT5 reported a fill but the resulting position could not be reconciled")
                event = self._event(
                    intent.intent_id,
                    "ERROR",
                    broker_order_id=broker_id,
                    message=f"UNCERTAIN_FILL: {self._blocked_reason}",
                )
                return self._finish_intent(intent, event, "UNCERTAIN", retcode)
            if not self._protection_matches(position, intent):
                close_result = self._emergency_close_unprotected(position, intent)
                self._block(
                    "Filled MT5 position lacked confirmed protection; "
                    f"emergency close result: {close_result}"
                )
                event = self._event(
                    intent.intent_id,
                    "ERROR",
                    broker_order_id=str(getattr(position, "ticket", broker_id)),
                    message=f"PROTECTION_NOT_CONFIRMED: {self._blocked_reason}",
                )
                return self._finish_intent(intent, event, "BLOCKED", retcode)
            filled = self._decimal(getattr(result, "volume", getattr(position, "volume", 0)))
            fill_price = self._decimal(
                getattr(result, "price", 0) or getattr(position, "price_open", 0)
            )
            kind = "FILLED" if retcode == self._DONE else "PARTIAL_FILL"
            event = self._event(
                intent.intent_id,
                kind,
                broker_order_id=str(getattr(position, "ticket", broker_id)),
                filled_quantity=filled,
                fill_price=fill_price,
                message=f"MT5 demo fill reconciled with stop and target; retcode={retcode}",
            )
            return self._finish_intent(intent, event, kind, retcode)
        if retcode == self._PLACED:
            order = self._find_intent_order(intent)
            if order is None:
                return self._uncertain_after_send(
                    intent, "MT5 reported PLACED but the pending broker order was not found", retcode
                )
            event = self._event(
                intent.intent_id,
                "ACCEPTED",
                broker_order_id=str(getattr(order, "ticket", broker_id)),
                message="MT5 demo order accepted and reconciled",
            )
            return self._finish_intent(intent, event, "ACCEPTED", retcode)
        if retcode in self._UNCERTAIN_RETCODES:
            return self._uncertain_after_send(
                intent,
                f"MT5 returned an uncertain trade result: {retcode} {getattr(result, 'comment', '')}",
                retcode,
            )
        event = self._event(
            intent.intent_id,
            "REJECTED",
            broker_order_id=broker_id,
            message=f"MT5 rejected the demo order: {retcode} {getattr(result, 'comment', '')}",
        )
        return self._finish_intent(intent, event, "REJECTED", retcode)

    def _recover_uncertain_intent(self, intent: OrderIntent) -> BrokerOrderEvent:
        position = self._find_intent_position(intent, None)
        if position is not None:
            if not self._protection_matches(position, intent):
                close_result = self._emergency_close_unprotected(position, intent)
                self._block(
                    "Recovered MT5 position lacked confirmed protection; "
                    f"emergency close result: {close_result}"
                )
                event = self._event(
                    intent.intent_id,
                    "ERROR",
                    broker_order_id=str(getattr(position, "ticket", "")),
                    message=f"PROTECTION_NOT_CONFIRMED: {self._blocked_reason}",
                )
                return self._finish_intent(intent, event, "BLOCKED")
            event = self._event(
                intent.intent_id,
                "FILLED",
                broker_order_id=str(getattr(position, "ticket", "")),
                filled_quantity=self._decimal(getattr(position, "volume", 0)),
                fill_price=self._decimal(getattr(position, "price_open", 0)),
                message="Recovered prior MT5 submission from broker position; no retry sent",
            )
            return self._finish_intent(intent, event, "RECOVERED")
        order = self._find_intent_order(intent)
        if order is not None:
            event = self._event(
                intent.intent_id,
                "ACCEPTED",
                broker_order_id=str(getattr(order, "ticket", "")),
                message="Recovered prior MT5 submission from broker order; no retry sent",
            )
            return self._finish_intent(intent, event, "RECOVERED")
        self._block("Prior MT5 submission outcome is unresolved; automatic retry is forbidden")
        event = self._event(
            intent.intent_id,
            "ERROR",
            message=f"UNCERTAIN_SUBMISSION: {self._blocked_reason}",
        )
        return self._finish_intent(intent, event, "UNCERTAIN")

    def _uncertain_after_send(
        self, intent: OrderIntent, message: str, retcode: int | None = None
    ) -> BrokerOrderEvent:
        self._block(message)
        # Read-only reconciliation is attempted for visibility, but never causes
        # another order_send call.
        try:
            position = self._find_intent_position(intent, None)
            order = self._find_intent_order(intent)
            evidence = f" position_found={position is not None} order_found={order is not None}"
        except Exception:
            evidence = " broker_state_unavailable=true"
        event = self._event(
            intent.intent_id,
            "ERROR",
            message=f"UNCERTAIN_SUBMISSION: {message}; no automatic retry.{evidence}",
        )
        return self._finish_intent(intent, event, "UNCERTAIN", retcode)

    def _find_intent_position(self, intent: OrderIntent, result: Any | None) -> Any | None:
        token = self._comment(intent.intent_id)
        result_ids = set()
        if result is not None:
            result_ids = {
                str(value)
                for value in (getattr(result, "order", 0), getattr(result, "deal", 0))
                if value
            }
        for attempt in range(self.reconciliation_attempts):
            positions = self.mt5.positions_get(symbol=self.broker_symbol)
            if positions is None:
                self._block(f"MT5 position reconciliation failed: {self._last_error()}")
                return None
            for position in positions:
                if not self._owned(position):
                    continue
                ticket = str(getattr(position, "ticket", ""))
                identifier = str(getattr(position, "identifier", ""))
                if getattr(position, "comment", "") == token or ticket in result_ids or identifier in result_ids:
                    return position
            if attempt + 1 < self.reconciliation_attempts:
                self._sleep(0.05 * (attempt + 1))
        return None

    def _find_intent_order(self, intent: OrderIntent) -> Any | None:
        orders = self.mt5.orders_get(symbol=self.broker_symbol)
        if orders is None:
            self._block(f"MT5 order reconciliation failed: {self._last_error()}")
            return None
        expected_comment = self._comment(intent.intent_id)
        return next(
            (
                order
                for order in orders
                if self._owned(order) and getattr(order, "comment", "") == expected_comment
            ),
            None,
        )

    def _protection_matches(self, position: Any, intent: OrderIntent) -> bool:
        if not self._price_matches(getattr(position, "sl", 0), intent.stop_price):
            return False
        broker_target = self._decimal(getattr(position, "tp", 0))
        if intent.target_price is None:
            return True
        return self._price_matches(broker_target, intent.target_price)

    def _emergency_close_unprotected(self, position: Any, intent: OrderIntent) -> str:
        ticket = str(getattr(position, "ticket", ""))
        tick = self.mt5.symbol_info_tick(self.broker_symbol)
        if tick is None:
            return "BLOCKED_NO_QUOTE"
        position_type = getattr(position, "type", None)
        buy_position = position_type == self._constant("POSITION_TYPE_BUY", 0)
        close_price = self._decimal(tick.bid if buy_position else tick.ask)
        close_type = (
            self._constant("ORDER_TYPE_SELL", 1)
            if buy_position
            else self._constant("ORDER_TYPE_BUY", 0)
        )
        point = self._decimal(getattr(self.symbol_info, "point", 0))
        deviation = int((intent.maximum_slippage / point).to_integral_value(rounding=ROUND_DOWN))
        request = {
            "action": self._constant("TRADE_ACTION_DEAL", 1),
            "symbol": self.broker_symbol,
            "position": int(ticket),
            "volume": float(self._decimal(getattr(position, "volume", 0))),
            "type": close_type,
            "price": self._price_float(close_price),
            "deviation": deviation,
            "magic": self.magic_number,
            "comment": self._comment(intent.intent_id, "SAFECLOSE"),
            "type_time": self._constant("ORDER_TIME_GTC", 0),
            "type_filling": (
                self._constant("ORDER_FILLING_FOK", 0)
                if self.order_filling == "FOK"
                else self._constant("ORDER_FILLING_IOC", 1)
            ),
        }
        check = self.mt5.order_check(request)
        if check is None or getattr(check, "retcode", None) != self._CHECK_OK:
            return f"BLOCKED_CLOSE_CHECK_{getattr(check, 'retcode', None)}"
        marker = self._event(
            intent.intent_id,
            "SUBMITTED",
            broker_order_id=ticket,
            message="Emergency close submitted because protection was not confirmed",
        )
        if not self.database.append("broker_order_event", marker.event_id, marker):
            return "BLOCKED_CLOSE_AUDIT"
        try:
            result = self.mt5.order_send(request)
        except Exception as error:
            return f"UNCERTAIN_CLOSE_{type(error).__name__}"
        retcode = getattr(result, "retcode", None) if result is not None else None
        close_event = self._event(
            intent.intent_id,
            "FILLED" if retcode == self._DONE else "ERROR",
            broker_order_id=ticket,
            filled_quantity=(
                self._decimal(getattr(result, "volume", 0)) if result is not None else Decimal("0")
            ),
            fill_price=(
                self._decimal(getattr(result, "price", 0)) if result is not None else None
            ),
            message=f"Emergency close result retcode={retcode}",
        )
        self.database.append("broker_order_event", close_event.event_id, close_event)
        if retcode != self._DONE:
            return f"BLOCKED_CLOSE_RETCODE_{retcode}"
        remaining = self.mt5.positions_get(ticket=int(ticket))
        if remaining is None:
            return "UNCERTAIN_CLOSE_RECONCILIATION"
        if list(remaining):
            return "BLOCKED_POSITION_STILL_OPEN"
        return "CLOSED"

    def _send_management_request(
        self,
        key: str,
        intent_id: str,
        broker_order_id: str,
        request: dict[str, Any],
        success_type: str,
        success_message: str,
    ) -> BrokerOrderEvent:
        check = self.mt5.order_check(request)
        if check is None or getattr(check, "retcode", None) != self._CHECK_OK:
            event = self._event(
                intent_id,
                "REJECTED",
                broker_order_id=broker_order_id,
                message=f"MT5 management check rejected: {getattr(check, 'retcode', None)}",
            )
        else:
            marker = self._event(
                intent_id,
                "SUBMITTED",
                broker_order_id=broker_order_id,
                message=f"Submitting MT5 management action once: {success_message}",
            )
            self.database.put_state(key, {"status": "SUBMITTING"})
            if not self.database.append("broker_order_event", marker.event_id, marker):
                raise RuntimeError("Duplicate management submission marker; automatic retry refused")
            try:
                result = self.mt5.order_send(request)
            except Exception as error:
                self._block(f"MT5 management result is uncertain: {type(error).__name__}")
                result = None
            retcode = getattr(result, "retcode", None) if result is not None else None
            event = self._event(
                intent_id,
                success_type if retcode == self._DONE else "ERROR",
                broker_order_id=broker_order_id,
                message=(
                    success_message
                    if retcode == self._DONE
                    else f"MT5 management result uncertain or rejected: retcode={retcode}"
                ),
            )
        self.database.append("broker_order_event", event.event_id, event)
        self.database.put_state(key, {"status": event.event_type, "event": event.model_dump(mode="json")})
        return event

    def _owned_order(self, broker_order_id: str) -> Any:
        try:
            orders = self.mt5.orders_get(ticket=int(broker_order_id))
        except TypeError:
            orders = self.mt5.orders_get()
        if orders is None:
            raise RuntimeError("MT5 pending-order state is unknown")
        order = next((item for item in orders if str(getattr(item, "ticket", "")) == broker_order_id), None)
        if order is None or not self._owned(order):
            raise RuntimeError("Refusing to cancel an order not owned by this system")
        return order

    def _owned_position(self, broker_order_id: str) -> Any:
        try:
            positions = self.mt5.positions_get(ticket=int(broker_order_id))
        except TypeError:
            positions = self.mt5.positions_get()
        if positions is None:
            raise RuntimeError("MT5 position state is unknown")
        position = next(
            (item for item in positions if str(getattr(item, "ticket", "")) == broker_order_id),
            None,
        )
        if position is None or not self._owned(position):
            raise RuntimeError("Refusing to modify a position not owned by this system")
        return position

    def _intent_id_for_broker_item(self, item: Any) -> str | None:
        comment = getattr(item, "comment", "")
        for row in self.database.records("order_intent"):
            if self._comment(row["record_id"]) == comment:
                return row["record_id"]
        return None

    def _intent(self, intent_id: str | None) -> OrderIntent | None:
        if not intent_id:
            return None
        row = self.database.record("order_intent", intent_id)
        return OrderIntent.model_validate(row["payload"]) if row else None

    def _confirmed_filled_quantity(self, intent_id: str | None) -> Decimal:
        if not intent_id:
            return Decimal("0")
        quantities = [
            self._decimal(row["payload"].get("filled_quantity", 0))
            for row in self.database.records("broker_order_event")
            if (
                row["payload"].get("intent_id") == intent_id
                and row["payload"].get("event_type") in {"FILLED", "PARTIAL_FILL"}
            )
        ]
        return max(quantities, default=Decimal("0"))

    def _order_side(self, item: Any) -> Side:
        order_type = int(getattr(item, "type", self._constant("ORDER_TYPE_BUY", 0)))
        buy_types = {
            self._constant("ORDER_TYPE_BUY", 0),
            self._constant("ORDER_TYPE_BUY_LIMIT", 2),
            self._constant("ORDER_TYPE_BUY_STOP", 4),
            self._constant("ORDER_TYPE_BUY_STOP_LIMIT", 6),
        }
        return Side.BUY if order_type in buy_types else Side.SELL

    @staticmethod
    def _item_time(item: Any) -> datetime | None:
        milliseconds = getattr(item, "time_msc", 0)
        epoch = (
            float(milliseconds) / 1000
            if milliseconds
            else float(getattr(item, "time", 0))
        )
        return datetime.fromtimestamp(epoch, timezone.utc) if epoch > 0 else None

    def _owned(self, item: Any) -> bool:
        return (
            getattr(item, "magic", None) == self.magic_number
            and str(getattr(item, "comment", "")).startswith(f"{self.comment_prefix}:")
        )

    def _validate_quantity(self, quantity: Decimal, spec: InstrumentSpec) -> None:
        if quantity < spec.quantity_minimum or quantity > spec.quantity_maximum:
            raise RuntimeError("Approved quantity is outside MT5 instrument limits")
        offset = quantity - spec.quantity_minimum
        if offset % spec.quantity_step != 0:
            raise RuntimeError("Approved quantity is not aligned to the MT5 volume step")

    def _validate_tick_freshness(self, tick: Any) -> None:
        tick_time = getattr(tick, "time_msc", 0)
        tick_epoch = float(tick_time) / 1000 if tick_time else float(getattr(tick, "time", 0))
        if tick_epoch <= 0:
            raise RuntimeError("MT5 quote has no trustworthy timestamp")
        age = self._utc_now().timestamp() - tick_epoch
        if age > self.maximum_tick_age_seconds or age < -5:
            raise RuntimeError("MT5 quote is stale or unreasonably ahead of the system clock")

    def _price_matches(self, broker_value: Any, expected: Decimal) -> bool:
        point = self._decimal(getattr(self.symbol_info, "point", 0))
        return point > 0 and abs(self._decimal(broker_value) - expected) <= point

    def _price_float(self, value: Decimal | None) -> float:
        if value is None:
            return 0.0
        digits = int(getattr(self.symbol_info, "digits", 2))
        return round(float(value), digits)

    def _risk_day_start(self, now: datetime) -> datetime:
        local_now = now.astimezone(self.risk_zone)
        local_start = local_now.replace(
            hour=self.risk_reset_hour,
            minute=0,
            second=0,
            microsecond=0,
        )
        if local_now < local_start:
            local_start -= timedelta(days=1)
        return local_start.astimezone(timezone.utc)

    def _deal_totals(self, deals: list[Any]) -> tuple[Decimal, Decimal, Decimal]:
        buy_type = self._constant("DEAL_TYPE_BUY", 0)
        sell_type = self._constant("DEAL_TYPE_SELL", 1)
        closed = Decimal("0")
        commission = Decimal("0")
        swap = Decimal("0")
        for deal in deals:
            deal_type = getattr(deal, "type", None)
            if deal_type in {buy_type, sell_type}:
                closed += self._decimal(getattr(deal, "profit", 0))
            commission += self._decimal(getattr(deal, "commission", 0))
            commission += self._decimal(getattr(deal, "fee", 0))
            swap += self._decimal(getattr(deal, "swap", 0))
        return closed, commission, swap

    def _broker_time(self, fallback: datetime) -> datetime:
        tick = self.mt5.symbol_info_tick(self.broker_symbol)
        if tick is None:
            self._block("MT5 broker time is unavailable because the current quote is missing")
            raise RuntimeError(self._blocked_reason)
        epoch_milliseconds = getattr(tick, "time_msc", 0)
        epoch = (
            float(epoch_milliseconds) / 1000
            if epoch_milliseconds
            else float(getattr(tick, "time", 0))
        )
        if epoch <= 0:
            self._block("MT5 broker time is unavailable")
            raise RuntimeError(self._blocked_reason)
        broker_time = datetime.fromtimestamp(epoch, timezone.utc)
        if broker_time > fallback + timedelta(seconds=5):
            self._block("MT5 broker time is unreasonably ahead of the system clock")
            raise RuntimeError(self._blocked_reason)
        return broker_time

    def _open_cash_risk(self, positions: list[Any], equity: Decimal) -> Decimal:
        if not positions:
            return Decimal("0")
        spec = self.get_instrument_spec()
        total = Decimal("0")
        for position in positions:
            if getattr(position, "symbol", None) != self.broker_symbol:
                # Version one cannot calculate other contracts reliably.  The
                # reconciliation check blocks entries; use full equity as a
                # conservative account-risk placeholder in the snapshot.
                return equity
            entry = self._decimal(getattr(position, "price_open", 0))
            stop = self._decimal(getattr(position, "sl", 0))
            quantity = self._decimal(getattr(position, "volume", 0))
            position_type = getattr(position, "type", None)
            buy_type = self._constant("POSITION_TYPE_BUY", 0)
            valid_stop = (
                stop > 0
                and entry > 0
                and quantity > 0
                and (
                    (position_type == buy_type and stop < entry)
                    or (position_type != buy_type and stop > entry)
                )
            )
            if not valid_stop:
                return equity
            total += (
                abs(entry - stop)
                / spec.tick_size
                * spec.tick_value
                * quantity
            )
        return total

    def _entry_switch_enabled(self) -> bool:
        return (
            self.demo_submission_enabled
            and self.environment.get(DEMO_ENABLE_ENV) == DEMO_ENABLE_VALUE
        )

    def _intent_state_key(self, intent_id: str) -> str:
        account = self.account_id or self.expected_account_id or "unknown"
        account_token = hashlib.sha256(str(account).encode("utf-8")).hexdigest()[:12]
        return f"mt5_intent:{account_token}:{self.magic_number}:{intent_id}"

    def _account_token(self) -> str:
        account = self.account_id or self.expected_account_id or "unknown"
        return hashlib.sha256(str(account).encode("utf-8")).hexdigest()[:12]

    def _finish_intent(
        self,
        intent: OrderIntent,
        event: BrokerOrderEvent,
        status: str,
        retcode: int | None = None,
    ) -> BrokerOrderEvent:
        self.database.append("broker_order_event", event.event_id, event, event.occurred_at_utc)
        self.database.put_state(
            self._intent_state_key(intent.intent_id),
            {
                "status": status,
                "retcode": retcode,
                "intent": intent.model_dump(mode="json"),
                "event": event.model_dump(mode="json"),
            },
        )
        return event

    def _event(
        self,
        intent_id: str,
        event_type: str,
        *,
        broker_order_id: str | None = None,
        filled_quantity: Decimal = Decimal("0"),
        fill_price: Decimal | None = None,
        message: str = "",
    ) -> BrokerOrderEvent:
        return BrokerOrderEvent(
            event_id=f"mt5-{uuid4().hex}",
            intent_id=intent_id,
            event_type=event_type,
            occurred_at_utc=self._utc_now(),
            broker_order_id=broker_order_id,
            filled_quantity=filled_quantity,
            fill_price=fill_price if fill_price and fill_price > 0 else None,
            message=message,
        )

    def _comment(self, intent_id: str, action: str = "ENTRY") -> str:
        token = hashlib.sha256(intent_id.encode("utf-8")).hexdigest()[:10]
        value = f"{self.comment_prefix}:{action}:{token}"
        return value[:31]

    def _result_broker_id(self, result: Any) -> str | None:
        value = getattr(result, "order", 0) or getattr(result, "deal", 0)
        return str(value) if value else None

    def _serializable_request(self, request: dict[str, Any]) -> dict[str, Any]:
        return {key: str(value) if isinstance(value, Decimal) else value for key, value in request.items()}

    def _constant(self, name: str, fallback: int) -> int:
        return int(getattr(self.mt5, name, fallback))

    def _decimal(self, value: Any) -> Decimal:
        return Decimal(str(value))

    def _utc_now(self) -> datetime:
        current = self._now()
        if current.tzinfo is None:
            raise RuntimeError("MT5 execution clock must return a timezone-aware timestamp")
        return current.astimezone(timezone.utc)

    def _require_connected(self) -> None:
        if not self.connected:
            raise RuntimeError("MT5 adapter is not connected")
        self.session.ensure_connected()
        self.account_id = self.session.account_id
        self.demo_verified = self.session.demo_verified
        self.symbol_info = self.session.symbol_info

    def _block(self, reason: str) -> None:
        self._blocked_reason = reason
        self.session.block(reason)

    def _last_error(self) -> Any:
        try:
            return self.mt5.last_error()
        except Exception:
            return "unavailable"
