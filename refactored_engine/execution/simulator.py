from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from uuid import uuid4

from refactored_engine.domain.enums import Side
from refactored_engine.domain.models import (
    BrokerOrderEvent, MarketObservation, OrderIntent, PositionState,
)
from refactored_engine.persistence.database import Database
from refactored_engine.strategies.cautious_gold import Bar
from .base import ExecutionAdapter


@dataclass(frozen=True)
class SimulatedClose:
    position: PositionState
    event: BrokerOrderEvent
    reason: str


class SimulatorExecutionAdapter(ExecutionAdapter):
    def __init__(self, slippage_points: Decimal = Decimal("0"),
                 tick_size: Decimal = Decimal("0.01"),
                 partial_fill_ratio: Decimal = Decimal("1"),
                 database: Database | None = None,
                 track_positions: bool = False) -> None:
        self.slippage_points = slippage_points
        self.tick_size = tick_size
        self.partial_fill_ratio = partial_fill_ratio
        self.connected = False
        self.market: MarketObservation | None = None
        self.events: dict[str, BrokerOrderEvent] = {}
        self.intent_events: dict[str, BrokerOrderEvent] = {}
        self.database = database
        self.track_positions = track_positions
        self.positions: dict[str, PositionState] = {}
        self._restore()

    def connect(self) -> None:
        self.connected = True

    def disconnect(self) -> None:
        self.connected = False

    def set_market(self, market: MarketObservation) -> None:
        self.market = market

    def health(self) -> dict[str, object]:
        return {"connected": self.connected, "market_available": self.market is not None}

    def get_account_snapshot(self):
        return None

    def get_open_orders(self) -> list[object]:
        return []

    def get_positions(self) -> list[object]:
        return list(self.positions.values())

    def submit_order(self, intent: OrderIntent) -> BrokerOrderEvent:
        if intent.intent_id in self.intent_events:
            return self.intent_events[intent.intent_id]
        if not self.connected or self.market is None:
            event = self._event(intent, "REJECTED", message="simulator is not ready")
        elif intent.expires_at_utc <= self.market.event_time_utc:
            event = self._event(intent, "REJECTED", message="order intent expired")
        else:
            side_price = self.market.ask if intent.side.value == "BUY" else self.market.bid
            if abs(side_price - intent.entry_price) > intent.maximum_slippage:
                event = self._event(intent, "REJECTED", message="market moved beyond approved slippage")
            else:
                direction = Decimal("1") if intent.side.value == "BUY" else Decimal("-1")
                fill = side_price + direction * self.slippage_points * self.tick_size
                if abs(fill - intent.entry_price) > intent.maximum_slippage:
                    event = self._event(intent, "REJECTED", message="simulated fill exceeds approved slippage")
                else:
                    filled = intent.quantity * self.partial_fill_ratio
                    kind = "FILLED" if filled == intent.quantity else "PARTIAL_FILL"
                    event = self._event(intent, kind, filled, fill)
        self.intent_events[intent.intent_id] = event
        self.events[event.event_id] = event
        if self.track_positions and event.event_type in ("FILLED", "PARTIAL_FILL") and event.filled_quantity > 0:
            position_id = f"SIM-POS-{intent.intent_id}"
            self.positions[position_id] = PositionState(
                position_id=position_id, intent_id=intent.intent_id,
                instrument=intent.instrument, side=intent.side,
                quantity=event.filled_quantity, entry_price=event.fill_price,
                stop_price=intent.stop_price, target_price=intent.target_price,
                opened_at_utc=self.market.event_time_utc,
                updated_at_utc=self.market.event_time_utc,
                broker_position_id=position_id, source="SIMULATOR",
            )
        self._persist()
        return event

    def _event(self, intent: OrderIntent, kind: str, filled: Decimal = Decimal("0"),
               price: Decimal | None = None, message: str = "") -> BrokerOrderEvent:
        return BrokerOrderEvent(
            event_id=f"broker-{uuid4().hex}", intent_id=intent.intent_id,
            event_type=kind, occurred_at_utc=datetime.now(timezone.utc),
            broker_order_id=f"SIM-{intent.intent_id}", filled_quantity=filled,
            fill_price=price, message=message,
        )

    def cancel_order(self, broker_order_id: str) -> BrokerOrderEvent:
        raise NotImplementedError("simulator market intents complete immediately")

    def modify_protection(self, broker_order_id: str, stop: str, target: str | None) -> BrokerOrderEvent:
        position = self.positions.get(broker_order_id)
        if position is None:
            raise ValueError("simulated position not found")
        new_stop = Decimal(stop)
        new_target = Decimal(target) if target is not None else position.target_price
        widens = (
            position.side == Side.BUY and new_stop < position.stop_price
        ) or (
            position.side == Side.SELL and new_stop > position.stop_price
        )
        if widens:
            raise ValueError("protection may be tightened but never widened")
        updated_at = self.market.event_time_utc if self.market else datetime.now(timezone.utc)
        self.positions[broker_order_id] = position.model_copy(update={
            "stop_price": new_stop, "target_price": new_target,
            "updated_at_utc": updated_at,
        })
        self._persist()
        event = BrokerOrderEvent(
            event_id=f"broker-{uuid4().hex}", intent_id=position.intent_id,
            event_type="MODIFIED", occurred_at_utc=updated_at,
            broker_order_id=broker_order_id, message="protection tightened",
        )
        self.events[event.event_id] = event
        return event

    def reconcile(self) -> dict[str, object]:
        return {"matched": True, "open_orders": 0, "positions": len(self.positions)}

    def process_bar(self, bar: Bar) -> list[SimulatedClose]:
        if not self.connected or self.market is None:
            raise RuntimeError("simulator is not ready")
        half_spread = (self.market.ask - self.market.bid) / Decimal("2")
        closes: list[SimulatedClose] = []
        for position_id, position in list(self.positions.items()):
            fill, reason = self._protective_fill(position, bar, half_spread)
            if fill is None:
                continue
            event = BrokerOrderEvent(
                event_id=f"broker-{uuid4().hex}", intent_id=position.intent_id,
                event_type="FILLED", occurred_at_utc=bar.completed_at_utc,
                broker_order_id=position_id, filled_quantity=position.quantity,
                fill_price=fill, message=f"protective {reason.lower()}",
            )
            self.events[event.event_id] = event
            closes.append(SimulatedClose(position=position, event=event, reason=reason))
            del self.positions[position_id]
        self._persist()
        return closes

    def close_position(self, position_id: str, reason: str) -> SimulatedClose:
        """Close one simulator-owned position at the current executable quote."""
        if not self.connected or self.market is None:
            raise RuntimeError("simulator is not ready")
        position = self.positions.get(position_id)
        if position is None:
            raise ValueError("simulated position not found")
        slip = self.slippage_points * self.tick_size
        fill = (
            self.market.bid - slip
            if position.side == Side.BUY
            else self.market.ask + slip
        )
        event = BrokerOrderEvent(
            event_id=f"broker-{uuid4().hex}",
            intent_id=position.intent_id,
            event_type="FILLED",
            occurred_at_utc=datetime.now(timezone.utc),
            broker_order_id=position_id,
            filled_quantity=position.quantity,
            fill_price=fill,
            message=f"manual risk-reduction close: {reason[:160]}",
        )
        self.events[event.event_id] = event
        del self.positions[position_id]
        self._persist()
        return SimulatedClose(position=position, event=event, reason="MANUAL_CLOSE")

    def _protective_fill(self, position: PositionState, bar: Bar,
                         half_spread: Decimal) -> tuple[Decimal | None, str | None]:
        slip = self.slippage_points * self.tick_size
        if position.side == Side.BUY:
            opened, low, high = bar.open - half_spread, bar.low - half_spread, bar.high - half_spread
            if low <= position.stop_price:
                return min(opened, position.stop_price) - slip, "STOP"
            if position.target_price is not None and high >= position.target_price:
                return max(opened, position.target_price), "TARGET"
        else:
            opened, low, high = bar.open + half_spread, bar.low + half_spread, bar.high + half_spread
            if high >= position.stop_price:
                return max(opened, position.stop_price) + slip, "STOP"
            if position.target_price is not None and low <= position.target_price:
                return min(opened, position.target_price), "TARGET"
        return None, None

    def _persist(self) -> None:
        if self.database is None or not self.track_positions:
            return
        self.database.put_state("simulator_execution", {
            "positions": [item.model_dump(mode="json") for item in self.positions.values()],
            "intent_events": {
                key: value.model_dump(mode="json") for key, value in self.intent_events.items()
            },
        })

    def _restore(self) -> None:
        if self.database is None or not self.track_positions:
            return
        stored = self.database.get_state("simulator_execution") or {}
        self.positions = {
            item["position_id"]: PositionState.model_validate(item)
            for item in stored.get("positions", [])
        }
        self.intent_events = {
            key: BrokerOrderEvent.model_validate(value)
            for key, value in stored.get("intent_events", {}).items()
        }
        self.events = {item.event_id: item for item in self.intent_events.values()}
