from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from types import SimpleNamespace

import pytest

from refactored_engine.config.models import AppConfig
from refactored_engine.config.loader import redacted_config
from refactored_engine.domain.enums import Mode, Side
from refactored_engine.domain.models import MarketObservation, OrderIntent, TradeProposal
from refactored_engine.app.mt5_demo_runtime import MT5DemoRuntime
from refactored_engine.data.mt5_feed import MT5BarFeed
from refactored_engine.execution.mt5 import (
    DEMO_ENABLE_ENV,
    DEMO_ENABLE_VALUE,
    MT5ExecutionAdapter,
)
from refactored_engine.execution.mt5_session import MT5TerminalSession
from refactored_engine.persistence.database import Database
from refactored_engine.strategies.cautious_gold import Bar


NOW = datetime(2026, 7, 29, 12, 0, tzinfo=timezone.utc)


class FakeMT5:
    ACCOUNT_TRADE_MODE_DEMO = 0
    ACCOUNT_TRADE_MODE_REAL = 2
    TRADE_ACTION_DEAL = 1
    TRADE_ACTION_SLTP = 6
    TRADE_ACTION_REMOVE = 8
    ORDER_TYPE_BUY = 0
    ORDER_TYPE_SELL = 1
    POSITION_TYPE_BUY = 0
    POSITION_TYPE_SELL = 1
    ORDER_FILLING_FOK = 0
    ORDER_FILLING_IOC = 1
    ORDER_TIME_GTC = 0
    TRADE_RETCODE_PLACED = 10008
    TRADE_RETCODE_DONE = 10009
    TRADE_RETCODE_DONE_PARTIAL = 10010
    DEAL_TYPE_BUY = 0
    DEAL_TYPE_SELL = 1
    DEAL_ENTRY_IN = 0
    DEAL_ENTRY_OUT = 1
    DEAL_ENTRY_OUT_BY = 3

    def __init__(self, *, trade_mode: int = 0) -> None:
        self.trade_mode = trade_mode
        self.initialized = False
        self.initialize_calls = 0
        self.shutdown_calls = 0
        self.check_retcode = 0
        self.send_retcode = self.TRADE_RETCODE_DONE
        self.close_retcode = self.TRADE_RETCODE_DONE
        self.create_position = True
        self.confirm_protection = True
        self.result_volume = 0.10
        self.tick_time = NOW.timestamp()
        self.send_calls: list[dict] = []
        self.check_calls: list[dict] = []
        self.positions: list[SimpleNamespace] = []
        self.orders: list[SimpleNamespace] = []
        self.deals: list[SimpleNamespace] = []

    def initialize(self):
        self.initialize_calls += 1
        self.initialized = True
        return True

    def shutdown(self):
        self.shutdown_calls += 1
        self.initialized = False

    def last_error(self):
        return (0, "fake")

    def terminal_info(self):
        return SimpleNamespace(connected=True) if self.initialized else None

    def account_info(self):
        return SimpleNamespace(
            login=123456,
            trade_mode=self.trade_mode,
            balance=100000.0,
            equity=99950.0,
            profit=-50.0,
            margin=100.0,
            margin_free=99850.0,
        )

    def symbol_info(self, symbol):
        return SimpleNamespace(
            name=symbol,
            visible=True,
            point=0.01,
            digits=2,
            trade_contract_size=100.0,
            trade_tick_size=0.01,
            trade_tick_value_loss=1.0,
            trade_tick_value=1.0,
            volume_min=0.01,
            volume_max=10.0,
            volume_step=0.01,
        )

    def symbol_select(self, symbol, selected):
        return True

    def symbol_info_tick(self, symbol):
        return SimpleNamespace(symbol=symbol, bid=2300.00, ask=2300.10, time=self.tick_time)

    def order_check(self, request):
        self.check_calls.append(dict(request))
        return SimpleNamespace(retcode=self.check_retcode, comment="check")

    def order_send(self, request):
        self.send_calls.append(dict(request))
        action = request["action"]
        if action == self.TRADE_ACTION_REMOVE:
            self.orders = [item for item in self.orders if item.ticket != request["order"]]
            return self._result(self.TRADE_RETCODE_DONE, request, order=request["order"])
        if action == self.TRADE_ACTION_SLTP:
            for position in self.positions:
                if position.ticket == request["position"]:
                    position.sl = request["sl"]
                    position.tp = request["tp"]
            return self._result(self.TRADE_RETCODE_DONE, request, order=request["position"])
        if request.get("position"):
            if self.close_retcode == self.TRADE_RETCODE_DONE:
                self.positions = [
                    item for item in self.positions if item.ticket != request["position"]
                ]
            return self._result(
                self.close_retcode,
                request,
                order=request["position"],
                volume=request["volume"],
            )

        retcode = self.send_retcode
        if retcode == self.TRADE_RETCODE_PLACED:
            self.orders.append(
                SimpleNamespace(
                    ticket=7001,
                    symbol=request["symbol"],
                    magic=request["magic"],
                    comment=request["comment"],
                )
            )
        if retcode in {self.TRADE_RETCODE_DONE, self.TRADE_RETCODE_DONE_PARTIAL} and self.create_position:
            volume = self.result_volume
            self.positions.append(
                SimpleNamespace(
                    ticket=7001,
                    identifier=7001,
                    symbol=request["symbol"],
                    magic=request["magic"],
                    comment=request["comment"],
                    type=(
                        self.POSITION_TYPE_BUY
                        if request["type"] == self.ORDER_TYPE_BUY
                        else self.POSITION_TYPE_SELL
                    ),
                    volume=volume,
                    price_open=request["price"],
                    sl=request["sl"] if self.confirm_protection else 0.0,
                    tp=request["tp"] if self.confirm_protection else 0.0,
                )
            )
        return self._result(retcode, request, order=7001, deal=8001, volume=self.result_volume)

    def positions_get(self, *, symbol=None, ticket=None):
        values = self.positions
        if symbol is not None:
            values = [item for item in values if item.symbol == symbol]
        if ticket is not None:
            values = [item for item in values if item.ticket == ticket]
        return tuple(values)

    def orders_get(self, *, symbol=None, ticket=None):
        values = self.orders
        if symbol is not None:
            values = [item for item in values if item.symbol == symbol]
        if ticket is not None:
            values = [item for item in values if item.ticket == ticket]
        return tuple(values)

    def history_deals_get(self, *args, position=None, **kwargs):
        values = self.deals
        if position is not None:
            values = [item for item in values if item.position_id == position]
        elif len(args) >= 2:
            start, end = args[:2]
            values = [
                item for item in values
                if start.timestamp() <= item.time <= end.timestamp()
            ]
        return tuple(values)

    @staticmethod
    def _result(retcode, request, *, order=0, deal=0, volume=0.0):
        return SimpleNamespace(
            retcode=retcode,
            comment="fake result",
            order=order,
            deal=deal,
            volume=volume,
            price=request.get("price", 2300.10),
        )


def make_intent(intent_id: str = "intent-mt5-1", quantity: str = "0.10") -> OrderIntent:
    return OrderIntent(
        intent_id=intent_id,
        decision_id="decision-mt5-1",
        instrument="XAUUSD",
        side=Side.BUY,
        quantity=Decimal(quantity),
        order_type="MARKET",
        entry_price=Decimal("2300.10"),
        stop_price=Decimal("2299.10"),
        target_price=Decimal("2302.10"),
        maximum_slippage=Decimal("0.20"),
        created_at_utc=NOW,
        expires_at_utc=NOW + timedelta(hours=1),
        mode=Mode.PAPER,
    )


def make_database(tmp_path) -> Database:
    database = Database(f"sqlite:///{tmp_path / 'mt5.db'}")
    database.initialize()
    return database


def make_adapter(
    database: Database,
    fake: FakeMT5,
    *,
    enabled: bool = True,
    environment: dict[str, str] | None = None,
) -> MT5ExecutionAdapter:
    adapter = MT5ExecutionAdapter(
        "123456",
        database=database,
        require_demo=True,
        mt5_module=fake,
        demo_submission_enabled=enabled,
        environment=(
            {DEMO_ENABLE_ENV: DEMO_ENABLE_VALUE} if environment is None else environment
        ),
        now=lambda: NOW,
        sleep=lambda _: None,
    )
    adapter.connect()
    return adapter


def persist_intent(database: Database, intent: OrderIntent) -> None:
    assert database.append("order_intent", intent.intent_id, intent)


def demo_config() -> AppConfig:
    return AppConfig.model_validate({
        "mode": "PAPER",
        "data": {"provider": "MT5"},
        "execution": {"adapter": "MT5"},
        "broker": {
            "expected_account_id": "123456",
            "require_demo": True,
            "demo_submission_enabled": True,
        },
    })


class AlwaysBuyStrategy:
    strategy_id = "test_cautious_gold"
    strategy_version = "test-1"

    def propose(self, hourly, four_hourly, market):
        latest = hourly[-1]
        return TradeProposal(
            proposal_id=f"proposal-{market.event_id}",
            strategy_id=self.strategy_id,
            strategy_version=self.strategy_version,
            instrument="XAUUSD",
            side=Side.BUY,
            entry_style="MARKET",
            suggested_entry=market.ask,
            mandatory_stop=market.ask - Decimal("1.00"),
            optional_target=market.ask + Decimal("2.00"),
            proposal_time_utc=market.event_time_utc,
            expires_at_utc=market.event_time_utc + timedelta(hours=1),
            reason_codes=["TEST_COMPLETED_BAR"],
            market_event_ids=[market.event_id, latest.event_id],
        )


class ExplodingStrategy:
    strategy_id = "test_failure"
    strategy_version = "test-1"

    def propose(self, hourly, four_hourly, market):
        raise RuntimeError("intentional strategy failure")


def completed_event(sequence: int = 1):
    completed = NOW - timedelta(minutes=1)
    bar = Bar(
        event_id=f"bar-{sequence}",
        completed_at_utc=completed,
        open=Decimal("2299"),
        high=Decimal("2301"),
        low=Decimal("2298"),
        close=Decimal("2300"),
    )
    market = MarketObservation(
        event_id=f"market-{sequence}",
        instrument="XAUUSD",
        bid=Decimal("2300.00"),
        ask=Decimal("2300.10"),
        event_time_utc=NOW,
        received_time_utc=NOW,
        source="fake-mt5",
        source_sequence=str(sequence),
        is_stale=False,
    )
    return bar, market


def test_real_account_is_refused_before_any_mutation(tmp_path):
    database = make_database(tmp_path)
    fake = FakeMT5(trade_mode=FakeMT5.ACCOUNT_TRADE_MODE_REAL)
    adapter = MT5ExecutionAdapter(
        "123456", database=database, require_demo=True, mt5_module=fake
    )
    with pytest.raises(RuntimeError, match="non-demo"):
        adapter.connect()
    assert not fake.send_calls


def test_demo_entry_requires_both_switches_and_persisted_intent(tmp_path):
    database = make_database(tmp_path)
    intent = make_intent()
    persist_intent(database, intent)
    fake = FakeMT5()
    adapter = make_adapter(database, fake, enabled=False)
    with pytest.raises(RuntimeError, match="Demo orders remain locked"):
        adapter.submit_order(intent)
    assert not fake.send_calls

    unpersisted = make_intent("intent-not-persisted")
    adapter = make_adapter(database, fake)
    with pytest.raises(RuntimeError, match="persisted first"):
        adapter.submit_order(unpersisted)
    assert not fake.send_calls


def test_order_check_rejection_never_reaches_order_send_and_is_idempotent(tmp_path):
    database = make_database(tmp_path)
    intent = make_intent()
    persist_intent(database, intent)
    fake = FakeMT5()
    fake.check_retcode = 10019
    adapter = make_adapter(database, fake)

    first = adapter.submit_order(intent)
    second = adapter.submit_order(intent)

    assert first.event_type == "REJECTED"
    assert second.event_id == first.event_id
    assert len(fake.check_calls) == 1
    assert not fake.send_calls


def test_protected_fill_is_reconciled_and_duplicate_intent_cannot_resubmit(tmp_path):
    database = make_database(tmp_path)
    intent = make_intent()
    persist_intent(database, intent)
    fake = FakeMT5()
    adapter = make_adapter(database, fake)

    first = adapter.submit_order(intent)
    second = adapter.submit_order(intent)

    assert first.event_type == "FILLED"
    assert first.broker_order_id == "7001"
    assert first.filled_quantity == Decimal("0.1")
    assert second.event_id == first.event_id
    assert len(fake.send_calls) == 1
    assert adapter.reconcile()["matched"] is True


def test_partial_fill_is_explicit_and_never_rounded_up(tmp_path):
    database = make_database(tmp_path)
    intent = make_intent(quantity="0.10")
    persist_intent(database, intent)
    fake = FakeMT5()
    fake.send_retcode = FakeMT5.TRADE_RETCODE_DONE_PARTIAL
    fake.result_volume = 0.04
    adapter = make_adapter(database, fake)

    event = adapter.submit_order(intent)

    assert event.event_type == "PARTIAL_FILL"
    assert event.filled_quantity == Decimal("0.04")
    assert fake.send_calls[0]["volume"] == 0.10


def test_uncertain_submission_blocks_adapter_and_is_never_retried(tmp_path):
    database = make_database(tmp_path)
    intent = make_intent()
    persist_intent(database, intent)
    fake = FakeMT5()
    fake.send_retcode = 10012
    fake.create_position = False
    adapter = make_adapter(database, fake)

    first = adapter.submit_order(intent)
    second = adapter.submit_order(intent)

    assert first.event_type == "ERROR"
    assert "no automatic retry" in first.message
    assert second.event_id == first.event_id
    assert len(fake.send_calls) == 1
    assert adapter.health()["blocked_reason"]


def test_restart_recovers_protected_position_without_resending(tmp_path):
    database = make_database(tmp_path)
    intent = make_intent()
    persist_intent(database, intent)
    fake = FakeMT5()
    adapter = make_adapter(database, fake)
    database.put_state(
        adapter._intent_state_key(intent.intent_id),
        {"status": "SUBMITTING", "intent": intent.model_dump(mode="json")},
    )
    fake.positions.append(
        SimpleNamespace(
            ticket=7001,
            identifier=7001,
            symbol="XAUUSD",
            magic=390073,
            comment=adapter._comment(intent.intent_id),
            type=FakeMT5.POSITION_TYPE_BUY,
            volume=0.10,
            price_open=2300.10,
            sl=2299.10,
            tp=2302.10,
        )
    )

    event = adapter.submit_order(intent)

    assert event.event_type == "FILLED"
    assert "no retry sent" in event.message
    assert not fake.send_calls


def test_missing_protection_triggers_one_emergency_close_and_blocks(tmp_path):
    database = make_database(tmp_path)
    intent = make_intent()
    persist_intent(database, intent)
    fake = FakeMT5()
    fake.confirm_protection = False
    adapter = make_adapter(database, fake)

    event = adapter.submit_order(intent)

    assert event.event_type == "ERROR"
    assert "PROTECTION_NOT_CONFIRMED" in event.message
    assert "CLOSED" in event.message
    assert len(fake.send_calls) == 2
    assert fake.positions == []
    assert adapter.health()["blocked_reason"]


def test_stale_quote_blocks_before_order_check_or_send(tmp_path):
    database = make_database(tmp_path)
    intent = make_intent()
    persist_intent(database, intent)
    fake = FakeMT5()
    fake.tick_time = (NOW - timedelta(minutes=10)).timestamp()
    adapter = make_adapter(database, fake)

    with pytest.raises(RuntimeError, match="stale"):
        adapter.submit_order(intent)
    assert not fake.check_calls
    assert not fake.send_calls


def test_account_snapshot_rebuilds_risk_day_costs_and_open_stop_risk(tmp_path):
    database = make_database(tmp_path)
    fake = FakeMT5()
    fake.deals.extend([
        SimpleNamespace(
            ticket=1,
            position_id=11,
            time=(NOW - timedelta(hours=1)).timestamp(),
            time_msc=0,
            type=FakeMT5.DEAL_TYPE_BUY,
            entry=FakeMT5.DEAL_ENTRY_OUT,
            magic=390073,
            profit=-75.0,
            commission=-2.5,
            swap=-1.5,
            fee=-0.5,
        ),
        # A balance operation must not masquerade as trading profit.
        SimpleNamespace(
            ticket=2,
            position_id=0,
            time=(NOW - timedelta(minutes=30)).timestamp(),
            time_msc=0,
            type=2,
            entry=0,
            magic=0,
            profit=5000.0,
            commission=0.0,
            swap=0.0,
            fee=0.0,
        ),
    ])
    fake.positions.append(SimpleNamespace(
        ticket=7001,
        identifier=7001,
        symbol="XAUUSD",
        magic=390073,
        comment="REFACTORED:ENTRY:placeholder",
        type=FakeMT5.POSITION_TYPE_BUY,
        volume=0.10,
        price_open=2300.10,
        sl=2299.10,
        tp=2302.10,
    ))
    adapter = make_adapter(database, fake)

    snapshot = adapter.get_account_snapshot()

    assert snapshot.closed_profit_loss_for_risk_day == Decimal("-75.0")
    assert snapshot.commission_for_risk_day == Decimal("-3.0")
    assert snapshot.swap_for_risk_day == Decimal("-1.5")
    assert snapshot.open_cash_risk == Decimal("10.0")
    assert snapshot.floating_profit_loss == Decimal("-50.0")


def test_foreign_position_blocks_reconciliation_without_managing_it(tmp_path):
    database = make_database(tmp_path)
    fake = FakeMT5()
    fake.positions.append(SimpleNamespace(
        ticket=8123,
        identifier=8123,
        symbol="XAUUSD",
        magic=999,
        comment="manual-position",
        type=FakeMT5.POSITION_TYPE_BUY,
        volume=0.10,
        price_open=2300.10,
        sl=2299.10,
        tp=2302.10,
    ))
    adapter = make_adapter(database, fake)

    result = adapter.reconcile()

    assert result["matched"] is False
    assert result["unowned_positions"] == 1
    assert not fake.send_calls


def test_stop_can_be_tightened_but_never_widened(tmp_path):
    database = make_database(tmp_path)
    intent = make_intent()
    persist_intent(database, intent)
    fake = FakeMT5()
    adapter = make_adapter(database, fake)
    assert adapter.submit_order(intent).event_type == "FILLED"

    with pytest.raises(ValueError, match="never widened"):
        adapter.modify_protection("7001", "2298.00", None)
    assert len(fake.send_calls) == 1

    event = adapter.modify_protection("7001", "2299.50", None)
    assert event.event_type == "MODIFIED"
    assert len(fake.send_calls) == 2
    assert fake.positions[0].sl == 2299.5


def test_only_owned_pending_order_can_be_cancelled_and_duplicate_is_idempotent(tmp_path):
    database = make_database(tmp_path)
    intent = make_intent()
    persist_intent(database, intent)
    fake = FakeMT5()
    adapter = make_adapter(database, fake)
    fake.orders.append(
        SimpleNamespace(
            ticket=9001,
            symbol="XAUUSD",
            magic=390073,
            comment=adapter._comment(intent.intent_id),
        )
    )

    first = adapter.cancel_order("9001")
    second = adapter.cancel_order("9001")

    assert first.event_type == "CANCELLED"
    assert second.event_id == first.event_id
    assert fake.orders == []
    assert len(fake.send_calls) == 1


def test_unowned_pending_order_is_never_cancelled(tmp_path):
    database = make_database(tmp_path)
    fake = FakeMT5()
    adapter = make_adapter(database, fake)
    fake.orders.append(
        SimpleNamespace(
            ticket=9002,
            symbol="XAUUSD",
            magic=999,
            comment="someone-else",
        )
    )

    with pytest.raises(RuntimeError, match="not owned"):
        adapter.cancel_order("9002")
    assert not fake.send_calls


def test_config_cannot_enable_demo_submission_without_account_binding():
    with pytest.raises(ValueError, match="expected account ID"):
        AppConfig.model_validate(
            {
                "mode": "PAPER",
                "execution": {"adapter": "MT5"},
                "broker": {"require_demo": True, "demo_submission_enabled": True},
            }
        )


def test_account_id_is_redacted_from_effective_configuration():
    config = AppConfig.model_validate(
        {"broker": {"expected_account_id": "123456", "require_demo": True}}
    )
    assert redacted_config(config)["broker"]["expected_account_id"] == "***"


def test_supervised_demo_runtime_routes_one_completed_bar_through_safety_pipeline(tmp_path):
    database = make_database(tmp_path)
    fake = FakeMT5()
    adapter = make_adapter(database, fake)
    runtime = MT5DemoRuntime(
        demo_config(),
        database,
        adapter,
        strategy=AlwaysBuyStrategy(),
        now=lambda: NOW,
    )
    runtime.start()
    bar, market = completed_event()

    result = runtime.process_completed_bar(bar, market)
    account_records_after_signal = len(database.records("account_snapshot"))
    duplicate = runtime.process_completed_bar(bar, market)

    assert result["status"] == "PROCESSED"
    assert result["risk_decision"]["status"] in {"APPROVED", "REDUCED"}
    assert result["entry_event"]["event_type"] == "FILLED"
    assert result["reconciliation"]["matched"] is True
    assert duplicate == {"status": "IGNORED", "reason": "DUPLICATE_EVENT"}
    assert len(fake.send_calls) == 1
    assert len(database.records("account_snapshot")) > account_records_after_signal
    assert runtime.status()["trades_today"] == 1
    assert runtime.status()["open_positions"] == 1
    assert Decimal(runtime.status()["open_cash_risk"]) > 0
    assert len(database.records("trade_proposal")) == 1
    assert len(database.records("risk_decision")) == 1
    assert len(database.records("order_intent")) == 1
    runtime.shutdown()


def test_shared_terminal_session_initializes_and_shuts_down_exactly_once(tmp_path):
    database = make_database(tmp_path)
    fake = FakeMT5()
    session = MT5TerminalSession(
        "123456",
        broker_symbol="XAUUSD",
        require_demo=True,
        mt5_module=fake,
        now=lambda: NOW,
        sleep=lambda _: None,
    )
    adapter = MT5ExecutionAdapter(
        "123456",
        database=database,
        require_demo=True,
        session=session,
        demo_submission_enabled=True,
        environment={DEMO_ENABLE_ENV: DEMO_ENABLE_VALUE},
        now=lambda: NOW,
    )
    feed = MT5BarFeed(
        "XAUUSD",
        require_demo=True,
        session=session,
        now=lambda: NOW,
    )

    adapter.connect()
    feed.connect()
    feed.disconnect()

    assert fake.initialize_calls == 1
    assert fake.shutdown_calls == 0
    assert adapter.health()["connected"] is True

    adapter.disconnect()
    assert fake.shutdown_calls == 1


def test_reconciliation_detects_external_stop_widening_and_oversized_position(tmp_path):
    database = make_database(tmp_path)
    intent = make_intent(quantity="0.10")
    persist_intent(database, intent)
    fake = FakeMT5()
    adapter = make_adapter(database, fake)
    assert adapter.submit_order(intent).event_type == "FILLED"
    fake.positions[0].sl = 2298.00
    fake.positions[0].volume = 0.20

    report = adapter.reconciliation_report()

    assert report.matched is False
    assert report.widened_stop_tickets == ["7001"]
    assert report.oversized_position_tickets == ["7001"]
    assert "SYSTEM_STOP_WIDENED" in report.blocking_reasons
    assert "SYSTEM_POSITION_EXCEEDS_CONFIRMED_FILL" in report.blocking_reasons


def test_demo_runtime_refuses_start_when_order_acknowledgement_is_missing(tmp_path):
    database = make_database(tmp_path)
    fake = FakeMT5()
    adapter = MT5ExecutionAdapter(
        "123456",
        database=database,
        require_demo=True,
        mt5_module=fake,
        demo_submission_enabled=True,
        environment={},
        now=lambda: NOW,
    )
    runtime = MT5DemoRuntime(
        demo_config(), database, adapter, strategy=AlwaysBuyStrategy(), now=lambda: NOW,
    )

    with pytest.raises(RuntimeError, match="new_entries_enabled"):
        runtime.start()

    assert not fake.send_calls
    assert runtime.status()["running"] is False
    assert database.records("mt5_demo_start_blocked")


def test_demo_runtime_startup_mismatch_blocks_before_strategy_or_order(tmp_path):
    database = make_database(tmp_path)
    fake = FakeMT5()
    fake.positions.append(SimpleNamespace(
        ticket=8123,
        identifier=8123,
        symbol="XAUUSD",
        magic=999,
        comment="manual-position",
        type=FakeMT5.POSITION_TYPE_BUY,
        volume=0.10,
        price_open=2300.10,
        sl=2299.10,
        tp=2302.10,
    ))
    adapter = MT5ExecutionAdapter(
        "123456",
        database=database,
        require_demo=True,
        mt5_module=fake,
        demo_submission_enabled=True,
        environment={DEMO_ENABLE_ENV: DEMO_ENABLE_VALUE},
        now=lambda: NOW,
    )
    runtime = MT5DemoRuntime(
        demo_config(), database, adapter, strategy=AlwaysBuyStrategy(), now=lambda: NOW,
    )

    with pytest.raises(RuntimeError, match="reconciliation"):
        runtime.start()

    assert not fake.send_calls
    assert runtime.status()["running"] is False


def test_strategy_failure_keeps_broker_monitoring_and_reconciliation_alive(tmp_path):
    database = make_database(tmp_path)
    fake = FakeMT5()
    adapter = make_adapter(database, fake)
    runtime = MT5DemoRuntime(
        demo_config(), database, adapter, strategy=ExplodingStrategy(), now=lambda: NOW,
    )
    runtime.start()
    bar, market = completed_event()

    result = runtime.process_completed_bar(bar, market)

    assert result["status"] == "SYSTEM_BLOCKED"
    assert result["reason"] == "STRATEGY_ERROR"
    assert result["reconciliation"]["matched"] is True
    assert runtime.status()["broker_connection"]["connected"] is True
    assert database.records("account_snapshot")
    assert not fake.send_calls
    runtime.shutdown()


def test_stale_demo_event_is_rejected_before_broker_submission(tmp_path):
    database = make_database(tmp_path)
    fake = FakeMT5()
    adapter = make_adapter(database, fake)
    runtime = MT5DemoRuntime(
        demo_config(), database, adapter, strategy=AlwaysBuyStrategy(), now=lambda: NOW,
    )
    runtime.start()
    bar, market = completed_event()
    stale = market.model_copy(update={
        "event_id": "market-stale",
        "received_time_utc": NOW - timedelta(minutes=10),
        "is_stale": True,
    })

    result = runtime.process_completed_bar(bar, stale)

    assert result == {"status": "IGNORED", "reason": "MARKET_DATA_OLD"}
    assert not fake.send_calls
    runtime.shutdown()
