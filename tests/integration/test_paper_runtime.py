from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from refactored_engine.app.paper_runtime import PaperRuntime
from refactored_engine.config.models import AppConfig, ExecutionConfig
from refactored_engine.domain.enums import Mode, Side
from refactored_engine.domain.models import MarketObservation, TradeProposal
from refactored_engine.persistence.database import Database
from refactored_engine.strategies.cautious_gold import Bar


class AlwaysPropose:
    def propose(self, hourly, four_hourly, market):
        return TradeProposal(
            proposal_id=f"proposal-{market.event_id}", strategy_id="test",
            strategy_version="1", instrument="XAUUSD", side=Side.BUY,
            entry_style="MARKET", suggested_entry=market.ask,
            mandatory_stop=market.ask - Decimal("1"),
            optional_target=market.ask + Decimal("2"),
            proposal_time_utc=market.event_time_utc,
            expires_at_utc=market.event_time_utc + timedelta(hours=1),
            reason_codes=["TEST"], market_event_ids=[market.event_id],
        )


def bar_and_market(index, when, *, low="2299.50", high="2300.50", close="2300.00"):
    bar = Bar(
        event_id=f"bar-{index}", completed_at_utc=when,
        open=Decimal("2300.00"), high=Decimal(high), low=Decimal(low),
        close=Decimal(close),
    )
    market = MarketObservation(
        event_id=f"market-{index}", instrument="XAUUSD",
        bid=Decimal(close) - Decimal("0.05"),
        ask=Decimal(close) + Decimal("0.05"),
        event_time_utc=when, received_time_utc=when,
        source="test", source_sequence=str(index), is_stale=False,
    )
    return bar, market


def paper_config():
    return AppConfig(
        mode=Mode.PAPER,
        execution=ExecutionConfig(
            adapter="SIMULATOR", commission_per_lot=Decimal("1"),
            slippage_points=Decimal("1")),
    )


def test_paper_runtime_deduplicates_recovers_position_and_executes_stop(tmp_path):
    now = datetime.now(timezone.utc).replace(microsecond=0)
    current = [now]
    url = f"sqlite:///{tmp_path / 'paper.db'}"
    database = Database(url)
    database.initialize()
    runtime = PaperRuntime(
        paper_config(), database, strategy=AlwaysPropose(), now=lambda: current[0],
    )
    runtime.start()

    first_bar, first_market = bar_and_market(1, now)
    first = runtime.process_completed_bar(first_bar, first_market)
    assert first["status"] == "PROCESSED"
    assert first["entry_event"]["event_type"] == "FILLED"
    assert runtime.status()["open_positions"] == 1
    duplicate = runtime.process_completed_bar(first_bar, first_market)
    assert duplicate == {"status": "IGNORED", "reason": "DUPLICATE_EVENT"}

    restarted_db = Database(url)
    restarted_db.initialize()
    restarted = PaperRuntime(
        paper_config(), restarted_db, strategy=AlwaysPropose(), now=lambda: current[0],
    )
    assert restarted.status()["running"] is True
    assert restarted.status()["open_positions"] == 1

    stop_bar, stop_market = bar_and_market(
        2, now + timedelta(hours=1), low="2298.00", high="2300.20", close="2299.00")
    current[0] = now + timedelta(hours=1)
    stopped = restarted.process_completed_bar(stop_bar, stop_market)
    assert stopped["closed_trades"][0]["exit_reason"] == "STOP"
    assert Decimal(stopped["closed_trades"][0]["net_profit_loss"]) < 0
    assert restarted.status()["open_positions"] == 0
    assert stopped["risk_decision"]["status"] == "SYSTEM_BLOCKED"
    assert "LOSS_COOLDOWN_ACTIVE" in stopped["risk_decision"]["rejection_codes"]


def test_paper_runtime_blocks_out_of_order_sequence_and_time(tmp_path):
    now = datetime.now(timezone.utc).replace(microsecond=0)
    current = [now]
    database = Database(f"sqlite:///{tmp_path / 'order.db'}")
    database.initialize()
    runtime = PaperRuntime(
        paper_config(), database, strategy=AlwaysPropose(), now=lambda: current[0],
    )
    runtime.start()
    bar, market = bar_and_market(5, now)
    runtime.process_completed_bar(bar, market)
    older_bar, older_market = bar_and_market(6, now - timedelta(hours=1))
    result = runtime.process_completed_bar(older_bar, older_market)
    assert result["reason"] == "OUT_OF_ORDER_EVENT"
    newer_bar, newer_market = bar_and_market(4, now + timedelta(hours=1))
    current[0] = now + timedelta(hours=1)
    result = runtime.process_completed_bar(newer_bar, newer_market)
    assert result["reason"] == "OUT_OF_ORDER_SEQUENCE"


def test_paper_runtime_shutdown_persists_and_blocks_processing(tmp_path):
    now = datetime.now(timezone.utc).replace(microsecond=0)
    database = Database(f"sqlite:///{tmp_path / 'shutdown.db'}")
    database.initialize()
    runtime = PaperRuntime(paper_config(), database, strategy=AlwaysPropose())
    runtime.start()
    status = runtime.shutdown()
    assert status["running"] is False
    bar, market = bar_and_market(1, now)
    assert runtime.process_completed_bar(bar, market)["reason"] == "RUNTIME_NOT_RUNNING"


def test_simulator_protection_can_only_tighten(tmp_path):
    now = datetime.now(timezone.utc).replace(microsecond=0)
    database = Database(f"sqlite:///{tmp_path / 'tighten.db'}")
    database.initialize()
    runtime = PaperRuntime(paper_config(), database, strategy=AlwaysPropose())
    runtime.start()
    bar, market = bar_and_market(1, now)
    runtime.process_completed_bar(bar, market)
    position = runtime.simulator.get_positions()[0]
    with pytest.raises(ValueError, match="never widened"):
        runtime.simulator.modify_protection(
            position.position_id, str(position.stop_price - Decimal("1")), None)
    event = runtime.simulator.modify_protection(
        position.position_id, str(position.stop_price + Decimal("0.25")), None)
    assert event.event_type == "MODIFIED"


def test_runtime_status_exposes_plain_account_risk_and_decision_state(tmp_path):
    now = datetime.now(timezone.utc).replace(microsecond=0)
    database = Database(f"sqlite:///{tmp_path / 'status.db'}")
    database.initialize()
    runtime = PaperRuntime(
        paper_config(), database, strategy=AlwaysPropose(), now=lambda: now,
    )
    runtime.start()
    bar, market = bar_and_market(1, now)
    runtime.process_completed_bar(bar, market)

    status = runtime.status()

    assert status["market_data_fresh"] is True
    assert status["account_data_fresh"] is True
    assert status["open_positions"] == 1
    assert len(status["positions"]) == 1
    assert Decimal(status["open_cash_risk"]) > 0
    assert Decimal(status["remaining_daily_loss_room"]) > 0
    assert Decimal(status["remaining_total_drawdown_room"]) > 0
    assert status["latest_proposal"]["instrument"] == "XAUUSD"
    assert status["latest_risk_decision"]["status"] in {"APPROVED", "REDUCED"}
    assert status["reconciliation"]["matched"] is True
    assert status["policy_version"] == "cautious-v1"


def test_confirmed_runtime_close_books_only_system_position_at_fresh_quote(tmp_path):
    current = [datetime.now(timezone.utc).replace(microsecond=0)]
    database = Database(f"sqlite:///{tmp_path / 'manual-close.db'}")
    database.initialize()
    runtime = PaperRuntime(
        paper_config(), database, strategy=AlwaysPropose(), now=lambda: current[0],
    )
    runtime.start()
    bar, market = bar_and_market(1, current[0])
    runtime.process_completed_bar(bar, market)

    result = runtime.close_system_positions("operator risk reduction drill")

    assert result["requested"] == 1
    assert result["closed"] == 1
    assert result["positions"][0]["exit_reason"] == "MANUAL_CLOSE"
    assert runtime.status()["open_positions"] == 0
    assert len(database.records("position_closure_request")) == 1
    assert len(database.records("closed_trade")) == 1


def test_old_ingestion_and_old_manual_close_are_blocked(tmp_path):
    current = [datetime.now(timezone.utc).replace(microsecond=0)]
    database = Database(f"sqlite:///{tmp_path / 'old-market.db'}")
    database.initialize()
    runtime = PaperRuntime(
        paper_config(), database, strategy=AlwaysPropose(), now=lambda: current[0],
    )
    runtime.start()
    old_bar, old_market = bar_and_market(1, current[0] - timedelta(minutes=5))
    assert runtime.process_completed_bar(old_bar, old_market)["reason"] == "MARKET_DATA_OLD"

    bar, market = bar_and_market(2, current[0])
    runtime.process_completed_bar(bar, market)
    future_bar, future_market = bar_and_market(3, current[0] + timedelta(minutes=1))
    assert (
        runtime.process_completed_bar(future_bar, future_market)["reason"]
        == "MARKET_CLOCK_DIFFERENCE"
    )
    current[0] += timedelta(minutes=5)
    with pytest.raises(RuntimeError, match="price is old"):
        runtime.close_system_positions("must not close blindly")
    assert runtime.status()["open_positions"] == 1


def test_paper_financing_is_persistent_and_triple_weekday_is_itemized(tmp_path):
    current = [datetime(2026, 7, 29, 21, tzinfo=timezone.utc)]  # Wednesday
    base = paper_config()
    execution = base.execution.model_copy(update={
        "commission_per_lot": Decimal("0"),
        "slippage_points": Decimal("0"),
        "overnight_financing_per_lot": Decimal("2"),
        "financing_rollover_hour_utc": 22,
        "triple_financing_weekday": 2,
    })
    config = base.model_copy(update={"execution": execution})
    url = f"sqlite:///{tmp_path / 'financing.db'}"
    database = Database(url)
    database.initialize()
    runtime = PaperRuntime(
        config, database, strategy=AlwaysPropose(), now=lambda: current[0],
    )
    runtime.start()
    first_bar, first_market = bar_and_market(1, current[0])
    runtime.process_completed_bar(first_bar, first_market)
    quantity = runtime.simulator.get_positions()[0].quantity

    current[0] += timedelta(hours=1)
    rollover_bar, rollover_market = bar_and_market(2, current[0])
    runtime.process_completed_bar(rollover_bar, rollover_market)

    expected = Decimal("2") * quantity * Decimal("3")
    status = runtime.status()
    assert Decimal(status["swap_today"]) == -expected
    charges = database.records("financing_charge")
    assert len(charges) == 1
    assert Decimal(charges[0]["payload"]["cash_cost"]) == expected

    restarted_database = Database(url)
    restarted_database.initialize()
    restarted = PaperRuntime(
        config, restarted_database, strategy=AlwaysPropose(), now=lambda: current[0],
    )
    assert Decimal(restarted.status()["swap_today"]) == -expected
    assert len(restarted.state["financing_rollovers"]) == 1
