import json
from datetime import datetime, timedelta, timezone
from decimal import Decimal

from refactored_engine.domain.models import AccountSnapshot
from refactored_engine.config.models import RiskConfig
from refactored_engine.execution.live_lock import canonical_manifest_hash, verify_live_lock
from refactored_engine.persistence.database import Database
from refactored_engine.risk.daily_limits import DailyRiskLedger
from refactored_engine.risk.policy import total_drawdown_reached


def account(now, balance="100000", equity="100000"):
    return AccountSnapshot(
        snapshot_id=f"a-{now.timestamp()}", balance=Decimal(balance), equity=Decimal(equity),
        floating_profit_loss=Decimal("0"), closed_profit_loss_for_risk_day=Decimal("0"),
        commission_for_risk_day=Decimal("0"), swap_for_risk_day=Decimal("0"),
        margin_used=Decimal("0"), free_margin=Decimal(equity), open_cash_risk=Decimal("0"),
        broker_time=now, captured_at_utc=now, source="test",
    )


def test_risk_day_and_loss_streak_survive_restart(tmp_path):
    now = datetime(2026, 7, 29, 10, tzinfo=timezone.utc)
    url = f"sqlite:///{tmp_path / 'risk.db'}"
    first_db = Database(url)
    first_db.initialize()
    first = DailyRiskLedger(first_db)
    state = first.record_trade_result(account(now), now, Decimal("-125"))
    assert state.trades == 1 and state.consecutive_losses == 1

    second_db = Database(url)
    second_db.initialize()
    recovered = DailyRiskLedger(second_db).load_or_create(account(now), now)
    assert recovered.trades == 1
    assert recovered.consecutive_losses == 1
    assert recovered.last_loss_at == now


def test_prague_risk_day_handles_midnight_and_daylight_saving(tmp_path):
    db = Database(f"sqlite:///{tmp_path / 'dst.db'}")
    db.initialize()
    ledger = DailyRiskLedger(db, "Europe/Prague", 0)
    before_local_midnight = datetime(2026, 3, 28, 22, 30, tzinfo=timezone.utc)
    after_local_midnight = datetime(2026, 3, 28, 23, 30, tzinfo=timezone.utc)
    assert ledger.risk_day_id(before_local_midnight) == "2026-03-28"
    assert ledger.risk_day_id(after_local_midnight) == "2026-03-29"


def test_total_equity_peak_survives_risk_day_reset_and_restart(tmp_path):
    day_one = datetime(2026, 7, 29, 12, tzinfo=timezone.utc)
    day_two = day_one + timedelta(days=1)
    url = f"sqlite:///{tmp_path / 'total-peak.db'}"
    database = Database(url)
    database.initialize()
    ledger = DailyRiskLedger(database)
    high = account(day_one, balance="110000", equity="120000")
    assert ledger.update_peak(high, day_one).peak_equity == Decimal("120000")

    restarted_database = Database(url)
    restarted_database.initialize()
    restarted = DailyRiskLedger(restarted_database)
    lower = account(day_two, balance="100000", equity="100000")
    next_day_state = restarted.load_or_create(lower, day_two)

    assert next_day_state.starting_balance == Decimal("100000")
    assert next_day_state.peak_equity == Decimal("120000")
    assert total_drawdown_reached(next_day_state, lower.equity, RiskConfig()) is True


def test_live_lock_requires_every_gate_and_valid_manifest(tmp_path, monkeypatch):
    expires = datetime.now(timezone.utc) + timedelta(hours=1)
    payload = {
        "approved_account_id": "12345", "instrument": "XAUUSD",
        "policy_version": "cautious-v1", "strategy_version": "1.0",
        "code_commit": "abc123", "expires_at_utc": expires.isoformat(),
    }
    payload["payload_sha256"] = canonical_manifest_hash(payload)
    manifest = tmp_path / "live.json"
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setenv("REFACTORED_ENGINE_ENABLE_LIVE", "ACK")
    monkeypatch.setenv("LIVE_CODE", "manual-value")
    ok, reasons = verify_live_lock(
        manifest_path=manifest, expected_account_id="12345", policy_version="cautious-v1",
        strategy_version="1.0", code_commit="abc123", environment_value="ACK",
        confirmation_code_env="LIVE_CODE", reconciliation_ok=True,
        emergency_stop_active=False, database_writable=True, health_green=True,
    )
    assert ok and reasons == []


def test_live_lock_fails_closed_on_missing_confirmation_and_commit_mismatch(tmp_path, monkeypatch):
    expires = datetime.now(timezone.utc) + timedelta(hours=1)
    payload = {
        "approved_account_id": "12345", "instrument": "XAUUSD",
        "policy_version": "cautious-v1", "strategy_version": "1.0",
        "code_commit": "approved", "expires_at_utc": expires.isoformat(),
    }
    payload["payload_sha256"] = canonical_manifest_hash(payload)
    manifest = tmp_path / "live.json"
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setenv("REFACTORED_ENGINE_ENABLE_LIVE", "ACK")
    monkeypatch.delenv("LIVE_CODE", raising=False)
    ok, reasons = verify_live_lock(
        manifest_path=manifest, expected_account_id="12345", policy_version="cautious-v1",
        strategy_version="1.0", code_commit="running", environment_value="ACK",
        confirmation_code_env="LIVE_CODE", reconciliation_ok=True,
        emergency_stop_active=False, database_writable=True, health_green=True,
    )
    assert not ok
    assert "LIVE_CONFIRMATION_MISSING" in reasons
    assert "LIVE_COMMIT_MISMATCH" in reasons
