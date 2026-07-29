from datetime import datetime, timedelta, timezone
from decimal import Decimal

from refactored_engine.app.feed_runner import ShadowFeedRunner
from refactored_engine.config.models import AppConfig, DataConfig
from refactored_engine.data.base import CompletedBarEvent
from refactored_engine.domain.enums import Mode
from refactored_engine.domain.models import MarketObservation
from refactored_engine.monitoring.health import HealthRegistry
from refactored_engine.monitoring.process_lock import ProcessLock
from refactored_engine.persistence.database import Database
from refactored_engine.strategies.cautious_gold import Bar


class FakeRuntime:
    def __init__(self): self.calls = 0; self.running = False
    def start(self): self.running = True
    def shutdown(self): self.running = False
    def process_completed_bar(self, bar, market):
        self.calls += 1
        return {"status": "PROCESSED", "bar_event_id": bar.event_id}


class FakeFeed:
    def __init__(self, event, connect_failures=0):
        self.event = event
        self.connect_failures = connect_failures
        self.connect_calls = 0
        self.connected = False

    def connect(self):
        self.connect_calls += 1
        if self.connect_calls <= self.connect_failures:
            raise ConnectionError("offline")
        self.connected = True

    def disconnect(self): self.connected = False
    def health(self): return {"connected": self.connected}
    def fetch_latest_completed(self): return self.event


def event(now, stale=False):
    bar = Bar(
        event_id="b1", completed_at_utc=now,
        open=Decimal("2300"), high=Decimal("2301"),
        low=Decimal("2299"), close=Decimal("2300"))
    market = MarketObservation(
        event_id="m1", instrument="XAUUSD", bid=Decimal("2299.9"), ask=Decimal("2300.1"),
        event_time_utc=now, received_time_utc=now, source="fake",
        source_sequence="1", is_stale=stale)
    return CompletedBarEvent(bar, market)


def make_runner(tmp_path, feed, runtime, now, sleeps):
    config = AppConfig(
        mode=Mode.PAPER,
        data=DataConfig(
            provider="MT5", reconnect_attempts=3,
            maximum_clock_drift_seconds=10,
            process_lock_path=tmp_path / "feed.lock"))
    database = Database(f"sqlite:///{tmp_path / 'feed.db'}")
    database.initialize()
    health = HealthRegistry()
    return ShadowFeedRunner(
        config, feed, runtime, database, health,
        ProcessLock(config.data.process_lock_path),
        sleep=lambda seconds: sleeps.append(seconds), now=lambda: now), health


def test_feed_runner_reconnects_with_bounded_backoff_and_processes(tmp_path):
    now = datetime(2026, 7, 29, 12, tzinfo=timezone.utc)
    runtime = FakeRuntime()
    feed = FakeFeed(event(now), connect_failures=2)
    sleeps = []
    runner, health = make_runner(tmp_path, feed, runtime, now, sleeps)
    runner.start()
    try:
        result = runner.run_once()
        assert result["status"] == "PROCESSED"
        assert feed.connect_calls == 3
        assert sleeps == [1, 2]
        assert runtime.calls == 1
        assert health.all()[-1].level == "HEALTHY"
    finally:
        runner.stop()


def test_feed_runner_blocks_stale_or_clock_different_quote(tmp_path):
    now = datetime(2026, 7, 29, 12, tzinfo=timezone.utc)
    runtime = FakeRuntime()
    feed = FakeFeed(event(now - timedelta(seconds=30), stale=True))
    runner, health = make_runner(tmp_path, feed, runtime, now, [])
    runner.start()
    try:
        result = runner.run_once()
        assert result["reason"] == "OLD_QUOTE_OR_CLOCK_DIFFERENCE"
        assert runtime.calls == 0
        assert health.all()[-1].level == "BLOCKED"
    finally:
        runner.stop()
