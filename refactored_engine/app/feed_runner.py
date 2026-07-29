from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Callable
from uuid import uuid4

from refactored_engine.config.models import AppConfig
from refactored_engine.data.base import MarketDataFeed
from refactored_engine.monitoring.clock import ClockDriftMonitor
from refactored_engine.monitoring.health import HealthRegistry
from refactored_engine.monitoring.process_lock import ProcessLock
from refactored_engine.persistence.database import Database


class ShadowFeedRunner:
    """Connects a read-only feed to PAPER simulation with bounded recovery."""

    def __init__(self, config: AppConfig, feed: MarketDataFeed,
                 runtime: object, database: Database,
                 health: HealthRegistry, process_lock: ProcessLock,
                 sleep: Callable[[float], None] = time.sleep,
                 now: Callable[[], datetime] | None = None,
                 runtime_owns_feed_session: bool = False) -> None:
        self.config = config
        self.feed = feed
        self.runtime = runtime
        self.database = database
        self.health = health
        self.process_lock = process_lock
        self.sleep = sleep
        self.now = now or (lambda: datetime.now(timezone.utc))
        self.clock = ClockDriftMonitor(config.data.maximum_clock_drift_seconds)
        self.runtime_owns_feed_session = runtime_owns_feed_session
        self.started = False

    def start(self) -> None:
        self.process_lock.acquire()
        try:
            if self.runtime_owns_feed_session:
                self.runtime.start()
                self._connect_with_backoff()
            else:
                self._connect_with_backoff()
                self.runtime.start()
            self.started = True
            self.health.set("market_feed", "HEALTHY", "Read-only feed connected")
        except Exception:
            if self.runtime_owns_feed_session:
                try:
                    self.runtime.shutdown()
                except Exception:
                    pass
            self.process_lock.release()
            raise

    def stop(self) -> None:
        try:
            if self.started:
                if self.runtime_owns_feed_session:
                    self.feed.disconnect()
                    self.runtime.shutdown()
                else:
                    self.runtime.shutdown()
                    self.feed.disconnect()
            else:
                self.feed.disconnect()
        finally:
            self.started = False
            self.process_lock.release()

    def run_once(self) -> dict[str, object]:
        if not self.started:
            raise RuntimeError("Shadow feed runner is not started")
        try:
            event = self.feed.fetch_latest_completed()
        except Exception as error:
            self.health.set("market_feed", "BLOCKED", f"Feed error: {error}")
            self.database.append(
                "feed_error", f"feed-error-{uuid4().hex}",
                {"error": str(error), "action": "new entries blocked"},
            )
            self._reconnect_after_error()
            return {"status": "ERROR", "reason": "FEED_UNAVAILABLE", "detail": str(error)}
        clock_ok, drift = self.clock.check(event.market.event_time_utc, self.now())
        if event.market.is_stale or not clock_ok:
            self.health.set("market_feed", "BLOCKED", f"Old quote or clock difference: {drift:.3f}s")
            self.database.append(
                "feed_event_blocked", f"feed-blocked-{uuid4().hex}",
                {"market_event_id": event.market.event_id, "is_stale": event.market.is_stale,
                 "clock_difference_seconds": drift}, event.market.received_time_utc,
            )
            return {"status": "IGNORED", "reason": "OLD_QUOTE_OR_CLOCK_DIFFERENCE",
                    "clock_difference_seconds": drift}
        self.health.set("market_feed", "HEALTHY", "Fresh completed bar and quote")
        return self.runtime.process_completed_bar(event.bar, event.market)

    def run_forever(self, stop_requested: Callable[[], bool],
                    max_events: int | None = None) -> int:
        processed = 0
        while not stop_requested() and (max_events is None or processed < max_events):
            self.run_once()
            processed += 1
            if not stop_requested() and (max_events is None or processed < max_events):
                self.sleep(self.config.data.poll_seconds)
        return processed

    def _connect_with_backoff(self) -> None:
        last_error: Exception | None = None
        for attempt in range(1, self.config.data.reconnect_attempts + 1):
            try:
                self.feed.connect()
                return
            except Exception as error:
                last_error = error
                self.database.append(
                    "feed_connection_error", f"feed-connect-{uuid4().hex}",
                    {"attempt": attempt, "error": str(error)},
                )
                if attempt < self.config.data.reconnect_attempts:
                    self.sleep(min(2 ** (attempt - 1), self.config.data.maximum_backoff_seconds))
        raise RuntimeError(
            f"Read-only feed failed after {self.config.data.reconnect_attempts} attempts: {last_error}"
        ) from last_error

    def _reconnect_after_error(self) -> None:
        try:
            self.feed.disconnect()
            if self.runtime_owns_feed_session:
                # Stop proposals before rebuilding the shared terminal session.
                self.runtime.shutdown()
                self.runtime.start()
            self._connect_with_backoff()
            self.health.set("market_feed", "DEGRADED", "Feed reconnected; waiting for a fresh event")
        except Exception as error:
            self.health.set("market_feed", "BLOCKED", f"Feed reconnect failed: {error}")
