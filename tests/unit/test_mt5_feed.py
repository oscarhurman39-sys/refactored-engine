from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from refactored_engine.data.mt5_feed import MT5BarFeed


class FakeMT5:
    ACCOUNT_TRADE_MODE_DEMO = 0
    TIMEFRAME_H1 = 60

    def __init__(self, now, *, trade_mode=0, tick_age=2, fail_initialize=False):
        self.now = now
        self.trade_mode = trade_mode
        self.tick_age = tick_age
        self.fail_initialize = fail_initialize
        self.shutdown_calls = 0
        self.copy_args = None

    def initialize(self): return not self.fail_initialize
    def shutdown(self): self.shutdown_calls += 1
    def last_error(self): return (1, "fake error")
    def account_info(self): return SimpleNamespace(trade_mode=self.trade_mode)
    def symbol_info(self, symbol): return SimpleNamespace(visible=True)
    def symbol_select(self, symbol, selected): return True
    def terminal_info(self): return SimpleNamespace(connected=True)

    def copy_rates_from_pos(self, symbol, timeframe, position, count):
        self.copy_args = (symbol, timeframe, position, count)
        open_time = int(self.now.timestamp()) - 3600
        return [{"time": open_time, "open": 2300.0, "high": 2304.0,
                 "low": 2298.0, "close": 2302.0}]

    def symbol_info_tick(self, symbol):
        seconds = self.now.timestamp() - self.tick_age
        return SimpleNamespace(
            time=int(seconds), time_msc=int(seconds * 1000),
            bid=2301.9, ask=2302.1)


def test_mt5_feed_uses_last_completed_h1_bar_and_current_quote():
    now = datetime(2026, 7, 29, 12, tzinfo=timezone.utc)
    mt5 = FakeMT5(now)
    feed = MT5BarFeed("GOLD", mt5_module=mt5, now=lambda: now)
    feed.connect()
    event = feed.fetch_latest_completed()
    assert mt5.copy_args == ("GOLD", mt5.TIMEFRAME_H1, 1, 1)
    assert event.bar.completed_at_utc == now
    assert str(event.market.bid) == "2301.9"
    assert event.market.is_stale is False
    assert event.market.instrument == "XAUUSD"


def test_mt5_feed_marks_old_tick_stale():
    now = datetime(2026, 7, 29, 12, tzinfo=timezone.utc)
    mt5 = FakeMT5(now, tick_age=121)
    feed = MT5BarFeed(
        "XAUUSD", maximum_tick_age_seconds=120,
        mt5_module=mt5, now=lambda: now)
    feed.connect()
    assert feed.fetch_latest_completed().market.is_stale is True


def test_mt5_feed_refuses_non_demo_account():
    now = datetime(2026, 7, 29, 12, tzinfo=timezone.utc)
    mt5 = FakeMT5(now, trade_mode=2)
    feed = MT5BarFeed("XAUUSD", require_demo=True, mt5_module=mt5, now=lambda: now)
    with pytest.raises(RuntimeError, match="demo"):
        feed.connect()
    assert mt5.shutdown_calls == 1


def test_mt5_feed_reports_initialization_failure():
    now = datetime(2026, 7, 29, 12, tzinfo=timezone.utc)
    feed = MT5BarFeed(
        "XAUUSD", mt5_module=FakeMT5(now, fail_initialize=True), now=lambda: now)
    with pytest.raises(RuntimeError, match="initialization"):
        feed.connect()
