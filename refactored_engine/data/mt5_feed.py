from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Any, Callable

from refactored_engine.data.base import CompletedBarEvent, MarketDataFeed
from refactored_engine.domain.models import MarketObservation
from refactored_engine.execution.mt5_session import MT5TerminalSession
from refactored_engine.strategies.cautious_gold import Bar


class MT5BarFeed(MarketDataFeed):
    """Read-only MT5 H1 feed. This class has no order methods."""

    def __init__(self, symbol: str, *, require_demo: bool = True,
                 maximum_tick_age_seconds: int = 120,
                 mt5_module: Any | None = None,
                 session: MT5TerminalSession | None = None,
                 now: Callable[[], datetime] | None = None) -> None:
        if session is not None and mt5_module is not None:
            raise ValueError("Pass either an MT5 terminal session or mt5_module, not both")
        if session is None and mt5_module is None:
            try:
                import MetaTrader5 as mt5_module
            except ImportError as error:
                raise RuntimeError(
                    "Install MetaTrader5 only on the Windows machine running the read-only shadow feed"
                ) from error
        self.session = session or MT5TerminalSession(
            None,
            broker_symbol=symbol,
            require_demo=require_demo,
            mt5_module=mt5_module,
            now=now,
        )
        self._owns_session = session is None
        self.mt5 = self.session.mt5
        self.symbol = symbol
        self.require_demo = require_demo
        self.maximum_tick_age_seconds = maximum_tick_age_seconds
        self.now = now or (lambda: datetime.now(timezone.utc))
        self.connected = False

    def connect(self) -> None:
        if self._owns_session:
            self.session.connect()
        else:
            self.session.ensure_connected()
        account = self.mt5.account_info()
        if account is None:
            self._disconnect_after_failed_validation()
            raise RuntimeError("MT5 account information is unavailable")
        if self.require_demo and getattr(account, "trade_mode", None) != self.mt5.ACCOUNT_TRADE_MODE_DEMO:
            self._disconnect_after_failed_validation()
            raise RuntimeError("Shadow feed requires an MT5 demo account")
        info = self.mt5.symbol_info(self.symbol)
        if info is None:
            self._disconnect_after_failed_validation()
            raise RuntimeError(f"MT5 symbol not found: {self.symbol}")
        if not getattr(info, "visible", False) and not self.mt5.symbol_select(self.symbol, True):
            self._disconnect_after_failed_validation()
            raise RuntimeError(f"MT5 could not select symbol: {self.symbol}")
        self.connected = True

    def disconnect(self) -> None:
        if self._owns_session:
            self.session.disconnect()
        self.connected = False

    def _disconnect_after_failed_validation(self) -> None:
        if self._owns_session:
            self.session.disconnect()
        self.connected = False

    def health(self) -> dict[str, object]:
        terminal = self.mt5.terminal_info() if self.connected else None
        return {"connected": self.connected and terminal is not None, "symbol": self.symbol}

    def fetch_latest_completed(self) -> CompletedBarEvent:
        if not self.connected:
            raise RuntimeError("MT5 feed is not connected")
        rates = self.mt5.copy_rates_from_pos(self.symbol, self.mt5.TIMEFRAME_H1, 1, 1)
        if rates is None or len(rates) != 1:
            raise RuntimeError(f"MT5 completed H1 bar is unavailable: {self.mt5.last_error()}")
        row = rates[0]
        value = lambda name: row[name]
        opened_at = datetime.fromtimestamp(int(value("time")), timezone.utc)
        completed_at = opened_at + timedelta(hours=1)
        observed = self.now().astimezone(timezone.utc)
        if completed_at > observed + timedelta(seconds=5):
            raise RuntimeError("MT5 returned a completed bar from the future")
        tick = self.mt5.symbol_info_tick(self.symbol)
        if tick is None:
            raise RuntimeError(f"MT5 quote is unavailable: {self.mt5.last_error()}")
        tick_time = datetime.fromtimestamp(
            float(getattr(tick, "time_msc", 0)) / 1000
            if getattr(tick, "time_msc", 0) else int(tick.time), timezone.utc)
        age = (observed - tick_time).total_seconds()
        bid, ask = Decimal(str(tick.bid)), Decimal(str(tick.ask))
        bar = Bar(
            event_id=f"mt5-{self.symbol}-h1-{opened_at.isoformat()}",
            completed_at_utc=completed_at,
            open=Decimal(str(value("open"))), high=Decimal(str(value("high"))),
            low=Decimal(str(value("low"))), close=Decimal(str(value("close"))),
        )
        market = MarketObservation(
            event_id=f"mt5-{self.symbol}-tick-{getattr(tick, 'time_msc', int(tick.time) * 1000)}",
            instrument="XAUUSD", bid=bid, ask=ask,
            event_time_utc=tick_time, received_time_utc=observed,
            source="mt5-read-only", source_sequence=str(int(value("time"))),
            is_stale=age < 0 or age > self.maximum_tick_age_seconds,
        )
        return CompletedBarEvent(bar=bar, market=market)
