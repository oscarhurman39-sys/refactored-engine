from __future__ import annotations

import time
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any

from refactored_engine.domain.models import RuntimeHealthSnapshot


class MT5TerminalSession:
    """Single owner for the process-wide MetaTrader 5 terminal connection."""

    def __init__(
        self,
        expected_account_id: str | None,
        *,
        broker_symbol: str,
        require_demo: bool = True,
        mt5_module: Any | None = None,
        now: Callable[[], datetime] | None = None,
        sleep: Callable[[float], None] = time.sleep,
        reconnect_attempts: int = 3,
        maximum_backoff_seconds: int = 30,
    ) -> None:
        if mt5_module is None:
            try:
                import MetaTrader5 as mt5_module
            except ImportError as error:
                raise RuntimeError(
                    "Install MetaTrader5 only on the Windows demo terminal machine"
                ) from error
        if reconnect_attempts < 1:
            raise ValueError("reconnect_attempts must be at least one")
        if maximum_backoff_seconds < 1:
            raise ValueError("maximum_backoff_seconds must be positive")
        self.mt5 = mt5_module
        self.expected_account_id = (
            str(expected_account_id) if expected_account_id is not None else None
        )
        self.broker_symbol = broker_symbol
        self.require_demo = require_demo
        self._now = now or (lambda: datetime.now(timezone.utc))
        self._sleep = sleep
        self.reconnect_attempts = reconnect_attempts
        self.maximum_backoff_seconds = maximum_backoff_seconds
        self.connected = False
        self.reconnecting = False
        self.demo_verified = False
        self.account_id: str | None = None
        self.symbol_info: Any | None = None
        self.blocked_reason: str | None = None
        self.reconnect_attempt = 0

    def connect(self) -> None:
        if self.connected and self._terminal_connected():
            self._verify_identity()
            return
        if not self.mt5.initialize():
            self._block(f"MT5 initialization failed: {self._last_error()}")
            raise RuntimeError(self.blocked_reason)
        try:
            self.connected = True
            self._verify_identity()
            self.blocked_reason = None
            self.reconnecting = False
            self.reconnect_attempt = 0
        except Exception:
            self.mt5.shutdown()
            self.connected = False
            self.demo_verified = False
            self.symbol_info = None
            raise

    def reconnect(self) -> None:
        self.reconnecting = True
        self.connected = False
        self.demo_verified = False
        self.symbol_info = None
        try:
            self.mt5.shutdown()
        except Exception:
            pass
        last_error: Exception | None = None
        for attempt in range(1, self.reconnect_attempts + 1):
            self.reconnect_attempt = attempt
            try:
                self.connect()
                return
            except Exception as error:
                last_error = error
                if attempt < self.reconnect_attempts:
                    self._sleep(min(2 ** (attempt - 1), self.maximum_backoff_seconds))
        self.reconnecting = False
        self._block(
            f"MT5 reconnect failed after {self.reconnect_attempts} attempts: "
            f"{type(last_error).__name__ if last_error else 'unknown error'}"
        )
        raise RuntimeError(self.blocked_reason) from last_error

    def disconnect(self) -> None:
        try:
            self.mt5.shutdown()
        finally:
            self.connected = False
            self.reconnecting = False
            self.demo_verified = False
            self.symbol_info = None
            self.reconnect_attempt = 0

    def ensure_connected(self) -> None:
        if not self.connected or not self._terminal_connected():
            self._block("MT5 terminal state is disconnected or unknown")
            raise RuntimeError(self.blocked_reason)
        self._verify_identity()

    def account_info(self) -> Any:
        self.ensure_connected()
        info = self.mt5.account_info()
        if info is None:
            self._block("MT5 account information is unavailable")
            raise RuntimeError(self.blocked_reason)
        return info

    def health_snapshot(self, *, new_entries_enabled: bool = False) -> RuntimeHealthSnapshot:
        terminal_connected = self.connected and self._terminal_connected()
        account_matches = bool(
            self.expected_account_id
            and self.account_id == self.expected_account_id
        )
        if self.reconnecting:
            state = "RECONNECTING"
        elif self.blocked_reason:
            state = "BLOCKED"
        elif terminal_connected:
            state = "CONNECTED"
        else:
            state = "DISCONNECTED"
        return RuntimeHealthSnapshot(
            state=state,
            connected=terminal_connected,
            demo_verified=self.demo_verified,
            account_matches=account_matches,
            symbol_confirmed=self.symbol_info is not None,
            new_entries_enabled=(
                terminal_connected
                and self.demo_verified
                and account_matches
                and self.symbol_info is not None
                and new_entries_enabled
                and not self.blocked_reason
            ),
            checked_at_utc=self._utc_now(),
            blocked_reason=self.blocked_reason,
            reconnect_attempt=self.reconnect_attempt,
        )

    def block(self, reason: str) -> None:
        self._block(reason)

    def _verify_identity(self) -> None:
        info = self.mt5.account_info()
        if info is None:
            self._block("MT5 account information is unavailable")
            raise RuntimeError(self.blocked_reason)
        demo_mode = int(getattr(self.mt5, "ACCOUNT_TRADE_MODE_DEMO", 0))
        self.demo_verified = getattr(info, "trade_mode", None) == demo_mode
        if self.require_demo and not self.demo_verified:
            self._block("PAPER mode refuses a non-demo MT5 account")
            raise RuntimeError(self.blocked_reason)
        raw_account_id = getattr(info, "login", None)
        self.account_id = str(raw_account_id) if raw_account_id not in {None, ""} else None
        if self.expected_account_id and not self.account_id:
            self._block("MT5 account identity is unavailable")
            raise RuntimeError(self.blocked_reason)
        if self.expected_account_id and self.account_id != self.expected_account_id:
            self._block("MT5 account does not match the configured account")
            raise RuntimeError(self.blocked_reason)
        symbol_info = self.mt5.symbol_info(self.broker_symbol)
        if symbol_info is None:
            self._block(f"MT5 broker symbol is unavailable: {self.broker_symbol}")
            raise RuntimeError(self.blocked_reason)
        if not getattr(symbol_info, "visible", True):
            if not self.mt5.symbol_select(self.broker_symbol, True):
                self._block(f"MT5 broker symbol could not be selected: {self.broker_symbol}")
                raise RuntimeError(self.blocked_reason)
            symbol_info = self.mt5.symbol_info(self.broker_symbol)
            if symbol_info is None:
                self._block(f"MT5 broker symbol disappeared: {self.broker_symbol}")
                raise RuntimeError(self.blocked_reason)
        self.symbol_info = symbol_info

    def _terminal_connected(self) -> bool:
        try:
            return self.mt5.terminal_info() is not None
        except Exception:
            return False

    def _block(self, reason: str) -> None:
        self.blocked_reason = reason

    def _last_error(self) -> Any:
        try:
            return self.mt5.last_error()
        except Exception:
            return "unavailable"

    def _utc_now(self) -> datetime:
        current = self._now()
        if current.tzinfo is None:
            raise RuntimeError("MT5 terminal clock must include a timezone")
        return current.astimezone(timezone.utc)
