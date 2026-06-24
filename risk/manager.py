"""
RiskManager — circuit breakers and position sizing for paper trading.

Circuit breakers trip when:
  · Daily loss exceeds max_daily_loss_pct (default 5%)
  · Drawdown from peak exceeds max_drawdown_pct (default 15%)
  · Trade count per day exceeds max_trades_per_day (default 50)

PAPER-ONLY CONSTRAINT: live_mode is always False here.
The flag exists to make the toggle path explicit when the operator
is ready — it must be set deliberately, not accidentally.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from datetime import date
from typing import Optional


@dataclass
class CircuitBreaker:
    """Per-bot hard limits. Shared state is protected by a lock."""

    max_daily_loss_pct:  float = 0.05   # 5%  daily loss → halt
    max_drawdown_pct:    float = 0.15   # 15% drawdown from equity peak → halt
    max_position_frac:   float = 1.00   # 100% max position size (paper)
    max_trades_per_day:  int   = 50

    _peak_equity:   float          = field(default=100_000.0, repr=False)
    _daily_loss:    float          = field(default=0.0,        repr=False)
    _trades_today:  int            = field(default=0,          repr=False)
    _last_reset:    date           = field(default_factory=date.today,    repr=False)
    _tripped:       bool           = field(default=False,      repr=False)
    _trip_reason:   str            = field(default="",         repr=False)
    _lock:          threading.Lock = field(default_factory=threading.Lock, repr=False)

    def _maybe_reset_daily(self) -> None:
        today = date.today()
        if self._last_reset != today:
            self._daily_loss   = 0.0
            self._trades_today = 0
            self._last_reset   = today

    def check(self, equity: float) -> tuple[bool, str]:
        """Return (allowed, reason). Call before every paper trade attempt."""
        with self._lock:
            self._maybe_reset_daily()
            if self._tripped:
                return False, self._trip_reason

            if equity > self._peak_equity:
                self._peak_equity = equity

            dd = (self._peak_equity - equity) / max(self._peak_equity, 1)
            if dd >= self.max_drawdown_pct:
                self._tripped    = True
                self._trip_reason = f"Drawdown {dd:.1%} exceeded limit {self.max_drawdown_pct:.1%}"
                return False, self._trip_reason

            if self._daily_loss >= self.max_daily_loss_pct:
                return False, f"Daily loss {self._daily_loss:.1%} hit limit {self.max_daily_loss_pct:.1%}"

            if self._trades_today >= self.max_trades_per_day:
                return False, f"Trade count {self._trades_today} hit daily limit {self.max_trades_per_day}"

            return True, "ok"

    def record_trade(self, pnl_pct: float) -> None:
        with self._lock:
            self._maybe_reset_daily()
            if pnl_pct < 0:
                self._daily_loss += abs(pnl_pct)
            self._trades_today += 1

    def reset(self) -> None:
        """Manually reset the circuit (operator action)."""
        with self._lock:
            self._tripped     = False
            self._trip_reason = ""
            self._daily_loss  = 0.0
            self._trades_today = 0

    def status(self) -> dict:
        with self._lock:
            self._maybe_reset_daily()
            peak = self._peak_equity
            return {
                "tripped":          self._tripped,
                "trip_reason":      self._trip_reason,
                "daily_loss_pct":   round(self._daily_loss, 4),
                "trades_today":     self._trades_today,
                "limits": {
                    "max_daily_loss_pct":  self.max_daily_loss_pct,
                    "max_drawdown_pct":    self.max_drawdown_pct,
                    "max_position_frac":   self.max_position_frac,
                    "max_trades_per_day":  self.max_trades_per_day,
                },
            }


class RiskManager:
    """
    Central risk gateway — one instance per app process.

    live_mode is intentionally hard-coded False.
    To enable live trading later, set live_mode = True AND wire up a
    real broker adapter.  Both steps must be deliberate.
    """
    live_mode: bool = False  # PAPER ONLY — flip only with explicit broker wiring

    def __init__(self):
        self._breakers: dict[str, CircuitBreaker] = {}
        self._lock = threading.Lock()

    def breaker(self, bot_id: str) -> CircuitBreaker:
        with self._lock:
            if bot_id not in self._breakers:
                self._breakers[bot_id] = CircuitBreaker()
            return self._breakers[bot_id]

    def size_position(self, signal: float, equity: float,
                      bot_id: str, kelly_f: float = 0.5) -> float:
        """
        Apply fractional Kelly position sizing with circuit-breaker cap.
        Returns paper position fraction in [0, 1].
        If the circuit is open, returns 0.0 (no trade).
        """
        cb = self.breaker(bot_id)
        allowed, _ = cb.check(equity)
        if not allowed:
            return 0.0
        sized = signal * kelly_f
        return float(min(max(sized, 0.0), cb.max_position_frac))

    def all_status(self) -> dict:
        return {bid: cb.status() for bid, cb in self._breakers.items()}


# App-level singleton
risk_manager = RiskManager()
