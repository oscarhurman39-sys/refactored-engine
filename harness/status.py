"""
Per-strategy status store — thread-safe in-memory state for the PWA dashboard.

Each bot slot holds a live snapshot: status, current position, downsampled
equity curve (~50 points), last 5 trades, key metrics, and honesty gate
verdict.  The Flask /api/status route reads this; /api/run writes to it.

Statuses: idle → running → done | error
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field
from typing import Optional


STATUS_IDLE    = "idle"
STATUS_RUNNING = "running"
STATUS_DONE    = "done"
STATUS_ERROR   = "error"

_EQUITY_POINTS = 50  # target downsampled equity curve length


@dataclass
class _TradeRec:
    entry_date: str
    exit_date:  str
    position:   float
    pnl:        float


@dataclass
class _Entry:
    bot_id: str
    name:   str
    status: str             = STATUS_IDLE
    position: float         = 0.0
    equity_dates:  list     = field(default_factory=list)
    equity_values: list     = field(default_factory=list)
    last_trades: list       = field(default_factory=list)   # list[_TradeRec]
    pnl_pct:       float    = 0.0
    sharpe:        float    = 0.0
    cagr:          float    = 0.0
    max_drawdown:  float    = 0.0
    num_trades:    int      = 0
    win_rate:      float    = 0.0
    verdict:       str      = ""
    gate1: bool             = False
    gate2: bool             = False
    gate3: bool             = False
    gate4: bool             = False
    gate3_skipped: bool     = True
    source: str             = ""
    data_start: str         = ""
    data_end:   str         = ""
    data_bars:  int         = 0
    error:  str             = ""
    updated_at: float       = 0.0


def _safe(v: float) -> float:
    return round(v, 4) if math.isfinite(v) else 0.0


class StatusStore:
    """
    Singleton-friendly thread-safe store for all bot statuses.

    Usage in Flask routes
    ----------------------
    store.set_running(bot_id)
    try:
        result, gate = run_strategy(...)
        store.set_done(bot_id, result, gate, source)
    except Exception as exc:
        store.set_error(bot_id, str(exc))
    """

    def __init__(self) -> None:
        self._lock: threading.Lock = threading.Lock()
        self._entries: dict[str, _Entry] = {}

    # ------------------------------------------------------------------ admin

    def init_bot(self, bot_id: str, name: str) -> None:
        """Register a bot slot.  Safe to call multiple times."""
        with self._lock:
            if bot_id not in self._entries:
                self._entries[bot_id] = _Entry(bot_id=bot_id, name=name)

    # ------------------------------------------------------------------ writes

    def set_running(self, bot_id: str) -> None:
        with self._lock:
            e = self._entries.get(bot_id)
            if e:
                e.status     = STATUS_RUNNING
                e.error      = ""
                e.updated_at = time.time()

    def set_done(
        self,
        bot_id: str,
        result,             # BacktestResult
        gate_report,        # GateReport | None
        source: str,
        *,
        data_start: str = "",
        data_end: str = "",
        data_bars: int = 0,
    ) -> None:
        """Populate a bot slot from a finished BacktestResult + GateReport."""
        m   = result.metrics
        eq  = result.equity
        pos = result.positions

        # Downsample equity to ~50 points
        step  = max(1, len(eq) // _EQUITY_POINTS)
        eq_s  = eq.iloc[::step]

        # Last 5 trades
        recent: list[_TradeRec] = []
        if result.trades is not None and len(result.trades):
            for _, row in result.trades.tail(5).iterrows():
                recent.append(_TradeRec(
                    entry_date = str(row["entry_date"])[:10],
                    exit_date  = str(row["exit_date"])[:10],
                    position   = float(row["position"]),
                    pnl        = round(float(row["pnl"]), 4),
                ))

        with self._lock:
            e = self._entries.get(bot_id)
            if not e:
                return
            e.status        = STATUS_DONE
            e.position      = float(pos.iloc[-1]) if len(pos) else 0.0
            e.equity_dates  = [str(d.date()) for d in eq_s.index]
            e.equity_values = [round(float(v), 2) for v in eq_s.values]
            e.last_trades   = recent
            e.pnl_pct       = _safe(m["total_return"])
            e.sharpe        = _safe(m["sharpe"])
            e.cagr          = _safe(m["cagr"])
            e.max_drawdown  = _safe(abs(m["max_drawdown"]))
            e.num_trades    = int(m["num_trades"])
            e.win_rate      = _safe(m["win_rate"]) if math.isfinite(m.get("win_rate", float("nan"))) else 0.0
            if gate_report is not None:
                e.verdict       = gate_report.verdict
                e.gate1         = gate_report.gate1_pass
                e.gate2         = gate_report.gate2_pass
                e.gate3         = gate_report.gate3_pass
                e.gate4         = gate_report.gate4_pass
                e.gate3_skipped = gate_report.gate3_skipped
            e.source     = source
            e.data_start = data_start
            e.data_end   = data_end
            e.data_bars  = data_bars
            e.error      = ""
            e.updated_at = time.time()

    def set_error(self, bot_id: str, error: str) -> None:
        with self._lock:
            e = self._entries.get(bot_id)
            if e:
                e.status     = STATUS_ERROR
                e.error      = error[:500]
                e.updated_at = time.time()

    # ------------------------------------------------------------------ reads

    def get_all(self) -> dict:
        with self._lock:
            return {bid: _serialise(e) for bid, e in self._entries.items()}

    def get_one(self, bot_id: str) -> Optional[dict]:
        with self._lock:
            e = self._entries.get(bot_id)
            return _serialise(e) if e else None


def _serialise(e: _Entry) -> dict:
    return {
        "bot_id":   e.bot_id,
        "name":     e.name,
        "status":   e.status,
        "position": e.position,
        "equity": {
            "dates":  e.equity_dates,
            "values": e.equity_values,
        },
        "last_trades": [
            {
                "entry_date": t.entry_date,
                "exit_date":  t.exit_date,
                "position":   t.position,
                "pnl":        t.pnl,
            }
            for t in e.last_trades
        ],
        "metrics": {
            "pnl_pct":      e.pnl_pct,
            "sharpe":       e.sharpe,
            "cagr":         e.cagr,
            "max_drawdown": e.max_drawdown,
            "num_trades":   e.num_trades,
            "win_rate":     e.win_rate,
        },
        "verdict": e.verdict,
        "gates": {
            "g1": e.gate1,
            "g2": e.gate2,
            "g3": e.gate3,
            "g4": e.gate4,
            "g3_skipped": e.gate3_skipped,
        },
        "source":     e.source,
        "data_window": {
            "start": e.data_start,
            "end":   e.data_end,
            "bars":  e.data_bars,
        },
        "error":      e.error,
        "updated_at": e.updated_at,
    }
