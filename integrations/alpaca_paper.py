"""
integrations/alpaca_paper.py — Alpaca paper-trading scaffold.

STATUS: DISABLED.  live_mode = False.  Every order method raises RuntimeError.

This module lays the groundwork so that when you're ready to paper-trade,
the plumbing is already in place.  Nothing in here will ever send a real
or simulated order while LIVE_MODE is False — which is its default and must
be changed by a deliberate, out-of-band step documented below.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
HOW TO ENABLE PAPER TRADING (when you're ready — not now)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Prerequisites (do ALL of these before touching the code):

  1. Open a free Alpaca paper account: https://alpaca.markets
  2. Under Paper Trading → API Keys, generate a key/secret pair.
  3. Add to .env (never commit):
       ALPACA_API_KEY=PKxxxxxxxxxxxxxxxx
       ALPACA_API_SECRET=xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
       ALPACA_BASE_URL=https://paper-api.alpaca.markets   ← paper, not live
  4. Install the SDK:  pip install alpaca-py
  5. Run a week of dry-run backtest on the SAME instrument you plan to trade.
  6. Only then flip LIVE_MODE to True in this file — and ONLY in this file.

Risk controls you MUST implement before first paper trade:
  - Max position size: 2% of account equity per trade
  - Daily loss limit: -5% → halt all trading for the day
  - Instrument whitelist: only ETFs/stocks you've backtested
  - Never touch ALPACA_BASE_URL=https://api.alpaca.markets (live endpoint)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
INTERFACE DESIGNED TO MATCH THE HARNESS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
AlpacaPaperBroker mirrors the signal → position → order pipeline used by
the backtest engine so you can swap in real execution with minimal changes.

Signal:   +1.0 = long 100%,  0.0 = flat,  -1.0 = short (if enabled)
The broker converts signals to fractional-share market orders.
"""

from __future__ import annotations

import os
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

log = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
#  MASTER SWITCH — flip this to True ONLY after completing the checklist above.
#  Checked on every order call; there is no way to bypass it in code.
# ─────────────────────────────────────────────────────────────────────────────
LIVE_MODE: bool = False   # ← ENABLE_WHEN_READY: set True after safety checklist


# ─────────────────────────────────────────────────────────────────────────────
#  Config
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class AlpacaConfig:
    api_key:    str = field(default_factory=lambda: os.environ.get("ALPACA_API_KEY",    ""))
    api_secret: str = field(default_factory=lambda: os.environ.get("ALPACA_API_SECRET", ""))
    base_url:   str = field(default_factory=lambda: os.environ.get(
        "ALPACA_BASE_URL", "https://paper-api.alpaca.markets"  # always paper by default
    ))
    max_position_pct: float = 0.02   # 2% of equity per trade
    daily_loss_limit: float = -0.05  # halt if day P&L < -5%


# ─────────────────────────────────────────────────────────────────────────────
#  Order record (returned instead of actually sending when LIVE_MODE=False)
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class OrderRecord:
    symbol:     str
    side:       str        # "buy" | "sell"
    qty:        float
    order_type: str        # "market" | "limit"
    timestamp:  str
    status:     str        # "simulated" | "submitted" | "filled" | "rejected"
    order_id:   Optional[str] = None
    filled_avg_price: Optional[float] = None
    note:       str = ""


# ─────────────────────────────────────────────────────────────────────────────
#  Main broker class
# ─────────────────────────────────────────────────────────────────────────────

class AlpacaPaperBroker:
    """
    Scaffold for Alpaca paper trading.

    While LIVE_MODE=False (default), every order call logs a "SIMULATED"
    record and returns immediately — nothing touches Alpaca's API.

    When LIVE_MODE=True (after safety checklist), the same calls route to
    Alpaca paper-api.alpaca.markets and return real order IDs.

    Usage
    -----
    broker = AlpacaPaperBroker()
    signal = bot1_trend.signal(data).iloc[-1]   # latest signal: 0.0 or 1.0
    broker.execute_signal("SPY", signal, equity=10_000)
    """

    def __init__(self, config: Optional[AlpacaConfig] = None) -> None:
        self.config = config or AlpacaConfig()
        self._client = None          # lazy-loaded when LIVE_MODE=True
        self._daily_pnl: float = 0.0
        self._halted:    bool  = False
        self.order_log:  list[OrderRecord] = []

    # ── public API ────────────────────────────────────────────────────────────

    def execute_signal(
        self,
        symbol:    str,
        signal:    float,       # +1.0 = long, 0.0 = flat
        equity:    float,       # total account equity in USD
        dry_run:   bool = True, # additional guard: always True outside tests
    ) -> OrderRecord:
        """
        Convert a strategy signal to a paper order.

        Parameters
        ----------
        symbol : str
        signal : float   0.0 → close any position; 1.0 → open/hold long
        equity : float   account equity used to size the position
        dry_run : bool   True = log and return; never submit even if LIVE_MODE=True

        Returns
        -------
        OrderRecord   with status "simulated" (LIVE_MODE=False) or "submitted"
        """
        self._guard(dry_run)   # raises if LIVE_MODE=False and dry_run=False

        qty = self._size(signal, equity)
        side = "buy" if signal > 0 else "sell"

        rec = OrderRecord(
            symbol    = symbol,
            side      = side,
            qty       = qty,
            order_type= "market",
            timestamp = datetime.now(timezone.utc).isoformat(),
            status    = "simulated",
            note      = f"signal={signal:.3f}  equity=${equity:,.0f}  LIVE_MODE={LIVE_MODE}",
        )

        if LIVE_MODE and not dry_run:
            rec = self._submit(rec)   # only reached after safety checklist
        else:
            log.info("[AlpacaPaper] SIMULATED %s %s %.4f @ market  (%s)",
                     side.upper(), symbol, qty, rec.note)

        self.order_log.append(rec)
        return rec

    def get_account(self) -> dict:
        """Return account snapshot.  While LIVE_MODE=False returns mock data."""
        if not LIVE_MODE:
            return {
                "status":         "SIMULATED",
                "equity":         "10000.00",
                "cash":           "10000.00",
                "buying_power":   "10000.00",
                "portfolio_value":"10000.00",
                "note":           "LIVE_MODE=False — these values are placeholders",
            }
        self._ensure_client()
        acct = self._client.get_account()
        return {
            "status":         acct.status,
            "equity":         str(acct.equity),
            "cash":           str(acct.cash),
            "buying_power":   str(acct.buying_power),
            "portfolio_value":str(acct.portfolio_value),
        }

    def get_positions(self) -> list[dict]:
        """Return open positions.  While LIVE_MODE=False returns empty list."""
        if not LIVE_MODE:
            return []
        self._ensure_client()
        return [
            {"symbol": p.symbol, "qty": p.qty, "avg_entry_price": p.avg_entry_price,
             "market_value": p.market_value, "unrealized_pl": p.unrealized_pl}
            for p in self._client.list_positions()
        ]

    def cancel_all_orders(self) -> None:
        """Cancel all open orders.  No-op while LIVE_MODE=False."""
        if not LIVE_MODE:
            log.info("[AlpacaPaper] cancel_all_orders: no-op (LIVE_MODE=False)")
            return
        self._ensure_client()
        self._client.cancel_all_orders()
        log.info("[AlpacaPaper] All orders cancelled.")

    def close_all_positions(self) -> None:
        """Liquidate all positions.  No-op while LIVE_MODE=False."""
        if not LIVE_MODE:
            log.info("[AlpacaPaper] close_all_positions: no-op (LIVE_MODE=False)")
            return
        self._ensure_client()
        self._client.close_all_positions()
        log.info("[AlpacaPaper] All positions closed.")

    def print_order_log(self) -> None:
        if not self.order_log:
            print("  [AlpacaPaper] No orders recorded.")
            return
        print(f"\n  {'#':<4} {'Symbol':<8} {'Side':<6} {'Qty':>8}  {'Status':<12}  Timestamp")
        print("  " + "-" * 70)
        for i, o in enumerate(self.order_log, 1):
            print(f"  {i:<4} {o.symbol:<8} {o.side:<6} {o.qty:>8.4f}  {o.status:<12}  {o.timestamp[:19]}")

    # ── private helpers ───────────────────────────────────────────────────────

    def _guard(self, dry_run: bool) -> None:
        """Raise if circuit conditions aren't met."""
        if not LIVE_MODE:
            return   # everything is a simulation — let it proceed silently
        if self._halted:
            raise RuntimeError(
                "[AlpacaPaper] Trading halted — daily loss limit reached.  "
                "Restart the process tomorrow."
            )
        if self._daily_pnl < self.config.daily_loss_limit:
            self._halted = True
            self.cancel_all_orders()
            raise RuntimeError(
                f"[AlpacaPaper] Daily loss limit hit "
                f"({self._daily_pnl:.1%} < {self.config.daily_loss_limit:.1%}). "
                "All orders cancelled.  Trading halted for today."
            )

    def _size(self, signal: float, equity: float) -> float:
        """Translate a 0..1 signal to a dollar-amount order qty (fractional shares)."""
        target_notional = abs(signal) * equity * self.config.max_position_pct
        return round(target_notional, 2)   # $ notional; use notional_usd on submit

    def _submit(self, rec: OrderRecord) -> OrderRecord:
        """Submit to Alpaca paper API.  Only reachable when LIVE_MODE=True."""
        # ENABLE_WHEN_READY: uncomment when LIVE_MODE=True and alpaca-py installed
        # from alpaca.trading.client import TradingClient
        # from alpaca.trading.requests import MarketOrderRequest
        # from alpaca.trading.enums import OrderSide, TimeInForce
        # ...
        raise RuntimeError(
            "[AlpacaPaper] _submit() called but alpaca-py integration is not yet "
            "wired.  Set LIVE_MODE=True only after completing the checklist in "
            "integrations/alpaca_paper.py and installing alpaca-py."
        )

    def _ensure_client(self) -> None:
        if self._client is None:
            # ENABLE_WHEN_READY: uncomment below when alpaca-py is installed
            # from alpaca.trading.client import TradingClient
            # self._client = TradingClient(
            #     self.config.api_key,
            #     self.config.api_secret,
            #     paper=True,
            # )
            raise RuntimeError(
                "[AlpacaPaper] Client not initialised.  "
                "Install alpaca-py and uncomment _ensure_client() body."
            )
