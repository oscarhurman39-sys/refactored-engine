from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
from decimal import Decimal
from zoneinfo import ZoneInfo

from refactored_engine.domain.models import AccountSnapshot
from refactored_engine.persistence.database import Database
from refactored_engine.risk.policy import RiskDayState


class DailyRiskLedger:
    """Persists the active risk day independently of process restarts."""

    STATE_KEY = "daily_risk_state"
    TOTAL_STATE_KEY = "total_risk_state"

    def __init__(self, database: Database, timezone_name: str = "Europe/Prague",
                 reset_hour: int = 0) -> None:
        self.database = database
        self.zone = ZoneInfo(timezone_name)
        self.reset_hour = reset_hour

    def risk_day_id(self, when: datetime) -> str:
        local = when.astimezone(self.zone)
        if local.hour < self.reset_hour:
            from datetime import timedelta
            local = local - timedelta(days=1)
        return local.date().isoformat()

    def load_or_create(self, account: AccountSnapshot, when: datetime) -> RiskDayState:
        day_id = self.risk_day_id(when)
        stored = self.database.get_state(self.STATE_KEY)
        if stored and stored.get("risk_day_id") == day_id:
            state = self._decode(stored)
            total_peak = self._load_total_peak(state.peak_equity)
            if total_peak > state.peak_equity:
                state = RiskDayState(
                    starting_balance=state.starting_balance,
                    peak_equity=total_peak,
                    trades=state.trades,
                    consecutive_losses=state.consecutive_losses,
                    last_loss_at=state.last_loss_at,
                )
                self._save(day_id, state)
            return state
        prior_peak = self._load_total_peak(max(account.balance, account.equity))
        current_peak = max(prior_peak, account.balance, account.equity)
        state = RiskDayState(
            starting_balance=account.balance,
            peak_equity=current_peak,
        )
        self._save_total_peak(current_peak)
        self._save(day_id, state)
        self.database.append(
            "risk_day_started", f"risk-day-{day_id}",
            {"risk_day_id": day_id, **self._encode(state)}, when.astimezone(timezone.utc),
        )
        return state

    def record_trade_result(self, account: AccountSnapshot, when: datetime,
                            net_profit_loss: Decimal) -> RiskDayState:
        """Backward-compatible combined entry/outcome recorder.

        New runtimes call :meth:`record_entry` when exposure is created and
        :meth:`record_outcome` when it closes.  Keeping this wrapper avoids
        changing older callers atomically while still making both operations
        idempotent.
        """
        token = f"legacy-{when.astimezone(timezone.utc).isoformat()}"
        self.record_entry(account, when, token)
        return self.record_outcome(account, when, net_profit_loss, token)

    def record_entry(self, account: AccountSnapshot, when: datetime,
                     entry_id: str) -> RiskDayState:
        if not entry_id:
            raise ValueError("entry_id is required")
        day_id = self.risk_day_id(when)
        current = self.load_or_create(account, when)
        stored = self.database.get_state(self.STATE_KEY) or {}
        entry_ids = list(stored.get("entry_ids", []))
        if entry_id in entry_ids:
            return current
        state = RiskDayState(
            starting_balance=current.starting_balance,
            peak_equity=max(current.peak_equity, account.equity),
            trades=current.trades + 1,
            consecutive_losses=current.consecutive_losses,
            last_loss_at=current.last_loss_at,
        )
        entry_ids.append(entry_id)
        self._save_total_peak(state.peak_equity)
        self._save(day_id, state, entry_ids=entry_ids)
        self.database.append(
            "risk_day_entry", f"risk-entry-{day_id}-{entry_id}",
            {"risk_day_id": day_id, "entry_id": entry_id, **self._encode(state)},
            when.astimezone(timezone.utc),
        )
        return state

    def record_outcome(self, account: AccountSnapshot, when: datetime,
                       net_profit_loss: Decimal, outcome_id: str) -> RiskDayState:
        if not outcome_id:
            raise ValueError("outcome_id is required")
        day_id = self.risk_day_id(when)
        current = self.load_or_create(account, when)
        stored = self.database.get_state(self.STATE_KEY) or {}
        outcome_ids = list(stored.get("outcome_ids", []))
        if outcome_id in outcome_ids:
            return current
        state = RiskDayState(
            starting_balance=current.starting_balance,
            peak_equity=max(current.peak_equity, account.equity),
            trades=current.trades,
            consecutive_losses=(
                current.consecutive_losses + 1 if net_profit_loss < 0 else 0
            ),
            last_loss_at=(
                when.astimezone(timezone.utc)
                if net_profit_loss < 0 else current.last_loss_at
            ),
        )
        outcome_ids.append(outcome_id)
        self._save_total_peak(state.peak_equity)
        self._save(day_id, state, outcome_ids=outcome_ids)
        self.database.append(
            "risk_day_outcome", f"risk-outcome-{day_id}-{outcome_id}",
            {
                "risk_day_id": day_id,
                "outcome_id": outcome_id,
                "net_profit_loss": str(net_profit_loss),
                **self._encode(state),
            },
            when.astimezone(timezone.utc),
        )
        return state

    def update_peak(self, account: AccountSnapshot, when: datetime) -> RiskDayState:
        day_id = self.risk_day_id(when)
        current = self.load_or_create(account, when)
        if account.equity <= current.peak_equity:
            return current
        state = RiskDayState(
            starting_balance=current.starting_balance, peak_equity=account.equity,
            trades=current.trades, consecutive_losses=current.consecutive_losses,
            last_loss_at=current.last_loss_at,
        )
        self._save_total_peak(state.peak_equity)
        self._save(day_id, state)
        return state

    def _load_total_peak(self, fallback: Decimal) -> Decimal:
        stored = self.database.get_state(self.TOTAL_STATE_KEY)
        if not stored:
            self._save_total_peak(fallback)
            return fallback
        return Decimal(str(stored["peak_equity"]))

    def _save_total_peak(self, peak: Decimal) -> None:
        stored = self.database.get_state(self.TOTAL_STATE_KEY)
        prior = Decimal(str(stored["peak_equity"])) if stored else Decimal("0")
        if peak > prior:
            self.database.put_state(self.TOTAL_STATE_KEY, {"peak_equity": str(peak)})

    def _save(self, day_id: str, state: RiskDayState, **metadata: object) -> None:
        prior = self.database.get_state(self.STATE_KEY) or {}
        preserved = (
            {
                "entry_ids": list(prior.get("entry_ids", [])),
                "outcome_ids": list(prior.get("outcome_ids", [])),
            }
            if prior.get("risk_day_id") == day_id
            else {"entry_ids": [], "outcome_ids": []}
        )
        preserved.update(metadata)
        self.database.put_state(
            self.STATE_KEY,
            {"risk_day_id": day_id, **self._encode(state), **preserved},
        )

    @staticmethod
    def _encode(state: RiskDayState) -> dict[str, object]:
        return {
            "starting_balance": str(state.starting_balance),
            "peak_equity": str(state.peak_equity),
            "trades": state.trades,
            "consecutive_losses": state.consecutive_losses,
            "last_loss_at": state.last_loss_at.isoformat() if state.last_loss_at else None,
        }

    @staticmethod
    def _decode(payload: dict[str, object]) -> RiskDayState:
        loss_time = payload.get("last_loss_at")
        return RiskDayState(
            starting_balance=Decimal(str(payload["starting_balance"])),
            peak_equity=Decimal(str(payload["peak_equity"])),
            trades=int(payload.get("trades", 0)),
            consecutive_losses=int(payload.get("consecutive_losses", 0)),
            last_loss_at=datetime.fromisoformat(str(loss_time)) if loss_time else None,
        )
