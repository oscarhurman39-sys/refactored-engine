from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal

from refactored_engine.config.models import RiskConfig


@dataclass(frozen=True)
class RiskDayState:
    starting_balance: Decimal
    peak_equity: Decimal
    trades: int = 0
    consecutive_losses: int = 0
    last_loss_at: datetime | None = None


def effective_day_result(closed: Decimal, floating: Decimal,
                         commission: Decimal, swap: Decimal) -> Decimal:
    return closed + floating + commission + swap


def daily_limit_reached(state: RiskDayState, result: Decimal, config: RiskConfig) -> bool:
    limit = state.starting_balance * config.internal_daily_loss_limit_pct / Decimal("100")
    return result <= -limit


def total_drawdown_reached(state: RiskDayState, equity: Decimal, config: RiskConfig) -> bool:
    limit = state.peak_equity * config.internal_total_drawdown_limit_pct / Decimal("100")
    return state.peak_equity - equity >= limit
