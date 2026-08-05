from __future__ import annotations

from datetime import timedelta
from decimal import Decimal
from uuid import uuid4

from refactored_engine.config.models import StrategyConfig
from refactored_engine.domain.enums import Side
from refactored_engine.domain.models import MarketObservation, TradeProposal
from refactored_engine.strategies.cautious_gold import Bar


class AlwaysLongStrategy:
    """Harness validation only. Never a trading candidate.

    This exists to answer one question about the plumbing rather than about a
    market: does a position held from the first bar to the last reproduce the
    instrument's own price move, net of the costs the engine claims to model?
    If it does not, every result the engine produces is suspect and no
    strategy comparison means anything.

    It proposes a single long entry with a stop far enough away that it cannot
    trigger and no target, so the position survives to the end of the replay.
    Because it carries no signal it must never be registered in a PAPER or
    LIVE profile; `refactored_engine.backtest.harness_validation` is its only
    intended caller.
    """

    strategy_id = "always_long_validation"
    strategy_version = "1.0"

    def __init__(
        self,
        config: StrategyConfig,
        instrument: str = "XAUUSD",
        stop_distance: Decimal = Decimal("40"),
    ) -> None:
        """`stop_distance` must stay inside `risk.maximum_stop_distance_points`
        or the risk layer rejects every proposal and the validation silently
        measures nothing. It must also be wider than the price path being
        tested, so the position is never stopped out."""
        self.config = config
        self.instrument = instrument
        self.stop_distance = stop_distance
        self._proposed = False

    @property
    def required_hourly_bars(self) -> int:
        """No indicator to warm; one prior bar is enough to have a close."""
        return 1

    def propose(self, hourly: list[Bar], four_hourly: list[Bar],
                market: MarketObservation) -> TradeProposal | None:
        if self._proposed or not hourly:
            return None
        latest = hourly[-1]
        if latest.completed_at_utc > market.event_time_utc:
            raise ValueError("strategy cannot consume a bar from the future")
        self._proposed = True
        entry = market.ask
        return TradeProposal(
            proposal_id=f"proposal-{uuid4().hex}", strategy_id=self.strategy_id,
            strategy_version=self.strategy_version, instrument=self.instrument, side=Side.BUY,
            entry_style="MARKET", suggested_entry=entry,
            mandatory_stop=entry - self.stop_distance,
            optional_target=None, proposal_time_utc=market.event_time_utc,
            expires_at_utc=market.event_time_utc + timedelta(hours=1),
            reason_codes=["HARNESS_VALIDATION_ONLY"],
            market_event_ids=[market.event_id, latest.event_id],
        )
