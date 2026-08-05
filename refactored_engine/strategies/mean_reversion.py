from __future__ import annotations

from datetime import timedelta
from decimal import Decimal
from uuid import uuid4

import pandas as pd

from refactored_engine.config.models import StrategyConfig
from refactored_engine.domain.enums import Side
from refactored_engine.domain.models import MarketObservation, TradeProposal
from refactored_engine.strategies.cautious_gold import Bar


class MeanReversionGoldStrategy:
    """Deliberate structural opposite of `cautious_gold_v1`.

    Where the breakout strategy buys strength confirmed by trend, this buys
    weakness away from a mean and targets the mean itself. The contrast is the
    point: the two archetypes should win in different regimes, and the regime
    report is what reveals whether the harness can tell them apart. If both
    look profitable over the same bars, suspect the harness before believing
    either.

    Known failure mode, stated up front rather than discovered later: a
    sustained trend runs this over repeatedly, because every new extreme looks
    like a deeper reversion opportunity. There is deliberately no trend filter
    in this version so that failure shows up in the regime tables instead of
    being masked.
    """

    strategy_id = "mean_reversion_gold_v1"
    strategy_version = "1.0"

    def __init__(self, config: StrategyConfig, instrument: str = "XAUUSD") -> None:
        self.config = config
        self.instrument = instrument

    @property
    def required_hourly_bars(self) -> int:
        """Hourly bars of pure warmup. The mean is an hourly EMA here, so this
        archetype warms far faster than the four-hour trend filter."""
        return max(self.config.trend_ema_period + 1, self.config.atr_period + 1)

    def propose(self, hourly: list[Bar], four_hourly: list[Bar],
                market: MarketObservation) -> TradeProposal | None:
        if len(hourly) < self.required_hourly_bars:
            return None
        latest = hourly[-1]
        if latest.completed_at_utc > market.event_time_utc:
            raise ValueError("strategy cannot consume a bar from the future")
        hour = latest.completed_at_utc.hour
        if not self.config.session_start_hour_utc <= hour < self.config.session_end_hour_utc:
            return None

        closes = pd.Series([float(item.close) for item in hourly])
        mean = Decimal(str(
            closes.ewm(span=self.config.trend_ema_period, adjust=False).mean().iloc[-1]
        ))
        atr = self._average_true_range(hourly)
        if not self.config.minimum_atr <= atr <= self.config.maximum_atr:
            return None

        deviation = (latest.close - mean) / atr
        threshold = self.config.reversion_entry_atr_multiple
        if deviation <= -threshold:
            side, entry = Side.BUY, market.ask
        elif deviation >= threshold:
            side, entry = Side.SELL, market.bid
        else:
            return None

        distance = atr * self.config.stop_atr_multiple
        stop = entry - distance if side == Side.BUY else entry + distance
        # The mean is the archetype-true target, which gives this strategy the
        # opposite trade profile to the breakout one: frequent small wins
        # rather than rare large ones. Reject the trade when the mean is too
        # close to justify the stop instead of quietly taking poor reward.
        reward = abs(mean - entry)
        if reward < distance * self.config.reversion_minimum_reward_multiple:
            return None
        if (side == Side.BUY and mean <= entry) or (side == Side.SELL and mean >= entry):
            return None

        return TradeProposal(
            proposal_id=f"proposal-{uuid4().hex}", strategy_id=self.strategy_id,
            strategy_version=self.strategy_version, instrument=self.instrument, side=side,
            entry_style="MARKET", suggested_entry=entry, mandatory_stop=stop,
            optional_target=mean, proposal_time_utc=market.event_time_utc,
            expires_at_utc=market.event_time_utc + timedelta(hours=1),
            reason_codes=[
                "H1_MEAN_DEVIATION", "REVERSION_TARGET_IS_MEAN", "VOLATILITY_ACCEPTABLE",
            ],
            market_event_ids=[market.event_id, latest.event_id],
        )

    def _average_true_range(self, hourly: list[Bar]) -> Decimal:
        ranges: list[Decimal] = []
        for index in range(len(hourly) - self.config.atr_period, len(hourly)):
            bar = hourly[index]
            previous_close = hourly[index - 1].close
            ranges.append(max(
                bar.high - bar.low,
                abs(bar.high - previous_close),
                abs(bar.low - previous_close),
            ))
        return sum(ranges, Decimal("0")) / Decimal(len(ranges))
