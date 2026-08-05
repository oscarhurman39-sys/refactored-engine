from __future__ import annotations

from datetime import timedelta
from decimal import Decimal
from uuid import uuid4

import pandas as pd

from refactored_engine.config.models import StrategyConfig
from refactored_engine.domain.enums import Side
from refactored_engine.domain.models import MarketObservation, TradeProposal
from refactored_engine.strategies.cautious_gold import Bar


class TrendFollowingStrategy:
    """One half of `cautious_gold_v1`: the four-hour trend filter, alone.

    `cautious_gold_v1` requires a breakout *and* trend agreement, so it is
    impossible to tell from its results which half carries the work. This is
    the trend half with the breakout removed: it takes a position in the
    direction of the four-hour EMA when price crosses it, and nothing else.
    Running it beside `breakout_gold_v1` and the conjunction is the ablation
    that answers the question.

    Known failure mode: whipsaws. In a range, price crosses the mean
    repeatedly and every crossing looks like a new trend.
    """

    strategy_id = "trend_gold_v1"
    strategy_version = "1.0"

    def __init__(self, config: StrategyConfig, instrument: str = "XAUUSD") -> None:
        self.config = config
        self.instrument = instrument

    @property
    def required_hourly_bars(self) -> int:
        return max(self.config.trend_ema_period * 4, self.config.atr_period + 1)

    def propose(self, hourly: list[Bar], four_hourly: list[Bar],
                market: MarketObservation) -> TradeProposal | None:
        if len(four_hourly) < self.config.trend_ema_period + 1:
            return None
        if len(hourly) < self.config.atr_period + 1:
            return None
        latest = hourly[-1]
        if latest.completed_at_utc > market.event_time_utc:
            raise ValueError("strategy cannot consume a bar from the future")
        hour = latest.completed_at_utc.hour
        if not self.config.session_start_hour_utc <= hour < self.config.session_end_hour_utc:
            return None

        closes = pd.Series([float(item.close) for item in four_hourly])
        ema_series = closes.ewm(span=self.config.trend_ema_period, adjust=False).mean()
        ema = Decimal(str(ema_series.iloc[-1]))
        previous_ema = Decimal(str(ema_series.iloc[-2]))
        previous_close = four_hourly[-2].close
        current_close = four_hourly[-1].close

        atr = _average_true_range(hourly, self.config.atr_period)
        if not self.config.minimum_atr <= atr <= self.config.maximum_atr:
            return None

        # A completed cross of the four-hour mean, not merely being above it,
        # so the entry is an event rather than a standing condition.
        crossed_up = previous_close <= previous_ema and current_close > ema
        crossed_down = previous_close >= previous_ema and current_close < ema
        if crossed_up:
            side, entry = Side.BUY, market.ask
        elif crossed_down:
            side, entry = Side.SELL, market.bid
        else:
            return None

        distance = atr * self.config.stop_atr_multiple
        stop = entry - distance if side == Side.BUY else entry + distance
        target_distance = distance * self.config.target_risk_multiple
        target = entry + target_distance if side == Side.BUY else entry - target_distance
        return TradeProposal(
            proposal_id=f"proposal-{uuid4().hex}", strategy_id=self.strategy_id,
            strategy_version=self.strategy_version, instrument=self.instrument, side=side,
            entry_style="MARKET", suggested_entry=entry, mandatory_stop=stop,
            optional_target=target, proposal_time_utc=market.event_time_utc,
            expires_at_utc=market.event_time_utc + timedelta(hours=1),
            reason_codes=["H4_TREND_CROSS", "VOLATILITY_ACCEPTABLE"],
            market_event_ids=[market.event_id, latest.event_id],
        )


class BreakoutStrategy:
    """The other half of `cautious_gold_v1`: the hourly breakout, alone.

    No trend filter. It buys a break of the recent high and sells a break of
    the recent low, which is what the conjunction does minus the permission
    slip from the four-hour EMA.

    Known failure mode: false breaks. In a range, every probe of the boundary
    triggers an entry that immediately reverses, and the ATR band is the only
    thing standing between this and constant churn.
    """

    strategy_id = "breakout_gold_v1"
    strategy_version = "1.0"

    def __init__(self, config: StrategyConfig, instrument: str = "XAUUSD") -> None:
        self.config = config
        self.instrument = instrument

    @property
    def required_hourly_bars(self) -> int:
        return max(self.config.breakout_period + 1, self.config.atr_period + 1)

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

        previous = hourly[-(self.config.breakout_period + 1):-1]
        prior_high = max(item.high for item in previous)
        prior_low = min(item.low for item in previous)
        atr = _average_true_range(hourly, self.config.atr_period)
        if not self.config.minimum_atr <= atr <= self.config.maximum_atr:
            return None

        if latest.close > prior_high:
            side, entry = Side.BUY, market.ask
        elif latest.close < prior_low:
            side, entry = Side.SELL, market.bid
        else:
            return None

        distance = atr * self.config.stop_atr_multiple
        stop = entry - distance if side == Side.BUY else entry + distance
        target_distance = distance * self.config.target_risk_multiple
        target = entry + target_distance if side == Side.BUY else entry - target_distance
        return TradeProposal(
            proposal_id=f"proposal-{uuid4().hex}", strategy_id=self.strategy_id,
            strategy_version=self.strategy_version, instrument=self.instrument, side=side,
            entry_style="MARKET", suggested_entry=entry, mandatory_stop=stop,
            optional_target=target, proposal_time_utc=market.event_time_utc,
            expires_at_utc=market.event_time_utc + timedelta(hours=1),
            reason_codes=["H1_BREAKOUT", "VOLATILITY_ACCEPTABLE"],
            market_event_ids=[market.event_id, latest.event_id],
        )


def _average_true_range(hourly: list[Bar], period: int) -> Decimal:
    ranges: list[Decimal] = []
    for index in range(len(hourly) - period, len(hourly)):
        bar = hourly[index]
        previous_close = hourly[index - 1].close
        ranges.append(max(
            bar.high - bar.low,
            abs(bar.high - previous_close),
            abs(bar.low - previous_close),
        ))
    return sum(ranges, Decimal("0")) / Decimal(len(ranges))
