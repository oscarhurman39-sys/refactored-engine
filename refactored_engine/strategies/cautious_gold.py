from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal
from uuid import uuid4

import pandas as pd

from refactored_engine.config.models import StrategyConfig
from refactored_engine.domain.enums import Side
from refactored_engine.domain.models import MarketObservation, TradeProposal


@dataclass(frozen=True)
class Bar:
    event_id: str
    completed_at_utc: datetime
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal


class CautiousGoldStrategy:
    strategy_id = "cautious_gold_v1"
    strategy_version = "1.0"

    def __init__(self, config: StrategyConfig, instrument: str = "XAUUSD") -> None:
        self.config = config
        self.instrument = instrument

    @property
    def required_hourly_bars(self) -> int:
        """Hourly bars of pure warmup before a proposal can be trusted.

        The four-hour trend filter dominates: it needs `trend_ema_period`
        completed four-hour bars, each aggregated from four hourly bars. A
        replay needs this many bars plus at least one more to act on.
        """
        return max(
            self.config.trend_ema_period * 4,
            self.config.breakout_period + 1,
            self.config.atr_period + 1,
        )

    def propose(self, hourly: list[Bar], four_hourly: list[Bar],
                market: MarketObservation) -> TradeProposal | None:
        minimum_hourly = max(self.config.breakout_period + 1, self.config.atr_period + 1)
        if len(hourly) < minimum_hourly or len(four_hourly) < self.config.trend_ema_period:
            return None
        latest = hourly[-1]
        if latest.completed_at_utc > market.event_time_utc:
            raise ValueError("strategy cannot consume a bar from the future")
        hour = latest.completed_at_utc.hour
        if not self.config.session_start_hour_utc <= hour < self.config.session_end_hour_utc:
            return None

        h4_closes = pd.Series([float(item.close) for item in four_hourly])
        ema = Decimal(str(h4_closes.ewm(span=self.config.trend_ema_period, adjust=False).mean().iloc[-1]))
        previous = hourly[-(self.config.breakout_period + 1):-1]
        prior_high = max(item.high for item in previous)
        prior_low = min(item.low for item in previous)
        ranges: list[Decimal] = []
        for index in range(len(hourly) - self.config.atr_period, len(hourly)):
            bar = hourly[index]
            previous_close = hourly[index - 1].close
            ranges.append(max(bar.high - bar.low, abs(bar.high - previous_close), abs(bar.low - previous_close)))
        atr = sum(ranges, Decimal("0")) / Decimal(len(ranges))
        if not self.config.minimum_atr <= atr <= self.config.maximum_atr:
            return None

        side: Side | None = None
        entry = market.ask
        if latest.close > prior_high and latest.close > ema:
            side = Side.BUY
            entry = market.ask
        elif latest.close < prior_low and latest.close < ema:
            side = Side.SELL
            entry = market.bid
        if side is None:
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
            reason_codes=["H4_TREND_CONFIRMED", "H1_BREAKOUT", "VOLATILITY_ACCEPTABLE"],
            market_event_ids=[market.event_id, latest.event_id],
        )
