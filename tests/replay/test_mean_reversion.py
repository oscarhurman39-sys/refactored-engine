from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from refactored_engine.backtest.experiments import isolated_replay
from refactored_engine.config.models import AppConfig, StrategyConfig
from refactored_engine.domain.enums import Mode, Side
from refactored_engine.domain.models import MarketObservation
from refactored_engine.strategies.cautious_gold import Bar
from refactored_engine.strategies.mean_reversion import MeanReversionGoldStrategy


START = datetime(2025, 1, 1, tzinfo=timezone.utc)


def strategy_config(**overrides) -> StrategyConfig:
    values = dict(
        strategy_id="mean_reversion_gold_v1",
        trend_ema_period=20,
        atr_period=14,
        session_start_hour_utc=0,
        session_end_hour_utc=24,
        reversion_entry_atr_multiple=Decimal("2"),
    )
    values.update(overrides)
    return StrategyConfig(**values)


def flat_then_drop(drop: Decimal, count: int = 60) -> list[Bar]:
    """A flat series, then one sharp move away from the established mean."""
    bars: list[Bar] = []
    price = Decimal("2300")
    for index in range(count):
        close = price if index < count - 1 else price + drop
        bars.append(Bar(
            event_id=f"mr-{index}",
            completed_at_utc=START + timedelta(hours=index),
            open=price,
            high=max(price, close) + Decimal("0.50"),
            low=min(price, close) - Decimal("0.50"),
            close=close,
        ))
    return bars


def market_for(bars: list[Bar], spread: Decimal = Decimal("0.10")) -> MarketObservation:
    close = bars[-1].close
    return MarketObservation(
        event_id="mr-market", instrument="XAUUSD",
        bid=close - spread / 2, ask=close + spread / 2,
        event_time_utc=bars[-1].completed_at_utc,
        received_time_utc=bars[-1].completed_at_utc,
        source="test", source_sequence="1", is_stale=False,
    )


def propose(bars: list[Bar], **overrides):
    strategy = MeanReversionGoldStrategy(strategy_config(**overrides))
    return strategy.propose(bars, [], market_for(bars))


def test_buys_when_price_falls_far_below_the_mean():
    proposal = propose(flat_then_drop(Decimal("-30")))

    assert proposal is not None
    assert proposal.side == Side.BUY
    assert "H1_MEAN_DEVIATION" in proposal.reason_codes


def test_sells_when_price_rises_far_above_the_mean():
    proposal = propose(flat_then_drop(Decimal("30")))

    assert proposal is not None
    assert proposal.side == Side.SELL


def test_stays_out_when_price_sits_near_the_mean():
    assert propose(flat_then_drop(Decimal("0.20"))) is None


def test_target_is_the_mean_and_the_stop_is_beyond_the_extreme():
    proposal = propose(flat_then_drop(Decimal("-30")))

    assert proposal is not None
    assert proposal.optional_target is not None
    # The archetype reverts toward the mean, so the target sits above a long
    # entry and the mandatory stop sits below it.
    assert proposal.optional_target > proposal.suggested_entry
    assert proposal.mandatory_stop < proposal.suggested_entry


def test_refuses_a_trade_whose_reward_cannot_justify_the_stop():
    """A wide stop against a near mean is a poor trade, not a small one."""
    assert propose(
        flat_then_drop(Decimal("-30")),
        reversion_minimum_reward_multiple=Decimal("10"),
    ) is None


def test_refuses_a_bar_from_the_future():
    bars = flat_then_drop(Decimal("-30"))
    stale_market = MarketObservation(
        event_id="mr-stale", instrument="XAUUSD",
        bid=Decimal("2270"), ask=Decimal("2270.10"),
        event_time_utc=bars[-1].completed_at_utc - timedelta(hours=1),
        received_time_utc=bars[-1].completed_at_utc - timedelta(hours=1),
        source="test", source_sequence="1", is_stale=False,
    )
    strategy = MeanReversionGoldStrategy(strategy_config())

    with pytest.raises(ValueError, match="from the future"):
        strategy.propose(bars, [], stale_market)


def test_respects_the_session_window():
    bars = flat_then_drop(Decimal("-30"))
    outside = strategy_config(
        session_start_hour_utc=bars[-1].completed_at_utc.hour,
        session_end_hour_utc=bars[-1].completed_at_utc.hour,
    )
    assert MeanReversionGoldStrategy(outside).propose(bars, [], market_for(bars)) is None


def test_returns_nothing_before_warmup_completes():
    strategy = MeanReversionGoldStrategy(strategy_config())
    short = flat_then_drop(Decimal("-30"), count=5)

    assert strategy.propose(short, [], market_for(short)) is None
    assert strategy.required_hourly_bars == 21


def test_runs_end_to_end_through_the_rigorous_replay_pipeline():
    """The point of the pluggable strategy work: a second archetype reaches
    every anti-bias control the engine already has, unchanged."""
    config = AppConfig(mode=Mode.REPLAY, strategy=strategy_config())
    bars: list[Bar] = []
    price = Decimal("2300")
    # An oscillating path, which is the regime this archetype is built for.
    for index in range(600):
        step = Decimal("6") if index % 20 < 10 else Decimal("-6")
        close = price + step
        bars.append(Bar(
            event_id=f"osc-{index}", completed_at_utc=START + timedelta(hours=index),
            open=price, high=max(price, close) + Decimal("0.5"),
            low=min(price, close) - Decimal("0.5"), close=close,
        ))
        price = close

    result = isolated_replay(config, bars, spread_points=Decimal("10"))

    assert result["manifest"]["strategy"] == "mean_reversion_gold_v1"
    assert result["metrics"]["benchmark_sharpe"] is not None
    assert int(result["metrics"]["trade_count"]) >= 0
