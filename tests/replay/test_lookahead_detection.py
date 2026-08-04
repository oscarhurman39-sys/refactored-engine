from __future__ import annotations

from datetime import timedelta
from decimal import Decimal
from uuid import uuid4

import pytest

from refactored_engine.backtest.lookahead import (
    LookAheadError,
    assert_no_lookahead,
    lookahead_report,
)
from refactored_engine.config.models import AppConfig, StrategyConfig
from refactored_engine.data.synthetic import synthetic_gold_bars
from refactored_engine.domain.enums import Mode, Side
from refactored_engine.domain.models import MarketObservation, TradeProposal
from refactored_engine.strategies.base import build_strategy
from refactored_engine.strategies.cautious_gold import Bar


BARS = synthetic_gold_bars(1200, seed=3, kind="garch")


def lab_config(strategy_id: str = "mean_reversion_gold_v1") -> AppConfig:
    return AppConfig(
        mode=Mode.REPLAY,
        strategy=StrategyConfig(
            strategy_id=strategy_id,
            trend_ema_period=30,
            session_start_hour_utc=0,
            session_end_hour_utc=24,
        ),
    )


class FullSampleNormalisingStrategy:
    """The most common real look-ahead: statistics fitted on the whole dataset.

    It z-scores the current close against the mean and standard deviation of
    the *entire* series, including bars that had not happened yet at the time
    of the decision. Nothing here reads a future bar directly, which is what
    makes it dangerous — it looks like ordinary normalisation, and in a
    vectorised backtest it is a single `.mean()` call.

    It is detectable because the fitted constants change when the series is
    truncated, so decisions in the shared past move.
    """

    strategy_id = "full_sample_normalisation"
    strategy_version = "1.0"

    def __init__(self, config: StrategyConfig, series: list[Bar], threshold: float = 0.9) -> None:
        self.config = config
        self.threshold = threshold
        closes = [float(bar.close) for bar in series]
        self.mean = sum(closes) / len(closes)
        variance = sum((value - self.mean) ** 2 for value in closes) / len(closes)
        self.deviation = variance ** 0.5 or 1.0

    @property
    def required_hourly_bars(self) -> int:
        return 30

    def propose(self, hourly: list[Bar], four_hourly: list[Bar],
                market: MarketObservation) -> TradeProposal | None:
        if len(hourly) < self.required_hourly_bars:
            return None
        latest = hourly[-1]
        score = (float(latest.close) - self.mean) / self.deviation
        if abs(score) < self.threshold:
            return None
        side = Side.BUY if score < 0 else Side.SELL
        entry = market.ask if side == Side.BUY else market.bid
        distance = entry * Decimal("0.004")
        stop = entry - distance if side == Side.BUY else entry + distance
        target = entry + distance if side == Side.BUY else entry - distance
        return TradeProposal(
            proposal_id=f"proposal-{uuid4().hex}", strategy_id=self.strategy_id,
            strategy_version=self.strategy_version, instrument="XAUUSD", side=side,
            entry_style="MARKET", suggested_entry=entry, mandatory_stop=stop,
            optional_target=target, proposal_time_utc=market.event_time_utc,
            expires_at_utc=market.event_time_utc + timedelta(hours=1),
            reason_codes=["DELIBERATE_LOOKAHEAD_FOR_TESTING"],
            market_event_ids=[market.event_id, latest.event_id],
        )


def test_detector_catches_statistics_fitted_on_the_whole_dataset():
    """The test that gives the detector its value. If this ever stops failing
    the cheat, the check is decorative."""
    config = lab_config()

    report = lookahead_report(
        config, BARS, truncations=(300,),
        data_aware_factory=lambda candidate, series: FullSampleNormalisingStrategy(
            candidate.strategy, series,
        ),
    )

    assert report["clean"] is False
    assert report["compared_trades"] > 0, "the cheat must actually have traded"
    assert "not trustworthy" in report["plain_english"]


def test_honest_strategies_pass_the_same_check():
    for strategy_id in ("mean_reversion_gold_v1", "breakout_gold_v1"):
        config = lab_config(strategy_id)

        def factory(candidate, _id=strategy_id):
            return build_strategy(_id, candidate)

        report = lookahead_report(
            config, BARS, truncations=(100,), strategy_factory=factory,
        )

        assert report["clean"] is True, f"{strategy_id} unexpectedly failed"
        assert report["compared_trades"] > 0, f"{strategy_id} produced nothing to compare"


def test_assert_raises_so_a_caller_cannot_ignore_a_leak():
    config = lab_config()

    with pytest.raises(LookAheadError):
        assert_no_lookahead(
            config, BARS, truncations=(300,),
            data_aware_factory=lambda candidate, series: FullSampleNormalisingStrategy(
                candidate.strategy, series,
            ),
        )


def test_a_check_that_compared_nothing_says_so_rather_than_passing_silently():
    """Zero trades before the cut means the check proved nothing. Reporting
    that as clean would be worse than reporting nothing."""
    config = lab_config("cautious_gold_v1")

    def factory(candidate):
        return build_strategy("cautious_gold_v1", candidate)

    report = lookahead_report(
        config, BARS[:200], truncations=(60,), strategy_factory=factory,
    )

    if report["compared_trades"] == 0:
        assert report["inconclusive"] is True
        assert "proves nothing" in report["plain_english"]


def test_truncation_outside_the_data_is_rejected():
    with pytest.raises(ValueError, match="outside the available bars"):
        lookahead_report(lab_config(), BARS, truncations=(len(BARS) + 1,))
