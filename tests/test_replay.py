"""
Replay tests.

Replay is where the OSINT premise becomes falsifiable, so its look-ahead
discipline has to be airtight: if an event can reach back and trade the bar
it happened on, every result the replay produces is inflated.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pandas as pd
import pytest

from engine.data import synthetic_ohlcv
from engine.harness import ZERO_COST, buy_and_hold, run_backtest
from engine.osint.gates import GateConfig
from engine.osint.replay import build_market_context, replay_events
from engine.osint.schema import AssetClass, OsintEvent

FIVE_ORIGINS = ("news", "military", "siren", "keyword_velocity", "official")


@pytest.fixture
def bars() -> pd.DataFrame:
    return synthetic_ohlcv(bars=400, seed=23, start="2022-01-03")


def event_at(index_ts: pd.Timestamp, event_id: str = "e1", **overrides) -> OsintEvent:
    kwargs = {
        "event_id": event_id,
        # Events land mid-session; the bar index is daily and tz-naive.
        "timestamp": index_ts.to_pydatetime().replace(hour=15, tzinfo=UTC),
        "headline": "Event",
        "origins": FIVE_ORIGINS,
        "severity": 0.9,
    }
    kwargs.update(overrides)
    return OsintEvent(**kwargs)


# --------------------------------------------------------------------------
# Market context
# --------------------------------------------------------------------------


def test_context_uses_only_bars_at_or_before_the_event(bars):
    as_of = bars.index[100].to_pydatetime().replace(tzinfo=UTC)
    context = build_market_context(bars, as_of, "SPY", AssetClass.EQUITY)

    assert context is not None
    assert context.price == pytest.approx(float(bars["Close"].iloc[100]))

    # Truncating the future must not change the answer.
    truncated = build_market_context(bars.iloc[:101], as_of, "SPY", AssetClass.EQUITY)
    assert truncated is not None
    assert truncated.price == context.price
    assert truncated.atr == pytest.approx(context.atr)


def test_context_is_none_before_atr_warm_up(bars):
    as_of = bars.index[5].to_pydatetime().replace(tzinfo=UTC)
    assert build_market_context(bars, as_of, "SPY", AssetClass.EQUITY) is None


def test_context_is_none_on_empty_bars():
    assert (
        build_market_context(
            pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"]),
            datetime(2024, 1, 1, tzinfo=UTC),
            "SPY",
            AssetClass.EQUITY,
        )
        is None
    )


# --------------------------------------------------------------------------
# Look-ahead
# --------------------------------------------------------------------------


def test_position_starts_on_the_bar_after_the_event(bars):
    idx = 200
    result = replay_events(
        bars, [event_at(bars.index[idx])], "SPY", AssetClass.EQUITY, hold_bars=3
    )

    assert result.accepted == 1
    # Nothing on or before the event bar...
    assert result.positions.iloc[: idx + 1].eq(0.0).all()
    # ...and exposure on the following bars only.
    assert result.positions.iloc[idx + 1] == 1.0
    assert result.positions.iloc[idx + 3] == 1.0
    assert result.positions.iloc[idx + 4] == 0.0


def test_replay_positions_need_no_further_lag(bars):
    """
    Replay bakes the one-bar delay in via searchsorted, so the harness must be
    called with lag=0. Double-lagging would understate the strategy; not
    lagging at all in replay would overstate it. This pins the convention.
    """
    idx = 150
    result = replay_events(
        bars, [event_at(bars.index[idx])], "SPY", AssetClass.EQUITY, hold_bars=2
    )
    entry_positions = result.positions.to_numpy().nonzero()[0]
    assert entry_positions[0] == idx + 1


def test_event_after_the_last_bar_produces_no_position(bars):
    late = bars.index[-1].to_pydatetime().replace(hour=23, tzinfo=UTC)
    result = replay_events(
        bars, [event_at(bars.index[-1], timestamp=late)], "SPY", AssetClass.EQUITY
    )
    assert result.positions.eq(0.0).all()


# --------------------------------------------------------------------------
# Gate integration
# --------------------------------------------------------------------------


def test_uncorroborated_events_never_reach_the_book(bars):
    events = [
        event_at(bars.index[i], event_id=f"e{i}", origins=("news",)) for i in (100, 150, 200)
    ]
    result = replay_events(bars, events, "SPY", AssetClass.EQUITY)

    assert result.accepted == 0
    assert result.rejected == 3
    assert result.rejection_reasons == {"corroboration": 3}
    assert result.positions.eq(0.0).all()


def test_rejection_reasons_are_tallied(bars):
    events = [
        event_at(bars.index[100], event_id="ok"),
        event_at(bars.index[110], event_id="thin", origins=("news", "military")),
        event_at(bars.index[120], event_id="thin2", origins=()),
    ]
    result = replay_events(bars, events, "SPY", AssetClass.EQUITY)
    assert result.accepted == 1
    assert result.rejection_reasons["corroboration"] == 2


def test_daily_budget_applies_across_the_replay(bars):
    """Ten events on the same day must not become ten positions."""
    day = bars.index[200]
    # 15:00-15:45 UTC is 10:00-10:45 New York, inside regular trading hours,
    # so the session gate passes and the budget gate is what is under test.
    events = [
        OsintEvent(
            event_id=f"burst-{i}",
            timestamp=day.to_pydatetime().replace(hour=15, minute=i * 5, tzinfo=UTC),
            headline="Burst",
            origins=FIVE_ORIGINS,
            severity=0.9,
        )
        for i in range(10)
    ]
    result = replay_events(
        bars, events, "SPY", AssetClass.EQUITY, config=GateConfig(max_signals_per_day=3)
    )
    assert result.accepted == 3
    assert result.queued == 0
    assert result.rejection_reasons.get("budget") == 7


def test_premarket_events_queue_to_the_open(bars):
    """An 06:00 New York headline is not a 06:00 New York fill."""
    day = bars.index[200]
    premarket = OsintEvent(
        event_id="dawn",
        timestamp=day.to_pydatetime().replace(hour=11, tzinfo=UTC),  # 06:00 NY
        headline="Overnight escalation",
        origins=FIVE_ORIGINS,
        severity=0.9,
    )
    result = replay_events(bars, [premarket], "SPY", AssetClass.EQUITY, hold_bars=2)

    assert result.queued == 1
    assert result.accepted == 0
    assert result.positions.sum() > 0  # still traded, just later


def test_events_are_processed_in_time_order_regardless_of_input_order(bars):
    a = event_at(bars.index[100], event_id="a")
    b = event_at(bars.index[200], event_id="b")

    forward = replay_events(bars, [a, b], "SPY", AssetClass.EQUITY, hold_bars=2)
    reversed_ = replay_events(bars, [b, a], "SPY", AssetClass.EQUITY, hold_bars=2)

    pd.testing.assert_series_equal(forward.positions, reversed_.positions)


# --------------------------------------------------------------------------
# End to end through the harness
# --------------------------------------------------------------------------


def test_replay_result_runs_through_the_standard_harness(bars):
    events = [event_at(bars.index[i], event_id=f"e{i}") for i in (60, 120, 180, 240, 300)]
    result = replay_events(bars, events, "SPY", AssetClass.EQUITY, hold_bars=5)

    backtest = run_backtest(bars["Close"], result.positions, lag=0)
    benchmark = buy_and_hold(bars["Close"])

    # The comparison that matters is against buy-and-hold, and the harness
    # must produce a real, finite answer for both sides.
    assert backtest.metrics.num_trades == result.accepted
    assert backtest.metrics.exposure > 0
    assert pd.notna(backtest.metrics.sharpe)
    assert pd.notna(benchmark.metrics.sharpe)


def test_a_strategy_that_never_trades_cannot_beat_the_benchmark(bars):
    """Sanity: zero accepted signals must give exactly zero return, not noise."""
    events = [event_at(bars.index[100], origins=("news",))]
    result = replay_events(bars, events, "SPY", AssetClass.EQUITY)
    backtest = run_backtest(bars["Close"], result.positions, costs=ZERO_COST, lag=0)
    assert backtest.metrics.total_return == pytest.approx(0.0, abs=1e-12)
