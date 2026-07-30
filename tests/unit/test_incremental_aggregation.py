from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from refactored_engine.data.historical import (
    IncrementalAggregator,
    aggregate_completed,
)
from refactored_engine.strategies.cautious_gold import Bar


START = datetime(2025, 1, 1, tzinfo=timezone.utc)


def sample_bars(count: int) -> list[Bar]:
    bars: list[Bar] = []
    price = Decimal("2300")
    for index in range(count):
        close = price + (Decimal("3") if index % 7 < 4 else Decimal("-2"))
        bars.append(Bar(
            event_id=f"agg-{index}",
            completed_at_utc=START + timedelta(hours=index),
            open=price,
            high=max(price, close) + Decimal("0.4"),
            low=min(price, close) - Decimal("0.6"),
            close=close,
        ))
        price = close
    return bars


def test_incremental_matches_batch_for_every_growing_prefix():
    """The optimisation is only safe if it is indistinguishable from the batch
    function at every step, including the partial groups it must not emit."""
    bars = sample_bars(103)
    aggregator = IncrementalAggregator(4)

    for length in range(len(bars) + 1):
        assert aggregator.extend(bars[:length]) == aggregate_completed(bars[:length], 4)


def test_trailing_incomplete_group_is_never_emitted():
    bars = sample_bars(11)
    aggregator = IncrementalAggregator(4)

    aggregated = aggregator.extend(bars)

    assert len(aggregated) == 2
    assert aggregated[-1].completed_at_utc == bars[7].completed_at_utc


def test_aggregated_bar_spans_the_whole_group():
    bars = sample_bars(4)
    aggregated = IncrementalAggregator(4).extend(bars)

    assert aggregated[0].open == bars[0].open
    assert aggregated[0].close == bars[-1].close
    assert aggregated[0].high == max(item.high for item in bars)
    assert aggregated[0].low == min(item.low for item in bars)


def test_a_shrinking_prefix_is_rejected_rather_than_silently_wrong():
    """The aggregator caches consumed bars, so a caller that rewinds would get
    stale aggregates. Fail loudly instead."""
    bars = sample_bars(20)
    aggregator = IncrementalAggregator(4)
    aggregator.extend(bars)

    with pytest.raises(ValueError, match="growing prefix"):
        aggregator.extend(bars[:8])


def test_window_must_be_at_least_one_bar():
    with pytest.raises(ValueError, match="at least one bar"):
        IncrementalAggregator(0)


def test_repeated_extension_without_new_bars_is_stable():
    bars = sample_bars(12)
    aggregator = IncrementalAggregator(4)

    first = list(aggregator.extend(bars))
    second = list(aggregator.extend(bars))

    assert first == second
