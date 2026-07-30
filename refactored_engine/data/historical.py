from __future__ import annotations

from datetime import timezone
from decimal import Decimal
from pathlib import Path

import pandas as pd

from refactored_engine.strategies.cautious_gold import Bar


REQUIRED_COLUMNS = {"timestamp", "open", "high", "low", "close"}


def load_hourly_csv(path: str | Path) -> list[Bar]:
    frame = pd.read_csv(path)
    missing = REQUIRED_COLUMNS - set(frame.columns.str.lower())
    if missing:
        raise ValueError(f"Historical CSV is missing columns: {sorted(missing)}")
    frame.columns = [column.lower() for column in frame.columns]
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, errors="raise")
    frame = frame.sort_values("timestamp")
    if frame["timestamp"].duplicated().any():
        raise ValueError("Historical CSV contains duplicate timestamps")
    bars: list[Bar] = []
    for index, row in frame.iterrows():
        opened = Decimal(str(row["open"]))
        high = Decimal(str(row["high"]))
        low = Decimal(str(row["low"]))
        close = Decimal(str(row["close"]))
        if low > min(opened, close) or high < max(opened, close) or low > high:
            raise ValueError(f"Invalid OHLC values at row {index}")
        completed = row["timestamp"].to_pydatetime().astimezone(timezone.utc)
        bars.append(Bar(
            event_id=f"csv-{completed.isoformat()}", completed_at_utc=completed,
            open=opened, high=high, low=low, close=close,
        ))
    return bars


def _aggregate_group(group: list[Bar], hours: int) -> Bar:
    return Bar(
        event_id=f"{hours}h-{group[-1].completed_at_utc.isoformat()}",
        completed_at_utc=group[-1].completed_at_utc,
        open=group[0].open, high=max(item.high for item in group),
        low=min(item.low for item in group), close=group[-1].close,
    )


def aggregate_completed(hourly: list[Bar], hours: int = 4) -> list[Bar]:
    """Build non-overlapping bars; discard the incomplete trailing group."""
    completed: list[Bar] = []
    for start in range(0, len(hourly) - hours + 1, hours):
        completed.append(_aggregate_group(hourly[start:start + hours], hours))
    return completed


class IncrementalAggregator:
    """Extends a non-overlapping aggregation as the visible prefix grows.

    `aggregate_completed` anchors its groups at index 0, so the result for a
    longer prefix strictly extends the result for a shorter one. A replay that
    recalls it once per bar therefore re-aggregates the entire history every
    bar, which makes the replay quadratic in bar count. This folds in only the
    newly completed groups and produces output identical to the batch function.

    The returned list is the aggregator's own storage and must be treated as
    read-only by callers; strategies only ever read their bar inputs.
    """

    def __init__(self, hours: int = 4) -> None:
        if hours < 1:
            raise ValueError("aggregation window must be at least one bar")
        self.hours = hours
        self._aggregated: list[Bar] = []
        self._consumed = 0

    def extend(self, hourly: list[Bar]) -> list[Bar]:
        if len(hourly) < self._consumed:
            raise ValueError(
                "IncrementalAggregator requires a growing prefix; "
                f"received {len(hourly)} bars after consuming {self._consumed}"
            )
        while self._consumed + self.hours <= len(hourly):
            group = hourly[self._consumed:self._consumed + self.hours]
            self._aggregated.append(_aggregate_group(group, self.hours))
            self._consumed += self.hours
        return self._aggregated
