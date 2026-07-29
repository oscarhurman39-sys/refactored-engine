from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from refactored_engine.domain.models import MarketObservation
from refactored_engine.strategies.cautious_gold import Bar


@dataclass(frozen=True)
class CompletedBarEvent:
    bar: Bar
    market: MarketObservation


class MarketDataFeed(ABC):
    @abstractmethod
    def connect(self) -> None: ...

    @abstractmethod
    def disconnect(self) -> None: ...

    @abstractmethod
    def fetch_latest_completed(self) -> CompletedBarEvent: ...

    @abstractmethod
    def health(self) -> dict[str, object]: ...
