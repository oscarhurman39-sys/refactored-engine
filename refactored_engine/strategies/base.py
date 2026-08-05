from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from refactored_engine.domain.models import MarketObservation, TradeProposal
from refactored_engine.strategies.cautious_gold import Bar

if TYPE_CHECKING:
    from refactored_engine.config.models import AppConfig


@runtime_checkable
class StrategyProtocol(Protocol):
    """The only contract the replay engine and live runtimes require.

    A strategy proposes; it never sizes, never submits, and never sees a
    forming bar. Quantity remains the risk controller's decision so that no
    strategy can widen risk by being clever.
    """

    strategy_id: str
    strategy_version: str

    @property
    def required_hourly_bars(self) -> int:
        """Hourly bars needed before the first proposal can be trusted.

        The replay engine refuses to run on less than this, so a strategy
        cannot silently emit signals from an unwarmed indicator.
        """

    def propose(
        self,
        hourly: list[Bar],
        four_hourly: list[Bar],
        market: MarketObservation,
    ) -> TradeProposal | None:
        """Return a proposal for the just-completed bar, or None."""


StrategyFactory = Callable[["AppConfig"], StrategyProtocol]


def build_strategy(strategy_id: str, config: "AppConfig") -> StrategyProtocol:
    """Resolve an archetype by its configured `strategy_id`.

    Unknown ids raise rather than silently falling back, so a typo in an
    approved configuration cannot quietly trade a different strategy than the
    one that was reviewed.
    """
    from refactored_engine.strategies.cautious_gold import CautiousGoldStrategy
    from refactored_engine.strategies.mean_reversion import MeanReversionGoldStrategy
    from refactored_engine.strategies.trend import BreakoutStrategy, TrendFollowingStrategy
    from refactored_engine.strategies.validation import AlwaysLongStrategy

    registry: dict[str, Callable[[], StrategyProtocol]] = {
        CautiousGoldStrategy.strategy_id: lambda: CautiousGoldStrategy(config.strategy, config.instrument.canonical_symbol),
        MeanReversionGoldStrategy.strategy_id: lambda: MeanReversionGoldStrategy(config.strategy, config.instrument.canonical_symbol),
        TrendFollowingStrategy.strategy_id: lambda: TrendFollowingStrategy(config.strategy, config.instrument.canonical_symbol),
        BreakoutStrategy.strategy_id: lambda: BreakoutStrategy(config.strategy, config.instrument.canonical_symbol),
        AlwaysLongStrategy.strategy_id: lambda: AlwaysLongStrategy(config.strategy, config.instrument.canonical_symbol),
    }
    if strategy_id not in registry:
        raise ValueError(
            f"Unknown strategy_id {strategy_id!r}; "
            f"available archetypes: {sorted(registry)}"
        )
    return registry[strategy_id]()


def default_strategy_factory(config: "AppConfig") -> StrategyProtocol:
    return build_strategy(config.strategy.strategy_id, config)
