from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from refactored_engine.backtest.experiments import isolated_replay
from refactored_engine.config.models import (
    AppConfig,
    ExecutionConfig,
    StrategyConfig,
)
from refactored_engine.domain.enums import Mode
from refactored_engine.strategies.base import build_strategy, default_strategy_factory
from refactored_engine.strategies.cautious_gold import Bar


START = datetime(2025, 1, 1, tzinfo=timezone.utc)
BAR_COUNT = 400


def linear_bars(step: Decimal, count: int = BAR_COUNT) -> list[Bar]:
    """A monotone path, so the buy-and-hold outcome is unambiguous and the
    held-position P/L is an exact linear function of `step`."""
    bars: list[Bar] = []
    price = Decimal("2300")
    for index in range(count):
        opened = price
        close = price + step
        bars.append(Bar(
            event_id=f"validation-{index}",
            completed_at_utc=START + timedelta(hours=index),
            open=opened,
            high=max(opened, close) + Decimal("0.05"),
            low=min(opened, close) - Decimal("0.05"),
            close=close,
        ))
        price = close
    return bars


def validation_config() -> AppConfig:
    return AppConfig(
        mode=Mode.REPLAY,
        strategy=StrategyConfig(
            strategy_id="always_long_validation",
            session_start_hour_utc=0,
            session_end_hour_utc=24,
        ),
        # Costs are stripped so the only thing left between the strategy and
        # the instrument is the arithmetic under test.
        execution=ExecutionConfig(
            commission_per_lot=Decimal("0"),
            slippage_points=Decimal("0"),
            overnight_financing_per_lot=Decimal("0"),
        ),
    )


def run_validation(step: Decimal, spread_points: Decimal = Decimal("0")) -> dict:
    return isolated_replay(
        validation_config(), linear_bars(step), spread_points=spread_points,
        starting_balance=Decimal("100000"),
    )


def net(result: dict) -> Decimal:
    return Decimal(str(result["metrics"]["net_profit_loss"]))


def test_held_position_is_never_stopped_out_during_validation():
    """If the stop or a target fires, the run stops measuring buy-and-hold and
    the identity tests below would silently be checking something else."""
    result = run_validation(Decimal("0.20"))

    assert result["trades"] == []
    assert result["metrics"]["exposure_time_pct"] > 0


def test_always_long_reproduces_the_instrument_move_proportionally():
    """The iron rule: a position held from first bar to last must track the
    instrument's own move exactly.

    Position size is fixed by the stop distance and the balance at entry, both
    identical across these runs, so doubling the price move must exactly double
    the result. Any drift here means the equity or mark-to-market plumbing is
    wrong, and no strategy comparison from this engine would mean anything.
    """
    single = net(run_validation(Decimal("0.20")))
    double = net(run_validation(Decimal("0.40")))

    assert single > 0
    assert double == single * 2


def test_always_long_gains_in_a_rising_market_and_loses_in_a_falling_one():
    """Sign sanity: the plumbing must not invert direction."""
    assert net(run_validation(Decimal("0.20"))) > 0
    assert net(run_validation(Decimal("-0.05"))) < 0


def test_costs_strictly_reduce_the_result():
    """A wider spread can never improve a result. If it does, costs are being
    credited somewhere instead of charged."""
    free = net(run_validation(Decimal("0.20"), spread_points=Decimal("0")))
    charged = net(run_validation(Decimal("0.20"), spread_points=Decimal("50")))

    assert charged < free


def test_metrics_stay_internally_coherent():
    metrics = run_validation(Decimal("0.20"))["metrics"]

    assert Decimal(str(metrics["net_profit_loss"])) > 0
    assert metrics["sharpe"] > 0, "a positive result cannot carry a negative Sharpe"
    assert -100 < metrics["maximum_drawdown_pct"] <= 0


def test_benchmark_risk_profile_is_reported_for_the_same_bars():
    metrics = run_validation(Decimal("0.20"))["metrics"]

    assert metrics["benchmark_sharpe"] is not None
    assert metrics["benchmark_maximum_drawdown_pct"] is not None
    assert isinstance(metrics["beats_benchmark_risk_adjusted"], bool)


def test_registry_resolves_each_archetype_by_configured_id():
    for strategy_id in (
        "cautious_gold_v1", "mean_reversion_gold_v1", "always_long_validation",
    ):
        strategy = build_strategy(strategy_id, validation_config())
        assert strategy.strategy_id == strategy_id
        assert strategy.required_hourly_bars >= 1


def test_registry_refuses_an_unknown_strategy_id():
    with pytest.raises(ValueError, match="Unknown strategy_id"):
        build_strategy("does_not_exist", validation_config())


def test_default_factory_follows_the_configured_strategy_id():
    assert default_strategy_factory(validation_config()).strategy_id == (
        "always_long_validation"
    )
