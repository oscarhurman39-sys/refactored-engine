from __future__ import annotations

import statistics

import pytest

from refactored_engine.data.synthetic import (
    SyntheticDataError,
    garch_returns,
    regime_switching_returns,
    synthetic_gold_bars,
)


def excess_kurtosis(values: list[float]) -> float:
    mean = statistics.mean(values)
    deviation = statistics.pstdev(values)
    return sum(((value - mean) / deviation) ** 4 for value in values) / len(values) - 3


def lag_one_autocorrelation(values: list[float]) -> float:
    mean = statistics.mean(values)
    numerator = sum(
        (values[i] - mean) * (values[i + 1] - mean) for i in range(len(values) - 1)
    )
    denominator = sum((value - mean) ** 2 for value in values)
    return numerator / denominator


def test_garch_returns_actually_cluster_their_volatility():
    """The generator is only useful if it has the property it claims. A series
    without volatility clustering is a constant-volatility random walk wearing
    a GARCH label, and it tests nothing a plain normal draw would not."""
    returns = garch_returns(6000, seed=7)
    squared = [value**2 for value in returns]

    assert lag_one_autocorrelation(squared) > 0.05


def test_garch_returns_have_fat_tails():
    assert excess_kurtosis(garch_returns(6000, seed=7)) > 1.0


def test_explosive_garch_parameters_are_rejected():
    with pytest.raises(SyntheticDataError, match="explosive"):
        garch_returns(100, seed=1, alpha=0.10, beta=0.93)


def test_student_t_needs_finite_variance():
    with pytest.raises(SyntheticDataError, match="degrees of freedom"):
        garch_returns(100, seed=1, degrees_of_freedom=2.0)


def test_regime_series_visits_both_states():
    returns = regime_switching_returns(6000, seed=5)

    first_half = statistics.pstdev(returns[:3000])
    second_half = statistics.pstdev(returns[3000:])
    assert len(returns) == 6000
    # Both states present means the volatility is not uniform across the series.
    assert max(first_half, second_half) > min(first_half, second_half)


def test_regime_generator_rejects_a_calmer_stressed_state():
    with pytest.raises(SyntheticDataError, match="more volatile"):
        regime_switching_returns(
            100, seed=1, calm_volatility=0.01, stressed_volatility=0.001,
        )


def test_generated_bars_are_internally_coherent():
    bars = synthetic_gold_bars(500, seed=9)

    assert len(bars) == 500
    for bar in bars:
        assert bar.low <= min(bar.open, bar.close)
        assert bar.high >= max(bar.open, bar.close)
        assert bar.low <= bar.high


def test_generation_is_reproducible_for_a_seed():
    first = synthetic_gold_bars(200, seed=3)
    second = synthetic_gold_bars(200, seed=3)
    different = synthetic_gold_bars(200, seed=4)

    assert [bar.close for bar in first] == [bar.close for bar in second]
    assert [bar.close for bar in first] != [bar.close for bar in different]


def test_unknown_series_kind_is_rejected():
    with pytest.raises(SyntheticDataError, match="unknown synthetic series kind"):
        synthetic_gold_bars(100, kind="brownian")
