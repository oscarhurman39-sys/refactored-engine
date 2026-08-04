from __future__ import annotations

import math
import random
from datetime import datetime, timedelta, timezone
from decimal import Decimal

from refactored_engine.strategies.cautious_gold import Bar


class SyntheticDataError(ValueError):
    pass


def garch_returns(
    count: int,
    *,
    seed: int,
    # Calibrated so the long-run annualised volatility lands near 15%, which is
    # the rough order of magnitude for gold. It is a plausible shape, not a fit.
    omega: float = 8.5e-8,
    alpha: float = 0.08,
    beta: float = 0.90,
    degrees_of_freedom: float = 5.0,
    drift: float = 0.0,
) -> list[float]:
    """GARCH(1,1) returns with Student-t innovations.

    Constant-volatility random walks are the weakest possible test of an
    anti-bias control: they have none of the properties that break real
    strategies. Real price series cluster their volatility and have fat tails,
    and a strategy that only survives on well-behaved noise has not been
    tested. `alpha + beta` must stay below one or the variance process is
    explosive and the series is not a usable market proxy.
    """
    if count < 1:
        raise SyntheticDataError("count must be positive")
    if alpha <= 0 or beta <= 0 or omega <= 0:
        raise SyntheticDataError("GARCH parameters must be positive")
    if alpha + beta >= 1:
        raise SyntheticDataError(
            f"GARCH is explosive: alpha + beta = {alpha + beta:.3f} must be below 1"
        )
    if degrees_of_freedom <= 2:
        raise SyntheticDataError(
            "Student-t needs more than two degrees of freedom for finite variance"
        )

    rng = random.Random(seed)
    long_run_variance = omega / (1 - alpha - beta)
    variance = long_run_variance
    previous_shock = 0.0
    # Student-t scaled to unit variance, so `variance` stays interpretable.
    scale = math.sqrt(degrees_of_freedom / (degrees_of_freedom - 2))
    returns: list[float] = []
    for _ in range(count):
        variance = omega + alpha * previous_shock**2 + beta * variance
        innovation = _student_t(rng, degrees_of_freedom) / scale
        shock = math.sqrt(variance) * innovation
        previous_shock = shock
        returns.append(drift + shock)
    return returns


def regime_switching_returns(
    count: int,
    *,
    seed: int,
    calm_volatility: float = 0.0009,
    stressed_volatility: float = 0.0028,
    calm_drift: float = 0.00004,
    stressed_drift: float = -0.00008,
    switch_probability: float = 0.002,
) -> list[float]:
    """Two-state returns: a calm drifting state and a stressed volatile one.

    Regime-conditional evaluation is meaningless if the test data has only one
    regime, so this generator guarantees both are visited.
    """
    if not 0 < switch_probability < 1:
        raise SyntheticDataError("switch probability must sit between zero and one")
    if stressed_volatility <= calm_volatility:
        raise SyntheticDataError("the stressed state must be more volatile than the calm one")

    rng = random.Random(seed)
    stressed = False
    returns: list[float] = []
    states: list[bool] = []
    for _ in range(count):
        if rng.random() < switch_probability:
            stressed = not stressed
        volatility = stressed_volatility if stressed else calm_volatility
        drift = stressed_drift if stressed else calm_drift
        returns.append(drift + rng.gauss(0, volatility))
        states.append(stressed)
    if len(set(states)) < 2 and count > 1:
        raise SyntheticDataError(
            "the generated series never switched regime; raise switch_probability or count"
        )
    return returns


def bars_from_returns(
    returns: list[float],
    *,
    seed: int,
    start_price: Decimal = Decimal("2300"),
    start_at: datetime | None = None,
    intrabar_range: float = 0.6,
) -> list[Bar]:
    """Turn a return series into OHLC bars with a coherent high and low.

    The high and low are placed around the open and close rather than
    independently, so `low <= min(open, close)` and `high >= max(open, close)`
    always hold and the bars survive the loader's own validation.
    """
    rng = random.Random(seed)
    start_at = start_at or datetime(2020, 1, 1, tzinfo=timezone.utc)
    bars: list[Bar] = []
    price = float(start_price)
    for index, value in enumerate(returns):
        opened = price
        close = opened * (1 + value)
        span = abs(close - opened) * intrabar_range + opened * 1e-5
        high = max(opened, close) + rng.random() * span
        low = min(opened, close) - rng.random() * span
        bars.append(Bar(
            event_id=f"synthetic-{index}",
            completed_at_utc=start_at + timedelta(hours=index),
            open=_price(opened), high=_price(high),
            low=_price(low), close=_price(close),
        ))
        price = close
    return bars


def synthetic_gold_bars(
    count: int = 6000,
    *,
    seed: int = 7,
    kind: str = "garch",
    drift: float = 0.0,
) -> list[Bar]:
    """A labelled synthetic XAUUSD-shaped series.

    This is a plumbing and robustness fixture, never evidence about gold. A
    strategy that looks profitable here has found a pattern in a random number
    generator, which is the single most useful negative result this repository
    can produce.
    """
    if kind == "garch":
        returns = garch_returns(count, seed=seed, drift=drift)
    elif kind == "regime":
        returns = regime_switching_returns(count, seed=seed)
    else:
        raise SyntheticDataError(f"unknown synthetic series kind: {kind!r}")
    return bars_from_returns(returns, seed=seed + 1)


def _student_t(rng: random.Random, degrees_of_freedom: float) -> float:
    """Student-t via the normal / chi-square ratio, using only `random`."""
    normal = rng.gauss(0.0, 1.0)
    chi_square = sum(rng.gauss(0.0, 1.0) ** 2 for _ in range(int(degrees_of_freedom)))
    if chi_square <= 0:
        return normal
    return normal / math.sqrt(chi_square / int(degrees_of_freedom))


def _price(value: float) -> Decimal:
    return Decimal(str(round(value, 2)))
