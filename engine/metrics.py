"""
Performance metrics, including the multiple-testing correction.

Stdlib-only maths (`statistics.NormalDist`) so the core has no scipy
dependency and the numbers are reproducible across environments.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from statistics import NormalDist
from typing import Any

import pandas as pd

TRADING_DAYS = 252
_EULER_MASCHERONI = 0.5772156649015329
_NORM = NormalDist()


@dataclass(frozen=True)
class Metrics:
    total_return: float
    cagr: float
    sharpe: float
    sortino: float
    max_drawdown: float
    calmar: float
    volatility: float
    win_rate: float
    num_trades: int
    num_bars: int
    exposure: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _years(index: pd.Index) -> float:
    if len(index) < 2:
        return 0.0
    if isinstance(index, pd.DatetimeIndex):
        days = (index[-1] - index[0]).days
        return days / 365.25 if days > 0 else 0.0
    return len(index) / TRADING_DAYS


def max_drawdown(equity: pd.Series) -> float:
    """Worst peak-to-trough decline as a negative fraction."""
    if equity.empty:
        return 0.0
    running_max = equity.cummax()
    return float(((equity - running_max) / running_max).min())


def sharpe_ratio(returns: pd.Series, periods_per_year: int = TRADING_DAYS) -> float:
    """Annualised Sharpe at a 0% risk-free rate."""
    clean = returns.dropna()
    if len(clean) < 2:
        return 0.0
    std = float(clean.std(ddof=1))
    if std <= 0 or not math.isfinite(std):
        return 0.0
    return float(clean.mean()) / std * math.sqrt(periods_per_year)


def sortino_ratio(returns: pd.Series, periods_per_year: int = TRADING_DAYS) -> float:
    """Like Sharpe but only downside deviation is treated as risk."""
    clean = returns.dropna()
    if len(clean) < 2:
        return 0.0
    downside = clean[clean < 0]
    if len(downside) < 2:
        return 0.0
    dd = float(downside.std(ddof=1))
    if dd <= 0 or not math.isfinite(dd):
        return 0.0
    return float(clean.mean()) / dd * math.sqrt(periods_per_year)


def compute_metrics(
    equity: pd.Series,
    returns: pd.Series,
    trade_returns: Sequence[float] = (),
    positions: pd.Series | None = None,
    start_value: float | None = None,
) -> Metrics:
    """
    Metrics from an equity curve.

    `equity[t]` is portfolio value at the close of bar t, so the first bar's
    entry cost is already inside `equity[0]`. Pass `start_value` (the capital
    put in) so total return and CAGR are measured against money in rather
    than against money in minus the first commission.

    `trade_returns` are per-round-trip returns; without them win_rate is 0.0
    and honestly reported as such rather than silently invented.
    """
    if equity.empty:
        return Metrics(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)

    start = float(start_value) if start_value is not None else float(equity.iloc[0])
    end = float(equity.iloc[-1])
    total_return = (end / start) - 1 if start > 0 else 0.0

    years = _years(equity.index)
    cagr = (end / start) ** (1 / years) - 1 if years > 0 and start > 0 and end > 0 else 0.0

    # Drawdown is measured from money in, so a strategy that is underwater
    # from the very first bar shows that drawdown instead of hiding it by
    # treating bar 0 as the high-water mark.
    if start_value is not None:
        dd_curve = pd.concat([pd.Series([start]), pd.Series(equity.to_numpy())], ignore_index=True)
    else:
        dd_curve = equity
    mdd = max_drawdown(dd_curve)
    clean = returns.dropna()
    vol = float(clean.std(ddof=1)) * math.sqrt(TRADING_DAYS) if len(clean) > 1 else 0.0

    wins = sum(1 for r in trade_returns if r > 0)
    win_rate = wins / len(trade_returns) if trade_returns else 0.0

    exposure = (
        float((positions.fillna(0) != 0).mean()) if positions is not None and len(positions) else 0.0
    )

    return Metrics(
        total_return=total_return,
        cagr=cagr,
        sharpe=sharpe_ratio(returns),
        sortino=sortino_ratio(returns),
        max_drawdown=mdd,
        calmar=(cagr / abs(mdd)) if mdd < 0 else 0.0,
        volatility=vol,
        win_rate=win_rate,
        num_trades=len(trade_returns),
        num_bars=len(equity),
        exposure=exposure,
    )


# --------------------------------------------------------------------------
# Multiple-testing correction
# --------------------------------------------------------------------------


def expected_max_sharpe(num_trials: int, sharpe_variance: float) -> float:
    """
    Expected maximum per-period Sharpe under the null (true SR = 0) across
    `num_trials` independent trials — Bailey & Lopez de Prado's benchmark.

    This is the number a strategy has to beat to be interesting. Test 50
    parameter sets and the best one looks good *by construction*; this says
    how good "good by construction" already is.
    """
    if num_trials < 1:
        raise ValueError("num_trials must be >= 1")
    if num_trials == 1:
        return 0.0
    if sharpe_variance <= 0 or not math.isfinite(sharpe_variance):
        return 0.0

    n = float(num_trials)
    term = (1 - _EULER_MASCHERONI) * _NORM.inv_cdf(1 - 1 / n) + _EULER_MASCHERONI * _NORM.inv_cdf(
        1 - 1 / (n * math.e)
    )
    return math.sqrt(sharpe_variance) * term


def deflated_sharpe_ratio(
    returns: pd.Series,
    num_trials: int = 1,
    sharpe_variance: float | None = None,
) -> float:
    """
    Probability that the observed Sharpe reflects genuine skill once you
    account for non-normal returns and for how many strategies were tried.

    Returns a probability in [0, 1]. Below ~0.95 is not evidence of an edge.

    Inputs are per-period (daily) returns; the SR used internally is
    per-period, NOT annualised — annualising here inflates the result.
    """
    clean = returns.dropna()
    n = len(clean)
    if n < 3:
        return 0.0

    std = float(clean.std(ddof=1))
    if std <= 0 or not math.isfinite(std):
        return 0.0

    sr = float(clean.mean()) / std  # per-period
    skew = float(pd.Series(clean).skew())
    kurt = float(pd.Series(clean).kurtosis()) + 3.0  # pandas gives excess kurtosis
    if not math.isfinite(skew):
        skew = 0.0
    if not math.isfinite(kurt):
        kurt = 3.0

    if sharpe_variance is None:
        # Under the null, Var(SR_hat) ~ 1/(n-1) per trial.
        sharpe_variance = 1.0 / (n - 1)

    sr0 = expected_max_sharpe(num_trials, sharpe_variance)

    denom_sq = 1.0 - skew * sr + ((kurt - 1.0) / 4.0) * sr**2
    if denom_sq <= 0 or not math.isfinite(denom_sq):
        return 0.0

    z = (sr - sr0) * math.sqrt(n - 1) / math.sqrt(denom_sq)
    if not math.isfinite(z):
        return 0.0
    return float(_NORM.cdf(z))


def probabilistic_sharpe_ratio(returns: pd.Series, benchmark_sr: float = 0.0) -> float:
    """
    Probability the true per-period Sharpe exceeds `benchmark_sr`.
    Same machinery as DSR with a single trial and an explicit benchmark.
    """
    clean = returns.dropna()
    n = len(clean)
    if n < 3:
        return 0.0
    std = float(clean.std(ddof=1))
    if std <= 0:
        return 0.0
    sr = float(clean.mean()) / std
    skew = float(pd.Series(clean).skew()) or 0.0
    kurt = (float(pd.Series(clean).kurtosis()) or 0.0) + 3.0
    denom_sq = 1.0 - skew * sr + ((kurt - 1.0) / 4.0) * sr**2
    if denom_sq <= 0:
        return 0.0
    z = (sr - benchmark_sr) * math.sqrt(n - 1) / math.sqrt(denom_sq)
    return float(_NORM.cdf(z))
