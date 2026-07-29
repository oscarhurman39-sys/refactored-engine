"""
refactored-engine core.

Research and education only. Nothing in this package places an order.
"""

from .data import load_ohlcv, normalise_ohlcv, synthetic_ohlcv
from .harness import (
    BacktestResult,
    CostModel,
    average_true_range,
    buy_and_hold,
    run_backtest,
    walk_forward_splits,
)
from .metrics import (
    Metrics,
    compute_metrics,
    deflated_sharpe_ratio,
    expected_max_sharpe,
    probabilistic_sharpe_ratio,
    sharpe_ratio,
)

__all__ = [
    "BacktestResult",
    "CostModel",
    "Metrics",
    "average_true_range",
    "buy_and_hold",
    "compute_metrics",
    "deflated_sharpe_ratio",
    "expected_max_sharpe",
    "load_ohlcv",
    "normalise_ohlcv",
    "probabilistic_sharpe_ratio",
    "run_backtest",
    "sharpe_ratio",
    "synthetic_ohlcv",
    "walk_forward_splits",
]
