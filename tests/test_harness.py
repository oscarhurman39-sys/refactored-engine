"""
Unit tests for backtest_engine.

Run with:  pytest tests/test_harness.py -v

Design principles
-----------------
- All tests use synthetic OHLCV (no network calls).
- Harness invariants tested, not strategy alpha (random data has no edge by design).
- Each test is independent and fast (<5s).
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
import pytest
from backtesting import Backtest, Strategy

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _synth(n: int = 600, seed: int = 7, drift: float = 0.0004) -> pd.DataFrame:
    from backtest_engine.core import make_synthetic_ohlcv
    return make_synthetic_ohlcv(n=n, seed=seed, drift=drift)


def _synth_pair(n: int = 600, seed1: int = 7, seed2: int = 13) -> pd.DataFrame:
    """Two synthetic series joined as a pairs-trading DataFrame."""
    from backtest_engine.core import make_synthetic_ohlcv
    base = make_synthetic_ohlcv(n=n, seed=seed1)
    other = make_synthetic_ohlcv(n=n, seed=seed2)
    base["IVV_Close"] = other["Close"].values
    return base


# ---------------------------------------------------------------------------
# 1. All-long signal equals buy-and-hold
# ---------------------------------------------------------------------------

class AlwaysLong(Strategy):
    def init(self) -> None:
        pass

    def next(self) -> None:
        if not self.position:
            self.buy()


def test_always_long_equals_buyandhold() -> None:
    """BuyAndHold and AlwaysLong must produce identical equity curves."""
    from backtest_engine.bots import BuyAndHold
    from backtest_engine.core import INITIAL_CASH, EFFECTIVE_COMMISSION

    data = _synth()
    cash, comm = INITIAL_CASH, EFFECTIVE_COMMISSION

    res_bah = Backtest(data, BuyAndHold, cash=cash, commission=comm).run()
    res_al = Backtest(data, AlwaysLong, cash=cash, commission=comm).run()

    bah_eq = res_bah["_equity_curve"]["Equity"].values
    al_eq = res_al["_equity_curve"]["Equity"].values

    np.testing.assert_allclose(bah_eq, al_eq, rtol=1e-6,
                                err_msg="BuyAndHold and AlwaysLong equity curves diverge")


# ---------------------------------------------------------------------------
# 2. Random signal → Sharpe near zero
# ---------------------------------------------------------------------------

class RandomSignal(Strategy):
    """Flip a fair coin each bar — expected Sharpe = 0."""

    seed: int = 42

    def init(self) -> None:
        rng = np.random.default_rng(self.seed)
        n = len(self.data.Close)
        self._signals = rng.integers(0, 2, n).tolist()

    def next(self) -> None:
        i = len(self.data.Close) - 1
        if i >= len(self._signals):
            return
        if self._signals[i] == 1:
            if not self.position:
                self.buy()
        else:
            if self.position:
                self.position.close()


def test_random_signal_sharpe_near_zero() -> None:
    """
    Random signal with zero drift and zero commission should have |Sharpe| < 1.0.

    We strip commission and drift so the only source of P&L is random entry/exit
    timing — isolating the "no systematic edge" property from the confounders of
    positive-drift markets (which systematically hurt long-flat alternators) and
    round-trip costs (which accumulate with ~300 trades on 600 bars).
    """
    from backtest_engine.core import INITIAL_CASH
    from backtest_engine.reports import compute_metrics

    data = _synth(n=800, seed=42, drift=0.0)   # zero drift → no directional bias
    res = Backtest(data, RandomSignal, cash=INITIAL_CASH, commission=0.0).run()
    metrics = compute_metrics(res)
    sharpe = metrics["Sharpe Ratio"]
    assert abs(sharpe) < 1.0, f"Random signal Sharpe={sharpe:.3f} is unexpectedly far from 0"


# ---------------------------------------------------------------------------
# 3. Walk-forward: train_end not in test slice
# ---------------------------------------------------------------------------

def test_walk_forward_no_lookahead() -> None:
    """The train_end date must not appear in the test slice of any WF period."""
    from backtest_engine.analysis import walk_forward_validation
    from backtest_engine.bots import TrendFollowing

    data = _synth(n=1400, seed=42)
    _, periods = walk_forward_validation(
        data, TrendFollowing,
        param_grid={"n_fast": [50], "n_slow": [200]},
        train_years=3, step_years=1,
    )
    for p in periods:
        train_end = pd.Timestamp(p["train_end"])
        test_start = pd.Timestamp(p["test_start"])
        assert test_start > train_end, (
            f"Look-ahead: test_start {test_start} ≤ train_end {train_end}"
        )


# ---------------------------------------------------------------------------
# 4. All strategies run without crashing on synthetic data
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("strategy_name", [
    "TrendFollowing", "MeanReversion", "Breakout",
    "VolTarget", "MLSignal_WalkForward", "Ensemble",
])
def test_strategy_runs(strategy_name: str) -> None:
    """Every strategy must complete a full backtest run without exception."""
    import importlib
    from backtest_engine.core import INITIAL_CASH, EFFECTIVE_COMMISSION

    bots = importlib.import_module("backtest_engine.bots")
    strat_cls = getattr(bots, strategy_name)
    data = _synth(n=800)

    res = Backtest(data, strat_cls, cash=INITIAL_CASH, commission=EFFECTIVE_COMMISSION).run()
    assert res["# Trades"] >= 0


def test_pairs_trading_runs() -> None:
    """PairsTrading must run on a DataFrame with IVV_Close column."""
    from backtest_engine.bots import PairsTrading
    from backtest_engine.core import INITIAL_CASH, EFFECTIVE_COMMISSION

    pair_data = _synth_pair(n=800)
    res = Backtest(pair_data, PairsTrading, cash=INITIAL_CASH, commission=EFFECTIVE_COMMISSION).run()
    assert res["# Trades"] >= 0


# ---------------------------------------------------------------------------
# 5. Cointegration rejects uncorrelated random pairs
# ---------------------------------------------------------------------------

def test_cointegration_rejects_random_pairs() -> None:
    """Two independent GBM series should fail the ADF cointegration test."""
    from backtest_engine.bots import find_cointegrated_pair
    from backtest_engine.core import make_synthetic_ohlcv

    a = make_synthetic_ohlcv(n=400, seed=1)["Close"]
    b = make_synthetic_ohlcv(n=400, seed=99)["Close"]

    # Run 5 independent random pairs — at least 4/5 must fail cointegration
    results = []
    for seed_a, seed_b in [(1, 99), (2, 100), (3, 101), (4, 102), (5, 103)]:
        s1 = make_synthetic_ohlcv(n=400, seed=seed_a)["Close"]
        s2 = make_synthetic_ohlcv(n=400, seed=seed_b)["Close"]
        _, _, coint = find_cointegrated_pair(s1, s2)
        results.append(coint)

    # At 5% significance level, expect ≤1 false positive across 5 independent tests
    false_positives = sum(results)
    assert false_positives <= 1, (
        f"Cointegration test accepted {false_positives}/5 random pairs (expected ≤1)"
    )


# ---------------------------------------------------------------------------
# 6. compute_metrics returns expected keys
# ---------------------------------------------------------------------------

def test_compute_metrics_keys() -> None:
    """compute_metrics must return all required keys."""
    from backtest_engine.bots import BuyAndHold
    from backtest_engine.core import INITIAL_CASH, EFFECTIVE_COMMISSION
    from backtest_engine.reports import compute_metrics

    res = Backtest(_synth(), BuyAndHold, cash=INITIAL_CASH, commission=EFFECTIVE_COMMISSION).run()
    metrics = compute_metrics(res)

    required = {"Total Return [%]", "CAGR [%]", "Sharpe Ratio", "Max Drawdown [%]", "# Trades"}
    missing = required - metrics.keys()
    assert not missing, f"compute_metrics missing keys: {missing}"


# ---------------------------------------------------------------------------
# 7. Indicators are deterministic and bounded
# ---------------------------------------------------------------------------

def test_rsi_bounded() -> None:
    """RSI must be in [0, 100] for all bars after warm-up."""
    from backtest_engine.indicators import rsi_series

    close = _synth()["Close"]
    rsi = rsi_series(close, period=14).dropna()
    assert rsi.between(0, 100).all(), "RSI produced values outside [0, 100]"


def test_adx_non_negative() -> None:
    """ADX must be ≥ 0 everywhere after warm-up."""
    from backtest_engine.indicators import adx_series

    data = _synth()
    adx = adx_series(data["High"], data["Low"], data["Close"]).dropna()
    assert (adx >= 0).all(), "ADX produced negative values"


def test_detect_regime_values() -> None:
    """detect_regime must only produce 'trending' or 'choppy'."""
    from backtest_engine.indicators import detect_regime

    data = _synth()
    regime = detect_regime(data["Close"], data["High"], data["Low"])
    unexpected = set(regime.unique()) - {"trending", "choppy"}
    assert not unexpected, f"Unexpected regime labels: {unexpected}"
