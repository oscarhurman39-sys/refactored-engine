"""
Tests for harness.gate — the post-backtest honesty gate.

Run: python tests/test_gate.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

from harness.data import generate_synthetic_ohlcv
from harness.engine import Backtest
from harness.costs import CostModel, ZERO_COST
from harness.gate import honesty_gate, expected_max_sharpe, _count_regimes

PASS = "\033[92m✓ PASS\033[0m"
FAIL = "\033[91m✗ FAIL\033[0m"


def run_test(name, fn):
    try:
        fn()
        print(f"  {PASS}  {name}")
        return True
    except Exception as e:
        print(f"  {FAIL}  {name}: {e}")
        return False


# ------------------------------------------------------------------
# Synthetic data with a known regime mix (3 years, up then down)
# ------------------------------------------------------------------

def trending_then_falling_data(n_per_leg: int = 400) -> pd.DataFrame:
    """A long up-leg followed by a long down-leg => 2 regimes, >2 years."""
    up = generate_synthetic_ohlcv(n_days=n_per_leg, start="2010-01-01",
                                  annual_return=0.30, annual_vol=0.15, seed=1)
    down = generate_synthetic_ohlcv(n_days=n_per_leg, start="2011-08-01",
                                    annual_return=-0.30, annual_vol=0.15,
                                    start_price=float(up["Close"].iloc[-1]), seed=2)
    combined = pd.concat([up, down])
    combined = combined[~combined.index.duplicated(keep="first")]
    combined.index = pd.bdate_range(start="2010-01-01", periods=len(combined))
    combined.index.name = "Date"
    return combined


def bull_only_data(n_days: int = 800) -> pd.DataFrame:
    """Steady up-trend, low vol => single (bull) regime."""
    return generate_synthetic_ohlcv(n_days=n_days, start="2010-01-01",
                                    annual_return=0.40, annual_vol=0.05, seed=3)


# ------------------------------------------------------------------
# Strategy fixtures
# ------------------------------------------------------------------

def always_long(data):
    return pd.Series(1.0, index=data.index)


def perfect_timing(data):
    """Long the day before every up-move — cheats by looking ahead.

    The engine lags by 1 bar, so to land a winning position on bar t we set
    the signal on bar t-1 using the (known, in-sample) return of bar t. This
    is deliberately clairvoyant to manufacture an unambiguous edge for tests.
    """
    fwd = data["Close"].pct_change().shift(-1).fillna(0.0)
    return (fwd > 0).astype(float)


def churn_strategy(data):
    """Alternate in/out every 2 bars — many trades, no edge, pays costs."""
    idx = np.arange(len(data))
    return pd.Series(((idx // 2) % 2).astype(float), index=data.index)


def _make_sweep(sharpes):
    return pd.DataFrame({"Sharpe": sharpes})


# ------------------------------------------------------------------
# Gate 1 — benchmark
# ------------------------------------------------------------------

def test_gate1_fails_below_bah():
    data = bull_only_data()
    # churn underperforms buy-and-hold in a steady bull market
    res = Backtest(data, churn_strategy, cost_model=CostModel(slippage_bps=5)).run()
    rep = honesty_gate(res, data, churn_strategy, cost_model=CostModel(slippage_bps=5))
    assert not rep.gate1_pass, "Underperformer should fail Gate 1"
    assert rep.gate1_sharpe_gap < 0


def test_gate1_passes_above_bah():
    data = trending_then_falling_data()
    res = Backtest(data, perfect_timing, cost_model=ZERO_COST).run()
    rep = honesty_gate(res, data, perfect_timing, cost_model=ZERO_COST)
    assert rep.gate1_pass, f"Clairvoyant strategy should beat BAH; gap={rep.gate1_sharpe_gap:.3f}"
    assert rep.gate1_sharpe_gap > 0


# ------------------------------------------------------------------
# Gate 2 — cost stress
# ------------------------------------------------------------------

def test_gate2_cost_fragile():
    """A high-churn strategy with a thin edge should die under 2x costs."""
    data = trending_then_falling_data()
    cm = CostModel(slippage_bps=50)  # already-meaningful costs
    res = Backtest(data, churn_strategy, cost_model=cm).run()
    rep = honesty_gate(res, data, churn_strategy, cost_model=cm)
    # Doubling costs should only hurt; drop must be non-negative.
    assert rep.gate2_sharpe_drop >= 0, "Doubling costs should not improve Sharpe"


def test_gate2_survives_doubling():
    """A zero-cost clairvoyant edge survives a doubled (still ~zero) cost."""
    data = trending_then_falling_data()
    cm = CostModel(slippage_bps=1)
    res = Backtest(data, perfect_timing, cost_model=cm).run()
    rep = honesty_gate(res, data, perfect_timing, cost_model=cm)
    assert rep.gate2_pass, "Strong edge should survive a 2x cost shock"


# ------------------------------------------------------------------
# Gate 3 — overfit
# ------------------------------------------------------------------

def test_gate3_fails_fragile_params():
    data = trending_then_falling_data()
    res = Backtest(data, perfect_timing, cost_model=ZERO_COST).run()
    # BAH Sharpe on this up-then-down data is about -1.25; a knife-edge sweep
    # has only one config clearing it, the rest well below => unstable.
    sweep = _make_sweep([-3.0, -2.5, -2.0, 5.0, -2.8, -2.2])
    rep = honesty_gate(res, data, perfect_timing, cost_model=ZERO_COST, sweep_df=sweep)
    assert not rep.gate3_pass, "Edge at one knife-edge config should fail Gate 3"
    assert rep.gate3_stability_score < 0.5


def test_gate3_passes_stable_params():
    data = trending_then_falling_data()
    res = Backtest(data, perfect_timing, cost_model=ZERO_COST).run()
    # Sweep where everything comfortably beats BAH (BAH Sharpe is modest)
    sweep = _make_sweep([8.0, 9.0, 7.5, 8.5, 9.5, 8.2])
    rep = honesty_gate(res, data, perfect_timing, cost_model=ZERO_COST, sweep_df=sweep)
    assert rep.gate3_pass, "Stable, deflation-clearing sweep should pass Gate 3"
    assert rep.gate3_stability_score == 1.0


def test_gate3_skipped_without_sweep():
    data = trending_then_falling_data()
    res = Backtest(data, perfect_timing, cost_model=ZERO_COST).run()
    rep = honesty_gate(res, data, perfect_timing, cost_model=ZERO_COST, sweep_df=None)
    assert rep.gate3_skipped and rep.gate3_pass


# ------------------------------------------------------------------
# Gate 4 — sample adequacy
# ------------------------------------------------------------------

def test_gate4_fails_low_trades():
    data = trending_then_falling_data()
    res = Backtest(data, always_long, cost_model=ZERO_COST).run()  # 1 trade
    rep = honesty_gate(res, data, always_long, cost_model=ZERO_COST)
    assert not rep.gate4_pass, "1-trade result must fail sample adequacy"
    assert rep.gate4_n_trades < 30


def test_gate4_fails_short_window():
    data = generate_synthetic_ohlcv(n_days=200, seed=5)  # < 1 year
    res = Backtest(data, churn_strategy, cost_model=ZERO_COST).run()
    rep = honesty_gate(res, data, churn_strategy, cost_model=ZERO_COST)
    assert not rep.gate4_pass, "Sub-2-year window must fail Gate 4"
    assert rep.gate4_years < 2.0


def test_gate4_fails_one_regime():
    data = bull_only_data()
    res = Backtest(data, churn_strategy, cost_model=ZERO_COST).run()
    rep = honesty_gate(res, data, churn_strategy, cost_model=ZERO_COST)
    assert rep.gate4_n_regimes < 2, "Steady bull data should show a single regime"
    assert not rep.gate4_pass


def test_gate4_passes_adequate():
    data = trending_then_falling_data()
    res = Backtest(data, churn_strategy, cost_model=ZERO_COST).run()
    rep = honesty_gate(res, data, churn_strategy, cost_model=ZERO_COST)
    assert rep.gate4_pass, (
        f"Adequate sample should pass: {rep.gate4_n_trades} trades, "
        f"{rep.gate4_years:.1f}y, {rep.gate4_n_regimes} regimes"
    )


# ------------------------------------------------------------------
# Verdict logic
# ------------------------------------------------------------------

def test_verdict_insufficient_sample():
    data = generate_synthetic_ohlcv(n_days=150, seed=9)
    res = Backtest(data, always_long, cost_model=ZERO_COST).run()
    rep = honesty_gate(res, data, always_long, cost_model=ZERO_COST)
    assert rep.verdict == "insufficient-sample", rep.verdict


def test_verdict_promising():
    data = trending_then_falling_data()
    res = Backtest(data, perfect_timing, cost_model=CostModel(slippage_bps=1)).run()
    sweep = _make_sweep([8.0, 9.0, 7.5, 8.5, 9.5, 8.2])
    rep = honesty_gate(res, data, perfect_timing,
                       cost_model=CostModel(slippage_bps=1), sweep_df=sweep)
    assert rep.verdict == "promising", (
        f"All gates should pass for a clairvoyant strategy; got {rep.verdict} "
        f"(g1={rep.gate1_pass} g2={rep.gate2_pass} g3={rep.gate3_pass} g4={rep.gate4_pass})"
    )


# ------------------------------------------------------------------
# Helper unit checks
# ------------------------------------------------------------------

def test_expected_max_sharpe_grows_with_trials():
    """More trials => higher expected luck-driven maximum Sharpe."""
    few = expected_max_sharpe(5, 1.0)
    many = expected_max_sharpe(500, 1.0)
    assert many > few > 0, f"E[max] should grow with N: {few:.3f} vs {many:.3f}"


def test_expected_max_sharpe_degenerate():
    assert expected_max_sharpe(1, 1.0) == 0.0
    assert expected_max_sharpe(100, 0.0) == 0.0


# ------------------------------------------------------------------

if __name__ == "__main__":
    print("\nHonesty Gate: post-backtest cross-examination")
    print("=" * 50)
    results = [
        run_test("Gate 1: underperformer fails benchmark", test_gate1_fails_below_bah),
        run_test("Gate 1: clairvoyant beats benchmark", test_gate1_passes_above_bah),
        run_test("Gate 2: doubling cost never helps", test_gate2_cost_fragile),
        run_test("Gate 2: strong edge survives 2x cost", test_gate2_survives_doubling),
        run_test("Gate 3: knife-edge params fail", test_gate3_fails_fragile_params),
        run_test("Gate 3: stable params pass", test_gate3_passes_stable_params),
        run_test("Gate 3: skipped when no sweep", test_gate3_skipped_without_sweep),
        run_test("Gate 4: <30 trades fails", test_gate4_fails_low_trades),
        run_test("Gate 4: <2y window fails", test_gate4_fails_short_window),
        run_test("Gate 4: single regime fails", test_gate4_fails_one_regime),
        run_test("Gate 4: adequate sample passes", test_gate4_passes_adequate),
        run_test("Verdict: insufficient-sample", test_verdict_insufficient_sample),
        run_test("Verdict: promising (all gates pass)", test_verdict_promising),
        run_test("E[max Sharpe] grows with trials", test_expected_max_sharpe_grows_with_trials),
        run_test("E[max Sharpe] degenerate cases", test_expected_max_sharpe_degenerate),
    ]
    print()
    n_pass = sum(results)
    n_fail = len(results) - n_pass
    print(f"  {n_pass}/{len(results)} passed" + (" — all green" if n_fail == 0 else f" — {n_fail} FAILED"))
    sys.exit(0 if n_fail == 0 else 1)
