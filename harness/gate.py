"""
Honesty Gate — the final cross-examination before a result earns "promising".

A backtest result is guilty until proven innocent. Before any strategy is
allowed to be called promising, it must survive four gates, each mapping to
one of the accountability questions in the research spec:

  GATE 1 — Benchmark beat (spec Q5)
      Net-of-cost CAGR *and* Sharpe must both beat buy-and-hold on the same
      data. Beating on one metric while losing on the other is not a win.

  GATE 2 — Cost honesty (spec Q5, stressed)
      Re-run with transaction costs DOUBLED. A real edge survives a 2x cost
      shock; an edge that evaporates was really just paying itself the
      spread. Failure => "cost-fragile".

  GATE 3 — Complexity / overfit (spec Q4 + Q3)
      The edge must hold across the parameter sweep (stability), and the
      best sweep Sharpe must exceed what pure luck would produce given the
      number of configurations tried (deflated Sharpe). A win that only
      appears at one knife-edge parameter set, or that is no better than the
      luckiest of N noise trials, is overfit.

  GATE 4 — Sample adequacy (spec Q3)
      Enough evidence to mean anything: >= 30 trades, >= 2 years of data,
      and >= 2 distinct market regimes (both an up-trend and a down-trend
      somewhere in the window). A winner built on a short, one-regime window
      is noise wearing a costume.

Verdict (harshest applicable label wins):
    insufficient-sample  >  cost-fragile  >  noise  >  promising
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
from scipy.stats import norm

from .costs import CostModel, ATRCostModel, DEFAULT_COST
from .engine import Backtest, BacktestResult


TRADING_DAYS = 252
_EULER_GAMMA = 0.5772156649015329


# ---------------------------------------------------------------------------
# Report container
# ---------------------------------------------------------------------------

@dataclass
class GateReport:
    # Gate 1 — benchmark
    gate1_pass: bool
    gate1_sharpe_gap: float          # strategy.sharpe - bah.sharpe
    gate1_cagr_gap: float            # strategy.cagr   - bah.cagr

    # Gate 2 — cost stress
    gate2_pass: bool
    gate2_stressed_sharpe: float
    gate2_sharpe_drop: float         # original sharpe - stressed sharpe

    # Gate 3 — overfit
    gate3_pass: bool
    gate3_stability_score: float     # fraction of sweep configs beating BAH
    gate3_n_above_bah: int
    gate3_n_total: int
    gate3_deflated_ok: bool          # best sweep Sharpe > expected-max-under-luck
    gate3_expected_max_sharpe: float
    gate3_skipped: bool              # True if no sweep supplied

    # Gate 4 — sample adequacy
    gate4_pass: bool
    gate4_n_trades: int
    gate4_years: float
    gate4_n_regimes: int

    verdict: str                     # promising / noise / cost-fragile / insufficient-sample


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _always_long(data: pd.DataFrame) -> pd.Series:
    return pd.Series(1.0, index=data.index)


def _double_cost(cost_model: CostModel | ATRCostModel,
                 data: pd.DataFrame) -> CostModel | ATRCostModel:
    """Return a copy of the cost model with transaction costs doubled."""
    if isinstance(cost_model, ATRCostModel):
        return ATRCostModel(data, k=cost_model.k * 2, period=cost_model.period)
    # flat CostModel
    return CostModel(
        commission_per_trade=cost_model.commission_per_trade * 2,
        slippage_bps=cost_model.slippage_bps * 2,
    )


def expected_max_sharpe(n_trials: int, sharpe_variance: float) -> float:
    """
    Expected maximum Sharpe ratio under the null (Bailey & Lopez de Prado).

    When you try N configurations on data with no real edge, the *best* one
    you find still looks good purely by luck. This returns how good — the
    expected maximum Sharpe from N independent noise trials whose Sharpe
    estimates have variance `sharpe_variance`.

        E[max SR] = sqrt(V) * ( (1-gamma) * Z^-1(1 - 1/N)
                                +  gamma   * Z^-1(1 - 1/(N*e)) )

    A real edge must clear this bar; clearing it only barely is a red flag.
    """
    if n_trials < 2 or sharpe_variance <= 0:
        return 0.0
    sd = math.sqrt(sharpe_variance)
    q1 = norm.ppf(1.0 - 1.0 / n_trials)
    q2 = norm.ppf(1.0 - 1.0 / (n_trials * math.e))
    return float(sd * ((1.0 - _EULER_GAMMA) * q1 + _EULER_GAMMA * q2))


def _count_regimes(data: pd.DataFrame, window: int = 126) -> int:
    """
    Count distinct market regimes in the window.

    A regime is detected from the rolling 6-month (126-bar) cumulative
    return: a sustained positive stretch is a bull regime, a sustained
    negative stretch a bear regime. Returns how many of {bull, bear} the
    data actually contains (0, 1, or 2).
    """
    rolling = data["Close"].pct_change().fillna(0.0).rolling(window).sum().dropna()
    if rolling.empty:
        return 0
    has_bull = bool((rolling > 0).any())
    has_bear = bool((rolling < 0).any())
    return int(has_bull) + int(has_bear)


# ---------------------------------------------------------------------------
# The gate
# ---------------------------------------------------------------------------

def honesty_gate(
    result: BacktestResult,
    data: pd.DataFrame,
    strategy_fn: Callable[[pd.DataFrame], pd.Series],
    cost_model: CostModel | ATRCostModel = DEFAULT_COST,
    sweep_df: pd.DataFrame | None = None,
    initial_capital: float = 100_000.0,
) -> GateReport:
    """
    Run all four honesty gates on a finished backtest result.

    Parameters
    ----------
    result : BacktestResult
        The strategy's main backtest (already run on `data` with `cost_model`).
    data : pd.DataFrame
        The OHLCV data the result was produced on.
    strategy_fn : callable
        The strategy, re-runnable for the doubled-cost stress test.
    cost_model : CostModel | ATRCostModel
        The cost model used for `result`. Doubled for Gate 2.
    sweep_df : pd.DataFrame | None
        Parameter-sensitivity sweep with a 'Sharpe' column. If None, Gate 3
        is skipped (recorded as a pass, but flagged as skipped).
    initial_capital : float

    Returns
    -------
    GateReport
    """
    m = result.metrics

    # Benchmark: buy-and-hold on the same data, same cost model.
    bah_result = Backtest(data, _always_long, cost_model=cost_model,
                          initial_capital=initial_capital, label="BAH").run()
    bah_sharpe = bah_result.metrics["sharpe"]
    bah_cagr = bah_result.metrics["cagr"]

    # ----- GATE 1: benchmark beat (both CAGR and Sharpe) -----
    sharpe_gap = m["sharpe"] - bah_sharpe
    cagr_gap = m["cagr"] - bah_cagr
    gate1_pass = (m["sharpe"] > bah_sharpe) and (m["cagr"] > bah_cagr)

    # ----- GATE 2: cost honesty (2x stress) -----
    stressed_cost = _double_cost(cost_model, data)
    stressed_result = Backtest(data, strategy_fn, cost_model=stressed_cost,
                               initial_capital=initial_capital,
                               label="Stressed").run()
    stressed_sharpe = stressed_result.metrics["sharpe"]
    sharpe_drop = m["sharpe"] - stressed_sharpe
    # Survives if it still beats buy-and-hold after the cost shock.
    gate2_pass = stressed_sharpe > bah_sharpe

    # ----- GATE 3: complexity / overfit -----
    if sweep_df is None or "Sharpe" not in getattr(sweep_df, "columns", []):
        gate3_skipped = True
        gate3_pass = True
        stability_score = float("nan")
        n_above = 0
        n_total = 0
        deflated_ok = True
        exp_max = float("nan")
    else:
        gate3_skipped = False
        sweep_sharpes = sweep_df["Sharpe"].dropna()
        n_total = int(len(sweep_sharpes))
        n_above = int((sweep_sharpes > bah_sharpe).sum())
        stability_score = float(n_above / n_total) if n_total else 0.0

        exp_max = expected_max_sharpe(n_total, float(sweep_sharpes.var(ddof=1))
                                      if n_total > 1 else 0.0)
        best_sharpe = float(sweep_sharpes.max()) if n_total else float("nan")
        deflated_ok = best_sharpe > exp_max

        # Stable across the grid AND best result not explainable by luck.
        gate3_pass = (stability_score >= 0.5) and deflated_ok

    # ----- GATE 4: sample adequacy -----
    n_trades = int(m["num_trades"])
    n_bars = len(data)
    years = n_bars / TRADING_DAYS
    n_regimes = _count_regimes(data)
    gate4_pass = (n_trades >= 30) and (years >= 2.0) and (n_regimes >= 2)

    # ----- Verdict (harshest applicable label wins) -----
    if not gate4_pass:
        verdict = "insufficient-sample"
    elif not gate2_pass:
        verdict = "cost-fragile"
    elif not (gate1_pass and gate3_pass):
        verdict = "noise"
    else:
        verdict = "promising"

    return GateReport(
        gate1_pass=gate1_pass,
        gate1_sharpe_gap=sharpe_gap,
        gate1_cagr_gap=cagr_gap,
        gate2_pass=gate2_pass,
        gate2_stressed_sharpe=stressed_sharpe,
        gate2_sharpe_drop=sharpe_drop,
        gate3_pass=gate3_pass,
        gate3_stability_score=stability_score,
        gate3_n_above_bah=n_above,
        gate3_n_total=n_total,
        gate3_deflated_ok=deflated_ok,
        gate3_expected_max_sharpe=exp_max,
        gate3_skipped=gate3_skipped,
        gate4_pass=gate4_pass,
        gate4_n_trades=n_trades,
        gate4_years=years,
        gate4_n_regimes=n_regimes,
        verdict=verdict,
    )


# ---------------------------------------------------------------------------
# Report printer
# ---------------------------------------------------------------------------

def print_gate_report(label: str, report: GateReport) -> None:
    def tag(p: bool) -> str:
        return "PASS" if p else "FAIL"

    print(f"\n  {'='*64}")
    print(f"  Honesty Gate — {label}")
    print(f"  {'-'*64}")
    print(
        f"  GATE 1  Benchmark beat   {tag(report.gate1_pass)}  "
        f"Sharpe gap {report.gate1_sharpe_gap:+.3f}, "
        f"CAGR gap {report.gate1_cagr_gap:+.2%}"
    )
    print(
        f"  GATE 2  Cost stress(2x)  {tag(report.gate2_pass)}  "
        f"stressed Sharpe {report.gate2_stressed_sharpe:.3f} "
        f"(drop {report.gate2_sharpe_drop:+.3f})"
    )
    if report.gate3_skipped:
        print(f"  GATE 3  Overfit check    SKIP  (no parameter sweep supplied)")
    else:
        print(
            f"  GATE 3  Overfit check    {tag(report.gate3_pass)}  "
            f"stability {report.gate3_stability_score:.0%} "
            f"({report.gate3_n_above_bah}/{report.gate3_n_total}), "
            f"deflated {'ok' if report.gate3_deflated_ok else 'FLUKE'} "
            f"(E[max] {report.gate3_expected_max_sharpe:.3f})"
        )
    print(
        f"  GATE 4  Sample adequacy  {tag(report.gate4_pass)}  "
        f"{report.gate4_n_trades} trades, {report.gate4_years:.1f}y, "
        f"{report.gate4_n_regimes} regime(s)"
    )
    print(f"  {'-'*64}")
    print(f"  VERDICT: {report.verdict.upper()}")
    print(f"  {'='*64}")
