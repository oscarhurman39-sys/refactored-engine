"""
backtest_engine.analysis
========================
Walk-forward validation, parameter optimisation, sensitivity sweeps,
and regime analysis tools.
"""
from __future__ import annotations

import logging
from itertools import product as iproduct
from typing import Any, Type

import numpy as np
import pandas as pd
from backtesting import Backtest, Strategy
from sklearn.model_selection import ParameterGrid

from backtest_engine.core import EFFECTIVE_COMMISSION, INITIAL_CASH
from backtest_engine.indicators import detect_regime

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Walk-forward validation
# ---------------------------------------------------------------------------

def walk_forward_validation(
    data: pd.DataFrame,
    strategy_class: Type[Strategy],
    param_grid: dict[str, list],
    train_years: int = 5,
    step_years: int = 1,
    cash: float = INITIAL_CASH,
    commission: float = EFFECTIVE_COMMISSION,
) -> tuple[pd.Series, list[dict]]:
    """
    Sliding walk-forward: for each window, grid-search params on the training
    slice, then test the best params on the next OOS slice.

    Fixed vs naive implementations:
    - ``future_dates[1]`` as test_start so the train_end bar never appears in
      the test slice (loc slicing is inclusive — off-by-one look-ahead otherwise).
    - OOS equity is chained: each period's curve is scaled to continue from the
      previous period's final equity rather than resetting to ``cash`` (which
      produces a sawtooth that overstates volatility and hides compounding).
    - ``except Exception`` not bare ``except`` — KeyboardInterrupt propagates.

    Returns
    -------
    oos_equity : pd.Series
        Chained OOS equity curve starting at ``cash``.
    period_results : list[dict]
        Per-window metrics including IS/OOS Sharpe and best params.
    """
    all_dates = data.index.sort_values()
    end_date = all_dates[-1]
    current_start = all_dates[0]

    oos_equity: pd.Series = pd.Series(dtype=float)
    period_results: list[dict] = []

    while (current_start + pd.DateOffset(years=train_years + step_years)) <= end_date:
        train_end = current_start + pd.DateOffset(years=train_years)
        test_end = train_end + pd.DateOffset(years=step_years)
        train_data = data.loc[current_start:train_end]

        future = data.loc[train_end:].index
        if len(future) < 2:
            break
        test_start = future[1]   # first bar NOT seen during training
        test_data = data.loc[test_start:test_end]

        if len(train_data) < 252 or len(test_data) < 20:
            current_start += pd.DateOffset(years=step_years)
            continue

        best_sharpe: float = -np.inf
        best_params: dict = {}
        keys = list(param_grid.keys())

        for values in iproduct(*param_grid.values()):
            params = dict(zip(keys, values))
            try:
                bt = Backtest(train_data, strategy_class, cash=cash, commission=commission)
                res = bt.run(**params)
                sharpe = res["Sharpe Ratio"]
                if sharpe > best_sharpe:
                    best_sharpe = sharpe
                    best_params = params
            except Exception:
                continue

        if not best_params:
            best_params = {k: v[0] for k, v in param_grid.items()}

        try:
            bt_test = Backtest(test_data, strategy_class, cash=cash, commission=commission)
            res_test = bt_test.run(**best_params)
        except Exception as exc:
            logger.warning("OOS eval failed for window ending %s: %s", test_end, exc)
            current_start += pd.DateOffset(years=step_years)
            continue

        eq_raw = res_test["_equity_curve"]["Equity"]
        if oos_equity.empty:
            oos_equity = eq_raw.copy()
        else:
            scale = oos_equity.iloc[-1] / eq_raw.iloc[0]
            oos_equity = pd.concat([oos_equity, eq_raw * scale])

        period_results.append(
            {
                "train_start": str(current_start.date()),
                "train_end": str(train_end.date()),
                "test_start": str(test_start.date()),
                "test_end": str(test_end.date()),
                "best_params": best_params,
                "is_sharpe": round(best_sharpe, 3),
                "oos_sharpe": round(res_test["Sharpe Ratio"], 3),
                "oos_return": round(res_test["Return [%]"], 2),
                "oos_maxdd": round(res_test["Max. Drawdown [%]"], 2),
            }
        )
        current_start += pd.DateOffset(years=step_years)

    if not oos_equity.empty:
        oos_equity = oos_equity[~oos_equity.index.duplicated(keep="first")]
        oos_equity.sort_index(inplace=True)

    return oos_equity, period_results


def print_walk_forward_results(
    name: str, oos_equity: pd.Series, period_results: list[dict]
) -> None:
    """Pretty-print walk-forward summary with IS/OOS Sharpe decay warning."""
    if not period_results:
        print(f"  {name}: no complete periods — need more data.")
        return

    print(f"\n{'=' * 80}")
    print(f"  Walk-Forward Validation — {name}")
    print(f"{'=' * 80}")
    print(
        f"  {'Train window':<24} {'Test window':<24} {'IS Sharpe':>10} "
        f"{'OOS Sharpe':>11} {'OOS Ret%':>9} {'MaxDD%':>7}"
    )
    print(f"  {'-' * 85}")

    for r in period_results:
        train_rng = f"{r['train_start']} → {r['train_end']}"
        test_rng = f"{r['test_start']} → {r['test_end']}"
        print(
            f"  {train_rng:<24} {test_rng:<24} {r['is_sharpe']:>10.2f} "
            f"{r['oos_sharpe']:>11.2f} {r['oos_return']:>9.1f} {r['oos_maxdd']:>7.1f}"
        )

    avg_oos = np.mean([r["oos_sharpe"] for r in period_results])
    avg_is = np.mean([r["is_sharpe"] for r in period_results])
    decay = avg_is - avg_oos
    overfit_tag = "  ⚠ overfit" if decay > 0.3 else ""
    print(
        f"\n  Avg IS Sharpe: {avg_is:.2f}  |  "
        f"Avg OOS Sharpe: {avg_oos:.2f}  |  "
        f"Decay: {decay:+.2f}{overfit_tag}"
    )

    if not oos_equity.empty:
        years = (oos_equity.index[-1] - oos_equity.index[0]).days / 365.25
        cagr = (
            (oos_equity.iloc[-1] / oos_equity.iloc[0]) ** (1 / years) - 1
            if years > 0
            else 0.0
        )
        rets = oos_equity.pct_change().dropna()
        sharpe = rets.mean() / rets.std() * np.sqrt(252) if rets.std() > 0 else 0.0
        print(f"  Combined OOS CAGR: {cagr:.1%}  |  OOS Sharpe: {sharpe:.2f}")


# ---------------------------------------------------------------------------
# Parameter optimisation (train / val split)
# ---------------------------------------------------------------------------

def optimize_strategy(
    train_data: pd.DataFrame,
    strategy_class: Type[Strategy],
    param_grid: dict[str, list],
    val_years: float = 1.0,
    cash: float = INITIAL_CASH,
    commission: float = EFFECTIVE_COMMISSION,
) -> tuple[dict, float]:
    """
    Grid-search ``param_grid`` on the early portion of ``train_data``, score on
    the last ``val_years`` as a held-out validation set.

    Returns ``(best_params, best_val_sharpe)``.  If every combination fails,
    falls back to the first combo rather than returning ``(None, -inf)`` which
    would crash the caller with ``bt.run(**None)``.
    """
    val_bars = int(val_years * 252)
    split_idx = len(train_data) - val_bars
    if split_idx <= 0 or val_bars < 20:
        raise ValueError(
            f"val_years={val_years} leaves split_idx={split_idx} with only "
            f"{len(train_data)} bars — not enough for a meaningful split."
        )

    train_sub = train_data.iloc[:split_idx]
    val_sub = train_data.iloc[split_idx:]

    all_combos = list(ParameterGrid(param_grid))
    first_valid: dict = all_combos[0] if all_combos else {}
    best_score: float = -np.inf
    best_params: dict = {}

    for params in all_combos:
        try:
            Backtest(train_sub, strategy_class, cash=cash, commission=commission).run(**params)
        except Exception:
            continue
        try:
            val_res = Backtest(val_sub, strategy_class, cash=cash, commission=commission).run(**params)
            score = val_res["Sharpe Ratio"]
            if not best_params:
                first_valid = params
            if score > best_score:
                best_score = score
                best_params = params
        except Exception:
            continue

    return best_params or first_valid, best_score


# ---------------------------------------------------------------------------
# Sensitivity sweep
# ---------------------------------------------------------------------------

def sensitivity_sweep(
    data: pd.DataFrame,
    strategy_class: Type[Strategy],
    param_grid: dict[str, list],
    cash: float = INITIAL_CASH,
    commission: float = EFFECTIVE_COMMISSION,
    label: str = "",
) -> list[dict]:
    """
    Exhaustive grid over ``param_grid``, returns a list of result dicts.
    Prints a line per combo and a range-stability verdict at the end.
    """
    title = f"Sensitivity Sweep{': ' + label if label else ''}"
    print(f"\n===== {title} =====")
    results = []
    keys = list(param_grid.keys())

    for values in iproduct(*param_grid.values()):
        params = dict(zip(keys, values))
        try:
            bt = Backtest(data, strategy_class, cash=cash, commission=commission)
            res = bt.run(**params)
            sharpe = res["Sharpe Ratio"]
            param_str = "  ".join(f"{k}={v}" for k, v in params.items())
            print(f"  {param_str} → Sharpe={sharpe:.2f}")
            results.append({**params, "sharpe": sharpe})
        except Exception as exc:
            logger.debug("Sweep combo %s failed: %s", params, exc)

    sharpes = [r["sharpe"] for r in results]
    if sharpes:
        lo, hi = min(sharpes), max(sharpes)
        tag = (
            "⚠ parameter-sensitive (overfit risk)" if hi - lo > 0.5 else "OK: tight range"
        )
        print(f"  Sharpe range {lo:.2f}–{hi:.2f} — {tag}")
    return results


# ---------------------------------------------------------------------------
# Regime analysis
# ---------------------------------------------------------------------------

def regime_breakdown(
    data: pd.DataFrame,
    results: Any,
    period: int = 14,
) -> dict[str, dict]:
    """
    Split the equity curve into trending / choppy sub-periods and compute
    mean daily return and win-rate for each regime.

    Useful for diagnosing which market conditions a strategy exploits.
    """
    regime = detect_regime(data["Close"], data["High"], data["Low"], period=period)
    equity = results["_equity_curve"]["Equity"]
    daily_ret = equity.pct_change().dropna()

    out: dict[str, dict] = {}
    for r in ("trending", "choppy"):
        mask = regime.reindex(daily_ret.index) == r
        sub = daily_ret[mask]
        if sub.empty:
            out[r] = {"mean_daily_ret": float("nan"), "win_rate": float("nan"), "n_days": 0}
        else:
            out[r] = {
                "mean_daily_ret": float(sub.mean()),
                "win_rate": float((sub > 0).mean()),
                "n_days": int(len(sub)),
            }
    return out
