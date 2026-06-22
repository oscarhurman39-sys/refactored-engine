"""
Performance metrics computed from a daily equity curve and trade log.

All metrics are annualised to 252 trading days.
"""

import numpy as np
import pandas as pd


TRADING_DAYS = 252


def _max_drawdown(equity: pd.Series) -> float:
    """Peak-to-trough drawdown as a positive fraction (0.20 = 20% loss)."""
    rolling_peak = equity.cummax()
    drawdown = (equity - rolling_peak) / rolling_peak
    return float(-drawdown.min())


def _cagr(equity: pd.Series) -> float:
    n_years = len(equity) / TRADING_DAYS
    if n_years <= 0:
        return float("nan")
    return float((equity.iloc[-1] / equity.iloc[0]) ** (1 / n_years) - 1)


def _sharpe(daily_returns: pd.Series, risk_free_rate: float = 0.05) -> float:
    rf_daily = (1 + risk_free_rate) ** (1 / TRADING_DAYS) - 1
    excess = daily_returns - rf_daily
    if excess.std() == 0:
        return float("nan")
    return float(excess.mean() / excess.std() * np.sqrt(TRADING_DAYS))


def compute_metrics(
    equity: pd.Series,
    daily_returns: pd.Series,
    trades: pd.DataFrame | None = None,
    risk_free_rate: float = 0.05,
) -> dict:
    """
    Parameters
    ----------
    equity : pd.Series
        Portfolio value over time, starting at initial capital.
    daily_returns : pd.Series
        Net daily return (already cost-adjusted).
    trades : pd.DataFrame or None
        Rows with at minimum a 'pnl' column (per-trade P&L).
        If None, win-rate / avg-win-loss-ratio are omitted.
    risk_free_rate : float
        Annual risk-free rate for Sharpe calculation.

    Returns
    -------
    dict with keys:
        total_return, cagr, sharpe, max_drawdown,
        num_trades, win_rate, avg_win_loss_ratio
    """
    total_return = float((equity.iloc[-1] / equity.iloc[0]) - 1)

    result = {
        "total_return": total_return,
        "cagr": _cagr(equity),
        "sharpe": _sharpe(daily_returns, risk_free_rate),
        "max_drawdown": _max_drawdown(equity),
        "num_trades": 0,
        "win_rate": float("nan"),
        "avg_win_loss_ratio": float("nan"),
    }

    if trades is not None and len(trades) > 0 and "pnl" in trades.columns:
        pnl = trades["pnl"]
        result["num_trades"] = len(pnl)
        wins = pnl[pnl > 0]
        losses = pnl[pnl <= 0]
        result["win_rate"] = float(len(wins) / len(pnl)) if len(pnl) else float("nan")
        avg_win = wins.mean() if len(wins) else 0.0
        avg_loss = abs(losses.mean()) if len(losses) else float("nan")
        result["avg_win_loss_ratio"] = (
            float(avg_win / avg_loss) if avg_loss and avg_loss != 0 else float("nan")
        )

    return result


def print_metrics(label: str, m: dict) -> None:
    """Pretty-print a metrics dict."""
    print(f"\n{'='*50}")
    print(f"  {label}")
    print(f"{'='*50}")
    print(f"  Total return   : {m['total_return']:>10.2%}")
    print(f"  CAGR           : {m['cagr']:>10.2%}")
    print(f"  Sharpe ratio   : {m['sharpe']:>10.3f}")
    print(f"  Max drawdown   : {m['max_drawdown']:>10.2%}")
    print(f"  Num trades     : {m['num_trades']:>10}")
    if not np.isnan(m["win_rate"]):
        print(f"  Win rate       : {m['win_rate']:>10.2%}")
    if not np.isnan(m["avg_win_loss_ratio"]):
        print(f"  Avg win/loss   : {m['avg_win_loss_ratio']:>10.3f}")
    print(f"{'='*50}")
