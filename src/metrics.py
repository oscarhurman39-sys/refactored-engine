"""
Performance metrics. All inputs are pandas Series indexed by date.
"""
import numpy as np
import pandas as pd

TRADING_DAYS = 252


def cagr(equity: pd.Series) -> float:
    """Compound Annual Growth Rate."""
    n_years = len(equity) / TRADING_DAYS
    if n_years <= 0 or equity.iloc[0] <= 0:
        return float("nan")
    return (equity.iloc[-1] / equity.iloc[0]) ** (1 / n_years) - 1


def sharpe(returns: pd.Series, rf_annual: float = 0.0) -> float:
    """Annualized Sharpe ratio (assumes daily returns)."""
    rf_daily = (1 + rf_annual) ** (1 / TRADING_DAYS) - 1
    excess = returns - rf_daily
    std = excess.std()
    if std == 0 or np.isnan(std):
        return float("nan")
    return (excess.mean() / std) * np.sqrt(TRADING_DAYS)


def max_drawdown(equity: pd.Series) -> float:
    """Peak-to-trough maximum drawdown (as a negative fraction)."""
    running_max = equity.cummax()
    dd = equity / running_max - 1
    return float(dd.min())


def drawdown_series(equity: pd.Series) -> pd.Series:
    """Return the full drawdown time series (values <= 0)."""
    return equity / equity.cummax() - 1


def win_rate(trade_returns: pd.Series) -> float:
    """Fraction of trades with positive return."""
    if len(trade_returns) == 0:
        return float("nan")
    return float((trade_returns > 0).mean())


def avg_win_loss(trade_returns: pd.Series) -> float:
    """Ratio of mean winning return to mean absolute losing return."""
    wins = trade_returns[trade_returns > 0]
    losses = trade_returns[trade_returns < 0]
    if len(losses) == 0 or len(wins) == 0:
        return float("nan")
    return float(wins.mean() / abs(losses.mean()))


def calmar(equity: pd.Series) -> float:
    """Calmar ratio: CAGR / |max drawdown|. Higher = better risk-adjusted return."""
    dd = max_drawdown(equity)
    if dd == 0 or np.isnan(dd):
        return float("nan")
    return cagr(equity) / abs(dd)


def extract_trades(position: pd.Series, daily_returns: pd.Series) -> pd.Series:
    """
    Approximate per-trade returns by grouping consecutive non-zero positions.
    Returns a Series of trade P&L values.
    """
    pos = position.values
    rets = daily_returns.values
    n = len(pos)
    active = (pos != 0).astype(np.int8)

    # Find where trades start (0→non-zero) and end (non-zero→0)
    starts = np.where((active[1:] == 1) & (active[:-1] == 0))[0] + 1
    ends   = np.where((active[:-1] == 1) & (active[1:] == 0))[0] + 1

    if active[0]:
        starts = np.concatenate([[0], starts])
    if active[-1]:
        ends = np.concatenate([ends, [n]])

    return pd.Series([rets[s:e].sum() for s, e in zip(starts, ends)])


def summarize(name: str, equity: pd.Series, net_returns: pd.Series,
              position: pd.Series) -> dict:
    """Build the full metrics dict for one bot run."""
    trades = extract_trades(position, net_returns)
    return {
        "name": name,
        "total_return": float(equity.iloc[-1] / equity.iloc[0] - 1),
        "cagr": cagr(equity),
        "sharpe": sharpe(net_returns),
        "calmar": calmar(equity),
        "max_drawdown": max_drawdown(equity),
        "win_rate": win_rate(trades),
        "avg_win_loss": avg_win_loss(trades),
        "n_trades": len(trades),
    }


def _fmt(val: float, spec: str) -> str:
    """Format a metric value, returning 'N/A' for NaN."""
    return format(val, spec) if not (isinstance(val, float) and np.isnan(val)) else "N/A"


def print_table(results: list[dict]) -> None:
    """Pretty-print a comparison table to stdout."""
    headers = ["Strategy", "Tot Ret", "CAGR", "Sharpe", "Calmar", "Max DD", "Win%", "W/L", "N Trades"]
    rows = []
    for r in results:
        rows.append([
            r["name"],
            f"{r['total_return']:+.1%}",
            _fmt(r["cagr"], "+.1%"),
            _fmt(r["sharpe"], ".2f"),
            _fmt(r.get("calmar", float("nan")), ".2f"),
            f"{r['max_drawdown']:.1%}",
            _fmt(r["win_rate"], ".1%"),
            _fmt(r["avg_win_loss"], ".2f"),
            str(r["n_trades"]),
        ])

    col_widths = [max(len(h), max(len(row[i]) for row in rows))
                  for i, h in enumerate(headers)]

    sep = "+-" + "-+-".join("-" * w for w in col_widths) + "-+"
    fmt = "| " + " | ".join(f"{{:<{w}}}" for w in col_widths) + " |"

    print(sep)
    print(fmt.format(*headers))
    print(sep)
    for row in rows:
        print(fmt.format(*row))
    print(sep)
