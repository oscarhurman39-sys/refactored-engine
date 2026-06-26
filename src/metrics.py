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


def extract_trades(position: pd.Series, daily_returns: pd.Series) -> pd.Series:
    """
    Approximate per-trade returns by grouping consecutive non-zero positions.
    Returns a Series of trade P&L values.
    """
    trade_rets = []
    in_trade = False
    current = 0.0

    for i, (pos, ret) in enumerate(zip(position, daily_returns)):
        if pos != 0:
            current += ret
            in_trade = True
        else:
            if in_trade:
                trade_rets.append(current)
                current = 0.0
                in_trade = False

    if in_trade:
        trade_rets.append(current)

    return pd.Series(trade_rets)


def summarize(name: str, equity: pd.Series, net_returns: pd.Series,
              position: pd.Series) -> dict:
    """Build the full metrics dict for one bot run."""
    trades = extract_trades(position, net_returns)
    return {
        "name": name,
        "total_return": float(equity.iloc[-1] / equity.iloc[0] - 1),
        "cagr": cagr(equity),
        "sharpe": sharpe(net_returns),
        "max_drawdown": max_drawdown(equity),
        "win_rate": win_rate(trades),
        "avg_win_loss": avg_win_loss(trades),
        "n_trades": len(trades),
    }


def print_table(results: list[dict]) -> None:
    """Pretty-print a comparison table to stdout."""
    headers = ["Strategy", "Tot Ret", "CAGR", "Sharpe", "Max DD", "Win%", "W/L", "N Trades"]
    rows = []
    for r in results:
        rows.append([
            r["name"],
            f"{r['total_return']:+.1%}",
            f"{r['cagr']:+.1%}",
            f"{r['sharpe']:.2f}" if not np.isnan(r["sharpe"]) else "N/A",
            f"{r['max_drawdown']:.1%}",
            f"{r['win_rate']:.1%}" if not np.isnan(r["win_rate"]) else "N/A",
            f"{r['avg_win_loss']:.2f}" if not np.isnan(r["avg_win_loss"]) else "N/A",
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
