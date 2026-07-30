from __future__ import annotations

from decimal import Decimal
from math import sqrt

import pandas as pd


def _benchmark_risk_profile(
    benchmark_closes: list[tuple[object, Decimal]] | None,
    strategy_sharpe: float,
) -> dict[str, object]:
    """Risk-adjusted buy-and-hold comparison over the same bars.

    A raw return comparison is not a fair test of skill: this strategy risks a
    fraction of a percent per trade and is flat most of the time, while
    buy-and-hold is fully exposed continuously. Compared on raw return the
    strategy loses to any rising market and wins in any falling one regardless
    of whether it has an edge. Sharpe is scale-free, so it compares them on
    return per unit of risk taken.

    The benchmark series is a gross price path: it excludes the overnight
    financing a real held CFD position would pay, so it flatters buy-and-hold
    and makes this the harder, more conservative bar.
    """
    if not benchmark_closes or len(benchmark_closes) < 3:
        return {
            "benchmark_sharpe": None,
            "benchmark_maximum_drawdown_pct": None,
            "beats_benchmark_risk_adjusted": None,
        }
    prices = pd.Series(
        [float(value) for _, value in benchmark_closes],
        index=[when for when, _ in benchmark_closes],
    )
    benchmark_returns = prices.pct_change().dropna()
    if len(benchmark_returns) < 2:
        return {
            "benchmark_sharpe": None,
            "benchmark_maximum_drawdown_pct": None,
            "beats_benchmark_risk_adjusted": None,
        }
    deviation = float(benchmark_returns.std())
    benchmark_sharpe = (
        float(benchmark_returns.mean()) / deviation * sqrt(24 * 252) if deviation else 0.0
    )
    benchmark_drawdown = prices / prices.cummax() - 1
    return {
        "benchmark_sharpe": benchmark_sharpe,
        "benchmark_maximum_drawdown_pct": float(benchmark_drawdown.min() * 100),
        "beats_benchmark_risk_adjusted": bool(strategy_sharpe > benchmark_sharpe),
    }


def calculate_metrics(equity: list[tuple[object, Decimal]], trades: list[dict[str, object]],
                      starting_balance: Decimal, trading_costs: Decimal,
                      risk_rejections: int, *, total_bars: int = 0,
                      position_bars: int = 0, turnover: Decimal = Decimal("0"),
                      benchmark_start: Decimal | None = None,
                      benchmark_end: Decimal | None = None,
                      benchmark_closes: list[tuple[object, Decimal]] | None = None,
                      cost_breakdown: dict[str, Decimal] | None = None) -> dict[str, object]:
    if not equity:
        return {"starting_balance": str(starting_balance), "ending_balance": str(starting_balance)}
    series = pd.Series([float(value) for _, value in equity], index=[when for when, _ in equity])
    returns = series.pct_change().dropna()
    running_max = series.cummax()
    drawdown = series / running_max - 1
    pnl = [Decimal(str(item["net_profit_loss"])) for item in trades]
    wins = [value for value in pnl if value > 0]
    losses = [value for value in pnl if value < 0]
    std = float(returns.std()) if len(returns) > 1 else 0.0
    period_sharpe = float(returns.mean()) / std if std else 0.0
    sharpe = float(returns.mean()) / std * sqrt(24 * 252) if std else 0.0
    downside = returns[returns < 0]
    downside_std = float(downside.std()) if len(downside) > 1 else 0.0
    sortino = float(returns.mean()) / downside_std * sqrt(24 * 252) if downside_std else 0.0
    gross_profit = sum(wins, Decimal("0"))
    gross_loss = abs(sum(losses, Decimal("0")))
    elapsed_days = max((series.index[-1] - series.index[0]).total_seconds() / 86400, 1 / 24)
    ending_equity = Decimal(str(series.iloc[-1]))
    years = elapsed_days / 365.25
    annualized = (float(ending_equity / starting_balance) ** (1 / years) - 1) * 100 if years > 0 and ending_equity > 0 else 0.0
    daily = series.resample("1D").last().pct_change().dropna()
    monthly = series.resample("ME").last().pct_change().dropna()
    yearly = series.resample("YE").last().pct_change().dropna()
    loss_streak = 0
    maximum_loss_streak = 0
    for value in pnl:
        loss_streak = loss_streak + 1 if value < 0 else 0
        maximum_loss_streak = max(maximum_loss_streak, loss_streak)

    def trade_group(field: str) -> dict[str, dict[str, object]]:
        grouped: dict[str, dict[str, object]] = {}
        for trade in trades:
            key = str(trade[field])
            values = [Decimal(str(item["net_profit_loss"])) for item in trades if str(item[field]) == key]
            grouped[key] = {
                "trades": len(values), "net_profit_loss": str(sum(values, Decimal("0"))),
                "win_rate_pct": sum(value > 0 for value in values) / len(values) * 100,
            }
        return grouped

    benchmark_return = None
    if benchmark_start and benchmark_end:
        benchmark_return = float((benchmark_end / benchmark_start - 1) * 100)
    benchmark = _benchmark_risk_profile(benchmark_closes, sharpe)
    costs = cost_breakdown or {}
    return {
        "starting_balance": str(starting_balance),
        "ending_equity": str(ending_equity),
        "net_profit_loss": str(ending_equity - starting_balance),
        "annualized_return_pct": annualized,
        "maximum_drawdown_pct": float(drawdown.min() * 100),
        "maximum_daily_loss_pct": float(daily.min() * 100) if len(daily) else 0.0,
        "sharpe": sharpe,
        "period_sharpe": period_sharpe,
        "return_observation_count": len(returns),
        "return_skewness": float(returns.skew()) if len(returns) > 2 else 0.0,
        "return_kurtosis": float(returns.kurt()) + 3 if len(returns) > 3 else 3.0,
        "sortino": sortino,
        "profit_factor": float(gross_profit / gross_loss) if gross_loss else None,
        "trade_count": len(trades),
        "win_rate_pct": (len(wins) / len(trades) * 100) if trades else 0.0,
        "average_win": str(gross_profit / len(wins)) if wins else "0",
        "average_loss": str(sum(losses, Decimal("0")) / len(losses)) if losses else "0",
        "largest_loss": str(min(losses)) if losses else "0",
        "maximum_consecutive_losses": maximum_loss_streak,
        "total_trading_costs": str(trading_costs),
        "spread_costs": str(costs.get("spread", Decimal("0"))),
        "commission_costs": str(costs.get("commission", Decimal("0"))),
        "slippage_costs": str(costs.get("slippage", Decimal("0"))),
        "swap_costs": str(costs.get("swap", Decimal("0"))),
        "turnover_quantity": str(turnover),
        "exposure_time_pct": position_bars / total_bars * 100 if total_bars else 0.0,
        "risk_rejections": risk_rejections,
        "benchmark_return_pct": benchmark_return,
        **benchmark,
        "by_side": trade_group("side") if trades else {},
        "by_exit_reason": trade_group("exit_reason") if trades else {},
        "monthly_returns_pct": {str(index.date()): float(value * 100) for index, value in monthly.items()},
        "yearly_returns_pct": {str(index.year): float(value * 100) for index, value in yearly.items()},
    }
