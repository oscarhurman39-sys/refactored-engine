from __future__ import annotations

import random
from datetime import datetime
from decimal import Decimal
from statistics import median
from typing import Iterable

from refactored_engine.config.models import AppConfig
from refactored_engine.persistence.database import Database
from refactored_engine.strategies.base import StrategyFactory, default_strategy_factory
from refactored_engine.strategies.cautious_gold import Bar
from .historical_replay import HistoricalReplayEngine
from .manifest import hash_bars, sha256_json


SENSITIVITY_PARAMETERS = {
    "breakout_period", "trend_ema_period", "atr_period",
    "stop_atr_multiple", "target_risk_multiple",
}


def strategy_warmup_bars(
    config: AppConfig, strategy_factory: StrategyFactory | None = None,
) -> int:
    """Warmup the configured strategy declares, rather than one archetype's
    assumption about a four-hour trend filter."""
    return (strategy_factory or default_strategy_factory)(config).required_hourly_bars


def isolated_replay(config: AppConfig, bars: list[Bar], *, spread_points: Decimal,
                    starting_balance: Decimal = Decimal("100000"),
                    trading_start_at=None,
                    information_delay_bars: int = 0,
                    strategy_factory: StrategyFactory | None = None) -> dict[str, object]:
    database = Database("sqlite:///:memory:")
    database.initialize()
    return HistoricalReplayEngine(
        config, database, strategy_factory=strategy_factory,
    ).run(
        bars, starting_balance, spread_points, trading_start_at=trading_start_at,
        information_delay_bars=information_delay_bars,
    )


def final_holdout(
    config: AppConfig,
    bars: list[Bar],
    *,
    holdout_bars: int,
    spread_points: Decimal = Decimal("10"),
    strategy_factory: StrategyFactory | None = None,
) -> dict[str, object]:
    """Evaluate fixed configuration once on the final untouched period."""
    warmup = strategy_warmup_bars(config, strategy_factory)
    if holdout_bars < 1:
        raise ValueError("holdout_bars must be positive")
    if len(bars) < warmup + holdout_bars:
        raise ValueError("Final holdout requires warmup data before the untouched period")
    holdout_start = bars[-holdout_bars].completed_at_utc
    result = isolated_replay(
        config,
        bars,
        spread_points=spread_points,
        trading_start_at=holdout_start,
        strategy_factory=strategy_factory,
    )
    return {
        "type": "final_untouched_holdout",
        "warning": (
            "Opening this result spends the holdout. Reusing it for parameter "
            "selection contaminates the test and must be recorded."
        ),
        "holdout_bars": holdout_bars,
        "holdout_start_utc": holdout_start.isoformat(),
        "holdout_end_utc": bars[-1].completed_at_utc.isoformat(),
        "result": result,
    }


def compare_research_replays(
    configured: dict[str, object], without_research: dict[str, object]
) -> dict[str, object]:
    configured_metrics = configured["metrics"]
    control_metrics = without_research["metrics"]
    return {
        "type": "worldmonitor_replay_comparison",
        "warning": "This comparison describes historical behavior; it cannot prove an edge.",
        "configured_research_manifest": configured["manifest"]["manifest_sha256"],
        "without_research_manifest": without_research["manifest"]["manifest_sha256"],
        "configured_research": {
            "net_profit_loss": configured_metrics["net_profit_loss"],
            "maximum_drawdown_pct": configured_metrics["maximum_drawdown_pct"],
            "trade_count": configured_metrics["trade_count"],
            "reductions": configured_metrics.get("worldmonitor_reductions", 0),
            "vetoes": configured_metrics.get("worldmonitor_vetoes", 0),
            "unavailable_blocks": configured_metrics.get("worldmonitor_unavailable_blocks", 0),
        },
        "without_research": {
            "net_profit_loss": control_metrics["net_profit_loss"],
            "maximum_drawdown_pct": control_metrics["maximum_drawdown_pct"],
            "trade_count": control_metrics["trade_count"],
        },
        "net_profit_loss_difference": str(
            Decimal(str(configured_metrics["net_profit_loss"]))
            - Decimal(str(control_metrics["net_profit_loss"]))
        ),
    }


def cost_stress(config: AppConfig, bars: list[Bar], spreads: Iterable[Decimal],
                slippages: Iterable[Decimal],
                strategy_factory: StrategyFactory | None = None) -> dict[str, object]:
    scenarios: list[dict[str, object]] = []
    for spread in spreads:
        for slippage in slippages:
            stressed_execution = config.execution.model_copy(update={"slippage_points": slippage})
            stressed = config.model_copy(update={"execution": stressed_execution})
            result = isolated_replay(
                stressed, bars, spread_points=spread, strategy_factory=strategy_factory,
            )
            scenarios.append({
                "spread_points": str(spread), "slippage_points": str(slippage),
                "net_profit_loss": result["metrics"]["net_profit_loss"],
                "maximum_drawdown_pct": result["metrics"]["maximum_drawdown_pct"],
                "trade_count": result["metrics"]["trade_count"],
                "period_sharpe": result["metrics"]["period_sharpe"],
                "manifest_sha256": result["manifest"]["manifest_sha256"],
            })
    values = [Decimal(str(item["net_profit_loss"])) for item in scenarios]
    return {
        "type": "cost_stress", "scenarios": scenarios,
        "all_scenarios_profitable": bool(values) and all(value > 0 for value in values),
        "worst_net_profit_loss": str(min(values)) if values else "0",
    }


def parameter_sensitivity(config: AppConfig, bars: list[Bar], parameter: str,
                          values: Iterable[int | Decimal],
                          spread_points: Decimal = Decimal("10"),
                          strategy_factory: StrategyFactory | None = None) -> dict[str, object]:
    if parameter not in SENSITIVITY_PARAMETERS:
        raise ValueError(f"Unsupported sensitivity parameter: {parameter}")
    scenarios: list[dict[str, object]] = []
    for value in values:
        strategy = config.strategy.model_copy(update={parameter: value})
        candidate = config.model_copy(update={"strategy": strategy})
        result = isolated_replay(
            candidate, bars, spread_points=spread_points, strategy_factory=strategy_factory,
        )
        scenarios.append({
            "value": str(value), "net_profit_loss": result["metrics"]["net_profit_loss"],
            "maximum_drawdown_pct": result["metrics"]["maximum_drawdown_pct"],
            "trade_count": result["metrics"]["trade_count"],
            "period_sharpe": result["metrics"]["period_sharpe"],
            "manifest_sha256": result["manifest"]["manifest_sha256"],
        })
    returns = [Decimal(str(item["net_profit_loss"])) for item in scenarios]
    central = Decimal(str(median(returns))) if returns else Decimal("0")
    sign_change = any(item > 0 for item in returns) and any(item < 0 for item in returns)
    range_value = max(returns) - min(returns) if returns else Decimal("0")
    fragile = sign_change or (central != 0 and range_value > abs(central) * 2) or any(
        int(item["trade_count"]) < 5 for item in scenarios)
    return {
        "type": "parameter_sensitivity", "parameter": parameter,
        "scenarios": scenarios, "median_net_profit_loss": str(central),
        "return_range": str(range_value), "sign_change": sign_change,
        "fragile": fragile,
    }


def parameter_sensitivity_grid(
    config: AppConfig,
    bars: list[Bar],
    first_parameter: str,
    first_values: Iterable[int | Decimal],
    second_parameter: str,
    second_values: Iterable[int | Decimal],
    spread_points: Decimal = Decimal("10"),
    strategy_factory: StrategyFactory | None = None,
) -> dict[str, object]:
    """Test parameter interactions without modifying approved configuration."""
    if first_parameter == second_parameter:
        raise ValueError("sensitivity grid parameters must be different")
    for parameter in (first_parameter, second_parameter):
        if parameter not in SENSITIVITY_PARAMETERS:
            raise ValueError(f"Unsupported sensitivity parameter: {parameter}")
    first = list(first_values)
    second = list(second_values)
    if not first or not second:
        raise ValueError("sensitivity grid requires values for both parameters")
    scenarios: list[dict[str, object]] = []
    for first_value in first:
        for second_value in second:
            strategy = config.strategy.model_copy(
                update={first_parameter: first_value, second_parameter: second_value}
            )
            candidate = config.model_copy(update={"strategy": strategy})
            result = isolated_replay(
                candidate, bars, spread_points=spread_points,
                strategy_factory=strategy_factory,
            )
            scenarios.append({
                first_parameter: str(first_value),
                second_parameter: str(second_value),
                "net_profit_loss": result["metrics"]["net_profit_loss"],
                "maximum_drawdown_pct": result["metrics"]["maximum_drawdown_pct"],
                "trade_count": result["metrics"]["trade_count"],
                "period_sharpe": result["metrics"]["period_sharpe"],
                "manifest_sha256": result["manifest"]["manifest_sha256"],
            })
    returns = [Decimal(str(item["net_profit_loss"])) for item in scenarios]
    positive = sum(value > 0 for value in returns)
    negative = sum(value < 0 for value in returns)
    sparse = sum(int(item["trade_count"]) < 5 for item in scenarios)
    fragile = bool(positive and negative) or sparse > len(scenarios) / 2
    return {
        "type": "parameter_sensitivity_grid",
        "parameters": [first_parameter, second_parameter],
        "scenarios": scenarios,
        "positive_scenarios": positive,
        "negative_scenarios": negative,
        "sparse_scenarios": sparse,
        "fragile": fragile,
        "report_sha256": sha256_json(scenarios),
    }


def walk_forward(config: AppConfig, bars: list[Bar], *, train_bars: int,
                 test_bars: int, step_bars: int | None = None,
                 spread_points: Decimal = Decimal("10"),
                 selection_parameter: str | None = None,
                 candidate_values: Iterable[int | Decimal] | None = None,
                 strategy_factory: StrategyFactory | None = None) -> dict[str, object]:
    minimum_warmup = strategy_warmup_bars(config, strategy_factory)
    if train_bars < minimum_warmup:
        raise ValueError(f"train_bars must be at least {minimum_warmup}")
    if test_bars < 1:
        raise ValueError("test_bars must be positive")
    step = step_bars or test_bars
    candidates = list(candidate_values or [])
    if selection_parameter is not None:
        if selection_parameter not in SENSITIVITY_PARAMETERS:
            raise ValueError(f"Unsupported selection parameter: {selection_parameter}")
        if len(candidates) < 2:
            raise ValueError("walk-forward selection requires at least two candidate values")
        if train_bars < minimum_warmup + 1:
            raise ValueError(
                f"train_bars must be at least {minimum_warmup + 1} for train-only selection"
            )
    windows: list[dict[str, object]] = []
    start = 0
    while start + train_bars + test_bars <= len(bars):
        test_start = start + train_bars
        end = test_start + test_bars
        window_bars = bars[start:end]
        selected_config = config
        train_scores: list[dict[str, object]] = []
        if selection_parameter is not None:
            train_slice = bars[start:test_start]
            for value in candidates:
                strategy = config.strategy.model_copy(update={selection_parameter: value})
                candidate = config.model_copy(update={"strategy": strategy})
                train_result = isolated_replay(
                    candidate, train_slice, spread_points=spread_points,
                    strategy_factory=strategy_factory,
                )
                train_scores.append({
                    "value": str(value),
                    "net_profit_loss": train_result["metrics"]["net_profit_loss"],
                    "trade_count": train_result["metrics"]["trade_count"],
                    "manifest_sha256": train_result["manifest"]["manifest_sha256"],
                })
            selected = max(
                train_scores,
                key=lambda item: (Decimal(str(item["net_profit_loss"])), -candidates.index(
                    next(value for value in candidates if str(value) == item["value"])
                )),
            )
            selected_value = next(
                value for value in candidates if str(value) == selected["value"]
            )
            selected_strategy = config.strategy.model_copy(
                update={selection_parameter: selected_value}
            )
            selected_config = config.model_copy(update={"strategy": selected_strategy})
        result = isolated_replay(
            selected_config, window_bars, spread_points=spread_points,
            trading_start_at=bars[test_start].completed_at_utc,
            strategy_factory=strategy_factory,
        )
        windows.append({
            "train_start_utc": bars[start].completed_at_utc.isoformat(),
            "test_start_utc": bars[test_start].completed_at_utc.isoformat(),
            "test_end_utc": bars[end - 1].completed_at_utc.isoformat(),
            "net_profit_loss": result["metrics"]["net_profit_loss"],
            "maximum_drawdown_pct": result["metrics"]["maximum_drawdown_pct"],
            "trade_count": result["metrics"]["trade_count"],
            "manifest_sha256": result["manifest"]["manifest_sha256"],
            "selected_parameter": selection_parameter,
            "selected_value": (
                str(getattr(selected_config.strategy, selection_parameter))
                if selection_parameter else None
            ),
            "train_scores": train_scores,
        })
        start += step
    if not windows:
        raise ValueError("not enough data for one walk-forward window")
    returns = [Decimal(str(item["net_profit_loss"])) for item in windows]
    return {
        "type": "walk_forward", "train_bars": train_bars,
        "test_bars": test_bars, "step_bars": step,
        "selection_parameter": selection_parameter,
        "candidate_values": [str(value) for value in candidates],
        "windows": windows,
        "profitable_windows_pct": sum(value > 0 for value in returns) / len(returns) * 100,
        "combined_net_profit_loss": str(sum(returns, Decimal("0"))),
    }


def data_quality_stress(
    config: AppConfig,
    bars: list[Bar],
    *,
    delays: Iterable[int] = (1, 2),
    missing_every: Iterable[int] = (24, 12),
    gaps: Iterable[tuple[int, Decimal]] = (),
    spread_points: Decimal = Decimal("10"),
    strategy_factory: StrategyFactory | None = None,
) -> dict[str, object]:
    """Challenge results with old information, missing bars, and price gaps."""
    baseline = isolated_replay(
        config, bars, spread_points=spread_points, strategy_factory=strategy_factory,
    )
    baseline_pnl = Decimal(str(baseline["metrics"]["net_profit_loss"]))
    baseline_trades = int(baseline["metrics"]["trade_count"])
    scenarios: list[dict[str, object]] = []

    def record(name: str, scenario_bars: list[Bar], result: dict[str, object], **details) -> None:
        scenarios.append({
            "name": name,
            "details": details,
            "input_bars": len(scenario_bars),
            "input_sha256": hash_bars(scenario_bars),
            "net_profit_loss": result["metrics"]["net_profit_loss"],
            "maximum_drawdown_pct": result["metrics"]["maximum_drawdown_pct"],
            "trade_count": result["metrics"]["trade_count"],
            "manifest_sha256": result["manifest"]["manifest_sha256"],
        })

    for delay in delays:
        if delay < 1:
            raise ValueError("data delays must be positive bar counts")
        result = isolated_replay(
            config, bars, spread_points=spread_points, information_delay_bars=delay,
            strategy_factory=strategy_factory,
        )
        record(f"information_delay_{delay}", bars, result, information_delay_bars=delay)
    for interval in missing_every:
        if interval < 2:
            raise ValueError("missing-data interval must be at least two")
        missing = [bar for index, bar in enumerate(bars) if (index + 1) % interval != 0]
        result = isolated_replay(
            config, missing, spread_points=spread_points, strategy_factory=strategy_factory,
        )
        record(
            f"missing_every_{interval}", missing, result,
            removed_bars=len(bars) - len(missing), interval=interval,
        )
    for index, gap_points in gaps:
        gapped = inject_gap(bars, index, gap_points, config.instrument.tick_size)
        result = isolated_replay(
            config, gapped, spread_points=spread_points, strategy_factory=strategy_factory,
        )
        record(
            f"gap_{index}_{gap_points}", gapped, result,
            bar_index=index, gap_points=str(gap_points),
        )

    reasons: list[str] = []
    for scenario in scenarios:
        scenario_pnl = Decimal(str(scenario["net_profit_loss"]))
        scenario_trades = int(scenario["trade_count"])
        if baseline_pnl > 0 >= scenario_pnl:
            reasons.append(f"{scenario['name']}: positive baseline became non-positive")
        if baseline_trades >= 5 and scenario_trades < baseline_trades / 2:
            reasons.append(f"{scenario['name']}: more than half the trades disappeared")
    return {
        "type": "data_quality_stress",
        "baseline": {
            "net_profit_loss": str(baseline_pnl),
            "maximum_drawdown_pct": baseline["metrics"]["maximum_drawdown_pct"],
            "trade_count": baseline_trades,
            "manifest_sha256": baseline["manifest"]["manifest_sha256"],
        },
        "scenarios": scenarios,
        "fragile": bool(reasons),
        "fragility_reasons": sorted(set(reasons)),
        "report_sha256": sha256_json(scenarios),
    }


def inject_gap(
    bars: list[Bar], index: int, gap_points: Decimal, tick_size: Decimal
) -> list[Bar]:
    if not 0 <= index < len(bars):
        raise ValueError("gap index is outside the input bars")
    delta = gap_points * tick_size
    stressed = list(bars)
    source = stressed[index]
    stressed[index] = Bar(
        event_id=f"{source.event_id}-gap-{gap_points}",
        completed_at_utc=source.completed_at_utc,
        open=source.open + delta,
        high=source.high + delta,
        low=source.low + delta,
        close=source.close + delta,
    )
    return stressed


def monte_carlo_trade_order(
    trades: list[dict[str, object]],
    *,
    starting_balance: Decimal = Decimal("100000"),
    iterations: int = 2000,
    seed: int = 7,
    drawdown_limit_pct: Decimal = Decimal("4"),
) -> dict[str, object]:
    """Reshuffle realized trade outcomes; never invent or resample profits."""
    if iterations < 1:
        raise ValueError("Monte Carlo iterations must be positive")
    pnl = [Decimal(str(trade["net_profit_loss"])) for trade in trades]
    input_hash = sha256_json([str(value) for value in pnl])
    if len(pnl) < 10:
        return {
            "type": "monte_carlo_trade_order",
            "status": "INSUFFICIENT_SAMPLE",
            "trade_count": len(pnl),
            "minimum_required": 10,
            "iterations": 0,
            "seed": seed,
            "input_sha256": input_hash,
            "fragile": True,
            "fragility_reasons": ["Fewer than 10 closed trades cannot support reshuffling analysis"],
        }
    rng = random.Random(seed)
    drawdowns: list[Decimal] = []
    streaks: list[int] = []
    limit_breaches = 0
    for _ in range(iterations):
        path = list(pnl)
        rng.shuffle(path)
        equity = starting_balance
        peak = starting_balance
        maximum_drawdown = Decimal("0")
        current_streak = 0
        maximum_streak = 0
        for value in path:
            equity += value
            peak = max(peak, equity)
            drawdown = (peak - equity) / peak * Decimal("100") if peak > 0 else Decimal("100")
            maximum_drawdown = max(maximum_drawdown, drawdown)
            current_streak = current_streak + 1 if value < 0 else 0
            maximum_streak = max(maximum_streak, current_streak)
        drawdowns.append(maximum_drawdown)
        streaks.append(maximum_streak)
        if maximum_drawdown >= drawdown_limit_pct:
            limit_breaches += 1
    positive = [value for value in pnl if value > 0]
    gross_profit = sum(positive, Decimal("0"))
    largest_share = max(positive) / gross_profit if gross_profit > 0 else Decimal("0")
    p95_drawdown = _percentile(drawdowns, Decimal("0.95"))
    reasons: list[str] = []
    if len(pnl) < 30:
        reasons.append("Fewer than 30 trades makes path-risk estimates unstable")
    if largest_share > Decimal("0.50"):
        reasons.append("More than half of gross profit came from one trade")
    if p95_drawdown >= drawdown_limit_pct:
        reasons.append("The 95th-percentile reshuffled drawdown reaches the configured limit")
    return {
        "type": "monte_carlo_trade_order",
        "status": "COMPLETED",
        "trade_count": len(pnl),
        "iterations": iterations,
        "seed": seed,
        "input_sha256": input_hash,
        "maximum_drawdown_pct": {
            "median": str(_percentile(drawdowns, Decimal("0.50"))),
            "p95": str(p95_drawdown),
            "p99": str(_percentile(drawdowns, Decimal("0.99"))),
        },
        "maximum_consecutive_losses": {
            "median": _percentile_int(streaks, Decimal("0.50")),
            "p95": _percentile_int(streaks, Decimal("0.95")),
            "p99": _percentile_int(streaks, Decimal("0.99")),
        },
        "drawdown_limit_breach_pct": limit_breaches / iterations * 100,
        "largest_trade_share_of_gross_profit_pct": str(largest_share * Decimal("100")),
        "fragile": bool(reasons),
        "fragility_reasons": reasons,
    }


def regime_report(
    bars: list[Bar],
    trades: list[dict[str, object]],
    *,
    lookback_bars: int = 24,
    trend_threshold_pct: Decimal = Decimal("0.30"),
    low_volatility_pct: Decimal = Decimal("0.08"),
    high_volatility_pct: Decimal = Decimal("0.25"),
) -> dict[str, object]:
    """Explain trade outcomes using only bars completed by each entry time."""
    if lookback_bars < 2:
        raise ValueError("regime lookback must be at least two bars")
    buckets: dict[str, list[Decimal]] = {}
    sessions: dict[str, list[Decimal]] = {}
    unclassified = 0
    for trade in trades:
        opened_at = datetime.fromisoformat(str(trade["opened_at"]))
        visible = [bar for bar in bars if bar.completed_at_utc <= opened_at]
        if len(visible) < lookback_bars + 1:
            unclassified += 1
            continue
        window = visible[-(lookback_bars + 1):]
        trend = (window[-1].close / window[0].close - Decimal("1")) * Decimal("100")
        average_range = sum(
            (bar.high - bar.low for bar in window[1:]), Decimal("0")
        ) / Decimal(lookback_bars)
        volatility = average_range / window[-1].close * Decimal("100")
        direction = (
            "UPTREND" if trend >= trend_threshold_pct
            else "DOWNTREND" if trend <= -trend_threshold_pct
            else "SIDEWAYS"
        )
        vol = (
            "LOW_VOL" if volatility <= low_volatility_pct
            else "HIGH_VOL" if volatility >= high_volatility_pct
            else "NORMAL_VOL"
        )
        pnl = Decimal(str(trade["net_profit_loss"]))
        buckets.setdefault(f"{direction}_{vol}", []).append(pnl)
        hour = opened_at.hour
        session = "EUROPE" if 7 <= hour < 13 else "US_OVERLAP" if 13 <= hour < 17 else "OTHER"
        sessions.setdefault(session, []).append(pnl)

    def summarize(groups: dict[str, list[Decimal]]) -> dict[str, dict[str, object]]:
        return {
            key: {
                "trade_count": len(values),
                "net_profit_loss": str(sum(values, Decimal("0"))),
                "win_rate_pct": sum(value > 0 for value in values) / len(values) * 100,
                "average_profit_loss": str(sum(values, Decimal("0")) / len(values)),
            }
            for key, values in sorted(groups.items())
        }

    result = {
        "type": "regime_report",
        "lookback_bars": lookback_bars,
        "by_market_regime": summarize(buckets),
        "by_session": summarize(sessions),
        "unclassified_trades": unclassified,
    }
    result["report_sha256"] = sha256_json(result)
    return result


def fragility_verdict(
    baseline: dict[str, object],
    *,
    sensitivity_reports: Iterable[dict[str, object]] = (),
    data_quality_report: dict[str, object] | None = None,
    monte_carlo_report: dict[str, object] | None = None,
    significance_report: dict[str, object] | None = None,
) -> dict[str, object]:
    """Combine challenge evidence without ever declaring a strategy robust."""
    reasons: list[str] = []
    metrics = baseline["metrics"]
    if int(metrics.get("trade_count", 0)) < 30:
        reasons.append("Fewer than 30 closed trades")
    if Decimal(str(metrics.get("net_profit_loss", "0"))) <= 0:
        reasons.append("Baseline net result is not positive after modeled costs")
    if metrics.get("beats_benchmark_risk_adjusted") is False:
        reasons.append(
            "Risk-adjusted result did not beat buy-and-hold over the same bars"
        )
    if any(bool(report.get("fragile")) for report in sensitivity_reports):
        reasons.append("Parameter sensitivity contains a fragility warning")
    if data_quality_report and data_quality_report.get("fragile"):
        reasons.append("Data-quality stresses materially changed the result")
    if monte_carlo_report and monte_carlo_report.get("fragile"):
        reasons.extend(str(item) for item in monte_carlo_report.get("fragility_reasons", []))
    if significance_report and not significance_report.get("passes_95_pct_threshold"):
        reasons.append("Sharpe significance did not clear the disclosed-trials 95% threshold")
    unique = list(dict.fromkeys(reasons))
    return {
        "verdict": "FRAGILE" if unique else "NOT_YET_PROVEN_FRAGILE",
        "is_proof_of_edge": False,
        "reasons": unique,
        "plain_english": (
            "The result failed one or more robustness checks."
            if unique else
            "These checks did not expose fragility, but they do not prove a real trading edge."
        ),
    }


def _percentile(values: list[Decimal], probability: Decimal) -> Decimal:
    ordered = sorted(values)
    position = int(
        ((Decimal(len(ordered) - 1) * probability).to_integral_value(rounding="ROUND_HALF_UP"))
    )
    return ordered[position]


def _percentile_int(values: list[int], probability: Decimal) -> int:
    ordered = sorted(values)
    position = int(
        ((Decimal(len(ordered) - 1) * probability).to_integral_value(rounding="ROUND_HALF_UP"))
    )
    return ordered[position]
