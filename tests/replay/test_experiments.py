from datetime import datetime, timedelta, timezone
from decimal import Decimal

from refactored_engine.backtest.experiments import (
    cost_stress,
    compare_research_replays,
    data_quality_stress,
    final_holdout,
    fragility_verdict,
    monte_carlo_trade_order,
    parameter_sensitivity,
    parameter_sensitivity_grid,
    regime_report,
    walk_forward,
)
from refactored_engine.config.models import AppConfig
from refactored_engine.domain.enums import Mode
from refactored_engine.strategies.cautious_gold import Bar


def mixed_bars(count=460):
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    bars = []
    price = Decimal("2200")
    for index in range(count):
        direction = Decimal("0.45") if (index // 80) % 2 == 0 else Decimal("-0.35")
        price += direction
        opened = price - direction / Decimal("2")
        bars.append(Bar(
            event_id=f"x-{index}", completed_at_utc=start + timedelta(hours=index),
            open=opened, high=max(opened, price) + Decimal("0.12"),
            low=min(opened, price) - Decimal("0.12"), close=price,
        ))
    return bars


def config():
    return AppConfig(mode=Mode.REPLAY)


def fast_config():
    base = AppConfig(mode=Mode.REPLAY)
    strategy = base.strategy.model_copy(update={
        "trend_ema_period": 10,
        "breakout_period": 5,
        "atr_period": 5,
        "session_start_hour_utc": 0,
        "session_end_hour_utc": 24,
    })
    risk = base.risk.model_copy(update={"maximum_slippage_points": Decimal("100")})
    return base.model_copy(update={"strategy": strategy, "risk": risk})


def test_cost_stress_reports_worst_case_and_every_scenario():
    report = cost_stress(
        config(), mixed_bars(), [Decimal("2"), Decimal("10")], [Decimal("0")])
    assert report["type"] == "cost_stress"
    assert len(report["scenarios"]) == 2
    assert "worst_net_profit_loss" in report


def test_parameter_sensitivity_returns_explicit_fragility_verdict():
    report = parameter_sensitivity(
        config(), mixed_bars(), "breakout_period", [18, 20])
    assert len(report["scenarios"]) == 2
    assert isinstance(report["fragile"], bool)
    assert report["parameter"] == "breakout_period"


def test_walk_forward_uses_train_data_only_as_warmup():
    report = walk_forward(config(), mixed_bars(), train_bars=400, test_bars=30)
    assert report["type"] == "walk_forward"
    assert report["windows"][0]["test_start_utc"] > report["windows"][0]["train_start_utc"]
    assert "combined_net_profit_loss" in report


def test_walk_forward_selects_parameters_using_train_scores_only():
    report = walk_forward(
        fast_config(), mixed_bars(90), train_bars=50, test_bars=20,
        selection_parameter="breakout_period", candidate_values=[4, 5],
    )
    assert report["selection_parameter"] == "breakout_period"
    assert len(report["windows"][0]["train_scores"]) == 2
    assert report["windows"][0]["selected_value"] in {"4", "5"}
    assert report["windows"][0]["test_start_utc"] > report["windows"][0]["train_start_utc"]


def test_two_dimensional_sensitivity_and_data_quality_stress_are_hashed():
    bars = mixed_bars(100)
    grid = parameter_sensitivity_grid(
        fast_config(), bars,
        "breakout_period", [4, 5],
        "stop_atr_multiple", [Decimal("1.4"), Decimal("1.5")],
    )
    quality = data_quality_stress(
        fast_config(), bars, delays=[1], missing_every=[10],
        gaps=[(70, Decimal("250"))],
    )
    assert len(grid["scenarios"]) == 4
    assert len(grid["report_sha256"]) == 64
    assert len(quality["scenarios"]) == 3
    assert len(quality["report_sha256"]) == 64
    assert quality["scenarios"][0]["details"]["information_delay_bars"] == 1


def test_monte_carlo_is_fixed_seed_and_refuses_tiny_samples():
    trades = [
        {"net_profit_loss": str(value)}
        for value in (12, -8, 10, -6, 9, -7, 11, -5, 8, -4, 7, -3)
    ]
    first = monte_carlo_trade_order(trades, iterations=200, seed=41)
    second = monte_carlo_trade_order(trades, iterations=200, seed=41)
    too_small = monte_carlo_trade_order(trades[:5], iterations=200, seed=41)
    assert first == second
    assert first["status"] == "COMPLETED"
    assert too_small["status"] == "INSUFFICIENT_SAMPLE"
    assert too_small["fragile"] is True


def test_regime_report_uses_only_information_available_by_entry():
    bars = mixed_bars(100)
    trades = [
        {
            "opened_at": bars[index].completed_at_utc.isoformat(),
            "net_profit_loss": str(Decimal(index - 40)),
        }
        for index in (40, 55, 70, 85)
    ]
    report = regime_report(bars, trades, lookback_bars=12)
    assert sum(item["trade_count"] for item in report["by_market_regime"].values()) == 4
    assert len(report["report_sha256"]) == 64


def test_fragility_verdict_never_claims_proof_of_edge():
    baseline = {"metrics": {"trade_count": 12, "net_profit_loss": "100"}}
    verdict = fragility_verdict(
        baseline,
        sensitivity_reports=[{"fragile": True}],
        monte_carlo_report={"fragile": True, "fragility_reasons": ["path risk"]},
    )
    assert verdict["verdict"] == "FRAGILE"
    assert verdict["is_proof_of_edge"] is False


def test_final_holdout_uses_prior_bars_only_as_warmup():
    bars = mixed_bars(90)
    report = final_holdout(fast_config(), bars, holdout_bars=20)
    assert report["type"] == "final_untouched_holdout"
    assert report["holdout_start_utc"] == bars[-20].completed_at_utc.isoformat()
    assert report["result"]["manifest"]["evaluation_start_utc"] == report["holdout_start_utc"]
    assert "spends the holdout" in report["warning"]


def test_research_comparison_is_descriptive_and_never_claims_an_edge():
    configured = {
        "manifest": {"manifest_sha256": "a" * 64},
        "metrics": {
            "net_profit_loss": "75", "maximum_drawdown_pct": "2",
            "trade_count": 8, "worldmonitor_reductions": 3,
            "worldmonitor_vetoes": 1, "worldmonitor_unavailable_blocks": 0,
        },
    }
    control = {
        "manifest": {"manifest_sha256": "b" * 64},
        "metrics": {
            "net_profit_loss": "100", "maximum_drawdown_pct": "3", "trade_count": 10,
        },
    }
    report = compare_research_replays(configured, control)
    assert report["net_profit_loss_difference"] == "-25"
    assert report["configured_research"]["reductions"] == 3
    assert "cannot prove an edge" in report["warning"]
