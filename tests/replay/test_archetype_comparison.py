from __future__ import annotations

from decimal import Decimal

import pytest

from refactored_engine.backtest.archetype_comparison import (
    TRIAL_STATE_KEY,
    compare_archetypes,
)
from refactored_engine.config.models import AppConfig, StrategyConfig
from refactored_engine.data.synthetic import synthetic_gold_bars
from refactored_engine.domain.enums import Mode
from refactored_engine.persistence.database import Database


BARS = synthetic_gold_bars(900, seed=21, kind="garch")
PAIR = ["mean_reversion_gold_v1", "breakout_gold_v1"]


def lab_config() -> AppConfig:
    return AppConfig(
        mode=Mode.REPLAY,
        strategy=StrategyConfig(
            trend_ema_period=30, session_start_hour_utc=0, session_end_hour_utc=24,
        ),
    )


def make_database(tmp_path) -> Database:
    database = Database(f"sqlite:///{tmp_path / 'lab.db'}")
    database.initialize()
    return database


def run(bars=BARS, ids=None, **kwargs):
    return compare_archetypes(
        lab_config(), bars, PAIR if ids is None else ids, spread_points=Decimal("30"),
        run_lookahead_check=False, **kwargs,
    )


def test_every_archetype_is_measured_on_identical_inputs():
    report = run()

    assert report["bars"] == len(BARS)
    assert len({entry["strategy_id"] for entry in report["archetypes"]}) == len(PAIR)
    assert report["spread_points"] == "30"


def test_no_best_or_winner_is_ever_declared():
    """The verdict is deliberately one-way. A ranking key would imply the
    comparison can certify an edge, which it cannot."""
    report = run()

    assert report["is_proof_of_edge"] is False
    assert "best" not in report
    assert "winner" not in report
    for entry in report["archetypes"]:
        assert "best" not in entry


def test_each_completed_archetype_carries_a_verdict_and_a_manifest():
    report = run()

    for entry in report["archetypes"]:
        if entry["status"] != "COMPLETED":
            continue
        assert entry["verdict"]["is_proof_of_edge"] is False
        assert len(entry["manifest_sha256"]) == 64
        assert "regime" in entry
        assert "deflated_sharpe" in entry


def test_duplicate_archetypes_are_rejected():
    with pytest.raises(ValueError, match="duplicates"):
        run(ids=["breakout_gold_v1", "breakout_gold_v1"])


def test_an_empty_archetype_list_is_rejected():
    with pytest.raises(ValueError, match="at least one archetype"):
        run(ids=[])


def test_an_archetype_without_enough_warmup_is_skipped_not_silently_run():
    report = run(bars=BARS[:100], ids=["cautious_gold_v1"])

    entry = report["archetypes"][0]
    assert entry["status"] == "SKIPPED"
    assert "warm" in entry["reason"]


def test_trial_count_accumulates_across_runs(tmp_path):
    """Every configuration examined is a trial. A per-run count would
    understate the multiple-testing correction on the next campaign."""
    database = make_database(tmp_path)

    first = run(database=database)
    second = run(database=database)

    assert first["campaign_trials_before"] == 0
    assert second["campaign_trials_before"] == first["campaign_trials_after"]
    assert second["campaign_trials_after"] > first["campaign_trials_after"]
    assert database.get_state(TRIAL_STATE_KEY)["trials"] == second["campaign_trials_after"]


def test_a_leaky_archetype_reports_no_performance_numbers():
    """The whole point of gating on look-ahead first: a strategy that fails
    must not produce a Sharpe anyone could be tempted by."""
    from tests.replay.test_lookahead_detection import FullSampleNormalisingStrategy

    import refactored_engine.backtest.archetype_comparison as module

    original = module.lookahead_report
    module.lookahead_report = lambda *a, **k: {
        "type": "lookahead_check", "clean": False, "checks": [],
        "compared_trades": 5, "inconclusive": False,
        "plain_english": "Truncating the future changed a past decision.",
    }
    try:
        report = compare_archetypes(
            lab_config(), BARS, ["breakout_gold_v1"], spread_points=Decimal("30"),
        )
    finally:
        module.lookahead_report = original

    entry = report["archetypes"][0]
    assert entry["status"] == "LOOKAHEAD_FAILED"
    assert "metrics" not in entry
    assert "verdict" not in entry
    assert report["lookahead_failures"] == ["breakout_gold_v1"]
    assert "before reading anything else" in report["plain_english"]
    assert FullSampleNormalisingStrategy.strategy_id == "full_sample_normalisation"
