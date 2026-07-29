from datetime import datetime, timedelta, timezone
from decimal import Decimal

from refactored_engine.backtest.historical_replay import HistoricalReplayEngine, OpenPosition
from refactored_engine.config.models import AppConfig, ResearchConfig, ResearchToolConfig
from refactored_engine.domain.enums import Mode, Side
from refactored_engine.domain.models import ResearchEvidence, ResearchWarning
from refactored_engine.persistence.database import Database
from refactored_engine.research.repository import ResearchRepository
from refactored_engine.strategies.cautious_gold import Bar


def trending_bars(count=430):
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    bars = []
    for index in range(count):
        close = Decimal("2200") + Decimal(index) * Decimal("0.50")
        opened = close - Decimal("0.25")
        bars.append(Bar(
            event_id=f"h-{index}", completed_at_utc=start + timedelta(hours=index),
            open=opened, high=close + Decimal("0.10"), low=opened - Decimal("0.10"), close=close,
        ))
    return bars


def replay(tmp_path, name):
    config = AppConfig(mode=Mode.REPLAY)
    database = Database(f"sqlite:///{tmp_path / name}")
    database.initialize()
    return HistoricalReplayEngine(config, database).run(
        trending_bars(), starting_balance=Decimal("100000"), spread_points=Decimal("2"))


def test_replay_runs_through_strategy_risk_execution_and_audit(tmp_path):
    result = replay(tmp_path, "one.db")
    assert result["manifest"]["bars"] == 430
    assert result["metrics"]["trade_count"] > 0
    assert result["metrics"]["risk_rejections"] >= 0
    assert len(result["manifest"]["input_sha256"]) == 64
    assert len(result["manifest"]["config_sha256"]) == 64
    assert len(result["manifest"]["manifest_sha256"]) == 64
    assert "exposure_time_pct" in result["metrics"]
    assert "benchmark_return_pct" in result["metrics"]
    assert Decimal(result["metrics"]["spread_costs"]) > 0
    assert "commission_costs" in result["metrics"]
    assert "slippage_costs" in result["metrics"]
    assert "swap_costs" in result["metrics"]
    assert all(trade["exit_reason"] in {"STOP", "TARGET"} for trade in result["trades"])


def test_replay_is_reproducible_for_identical_inputs(tmp_path):
    first = replay(tmp_path, "first.db")
    second = replay(tmp_path, "second.db")
    assert first["manifest"] == second["manifest"]
    assert first["metrics"] == second["metrics"]
    assert first["trades"] == second["trades"]


def test_replay_rejects_insufficient_warmup(tmp_path):
    config = AppConfig(mode=Mode.REPLAY)
    database = Database(f"sqlite:///{tmp_path / 'short.db'}")
    database.initialize()
    engine = HistoricalReplayEngine(config, database)
    try:
        engine.run(trending_bars(100))
    except ValueError as error:
        assert "warm" in str(error).lower()
    else:
        raise AssertionError("short replay should fail")


def test_close_signal_is_only_filled_from_the_next_bar_open(tmp_path):
    base = AppConfig(mode=Mode.REPLAY)
    strategy = base.strategy.model_copy(update={
        "trend_ema_period": 10,
        "breakout_period": 5,
        "atr_period": 5,
        "session_start_hour_utc": 0,
        "session_end_hour_utc": 24,
    })
    risk = base.risk.model_copy(update={"maximum_slippage_points": Decimal("100")})
    config = base.model_copy(update={"strategy": strategy, "risk": risk})
    bars = trending_bars(90)
    database = Database(f"sqlite:///{tmp_path / 'timing.db'}")
    database.initialize()

    result = HistoricalReplayEngine(config, database).run(
        bars, spread_points=Decimal("2"),
    )

    assert result["trades"]
    for trade in result["trades"]:
        signal_time = datetime.fromisoformat(trade["signal_time"])
        opened_at = datetime.fromisoformat(trade["opened_at"])
        assert opened_at >= signal_time
        next_bar = next(
            bar for index, bar in enumerate(bars)
            if index > 0 and bars[index - 1].completed_at_utc == opened_at
        )
        expected_ask = next_bar.open + Decimal("0.01")
        assert Decimal(trade["entry_price"]) == expected_ask
        assert Decimal(trade["entry_price"]) != Decimal(trade["signal_suggested_entry"])
    assert result["manifest"]["engine"] == "historical-replay-v3-next-open"


def test_replay_applies_only_point_in_time_research_and_counts_reductions(tmp_path):
    base = AppConfig(mode=Mode.REPLAY)
    strategy = base.strategy.model_copy(update={
        "trend_ema_period": 10,
        "breakout_period": 5,
        "atr_period": 5,
        "session_start_hour_utc": 0,
        "session_end_hour_utc": 24,
    })
    risk = base.risk.model_copy(update={"maximum_slippage_points": Decimal("100")})
    research = ResearchConfig(
        enabled=True,
        maximum_age_minutes=10080,
        tools=[ResearchToolConfig(
            name="get_market_data",
            required=True,
            maximum_age_minutes=10080,
            ttl_minutes=10080,
        )],
    )
    config = base.model_copy(update={"strategy": strategy, "risk": risk, "research": research})
    bars = trending_bars(90)
    before_start = bars[0].completed_at_utc - timedelta(hours=1)
    after_end = bars[-1].completed_at_utc + timedelta(hours=2)
    database = Database(f"sqlite:///{tmp_path / 'research-replay.db'}")
    database.initialize()
    repository = ResearchRepository(database)
    evidence = ResearchEvidence(
        evidence_id="historical-evidence-1",
        provider="worldmonitor-archive",
        provider_record_id="archive-1",
        tool_name="get_market_data",
        request_arguments={},
        observed_at_utc=before_start,
        collected_at_utc=before_start,
        expires_at_utc=after_end,
        is_stale=False,
        raw_payload_hash="a" * 64,
        raw_payload_location="verified-archive/evidence.json",
        summary="prospectively captured test evidence",
    )
    repository.append_evidence(evidence)
    repository.append_warning(ResearchWarning(
        warning_id="historical-warning-1",
        instrument="XAUUSD",
        as_of_utc=before_start,
        expires_at_utc=after_end,
        severity="CAUTION",
        confidence=Decimal("1"),
        maximum_risk_multiplier=Decimal("0.25"),
        direction="NEUTRAL",
        reason_codes=["PROSPECTIVE_TEST_CAUTION"],
        evidence_ids=[evidence.evidence_id],
        generator_name="test-reviewed-policy",
        generator_version="1",
    ))

    reduced = HistoricalReplayEngine(config, database).run(
        bars, spread_points=Decimal("2"),
    )
    baseline_database = Database(f"sqlite:///{tmp_path / 'baseline-replay.db'}")
    baseline_database.initialize()
    baseline = HistoricalReplayEngine(
        config.model_copy(update={"research": ResearchConfig(enabled=False)}),
        baseline_database,
    ).run(bars, spread_points=Decimal("2"))

    assert reduced["metrics"]["worldmonitor_reductions"] > 0
    assert reduced["metrics"]["worldmonitor_vetoes"] == 0
    assert reduced["metrics"]["worldmonitor_unavailable_blocks"] == 0
    assert reduced["manifest"]["research_enabled"] is True
    assert Decimal(reduced["trades"][0]["quantity"]) < Decimal(baseline["trades"][0]["quantity"])


def test_replay_financing_uses_configured_triple_weekday(tmp_path):
    base = AppConfig(mode=Mode.REPLAY)
    execution = base.execution.model_copy(update={
        "overnight_financing_per_lot": Decimal("2"),
        "financing_rollover_hour_utc": 22,
        "triple_financing_weekday": 2,
    })
    config = base.model_copy(update={"execution": execution})
    database = Database(f"sqlite:///{tmp_path / 'financing-unit.db'}")
    database.initialize()
    engine = HistoricalReplayEngine(config, database)
    opened = datetime(2026, 7, 29, 20, tzinfo=timezone.utc)
    position = OpenPosition(
        side=Side.BUY,
        quantity=Decimal("2"),
        entry_price=Decimal("2300"),
        stop_price=Decimal("2290"),
        target_price=None,
        opened_at=opened,
        entry_cost=Decimal("0"),
        entry_spread_cost=Decimal("0"),
        entry_slippage_cost=Decimal("0"),
        signal_time=opened,
        signal_entry=Decimal("2300"),
    )
    rollover = Bar(
        event_id="rollover",
        completed_at_utc=datetime(2026, 7, 29, 22, tzinfo=timezone.utc),
        open=Decimal("2300"), high=Decimal("2301"),
        low=Decimal("2299"), close=Decimal("2300"),
    )

    assert engine._financing_charge(position, rollover) == Decimal("12")
