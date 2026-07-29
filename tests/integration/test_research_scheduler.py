from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

from refactored_engine.app.paper_runtime import PaperRuntime
from refactored_engine.config.models import (
    AppConfig,
    ResearchConfig,
    ResearchRuleConfig,
    ResearchToolConfig,
)
from refactored_engine.domain.enums import Mode, Side
from refactored_engine.domain.models import MarketObservation, ResearchEvidence, TradeProposal
from refactored_engine.persistence.database import Database
from refactored_engine.monitoring.audit import AuditChainBuilder
from refactored_engine.research.policy import DeterministicWarningPolicy
from refactored_engine.research.repository import ResearchRepository
from refactored_engine.research.scheduler import WorldMonitorScheduler
from refactored_engine.research.worldmonitor import WorldMonitorBoundary
from refactored_engine.strategies.cautious_gold import Bar


NOW = datetime(2026, 7, 29, 12, 0, tzinfo=timezone.utc)


class MutableClock:
    def __init__(self, current=NOW):
        self.current = current

    def __call__(self):
        return self.current


class FakeWorldMonitor:
    def __init__(self, clock: MutableClock, *, fail=False, tool_error=False):
        self.clock = clock
        self.fail = fail
        self.tool_error = tool_error
        self.calls = 0

    def list_tools(self):
        return {
            "tools": [
                {
                    "name": "get_market_data",
                    "description": "market cache",
                    "inputSchema": {
                        "type": "object",
                        "properties": {"region": {"type": "string", "enum": ["global"]}},
                        "required": ["region"],
                        "additionalProperties": False,
                    },
                },
                {
                    "name": "get_conflict_events",
                    "description": "conflict cache",
                    "inputSchema": {"type": "object", "properties": {}},
                },
            ]
        }

    def call_tool(self, name, **arguments):
        self.calls += 1
        if self.fail:
            raise ConnectionError("provider offline with secret-like text wm_live_do_not_store")
        if self.tool_error:
            return {
                "isError": True,
                "content": [{"type": "text", "text": "quota unavailable"}],
            }
        payload = {
            "cached_at": self.clock.current.isoformat().replace("+00:00", "Z"),
            "stale": False,
            "data": {"alerts": [{"severity": "critical"}]},
            "tool": name,
            "arguments": arguments,
        }
        return {"content": [{"type": "text", "text": json.dumps(payload)}]}


def research_config(*, two_tools=False):
    tools = [
        ResearchToolConfig(
            name="get_market_data",
            category="MARKET",
            arguments={"region": "global"},
            required=True,
            poll_minutes=30,
            ttl_minutes=120,
        )
    ]
    if two_tools:
        tools.append(ResearchToolConfig(
            name="get_conflict_events",
            category="CONFLICT",
            arguments={},
            required=True,
            poll_minutes=30,
            ttl_minutes=120,
        ))
    return ResearchConfig(
        enabled=True,
        maximum_attempts=2,
        initial_retry_seconds=Decimal("0"),
        tools=tools,
        rules=[ResearchRuleConfig(
            rule_id="critical-alert",
            tool_name="get_market_data",
            path="data.alerts.*.severity",
            operator="EQ",
            value="critical",
            severity="HIGH",
            confidence=Decimal("1"),
            maximum_risk_multiplier=Decimal("0.25"),
            direction="NEUTRAL",
            reason_codes=["WORLDMONITOR_CRITICAL_ALERT"],
        )],
    )


def make_database(tmp_path, name="research.db"):
    database = Database(f"sqlite:///{tmp_path / name}")
    database.initialize()
    return database


def test_scheduler_discovers_validates_stores_raw_then_creates_warning(tmp_path):
    clock = MutableClock()
    client = FakeWorldMonitor(clock)
    database = make_database(tmp_path)
    boundary = WorldMonitorBoundary(client, tmp_path / "evidence", now=clock, sleep=lambda _: None)
    scheduler = WorldMonitorScheduler(
        boundary, database, research_config(), now=clock, sleep=lambda _: None,
    )

    first = scheduler.run_once()
    second = scheduler.run_once()

    assert first["collected"] == 1
    assert first["warnings_created"] == 1
    assert first["active_multiplier"] == "0.25"
    assert first["required_tools_fresh"] is True
    assert second["collected"] == 0
    assert client.calls == 1
    record_types = [row["record_type"] for row in database.records()]
    assert record_types.index("research_evidence") < record_types.index("research_warning")
    evidence = ResearchRepository(database).snapshot(NOW, research_config()).evidence[0]
    assert Path(evidence.raw_payload_location).is_file()
    assert hashlib.sha256(Path(evidence.raw_payload_location).read_bytes()).hexdigest() == evidence.raw_payload_hash

    restarted = WorldMonitorScheduler(
        boundary, database, research_config(), now=clock, sleep=lambda _: None,
    )
    assert restarted.run_once()["collected"] == 0
    assert client.calls == 1


def test_scheduler_persists_tool_level_failure_without_fabricating_evidence(tmp_path):
    clock = MutableClock()
    client = FakeWorldMonitor(clock, tool_error=True)
    database = make_database(tmp_path)
    scheduler = WorldMonitorScheduler(
        WorldMonitorBoundary(client, tmp_path / "evidence", now=clock, sleep=lambda _: None),
        database,
        research_config(),
        now=clock,
        sleep=lambda _: None,
    )

    result = scheduler.run_once()

    assert result["failed"] == 1
    assert result["required_tools_fresh"] is False
    assert database.records("research_evidence") == []
    errors = ResearchRepository(database).latest_collection_errors()
    assert len(errors) == 1
    assert errors[0].status == "ERROR"
    assert errors[0].retry_count == 1


def test_collection_failure_message_does_not_persist_provider_exception_text(tmp_path):
    clock = MutableClock()
    database = make_database(tmp_path)
    scheduler = WorldMonitorScheduler(
        WorldMonitorBoundary(
            FakeWorldMonitor(clock, fail=True), tmp_path / "evidence", now=clock,
            sleep=lambda _: None,
        ),
        database,
        research_config(),
        now=clock,
        sleep=lambda _: None,
    )

    scheduler.run_once()

    serialized = json.dumps(database.records())
    assert "wm_live_do_not_store" not in serialized
    assert "ConnectionError" in serialized


def test_discovery_failure_is_persisted_as_blocked_without_provider_text(tmp_path):
    class DiscoveryFailureWorldMonitor(FakeWorldMonitor):
        def list_tools(self):
            raise ConnectionError("catalog secret wm_catalog_do_not_store")

    clock = MutableClock()
    database = make_database(tmp_path)
    scheduler = WorldMonitorScheduler(
        WorldMonitorBoundary(
            DiscoveryFailureWorldMonitor(clock), tmp_path / "evidence", now=clock,
            sleep=lambda _: None,
        ),
        database,
        research_config(),
        now=clock,
        sleep=lambda _: None,
    )

    result = scheduler.run_once()

    assert result["failed"] == 1
    assert result["required_tools_fresh"] is False
    assert result["discovery_error_type"] == "ConnectionError"
    assert len(database.records("research_scheduler_run")) == 1
    assert "wm_catalog_do_not_store" not in json.dumps(database.records())


def test_existing_restrictive_warning_survives_later_provider_outage(tmp_path):
    clock = MutableClock()
    client = FakeWorldMonitor(clock)
    database = make_database(tmp_path)
    scheduler = WorldMonitorScheduler(
        WorldMonitorBoundary(client, tmp_path / "evidence", now=clock, sleep=lambda _: None),
        database,
        research_config(),
        now=clock,
        sleep=lambda _: None,
    )
    assert scheduler.run_once()["active_multiplier"] == "0.25"

    clock.current += timedelta(minutes=31)
    client.fail = True
    result = scheduler.run_once()

    assert result["failed"] == 1
    assert result["active_multiplier"] == "0.25"
    assert result["required_tools_fresh"] is True
    assert len(ResearchRepository(database).snapshot(clock.current, research_config()).warnings) == 1


def test_repository_requires_every_required_tool_and_blocks_future_evidence(tmp_path):
    database = make_database(tmp_path)
    repository = ResearchRepository(database)
    config = research_config(two_tools=True)
    market = make_evidence(tmp_path, "get_market_data", NOW)
    future_conflict = make_evidence(
        tmp_path, "get_conflict_events", NOW + timedelta(hours=1), suffix="future",
    )
    repository.append_evidence(market)
    repository.append_evidence(future_conflict)

    historical = repository.snapshot(NOW + timedelta(minutes=5), config)
    future = repository.snapshot(NOW + timedelta(hours=1, minutes=5), config)

    assert historical.required_tools_fresh is False
    assert historical.tool_status["get_conflict_events"]["status"] == "MISSING"
    assert all(item.evidence_id != future_conflict.evidence_id for item in historical.evidence)
    assert future.required_tools_fresh is True


def test_warning_policy_rejects_tampered_raw_evidence(tmp_path):
    evidence = make_evidence(tmp_path, "get_market_data", NOW)
    path = Path(evidence.raw_payload_location)
    path.write_text('{"data":{"alerts":[{"severity":"safe"}]}}', encoding="utf-8")

    try:
        DeterministicWarningPolicy(research_config()).evaluate(evidence, NOW)
    except RuntimeError as error:
        assert "hash" in str(error)
    else:
        raise AssertionError("tampered research evidence must fail closed")


class AlwaysProposal:
    def __init__(self):
        self.count = 0

    def propose(self, hourly, four_hourly, market):
        self.count += 1
        return TradeProposal(
            proposal_id=f"paper-research-proposal-{self.count}",
            strategy_id="test",
            strategy_version="1",
            instrument="XAUUSD",
            side=Side.BUY,
            entry_style="MARKET",
            suggested_entry=market.ask,
            mandatory_stop=market.ask - Decimal("1"),
            optional_target=market.ask + Decimal("2"),
            proposal_time_utc=market.event_time_utc,
            expires_at_utc=market.event_time_utc + timedelta(hours=1),
            reason_codes=["TEST"],
            market_event_ids=[market.event_id],
        )


def test_paper_runtime_uses_repository_snapshot_and_blocks_partial_research(tmp_path):
    database = make_database(tmp_path)
    research = research_config(two_tools=True)
    config = AppConfig(mode=Mode.PAPER, research=research)
    repository = ResearchRepository(database)
    repository.append_evidence(make_evidence(tmp_path, "get_market_data", NOW))
    runtime = PaperRuntime(
        config, database, strategy=AlwaysProposal(), research_repository=repository,
        now=MutableClock(),
    )
    runtime.start()
    bar, market = paper_event()

    result = runtime.process_completed_bar(bar, market)

    assert result["risk_decision"]["status"] == "SYSTEM_BLOCKED"
    assert "RESEARCH_UNAVAILABLE_OR_OLD" in result["risk_decision"]["rejection_codes"]
    assert result["research"]["required_tools_fresh"] is False
    assert result["entry_event"] is None


def test_paper_runtime_reduces_size_when_all_required_research_is_fresh(tmp_path):
    clock = MutableClock()
    database = make_database(tmp_path)
    research = research_config(two_tools=True)
    scheduler = WorldMonitorScheduler(
        WorldMonitorBoundary(
            FakeWorldMonitor(clock), tmp_path / "evidence", now=clock, sleep=lambda _: None,
        ),
        database,
        research,
        now=clock,
        sleep=lambda _: None,
    )
    collection = scheduler.run_once()
    assert collection["required_tools_fresh"] is True
    assert collection["active_multiplier"] == "0.25"
    runtime = PaperRuntime(
        AppConfig(mode=Mode.PAPER, research=research),
        database,
        strategy=AlwaysProposal(),
        research_repository=ResearchRepository(database),
        now=clock,
    )
    runtime.start()
    bar, market = paper_event()

    result = runtime.process_completed_bar(bar, market)

    assert result["risk_decision"]["status"] == "REDUCED"
    assert result["risk_decision"]["risk_multiplier"] == "0.25"
    assert result["risk_decision"]["approved_cash_risk"] == "50.00"
    assert result["entry_event"] is not None
    chain = AuditChainBuilder(database).build(result["entry_event"]["event_id"])
    assert chain["complete"] is True
    assert len(chain["research_warnings"]) == 1
    assert len(chain["research_evidence"]) == 1
    serialized_chain = json.dumps(chain)
    assert "raw_payload_location" not in serialized_chain
    assert "request_arguments" not in serialized_chain


def make_evidence(tmp_path, tool_name, when, suffix="base"):
    payload = {
        "cached_at": when.isoformat(),
        "stale": False,
        "data": {"alerts": [{"severity": "normal"}]},
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()
    path = tmp_path / f"{tool_name}-{suffix}-{digest}.json"
    path.write_bytes(raw)
    return ResearchEvidence(
        evidence_id=f"evidence-{tool_name}-{suffix}",
        provider="worldmonitor",
        provider_record_id=digest[:20],
        tool_name=tool_name,
        request_arguments={},
        observed_at_utc=when,
        collected_at_utc=when,
        expires_at_utc=when + timedelta(hours=2),
        is_stale=False,
        raw_payload_hash=digest,
        raw_payload_location=str(path),
        summary="test evidence",
        request_time_utc=when,
        response_time_utc=when,
        retry_count=0,
    )


def paper_event():
    bar = Bar(
        event_id="paper-research-bar",
        completed_at_utc=NOW,
        open=Decimal("2299.5"),
        high=Decimal("2300.5"),
        low=Decimal("2299"),
        close=Decimal("2300"),
    )
    market = MarketObservation(
        event_id="paper-research-market",
        instrument="XAUUSD",
        bid=Decimal("2300"),
        ask=Decimal("2300.10"),
        event_time_utc=NOW,
        received_time_utc=NOW,
        source="test",
        source_sequence="1",
        is_stale=False,
    )
    return bar, market


def test_scheduler_records_catalog_hash_and_approved_policy_verdict(tmp_path):
    from datetime import timedelta

    from refactored_engine.config.models import ResearchPolicyApprovalConfig

    clock = MutableClock()
    client = FakeWorldMonitor(clock)
    database = make_database(tmp_path)
    boundary = WorldMonitorBoundary(client, tmp_path / "evidence", now=clock, sleep=lambda _: None)
    boundary.discover_tools()
    discovered_hash = boundary.catalog_hash
    assert discovered_hash

    base = research_config()
    approved = base.model_copy(update={"approval": ResearchPolicyApprovalConfig(
        approved_catalog_hash=discovered_hash,
        approved_rules_hash=base.rules_hash(),
        reviewed_by="oscar",
        reviewed_at_utc=NOW - timedelta(days=1),
        expires_at_utc=NOW + timedelta(days=30),
    )})
    scheduler = WorldMonitorScheduler(
        boundary, database, approved, now=clock, sleep=lambda _: None,
    )

    result = scheduler.run_once()

    state = database.get_state(WorldMonitorScheduler.STATE_KEY)
    assert state["last_catalog_hash"] == discovered_hash
    assert result["policy_approval"]["approved"] is True
    assert result["policy_approval"]["reasons"] == []


def test_scheduler_reports_catalog_drift_against_the_approved_policy(tmp_path):
    from datetime import timedelta

    from refactored_engine.config.models import ResearchPolicyApprovalConfig

    clock = MutableClock()
    client = FakeWorldMonitor(clock)
    database = make_database(tmp_path)
    boundary = WorldMonitorBoundary(client, tmp_path / "evidence", now=clock, sleep=lambda _: None)

    base = research_config()
    approved = base.model_copy(update={"approval": ResearchPolicyApprovalConfig(
        approved_catalog_hash="d" * 64,
        approved_rules_hash=base.rules_hash(),
        reviewed_by="oscar",
        reviewed_at_utc=NOW - timedelta(days=1),
        expires_at_utc=NOW + timedelta(days=30),
    )})
    scheduler = WorldMonitorScheduler(
        boundary, database, approved, now=clock, sleep=lambda _: None,
    )

    result = scheduler.run_once()

    assert result["policy_approval"]["approved"] is False
    assert "CATALOG_HASH_MISMATCH" in result["policy_approval"]["reasons"]
