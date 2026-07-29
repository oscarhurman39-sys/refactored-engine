from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest
from pydantic import ValidationError

from refactored_engine.config.models import (
    AppConfig,
    BrokerConfig,
    ExecutionConfig,
    ResearchConfig,
    ResearchPolicyApprovalConfig,
    ResearchRuleConfig,
    ResearchToolConfig,
)
from refactored_engine.domain.enums import Mode
from refactored_engine.persistence.database import Database
from refactored_engine.research.approval import (
    SCHEDULER_STATE_KEY,
    PolicyApprovalVerifier,
)


NOW = datetime(2026, 7, 29, 12, 0, tzinfo=timezone.utc)
CATALOG_HASH = "a" * 64


def research_config(**overrides) -> ResearchConfig:
    values = dict(
        enabled=True,
        tools=[ResearchToolConfig(name="get_market_data", required=True)],
        rules=[ResearchRuleConfig(
            rule_id="critical-alert",
            tool_name="get_market_data",
            path="data.alerts.*.severity",
            operator="EQ",
            value="critical",
            maximum_risk_multiplier=Decimal("0.25"),
            reason_codes=["WORLDMONITOR_CRITICAL_ALERT"],
        )],
    )
    values.update(overrides)
    return ResearchConfig(**values)


def approval_for(config: ResearchConfig, **overrides) -> ResearchPolicyApprovalConfig:
    values = dict(
        approved_catalog_hash=CATALOG_HASH,
        approved_rules_hash=config.rules_hash(),
        reviewed_by="oscar",
        reviewed_at_utc=NOW - timedelta(days=1),
        expires_at_utc=NOW + timedelta(days=30),
    )
    values.update(overrides)
    return ResearchPolicyApprovalConfig(**values)


def demo_submission_app_config(research: ResearchConfig) -> AppConfig:
    return AppConfig(
        mode=Mode.PAPER,
        research=research,
        execution=ExecutionConfig(adapter="MT5"),
        broker=BrokerConfig(
            require_demo=True,
            demo_submission_enabled=True,
            expected_account_id="123456",
        ),
    )


def make_database(tmp_path) -> Database:
    database = Database(f"sqlite:///{tmp_path / 'approval.db'}")
    database.initialize()
    return database


def record_discovery(database: Database, catalog_hash: str) -> None:
    database.put_state(SCHEDULER_STATE_KEY, {
        "tools": {},
        "last_run_utc": NOW.isoformat(),
        "last_catalog_hash": catalog_hash,
        "last_catalog_discovered_at_utc": NOW.isoformat(),
    })


def test_demo_submission_with_research_requires_reviewed_approval():
    with pytest.raises(ValidationError, match="manually reviewed policy approval"):
        demo_submission_app_config(research_config())


def test_demo_submission_rejects_approval_of_different_rules():
    config = research_config()
    stale_approval = approval_for(config, approved_rules_hash="b" * 64)
    with pytest.raises(ValidationError, match="does not match the configured"):
        demo_submission_app_config(research_config(approval=stale_approval))


def test_demo_submission_accepts_matching_unexpired_approval():
    config = research_config()
    app = demo_submission_app_config(research_config(approval=approval_for(config)))
    assert app.research.approval is not None


def test_editing_a_rule_changes_the_rules_hash():
    base = research_config()
    edited = research_config(rules=[ResearchRuleConfig(
        rule_id="critical-alert",
        tool_name="get_market_data",
        path="data.alerts.*.severity",
        operator="EQ",
        value="critical",
        maximum_risk_multiplier=Decimal("0.50"),
        reason_codes=["WORLDMONITOR_CRITICAL_ALERT"],
    )])
    assert base.rules_hash() != edited.rules_hash()


def test_editing_the_collection_plan_changes_the_rules_hash():
    base = research_config()
    extended = research_config(tools=[
        ResearchToolConfig(name="get_market_data", required=True),
        ResearchToolConfig(name="get_conflict_events", required=False),
    ])
    assert base.rules_hash() != extended.rules_hash()


def test_approval_must_expire_after_review_time():
    config = research_config()
    with pytest.raises(ValidationError, match="expire after"):
        approval_for(config, expires_at_utc=NOW - timedelta(days=2))


def test_verifier_approves_matching_catalog_and_rules(tmp_path):
    config = research_config()
    config = research_config(approval=approval_for(config))
    database = make_database(tmp_path)
    record_discovery(database, CATALOG_HASH)

    verdict = PolicyApprovalVerifier(config, database).verify(NOW)

    assert verdict.approved is True
    assert verdict.reasons == []
    assert verdict.discovered_catalog_hash == CATALOG_HASH


def test_verifier_fails_closed_without_any_approval(tmp_path):
    database = make_database(tmp_path)
    record_discovery(database, CATALOG_HASH)

    verdict = PolicyApprovalVerifier(research_config(), database).verify(NOW)

    assert verdict.approved is False
    assert verdict.reasons == ["POLICY_APPROVAL_MISSING"]


def test_verifier_fails_closed_before_any_discovery(tmp_path):
    config = research_config()
    config = research_config(approval=approval_for(config))
    database = make_database(tmp_path)

    verdict = PolicyApprovalVerifier(config, database).verify(NOW)

    assert verdict.approved is False
    assert "CATALOG_NOT_DISCOVERED" in verdict.reasons


def test_verifier_rejects_a_changed_catalog(tmp_path):
    config = research_config()
    config = research_config(approval=approval_for(config))
    database = make_database(tmp_path)
    record_discovery(database, "c" * 64)

    verdict = PolicyApprovalVerifier(config, database).verify(NOW)

    assert verdict.approved is False
    assert "CATALOG_HASH_MISMATCH" in verdict.reasons


def test_verifier_rejects_an_expired_approval(tmp_path):
    config = research_config()
    config = research_config(approval=approval_for(config))
    database = make_database(tmp_path)
    record_discovery(database, CATALOG_HASH)

    verdict = PolicyApprovalVerifier(config, database).verify(NOW + timedelta(days=31))

    assert verdict.approved is False
    assert "POLICY_APPROVAL_EXPIRED" in verdict.reasons


def test_verifier_rejects_rule_drift_after_approval(tmp_path):
    approved_against = research_config()
    drifted = research_config(
        warning_policy_version="worldmonitor-cautious-v2",
        approval=approval_for(approved_against),
    )
    database = make_database(tmp_path)
    record_discovery(database, CATALOG_HASH)

    verdict = PolicyApprovalVerifier(drifted, database).verify(NOW)

    assert verdict.approved is False
    assert "POLICY_RULES_HASH_MISMATCH" in verdict.reasons


def test_verifier_requires_timezone_aware_clock(tmp_path):
    database = make_database(tmp_path)
    with pytest.raises(ValueError, match="timezone"):
        PolicyApprovalVerifier(research_config(), database).verify(
            datetime(2026, 7, 29, 12, 0)
        )
