from __future__ import annotations

from decimal import Decimal

from refactored_engine.config.models import (
    ResearchConfig,
    ResearchRuleConfig,
    ResearchToolConfig,
)
from refactored_engine.research.rule_coverage import rule_coverage_report


def rule(rule_id: str, path: str, tool_name: str = "get_market_data") -> ResearchRuleConfig:
    return ResearchRuleConfig(
        rule_id=rule_id,
        tool_name=tool_name,
        path=path,
        operator="EQ",
        value="critical",
        maximum_risk_multiplier=Decimal("0.25"),
        reason_codes=["WORLDMONITOR_CRITICAL_ALERT"],
    )


def config_with(*rules: ResearchRuleConfig) -> ResearchConfig:
    tool_names = {item.tool_name for item in rules} or {"get_market_data"}
    return ResearchConfig(
        enabled=True,
        tools=[ResearchToolConfig(name=name) for name in sorted(tool_names)],
        rules=list(rules),
    )


PAYLOAD = {"data": {"alerts": [{"severity": "critical"}, {"severity": "low"}]}}


def test_resolving_rule_is_reported_with_sample_values():
    report = rule_coverage_report(
        config_with(rule("critical-alert", "data.alerts.*.severity")),
        {"get_market_data": PAYLOAD},
    )

    assert report["every_rule_resolves"] is True
    assert report["resolving_rule_count"] == 1
    entry = report["rules"][0]
    assert entry["status"] == "RESOLVES"
    assert entry["resolved_value_count"] == 2
    assert entry["sample_values"] == ["critical", "low"]


def test_rule_whose_path_never_resolves_is_flagged():
    report = rule_coverage_report(
        config_with(rule("typo-rule", "data.alarms.*.severity")),
        {"get_market_data": PAYLOAD},
    )

    assert report["every_rule_resolves"] is False
    assert report["unresolved_rule_ids"] == ["typo-rule"]
    assert report["rules"][0]["status"] == "PATH_NEVER_RESOLVES"
    assert "cannot" in report["plain_english"]


def test_rule_without_an_observed_payload_is_not_treated_as_resolving():
    report = rule_coverage_report(
        config_with(rule("unobserved", "data.alerts.*.severity")), {},
    )

    assert report["every_rule_resolves"] is False
    assert report["rules"][0]["status"] == "NO_OBSERVED_PAYLOAD"
    assert report["tools_without_observed_payload"] == ["get_market_data"]


def test_a_policy_with_no_rules_never_claims_full_coverage():
    report = rule_coverage_report(config_with(), {"get_market_data": PAYLOAD})

    assert report["rule_count"] == 0
    assert report["every_rule_resolves"] is False


def test_object_and_array_values_are_summarised_not_dumped():
    report = rule_coverage_report(
        config_with(rule("object-rule", "data")), {"get_market_data": PAYLOAD},
    )

    assert report["rules"][0]["sample_values"] == [{"type": "object", "keys": ["alerts"]}]
