from decimal import Decimal

import pytest
from pydantic import ValidationError

from refactored_engine.config.models import (
    AppConfig,
    ResearchConfig,
    ResearchRuleConfig,
    ResearchToolConfig,
)
from refactored_engine.domain.enums import Mode


def test_collection_plan_rejects_duplicate_tool_names():
    with pytest.raises(ValidationError, match="tool names must be unique"):
        ResearchConfig(tools=[
            ResearchToolConfig(name="get_market_data"),
            ResearchToolConfig(name="get_market_data"),
        ])


def test_collection_plan_rejects_duplicate_warning_rule_ids():
    rule = ResearchRuleConfig(
        rule_id="reviewed-caution",
        tool_name="get_market_data",
        path="data.risk",
        operator="EQ",
        value="high",
        maximum_risk_multiplier=Decimal("0.5"),
        reason_codes=["REVIEWED_CAUTION"],
    )
    with pytest.raises(ValidationError, match="rule IDs must be unique"):
        ResearchConfig(rules=[rule, rule])


def test_tool_arguments_reject_nested_credential_like_fields():
    with pytest.raises(ValidationError, match="must not contain credentials"):
        ResearchToolConfig(
            name="get_market_data",
            arguments={"filters": [{"access_token": "must-not-be-stored"}]},
        )


def test_paper_research_cannot_use_permissive_outage_policy():
    with pytest.raises(ValidationError, match="must block entries"):
        AppConfig(
            mode=Mode.PAPER,
            research=ResearchConfig(
                enabled=True,
                failure_policy="UNCHANGED_WHEN_UNAVAILABLE",
                tools=[ResearchToolConfig(name="get_market_data")],
            ),
        )
