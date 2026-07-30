from __future__ import annotations

import hashlib
import json
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from refactored_engine.domain.enums import Mode


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ApplicationConfig(StrictModel):
    name: str = "Refactored Engine"
    version: str = "0.1.0"


class ClockConfig(StrictModel):
    risk_timezone: str = "Europe/Prague"
    reset_hour: int = Field(default=0, ge=0, le=23)
    market_max_age_seconds: int = Field(default=120, gt=0)
    account_max_age_seconds: int = Field(default=30, gt=0)


class DataConfig(StrictModel):
    provider: Literal["HTTP", "MT5"] = "HTTP"
    poll_seconds: int = Field(default=15, ge=1, le=3600)
    maximum_tick_age_seconds: int = Field(default=120, ge=1)
    maximum_clock_drift_seconds: int = Field(default=10, ge=1)
    reconnect_attempts: int = Field(default=3, ge=1, le=10)
    maximum_backoff_seconds: int = Field(default=30, ge=1, le=300)
    process_lock_path: Path = Path("data/paper-runtime.lock")


class InstrumentConfig(StrictModel):
    canonical_symbol: str = "XAUUSD"
    broker_symbol: str = "XAUUSD"
    contract_size: Decimal = Decimal("100")
    tick_size: Decimal = Decimal("0.01")
    tick_value: Decimal = Decimal("1")
    quantity_minimum: Decimal = Decimal("0.01")
    quantity_maximum: Decimal = Decimal("10")
    quantity_step: Decimal = Decimal("0.01")


class StrategyConfig(StrictModel):
    strategy_id: str = "cautious_gold_v1"
    decision_timeframe: str = "1h"
    trend_timeframe: str = "4h"
    trend_ema_period: int = 100
    breakout_period: int = 20
    atr_period: int = 14
    stop_atr_multiple: Decimal = Decimal("1.5")
    target_risk_multiple: Decimal = Decimal("2")
    session_start_hour_utc: int = 7
    session_end_hour_utc: int = 17
    minimum_atr: Decimal = Decimal("0.10")
    maximum_atr: Decimal = Decimal("100")
    # Mean-reversion archetype only; ignored by breakout/trend strategies.
    reversion_entry_atr_multiple: Decimal = Field(default=Decimal("2"), gt=0, le=10)
    reversion_minimum_reward_multiple: Decimal = Field(default=Decimal("0.5"), gt=0, le=10)


class RiskConfig(StrictModel):
    policy_version: str = "cautious-v1"
    risk_per_trade_pct: Decimal = Decimal("0.20")
    maximum_open_risk_pct: Decimal = Decimal("0.40")
    maximum_trades_per_risk_day: int = 2
    maximum_consecutive_losses: int = 2
    internal_daily_loss_limit_pct: Decimal = Decimal("1.00")
    internal_total_drawdown_limit_pct: Decimal = Decimal("4.00")
    minimum_stop_distance_points: Decimal = Decimal("10")
    maximum_stop_distance_points: Decimal = Decimal("5000")
    maximum_spread_points: Decimal = Decimal("50")
    maximum_slippage_points: Decimal = Decimal("20")
    cooldown_after_loss_minutes: int = 120
    one_position_per_instrument: bool = True
    allow_martingale: bool = False
    allow_grid: bool = False
    allow_averaging_down: bool = False
    allow_pyramiding: bool = False

    @model_validator(mode="after")
    def forbidden_methods_stay_disabled(self) -> "RiskConfig":
        if any((self.allow_martingale, self.allow_grid, self.allow_averaging_down, self.allow_pyramiding)):
            raise ValueError("unsafe position expansion methods are forbidden in version one")
        return self


class ResearchToolConfig(StrictModel):
    name: str = Field(min_length=1)
    category: Literal[
        "MARKET", "ECONOMIC", "ENERGY", "CONFLICT", "COUNTRY_RISK",
        "SANCTIONS", "NEWS", "SUPPLY_CHAIN", "OTHER",
    ] = "OTHER"
    arguments: dict[str, Any] = Field(default_factory=dict)
    required: bool = True
    poll_minutes: int = Field(default=30, ge=1, le=1440)
    ttl_minutes: int = Field(default=120, ge=1, le=10080)
    maximum_age_minutes: int | None = Field(default=None, ge=1, le=10080)

    @model_validator(mode="after")
    def credentials_do_not_belong_in_tool_arguments(self) -> "ResearchToolConfig":
        unsafe = _credential_like_argument_paths(self.arguments)
        if unsafe:
            raise ValueError(
                "World Monitor request arguments must not contain credentials; "
                f"use the environment-authenticated provider client instead: {unsafe}"
            )
        return self


class ResearchRuleConfig(StrictModel):
    rule_id: str = Field(min_length=1)
    tool_name: str = Field(min_length=1)
    path: str = Field(min_length=1)
    operator: Literal["EQ", "NE", "GT", "GTE", "LT", "LTE", "CONTAINS", "IN"]
    value: Any
    severity: Literal["INFO", "CAUTION", "HIGH", "VETO"] = "CAUTION"
    confidence: Decimal = Field(default=Decimal("1"), ge=0, le=1)
    maximum_risk_multiplier: Decimal = Field(ge=0, le=1)
    direction: Literal["BULLISH", "BEARISH", "NEUTRAL"] = "NEUTRAL"
    reason_codes: list[str] = Field(min_length=1)


class ResearchPolicyApprovalConfig(StrictModel):
    """A manually reviewed binding between the discovered tool catalog and the
    deterministic warning rules. Produced by a human after review; never
    generated or refreshed automatically."""

    approved_catalog_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    approved_rules_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    reviewed_by: str = Field(min_length=1)
    reviewed_at_utc: datetime
    expires_at_utc: datetime

    @model_validator(mode="after")
    def review_window_is_coherent(self) -> "ResearchPolicyApprovalConfig":
        if self.reviewed_at_utc.tzinfo is None or self.expires_at_utc.tzinfo is None:
            raise ValueError("policy approval timestamps must include a timezone")
        if self.expires_at_utc <= self.reviewed_at_utc:
            raise ValueError("policy approval must expire after its review time")
        return self


class ResearchConfig(StrictModel):
    enabled: bool = False
    failure_policy: Literal["BLOCK_WHEN_EXPIRED", "UNCHANGED_WHEN_UNAVAILABLE"] = "BLOCK_WHEN_EXPIRED"
    maximum_age_minutes: int = Field(default=120, ge=1, le=10080)
    evidence_directory: Path = Path("data/evidence")
    collection_interval_seconds: int = Field(default=60, ge=5, le=3600)
    maximum_attempts: int = Field(default=3, ge=1, le=5)
    initial_retry_seconds: Decimal = Field(default=Decimal("1"), ge=0, le=30)
    maximum_backoff_minutes: int = Field(default=240, ge=1, le=1440)
    warning_policy_version: str = "worldmonitor-cautious-v1"
    tools: list[ResearchToolConfig] = Field(default_factory=list)
    rules: list[ResearchRuleConfig] = Field(default_factory=list)
    approval: ResearchPolicyApprovalConfig | None = None

    def rules_hash(self) -> str:
        """Deterministic digest of everything the reviewed policy covers: the
        warning rules, the collection plan, and the policy version. Any edit
        to these invalidates an existing approval."""
        material = {
            "warning_policy_version": self.warning_policy_version,
            "rules": [item.model_dump(mode="json") for item in self.rules],
            "tools": [item.model_dump(mode="json") for item in self.tools],
        }
        return hashlib.sha256(
            json.dumps(material, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
        ).hexdigest()

    @model_validator(mode="after")
    def collection_plan_is_unambiguous(self) -> "ResearchConfig":
        tool_names = [item.name for item in self.tools]
        if len(tool_names) != len(set(tool_names)):
            raise ValueError("World Monitor collection tool names must be unique")
        rule_ids = [item.rule_id for item in self.rules]
        if len(rule_ids) != len(set(rule_ids)):
            raise ValueError("World Monitor warning rule IDs must be unique")
        return self


class ExecutionConfig(StrictModel):
    adapter: str = "SIMULATOR"
    commission_per_lot: Decimal = Decimal("0")
    slippage_points: Decimal = Decimal("0")
    partial_fill_ratio: Decimal = Field(default=Decimal("1"), gt=0, le=1)
    random_seed: int = 7
    simulated_starting_balance: Decimal = Field(default=Decimal("100000"), gt=0)
    overnight_financing_per_lot: Decimal = Field(default=Decimal("0"), ge=0)
    financing_rollover_hour_utc: int = Field(default=22, ge=0, le=23)
    triple_financing_weekday: int = Field(default=2, ge=0, le=6)


class BrokerConfig(StrictModel):
    expected_account_id: str | None = None
    require_demo: bool = True
    demo_submission_enabled: bool = False
    magic_number: int = 390073
    comment_prefix: str = "REFACTORED"
    order_filling: Literal["FOK", "IOC"] = "IOC"


class DatabaseConfig(StrictModel):
    url: str = "sqlite:///data/refactored_engine.db"


class LoggingConfig(StrictModel):
    level: str = "INFO"
    structured_json: bool = True


class DashboardConfig(StrictModel):
    host: str = "127.0.0.1"
    port: int = 8765
    control_token_env: str = "REFACTORED_ENGINE_CONTROL_TOKEN"


class LiveLockConfig(StrictModel):
    manifest_path: Path | None = None
    enable_environment_value: str = "I_UNDERSTAND_REAL_MONEY_RISK"
    confirmation_code_env: str = "REFACTORED_ENGINE_LIVE_CONFIRMATION"


class AppConfig(StrictModel):
    application: ApplicationConfig = ApplicationConfig()
    mode: Mode = Mode.RESEARCH
    clock: ClockConfig = ClockConfig()
    data: DataConfig = DataConfig()
    instrument: InstrumentConfig = InstrumentConfig()
    strategy: StrategyConfig = StrategyConfig()
    risk: RiskConfig = RiskConfig()
    research: ResearchConfig = ResearchConfig()
    execution: ExecutionConfig = ExecutionConfig()
    broker: BrokerConfig = BrokerConfig()
    database: DatabaseConfig = DatabaseConfig()
    logging: LoggingConfig = LoggingConfig()
    dashboard: DashboardConfig = DashboardConfig()
    live_lock: LiveLockConfig = LiveLockConfig()

    @model_validator(mode="after")
    def live_profile_is_deliberately_incomplete(self) -> "AppConfig":
        if self.mode == Mode.LIVE and (not self.live_lock.manifest_path or not self.broker.expected_account_id):
            raise ValueError("LIVE requires a manifest path and expected account ID")
        if self.mode == Mode.PAPER and self.execution.adapter == "MT5" and not self.broker.require_demo:
            raise ValueError("PAPER MT5 configuration must require a demo account")
        if self.broker.demo_submission_enabled and (
            self.mode != Mode.PAPER
            or self.execution.adapter != "MT5"
            or not self.broker.require_demo
            or not self.broker.expected_account_id
        ):
            raise ValueError(
                "MT5 demo submission requires PAPER mode, the MT5 adapter, "
                "demo-account enforcement, and an expected account ID"
            )
        if self.broker.demo_submission_enabled and self.research.enabled:
            if self.research.approval is None:
                raise ValueError(
                    "MT5 demo submission with World Monitor research requires a "
                    "manually reviewed policy approval; fresh data alone is not approval"
                )
            if self.research.approval.approved_rules_hash != self.research.rules_hash():
                raise ValueError(
                    "World Monitor policy approval does not match the configured "
                    "deterministic rules; re-review and update the approval"
                )
        if self.research.enabled:
            planned_tools = {item.name for item in self.research.tools}
            if self.mode in {Mode.PAPER, Mode.LIVE}:
                if not planned_tools or not any(item.required for item in self.research.tools):
                    raise ValueError(
                        "PAPER/LIVE research requires at least one required discovered tool plan"
                    )
                if self.research.failure_policy != "BLOCK_WHEN_EXPIRED":
                    raise ValueError("PAPER/LIVE research must block entries when required evidence expires")
            unknown_rule_tools = {
                rule.tool_name for rule in self.research.rules if rule.tool_name not in planned_tools
            }
            if unknown_rule_tools:
                raise ValueError(
                    f"Research rules reference tools not present in the collection plan: {sorted(unknown_rule_tools)}"
                )
        return self


def _credential_like_argument_paths(value: Any, prefix: str = "arguments") -> list[str]:
    unsafe: list[str] = []
    if isinstance(value, dict):
        for key, item in value.items():
            lowered = str(key).lower().replace("-", "_")
            if (
                lowered in {"password", "secret", "token", "api_key", "authorization"}
                or lowered.endswith(("_password", "_secret", "_token", "_api_key"))
            ):
                unsafe.append(f"{prefix}.{key}")
            unsafe.extend(_credential_like_argument_paths(item, f"{prefix}.{key}"))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            unsafe.extend(_credential_like_argument_paths(item, f"{prefix}[{index}]"))
    return unsafe
