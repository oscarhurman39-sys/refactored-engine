from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from refactored_engine.config.models import ResearchConfig, ResearchRuleConfig
from refactored_engine.domain.models import ResearchEvidence, ResearchWarning


class DeterministicWarningPolicy:
    """Turn declared provider fields into restrictive warnings without AI."""

    def __init__(self, config: ResearchConfig) -> None:
        self.config = config

    def evaluate(
        self, evidence: ResearchEvidence, as_of: datetime
    ) -> list[ResearchWarning]:
        as_of = _utc(as_of)
        if evidence.collected_at_utc > as_of or evidence.observed_at_utc > as_of:
            raise ValueError("Research policy cannot evaluate evidence from the future")
        if evidence.expires_at_utc <= as_of:
            return []
        payload = self._verified_payload(evidence)
        warnings: list[ResearchWarning] = []
        for rule in self.config.rules:
            if rule.tool_name != evidence.tool_name:
                continue
            values = _extract_values(payload, rule.path.split("."))
            if not any(_matches(value, rule) for value in values):
                continue
            identity = {
                "policy_version": self.config.warning_policy_version,
                "rule_id": rule.rule_id,
                "evidence_id": evidence.evidence_id,
                "as_of": as_of.isoformat(),
            }
            digest = hashlib.sha256(
                json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            warnings.append(ResearchWarning(
                warning_id=f"warning-{digest[:32]}",
                instrument="XAUUSD",
                as_of_utc=as_of,
                expires_at_utc=evidence.expires_at_utc,
                severity=rule.severity,
                confidence=rule.confidence,
                maximum_risk_multiplier=min(Decimal("1"), rule.maximum_risk_multiplier),
                direction=rule.direction,
                reason_codes=list(rule.reason_codes),
                evidence_ids=[evidence.evidence_id],
                generator_name="deterministic-worldmonitor-policy",
                generator_version=self.config.warning_policy_version,
            ))
        return warnings

    @staticmethod
    def _verified_payload(evidence: ResearchEvidence) -> dict[str, Any]:
        path = Path(evidence.raw_payload_location)
        if not path.is_file():
            raise RuntimeError("World Monitor raw evidence file is missing")
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != evidence.raw_payload_hash:
            raise RuntimeError("World Monitor raw evidence hash does not match its audit record")
        payload = json.loads(raw.decode("utf-8"))
        if not isinstance(payload, dict):
            raise RuntimeError("World Monitor raw evidence must contain a JSON object")
        return payload


def _extract_values(value: Any, parts: list[str]) -> list[Any]:
    if not parts:
        return [value]
    head, *tail = parts
    if head == "*":
        if isinstance(value, dict):
            children = value.values()
        elif isinstance(value, list):
            children = value
        else:
            return []
        return [item for child in children for item in _extract_values(child, tail)]
    if isinstance(value, dict) and head in value:
        return _extract_values(value[head], tail)
    if isinstance(value, list) and head.isdigit():
        index = int(head)
        return _extract_values(value[index], tail) if index < len(value) else []
    return []


def _matches(actual: Any, rule: ResearchRuleConfig) -> bool:
    expected = rule.value
    if rule.operator == "EQ":
        return actual == expected
    if rule.operator == "NE":
        return actual != expected
    if rule.operator == "CONTAINS":
        return isinstance(actual, (str, list, tuple, set, dict)) and expected in actual
    if rule.operator == "IN":
        return isinstance(expected, (list, tuple, set, dict, str)) and actual in expected
    try:
        left = Decimal(str(actual))
        right = Decimal(str(expected))
    except (InvalidOperation, ValueError):
        return False
    return {
        "GT": left > right,
        "GTE": left >= right,
        "LT": left < right,
        "LTE": left <= right,
    }.get(rule.operator, False)


def _utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        raise ValueError("Research policy time must include a timezone")
    return value.astimezone(timezone.utc)
