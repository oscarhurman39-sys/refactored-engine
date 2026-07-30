from __future__ import annotations

from typing import Any

from refactored_engine.config.models import ResearchConfig
from refactored_engine.research.policy import _extract_values


def rule_coverage_report(
    config: ResearchConfig, payloads: dict[str, Any],
) -> dict[str, Any]:
    """Report which warning rules actually resolve against observed payloads.

    A rule whose dotted path never matches produces silence, not an error: it
    is a risk control that can never fire. Reviewing such a rule is
    rubber-stamping, so this report is the artifact a human needs before
    signing a policy approval. It is diagnostic only and never changes a
    multiplier or approves anything.

    `payloads` maps tool name to one observed raw response for that tool.
    """
    rules: list[dict[str, Any]] = []
    for rule in config.rules:
        payload = payloads.get(rule.tool_name)
        if payload is None:
            rules.append({
                "rule_id": rule.rule_id,
                "tool_name": rule.tool_name,
                "path": rule.path,
                "status": "NO_OBSERVED_PAYLOAD",
                "resolved_value_count": 0,
                "sample_values": [],
            })
            continue
        values = _extract_values(payload, [part for part in rule.path.split(".") if part])
        rules.append({
            "rule_id": rule.rule_id,
            "tool_name": rule.tool_name,
            "path": rule.path,
            "status": "RESOLVES" if values else "PATH_NEVER_RESOLVES",
            "resolved_value_count": len(values),
            "sample_values": [_summarise(item) for item in values[:5]],
        })

    planned = {item.name for item in config.tools}
    unresolved = [item for item in rules if item["status"] != "RESOLVES"]
    return {
        "type": "research_rule_coverage",
        "rules": rules,
        "rule_count": len(rules),
        "resolving_rule_count": len(rules) - len(unresolved),
        "unresolved_rule_ids": [str(item["rule_id"]) for item in unresolved],
        "tools_without_observed_payload": sorted(planned - set(payloads)),
        "every_rule_resolves": not unresolved and bool(rules),
        "plain_english": (
            "Every configured rule resolved against an observed payload."
            if not unresolved and rules else
            "Some rules never resolved against an observed payload; they cannot "
            "fire as written and must be corrected or removed before approval."
        ),
    }


def _summarise(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, dict):
        return {"type": "object", "keys": sorted(value)[:10]}
    if isinstance(value, list):
        return {"type": "array", "length": len(value)}
    return {"type": type(value).__name__}
