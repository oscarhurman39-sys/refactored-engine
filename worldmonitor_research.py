"""WorldMonitor MCP adapter and evidence snapshot collector."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Iterable, List, Optional

from evidence_store import EvidenceStore
from research_models import EvidenceItem, ResearchSignal


DEFAULT_TOOLS = (
    "get_market_data",
    "get_news_intelligence",
    "get_country_risk",
    "get_sanctions_data",
    "get_energy_intelligence",
)


class WorldMonitorResearchClient:
    """Small boundary around the official SDK, injectable for offline tests."""

    def __init__(self, api_key: Optional[str] = None, client: Any = None) -> None:
        if client is None:
            try:
                from worldmonitor_sdk import Client
            except ImportError as error:
                raise RuntimeError(
                    "Install the optional integration with: pip install worldmonitor-sdk"
                ) from error
            client = Client(api_key=api_key)
        self.client = client

    def list_tools(self) -> Any:
        return self.client.list_tools()

    def fetch(self, tool_name: str, **arguments: Any) -> Dict[str, Any]:
        result = self.client.call_tool(tool_name, **arguments)
        return _unwrap_mcp_result(result)

    def collect_evidence(
        self,
        requests: Iterable[Dict[str, Any]],
        collected_at: Optional[datetime] = None,
    ) -> List[EvidenceItem]:
        collected_at = collected_at or datetime.now(timezone.utc)
        evidence: List[EvidenceItem] = []
        for request in requests:
            tool_name = request["tool"]
            arguments = request.get("arguments", {})
            payload = self.fetch(tool_name, **arguments)
            observed_at = payload.get("cached_at") or collected_at.isoformat()
            canonical = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
            source_id = f"wm-{hashlib.sha256(canonical).hexdigest()[:20]}"
            evidence.append(EvidenceItem(
                source="worldmonitor",
                source_id=source_id,
                evidence_type=tool_name,
                observed_at=observed_at,
                stale=bool(payload.get("stale", False)),
                summary=f"WorldMonitor snapshot from {tool_name}",
                payload=payload,
            ))
        return evidence

    def save_agent_signal(
        self,
        *,
        ticker: str,
        direction: str,
        confidence: float,
        risk_multiplier: float,
        rationale: str,
        evidence: List[EvidenceItem],
        horizon_days: int = 1,
        ttl_hours: int = 24,
        store: Optional[EvidenceStore] = None,
        model: str = "research-agent",
    ) -> ResearchSignal:
        now = datetime.now(timezone.utc)
        digest = hashlib.sha256(
            f"{ticker}|{now.isoformat()}|{direction}|{rationale}".encode("utf-8")
        ).hexdigest()[:20]
        signal = ResearchSignal(
            signal_id=f"research-{digest}",
            ticker=ticker.upper(),
            as_of=now.isoformat(),
            expires_at=(now + timedelta(hours=ttl_hours)).isoformat(),
            direction=direction,  # validated by ResearchSignal at runtime
            confidence=confidence,
            risk_multiplier=risk_multiplier,
            horizon_days=horizon_days,
            evidence=evidence,
            rationale=rationale,
            model=model,
        )
        (store or EvidenceStore()).append(signal)
        return signal


def _unwrap_mcp_result(result: Any) -> Dict[str, Any]:
    """Decode the SDK's MCP content block into the underlying JSON payload."""
    if isinstance(result, dict) and "content" in result:
        blocks = result.get("content") or []
        for block in blocks:
            if block.get("type") == "text":
                text = block.get("text", "")
                try:
                    decoded = json.loads(text)
                except (TypeError, json.JSONDecodeError):
                    return {"text": text}
                return decoded if isinstance(decoded, dict) else {"data": decoded}
    if isinstance(result, dict):
        return result
    return {"data": result}

