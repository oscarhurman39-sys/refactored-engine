from __future__ import annotations

from typing import Any

from refactored_engine.persistence.database import Database


class AuditChainBuilder:
    """Reconstruct broker-event ancestry without exposing raw evidence files."""

    def __init__(self, database: Database) -> None:
        self.database = database

    def build(self, broker_event_id: str) -> dict[str, Any] | None:
        broker_record = self.database.record("broker_order_event", broker_event_id)
        if broker_record is None:
            return None
        broker_event = broker_record["payload"]
        missing: list[str] = []

        intent = self._payload("order_intent", broker_event.get("intent_id"), missing)
        decision = self._payload(
            "risk_decision", intent.get("decision_id") if intent else None, missing,
        )
        proposal = self._payload(
            "trade_proposal", decision.get("proposal_id") if decision else None, missing,
        )
        account = self._payload(
            "account_snapshot", decision.get("account_snapshot_id") if decision else None,
            missing,
        )

        market_inputs: list[dict[str, Any]] = []
        for event_id in (proposal or {}).get("market_event_ids", []):
            market = self.database.record("market_observation", event_id)
            bar = self.database.record("completed_bar", event_id)
            record = market or bar
            if record is None:
                missing.append(f"market_input:{event_id}")
            else:
                market_inputs.append({
                    "record_type": record["record_type"],
                    "record_id": record["record_id"],
                    "payload": record["payload"],
                })

        warnings: list[dict[str, Any]] = []
        evidence: list[dict[str, Any]] = []
        evidence_seen: set[str] = set()
        for warning_id in (decision or {}).get("research_warning_ids", []):
            warning = self.database.record("research_warning", warning_id)
            if warning is None:
                missing.append(f"research_warning:{warning_id}")
                continue
            warning_payload = warning["payload"]
            warnings.append(warning_payload)
            for evidence_id in warning_payload.get("evidence_ids", []):
                if evidence_id in evidence_seen:
                    continue
                evidence_seen.add(evidence_id)
                item = self.database.record("research_evidence", evidence_id)
                if item is None:
                    missing.append(f"research_evidence:{evidence_id}")
                    continue
                payload = item["payload"]
                # Deliberately omit raw file location and request arguments from
                # the dashboard-facing chain.
                evidence.append({
                    "evidence_id": payload.get("evidence_id"),
                    "provider": payload.get("provider"),
                    "provider_record_id": payload.get("provider_record_id"),
                    "tool_name": payload.get("tool_name"),
                    "observed_at_utc": payload.get("observed_at_utc"),
                    "collected_at_utc": payload.get("collected_at_utc"),
                    "expires_at_utc": payload.get("expires_at_utc"),
                    "is_stale": payload.get("is_stale"),
                    "raw_payload_hash": payload.get("raw_payload_hash"),
                    "summary": payload.get("summary"),
                })

        return {
            "complete": not missing,
            "missing_links": missing,
            "broker_event": broker_event,
            "order_intent": intent,
            "risk_decision": decision,
            "trade_proposal": proposal,
            "account_snapshot": account,
            "market_inputs": market_inputs,
            "research_warnings": warnings,
            "research_evidence": evidence,
            "versions": {
                "strategy": (proposal or {}).get("strategy_version"),
                "policy": (decision or {}).get("policy_version"),
                "schema": broker_event.get("schema_version"),
            },
        }

    def recent(self, limit: int = 20) -> list[dict[str, Any]]:
        if limit < 1 or limit > 100:
            raise ValueError("Audit-chain limit must be between 1 and 100")
        events = self.database.records("broker_order_event")[-limit:]
        return [
            chain for item in events
            if (chain := self.build(item["record_id"])) is not None
        ]

    def _payload(
        self, record_type: str, record_id: str | None, missing: list[str]
    ) -> dict[str, Any] | None:
        if not record_id:
            missing.append(f"{record_type}:missing-id")
            return None
        record = self.database.record(record_type, record_id)
        if record is None:
            missing.append(f"{record_type}:{record_id}")
            return None
        return record["payload"]
