from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from refactored_engine.config.models import ResearchConfig
from refactored_engine.domain.models import (
    ResearchCollectionEvent,
    ResearchEvidence,
    ResearchWarning,
)
from refactored_engine.persistence.database import Database


@dataclass(frozen=True)
class ResearchSnapshot:
    as_of_utc: datetime
    evidence: list[ResearchEvidence]
    warnings: list[ResearchWarning]
    required_tools_fresh: bool
    tool_status: dict[str, dict[str, Any]]
    active_multiplier: str


class ResearchRepository:
    """Point-in-time view over append-only research audit records."""

    def __init__(self, database: Database) -> None:
        self.database = database

    def append_evidence(self, evidence: ResearchEvidence) -> bool:
        return self.database.append(
            "research_evidence", evidence.evidence_id, evidence, evidence.collected_at_utc,
        )

    def append_warning(self, warning: ResearchWarning) -> bool:
        return self.database.append(
            "research_warning", warning.warning_id, warning, warning.as_of_utc,
        )

    def append_collection_event(self, event: ResearchCollectionEvent) -> bool:
        return self.database.append(
            "research_collection_event", event.event_id, event, event.response_time_utc,
        )

    def snapshot(self, as_of: datetime, config: ResearchConfig) -> ResearchSnapshot:
        as_of = _utc(as_of)
        evidence = [
            ResearchEvidence.model_validate(row["payload"])
            for row in self.database.records("research_evidence")
        ]
        # This filter is the historical-leakage boundary: neither collection nor
        # provider observation may be later than the decision being reconstructed.
        eligible = [
            item for item in evidence
            if item.collected_at_utc <= as_of and item.observed_at_utc <= as_of
        ]
        latest_by_tool: dict[str, ResearchEvidence] = {}
        for item in sorted(
            eligible, key=lambda value: (value.collected_at_utc, value.observed_at_utc),
        ):
            latest_by_tool[item.tool_name] = item

        tool_status: dict[str, dict[str, Any]] = {}
        required_fresh = True
        for plan in config.tools:
            item = latest_by_tool.get(plan.name)
            maximum_age = timedelta(
                minutes=plan.maximum_age_minutes or config.maximum_age_minutes
            )
            fresh = bool(
                item
                and not item.is_stale
                and item.expires_at_utc > as_of
                and as_of - item.collected_at_utc <= maximum_age
            )
            if plan.required and not fresh:
                required_fresh = False
            tool_status[plan.name] = {
                "category": plan.category,
                "required": plan.required,
                "status": "FRESH" if fresh else "STALE" if item else "MISSING",
                "evidence_id": item.evidence_id if item else None,
                "observed_at_utc": item.observed_at_utc.isoformat() if item else None,
                "collected_at_utc": item.collected_at_utc.isoformat() if item else None,
                "expires_at_utc": item.expires_at_utc.isoformat() if item else None,
            }

        warnings = [
            ResearchWarning.model_validate(row["payload"])
            for row in self.database.records("research_warning")
        ]
        active_warnings = [
            item for item in warnings
            if item.as_of_utc <= as_of < item.expires_at_utc
        ]
        linked_ids = {
            evidence_id for warning in active_warnings for evidence_id in warning.evidence_ids
        }
        selected_ids = {
            item.evidence_id for item in latest_by_tool.values()
        } | linked_ids
        selected_evidence = [item for item in eligible if item.evidence_id in selected_ids]
        multipliers = [item.maximum_risk_multiplier for item in active_warnings]
        active_multiplier = str(min(multipliers, default=1))
        return ResearchSnapshot(
            as_of_utc=as_of,
            evidence=selected_evidence,
            warnings=active_warnings,
            required_tools_fresh=required_fresh,
            tool_status=tool_status,
            active_multiplier=active_multiplier,
        )

    def latest_collection_errors(self, limit: int = 20) -> list[ResearchCollectionEvent]:
        events = [
            ResearchCollectionEvent.model_validate(row["payload"])
            for row in self.database.records("research_collection_event")
        ]
        return [item for item in events if item.status == "ERROR"][-limit:]


def _utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        raise ValueError("Research snapshot time must include a timezone")
    return value.astimezone(timezone.utc)
