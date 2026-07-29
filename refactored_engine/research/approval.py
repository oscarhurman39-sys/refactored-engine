from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from refactored_engine.config.models import ResearchConfig
from refactored_engine.persistence.database import Database

# The scheduler persists its state (including the last discovered catalog
# hash) under this key. Defined here so the verifier does not import the
# scheduler; the scheduler imports this constant instead.
SCHEDULER_STATE_KEY = "worldmonitor_scheduler"


@dataclass(frozen=True)
class PolicyApprovalStatus:
    approved: bool
    reasons: list[str] = field(default_factory=list)
    reviewed_by: str | None = None
    expires_at_utc: datetime | None = None
    approved_catalog_hash: str | None = None
    discovered_catalog_hash: str | None = None

    def as_payload(self) -> dict[str, Any]:
        return {
            "approved": self.approved,
            "reasons": list(self.reasons),
            "reviewed_by": self.reviewed_by,
            "expires_at_utc": self.expires_at_utc.isoformat() if self.expires_at_utc else None,
            "approved_catalog_hash": self.approved_catalog_hash,
            "discovered_catalog_hash": self.discovered_catalog_hash,
        }


class PolicyApprovalVerifier:
    """Fail-closed check that a manually reviewed policy still binds the exact
    discovered tool catalog and deterministic rules. Any gap — no approval,
    no discovery yet, hash drift, or expiry — refuses approval."""

    def __init__(self, config: ResearchConfig, database: Database) -> None:
        self.config = config
        self.database = database

    def verify(self, as_of: datetime) -> PolicyApprovalStatus:
        if as_of.tzinfo is None:
            raise ValueError("Policy approval verification time must include a timezone")
        as_of = as_of.astimezone(timezone.utc)
        approval = self.config.approval
        if approval is None:
            return PolicyApprovalStatus(approved=False, reasons=["POLICY_APPROVAL_MISSING"])

        reasons: list[str] = []
        if approval.approved_rules_hash != self.config.rules_hash():
            reasons.append("POLICY_RULES_HASH_MISMATCH")
        if as_of < approval.reviewed_at_utc:
            reasons.append("POLICY_APPROVAL_NOT_YET_EFFECTIVE")
        if as_of >= approval.expires_at_utc:
            reasons.append("POLICY_APPROVAL_EXPIRED")

        discovered = self._discovered_catalog_hash()
        if discovered is None:
            reasons.append("CATALOG_NOT_DISCOVERED")
        elif discovered != approval.approved_catalog_hash:
            reasons.append("CATALOG_HASH_MISMATCH")

        return PolicyApprovalStatus(
            approved=not reasons,
            reasons=reasons,
            reviewed_by=approval.reviewed_by,
            expires_at_utc=approval.expires_at_utc,
            approved_catalog_hash=approval.approved_catalog_hash,
            discovered_catalog_hash=discovered,
        )

    def _discovered_catalog_hash(self) -> str | None:
        state = self.database.get_state(SCHEDULER_STATE_KEY) or {}
        value = state.get("last_catalog_hash")
        return str(value) if value else None
