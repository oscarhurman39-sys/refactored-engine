from datetime import datetime, timezone
from decimal import Decimal

from refactored_engine.domain.models import ResearchEvidence, ResearchWarning


class WarningGate:
    """Validates research links and returns only risk-preserving reductions."""

    def active_multiplier(self, warnings: list[ResearchWarning],
                          evidence: list[ResearchEvidence], when: datetime) -> Decimal:
        when = when.astimezone(timezone.utc)
        known = {item.evidence_id: item for item in evidence}
        multipliers: list[Decimal] = []
        for warning in warnings:
            if not warning.as_of_utc <= when < warning.expires_at_utc:
                continue
            linked = [known.get(item) for item in warning.evidence_ids]
            if not linked or any(item is None for item in linked):
                return Decimal("0")
            if any(item.is_stale or item.expires_at_utc <= when for item in linked if item):
                return Decimal("0")
            multipliers.append(min(Decimal("1"), warning.maximum_risk_multiplier))
        return min(multipliers, default=Decimal("1"))
