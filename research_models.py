"""Typed, serializable contracts for external research evidence."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional


Direction = Literal["bullish", "bearish", "neutral"]


def parse_utc(value: str) -> datetime:
    """Parse an ISO-8601 timestamp and require an explicit timezone."""
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError(f"Timestamp must include a timezone: {value!r}")
    return parsed.astimezone(timezone.utc)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


@dataclass(frozen=True)
class EvidenceItem:
    source: str
    source_id: str
    evidence_type: str
    observed_at: str
    summary: str = ""
    stale: bool = False
    payload: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        parse_utc(self.observed_at)
        if not self.source_id:
            raise ValueError("source_id is required for auditability")


@dataclass(frozen=True)
class ResearchSignal:
    """A research opinion. It is context, never an execution instruction."""

    signal_id: str
    ticker: str
    as_of: str
    expires_at: str
    direction: Direction
    confidence: float
    risk_multiplier: float
    horizon_days: int
    evidence: List[EvidenceItem] = field(default_factory=list)
    rationale: str = ""
    model: str = "external-research-agent"

    def __post_init__(self) -> None:
        as_of = parse_utc(self.as_of)
        expires_at = parse_utc(self.expires_at)
        if expires_at <= as_of:
            raise ValueError("expires_at must be later than as_of")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be between 0 and 1")
        if not 0.0 <= self.risk_multiplier <= 1.0:
            raise ValueError("risk_multiplier must be between 0 and 1")
        if self.horizon_days < 1:
            raise ValueError("horizon_days must be positive")
        if self.direction not in ("bullish", "bearish", "neutral"):
            raise ValueError("direction must be bullish, bearish, or neutral")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: Dict[str, Any]) -> "ResearchSignal":
        data = dict(value)
        data["evidence"] = [EvidenceItem(**item) for item in data.get("evidence", [])]
        return cls(**data)
