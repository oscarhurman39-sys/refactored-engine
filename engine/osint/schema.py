"""
Signal and event schemas for the OSINT pipeline.

Design rule: a TradeSignal cannot be constructed without a hard stop-loss.
The bots don't have to *remember* to read `recommended_stop` — a payload
without one fails to exist. That removes a whole class of live-execution bug
rather than documenting it away.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any


class AssetClass(StrEnum):
    FX = "fx"
    COMMODITY = "commodity"
    EQUITY = "equity"
    INDEX = "index"
    CRYPTO = "crypto"


class Direction(StrEnum):
    LONG = "long"
    SHORT = "short"


class Decision(StrEnum):
    """Outcome of running an event through the gates."""

    PASS = "pass"
    REJECT = "reject"
    QUEUE = "queue"  # valid signal, but must not execute yet (illiquid session)


@dataclass(frozen=True)
class GateResult:
    """Result of a single risk gate. `detail` is for the audit log."""

    name: str
    decision: Decision
    reason: str
    detail: Mapping[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return self.decision is Decision.PASS

    @property
    def blocking(self) -> bool:
        return self.decision is Decision.REJECT


@dataclass(frozen=True)
class OsintEvent:
    """
    A normalised intelligence event.

    This is deliberately *our* schema, not World Monitor's. The adapter in
    `worldmonitor.py` maps upstream payloads into this shape and fails closed
    when it cannot. That keeps an upstream field rename from silently
    degrading the corroboration gate into a pass-through.
    """

    event_id: str
    timestamp: datetime
    headline: str
    origins: tuple[str, ...]  # distinct independent source *types*
    severity: float  # 0.0 - 1.0, upstream-provided or derived
    raw: Mapping[str, Any] = field(default_factory=dict)
    chokepoint: str | None = None
    transit_count: float | None = None
    country: str | None = None

    def __post_init__(self) -> None:
        if not self.event_id:
            raise ValueError("event_id is required")
        if self.timestamp.tzinfo is None:
            raise ValueError("timestamp must be timezone-aware (use UTC)")
        if not 0.0 <= self.severity <= 1.0:
            raise ValueError(f"severity out of range: {self.severity}")

    @property
    def origin_count(self) -> int:
        """Distinct origin types. Duplicates of the same type do not corroborate."""
        return len({o.strip().lower() for o in self.origins if o and o.strip()})

    def age_seconds(self, now: datetime | None = None) -> float:
        now = now or datetime.now(UTC)
        return (now - self.timestamp).total_seconds()


@dataclass(frozen=True)
class TradeSignal:
    """
    The payload handed to the execution bots.

    Invariants enforced at construction:
      - stop_loss_pct must be present, finite, and strictly within (0, 0.5]
      - confidence_score must be within [0, 1]
      - a QUEUE decision must carry a release time
    """

    signal_id: str
    asset_class: AssetClass
    symbol: str
    direction: Direction
    confidence_score: float
    recommended_stop: float  # fractional, e.g. 0.018 == 1.8% adverse move
    decision: Decision
    issued_at: datetime
    source_event_id: str
    release_at: datetime | None = None
    gate_log: tuple[GateResult, ...] = ()

    def __post_init__(self) -> None:
        stop = self.recommended_stop
        if stop is None or not isinstance(stop, (int, float)) or isinstance(stop, bool):
            raise ValueError("recommended_stop must be a number")
        if not math.isfinite(stop):
            raise ValueError(f"recommended_stop must be finite, got {stop!r}")
        if not 0.0 < stop <= 0.5:
            raise ValueError(
                f"recommended_stop must be in (0, 0.5], got {stop!r}. "
                "A missing or absurd stop is a rejected signal, not a market order."
            )
        if not 0.0 <= self.confidence_score <= 1.0:
            raise ValueError(f"confidence_score out of range: {self.confidence_score}")
        if self.decision is Decision.QUEUE and self.release_at is None:
            raise ValueError("a QUEUE signal must carry release_at")
        if self.issued_at.tzinfo is None:
            raise ValueError("issued_at must be timezone-aware (use UTC)")

    @property
    def executable_now(self) -> bool:
        return self.decision is Decision.PASS

    def to_payload(self) -> dict[str, Any]:
        """
        Wire format for the execution bots. Keys match the architecture doc:
        asset_class / direction / confidence_score / recommended_stop.
        """
        return {
            "signal_id": self.signal_id,
            "asset_class": self.asset_class.value,
            "symbol": self.symbol,
            "direction": self.direction.value,
            "confidence_score": round(self.confidence_score, 4),
            "recommended_stop": round(self.recommended_stop, 6),
            "decision": self.decision.value,
            "issued_at": self.issued_at.isoformat(),
            "release_at": self.release_at.isoformat() if self.release_at else None,
            "source_event_id": self.source_event_id,
            "gate_log": [
                {k: v for k, v in asdict(g).items() if k != "detail"}
                for g in self.gate_log
            ],
        }


def validate_broker_payload(payload: Mapping[str, Any]) -> None:
    """
    Last line of defence, called by an execution bot immediately before it
    hits the broker API. Raises on anything that would send a naked order.

    Deliberately duplicates the TradeSignal invariants: the bot may have
    received this as JSON over a bus, in which case the dataclass guarantees
    no longer apply.
    """
    required = {"asset_class", "direction", "recommended_stop", "decision"}
    missing = required - set(payload)
    if missing:
        raise ValueError(f"payload missing required keys: {sorted(missing)}")

    if payload["decision"] != Decision.PASS.value:
        raise ValueError(
            f"refusing to execute a signal with decision={payload['decision']!r}; "
            "only 'pass' is executable"
        )

    stop = payload["recommended_stop"]
    if not isinstance(stop, (int, float)) or isinstance(stop, bool):
        raise ValueError(f"recommended_stop must be numeric, got {type(stop).__name__}")
    if not math.isfinite(stop) or not 0.0 < stop <= 0.5:
        raise ValueError(f"recommended_stop out of bounds: {stop!r}")


def normalise_origins(value: Any) -> tuple[str, ...]:
    """
    Coerce an upstream 'origins' field into a tuple of strings.

    Fails closed: anything we don't recognise becomes an empty tuple, which
    the corroboration gate then rejects. Never guess a count.
    """
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,)
    if isinstance(value, Mapping):
        # e.g. {"news": 3, "military": 1} -> the *keys* are the origin types
        return tuple(str(k) for k in value)
    if isinstance(value, Sequence):
        out: list[str] = []
        for item in value:
            if isinstance(item, str):
                out.append(item)
            elif isinstance(item, Mapping):
                label = item.get("type") or item.get("origin") or item.get("source")
                if isinstance(label, str):
                    out.append(label)
        return tuple(out)
    return ()
