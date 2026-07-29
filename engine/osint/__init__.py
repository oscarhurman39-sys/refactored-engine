"""
OSINT signal pipeline: intelligence events in, gated trade signals out.

Nothing here connects to a broker. `ResearchAgent` produces a payload; what
consumes that payload is out of scope for this repository by design.
"""

from .gates import (
    DEFAULT_SESSIONS,
    GateConfig,
    SessionWindow,
    compute_atr_stop,
    gate_budget,
    gate_chokepoint,
    gate_corroboration,
    gate_dedupe,
    gate_session,
    gate_staleness,
    gate_stop_loss,
)
from .pipeline import AgentDecision, AgentState, MarketContext, ResearchAgent
from .replay import ReplayResult, build_market_context, replay_events
from .schema import (
    AssetClass,
    Decision,
    Direction,
    GateResult,
    OsintEvent,
    TradeSignal,
    normalise_origins,
    validate_broker_payload,
)
from .worldmonitor import (
    FieldMap,
    SchemaError,
    WorldMonitorPoller,
    extract_records,
    parse_event,
    parse_events,
)

__all__ = [
    "AgentDecision",
    "AgentState",
    "AssetClass",
    "DEFAULT_SESSIONS",
    "Decision",
    "Direction",
    "FieldMap",
    "GateConfig",
    "GateResult",
    "MarketContext",
    "OsintEvent",
    "ReplayResult",
    "ResearchAgent",
    "SchemaError",
    "SessionWindow",
    "TradeSignal",
    "WorldMonitorPoller",
    "build_market_context",
    "compute_atr_stop",
    "extract_records",
    "gate_budget",
    "gate_chokepoint",
    "gate_corroboration",
    "gate_dedupe",
    "gate_session",
    "gate_staleness",
    "gate_stop_loss",
    "normalise_origins",
    "parse_event",
    "parse_events",
    "replay_events",
    "validate_broker_payload",
]
