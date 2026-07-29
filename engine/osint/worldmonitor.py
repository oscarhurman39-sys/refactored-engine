"""
World Monitor adapter.

Two things about the real SDK drove this design, both verified by unpacking
worldmonitor_sdk 0.1.1 from PyPI rather than assuming:

  1. It is **synchronous request/response**. There is no subscribe/stream/
     websocket method — `Client` exposes `call_tool`, `get`, and a set of
     curated helpers (`world_brief`, `conflict_events`, `maritime_activity`,
     ...). "Subscribe to the breaking alerts endpoint" is not a thing the SDK
     can do. So this is a **poller** with change detection, not a listener.

  2. It is stdlib-only and blocking, so polling it from an asyncio loop must
     go through a thread executor or it will stall the event loop.

The upstream payload schema is NOT verified — this environment's proxy blocks
worldmonitor.app, so the exact field names carrying corroboration counts are
unconfirmed. `FieldMap` therefore makes the mapping explicit and configurable,
and `parse_event` fails closed: an unrecognised payload yields no event, which
the corroboration gate would reject anyway. Confirm the real field names
against a live response before trusting this with money.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from .schema import OsintEvent, normalise_origins

log = logging.getLogger(__name__)

# Candidate key names, tried in order. Extend once the live schema is known.
DEFAULT_ID_KEYS = ("id", "event_id", "eventId", "uuid", "guid")
DEFAULT_TIME_KEYS = ("timestamp", "time", "occurred_at", "occurredAt", "published_at", "date")
DEFAULT_HEADLINE_KEYS = ("headline", "title", "summary", "name", "description")
DEFAULT_ORIGIN_KEYS = ("origins", "origin_types", "originTypes", "sources", "corroboration")
DEFAULT_SEVERITY_KEYS = ("severity", "score", "risk_score", "riskScore", "confidence")
DEFAULT_TRANSIT_KEYS = ("transit_count", "transitCount", "vessel_count", "vessels", "transits")
DEFAULT_CHOKEPOINT_KEYS = ("chokepoint", "choke_point", "strait", "location")
DEFAULT_COUNTRY_KEYS = ("country", "country_code", "countryCode", "iso")


@dataclass(frozen=True)
class FieldMap:
    """Explicit upstream->internal key mapping. Override once verified live."""

    id_keys: Sequence[str] = DEFAULT_ID_KEYS
    time_keys: Sequence[str] = DEFAULT_TIME_KEYS
    headline_keys: Sequence[str] = DEFAULT_HEADLINE_KEYS
    origin_keys: Sequence[str] = DEFAULT_ORIGIN_KEYS
    severity_keys: Sequence[str] = DEFAULT_SEVERITY_KEYS
    transit_keys: Sequence[str] = DEFAULT_TRANSIT_KEYS
    chokepoint_keys: Sequence[str] = DEFAULT_CHOKEPOINT_KEYS
    country_keys: Sequence[str] = DEFAULT_COUNTRY_KEYS


class SchemaError(ValueError):
    """Raised when a payload cannot be mapped into an OsintEvent."""


def _first(payload: Mapping[str, Any], keys: Iterable[str]) -> Any:
    for key in keys:
        if key in payload and payload[key] is not None:
            return payload[key]
    return None


def _coerce_time(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=UTC)
    if isinstance(value, (int, float)):
        # Heuristic: >1e11 is almost certainly milliseconds, not seconds.
        seconds = value / 1000.0 if value > 1e11 else float(value)
        try:
            return datetime.fromtimestamp(seconds, tz=UTC)
        except (OverflowError, OSError, ValueError):
            return None
    if isinstance(value, str):
        text = value.strip().replace("Z", "+00:00")
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError:
            return None
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)
    return None


def _coerce_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            return None
    return None


def _normalise_severity(raw: Any) -> float:
    """
    Coerce an upstream severity onto [0, 1].

    Upstream may use 0-1, 0-10, or 0-100 and the docs don't pin it down, so a
    value above 1 is rescaled by the smallest plausible divisor. Unknown or
    unparseable severity becomes 0.0 — low confidence, never high.
    """
    value = _coerce_float(raw)
    if value is None:
        return 0.0
    if value < 0:
        return 0.0
    if value <= 1.0:
        return value
    if value <= 10.0:
        return value / 10.0
    if value <= 100.0:
        return value / 100.0
    return 1.0


def parse_event(payload: Mapping[str, Any], fields: FieldMap = FieldMap()) -> OsintEvent:
    """
    Map one upstream payload into an OsintEvent.

    Raises SchemaError when the payload lacks an id or a usable timestamp —
    the two fields with no safe default. Everything else degrades to a value
    that makes the gates *more* conservative, never less.
    """
    if not isinstance(payload, Mapping):
        raise SchemaError(f"expected a mapping, got {type(payload).__name__}")

    raw_id = _first(payload, fields.id_keys)
    if raw_id is None or not str(raw_id).strip():
        raise SchemaError(f"no id field found; tried {list(fields.id_keys)}")

    timestamp = _coerce_time(_first(payload, fields.time_keys))
    if timestamp is None:
        raise SchemaError(f"no parseable timestamp; tried {list(fields.time_keys)}")

    headline = _first(payload, fields.headline_keys)
    origins = normalise_origins(_first(payload, fields.origin_keys))

    return OsintEvent(
        event_id=str(raw_id).strip(),
        timestamp=timestamp,
        headline=str(headline).strip() if headline is not None else "",
        origins=origins,
        severity=_normalise_severity(_first(payload, fields.severity_keys)),
        raw=dict(payload),
        chokepoint=(
            str(_first(payload, fields.chokepoint_keys))
            if _first(payload, fields.chokepoint_keys) is not None
            else None
        ),
        transit_count=_coerce_float(_first(payload, fields.transit_keys)),
        country=(
            str(_first(payload, fields.country_keys))
            if _first(payload, fields.country_keys) is not None
            else None
        ),
    )


def parse_events(
    payloads: Iterable[Mapping[str, Any]], fields: FieldMap = FieldMap()
) -> tuple[list[OsintEvent], list[str]]:
    """
    Bulk parse. Returns (events, errors) — a malformed record is logged and
    skipped, never allowed to abort the whole poll.
    """
    events: list[OsintEvent] = []
    errors: list[str] = []
    for payload in payloads:
        try:
            events.append(parse_event(payload, fields))
        except (SchemaError, ValueError) as exc:
            errors.append(str(exc))
            log.warning("dropping unparseable OSINT payload: %s", exc)
    return events, errors


def extract_records(response: Any) -> list[Mapping[str, Any]]:
    """
    Pull a list of records out of an arbitrarily-shaped MCP/REST response.

    Handles the common envelopes (`{"data": [...]}`, `{"events": [...]}`,
    MCP's `{"content": [{"type": "text", "text": "<json>"}]}`) without
    committing to any of them.
    """
    import json

    if response is None:
        return []
    if isinstance(response, list):
        return [r for r in response if isinstance(r, Mapping)]
    if not isinstance(response, Mapping):
        return []

    # MCP tool-call envelope: JSON hidden inside a text content block.
    content = response.get("content")
    if isinstance(content, list):
        for block in content:
            if isinstance(block, Mapping) and isinstance(block.get("text"), str):
                try:
                    return extract_records(json.loads(block["text"]))
                except json.JSONDecodeError:
                    continue

    for key in ("events", "alerts", "data", "results", "items", "records"):
        value = response.get(key)
        if isinstance(value, list):
            return [r for r in value if isinstance(r, Mapping)]
        if isinstance(value, Mapping):
            return extract_records(value)

    return []


@dataclass
class WorldMonitorPoller:
    """
    Polls World Monitor and yields *new* events only.

    Not a subscriber — see the module docstring. `client` is anything exposing
    `call_tool(name, arguments=None, **kwargs)`, which both the real
    `worldmonitor_sdk.Client` and the test fakes satisfy. Injecting it keeps
    this class testable with no network and no API key.
    """

    client: Any
    tool_name: str = "get_conflict_events"
    arguments: Mapping[str, Any] = field(default_factory=dict)
    fields: FieldMap = field(default_factory=FieldMap)
    _seen: set[str] = field(default_factory=set, init=False)
    max_seen: int = 5000

    def poll(self) -> list[OsintEvent]:
        try:
            response = self.client.call_tool(self.tool_name, dict(self.arguments))
        except Exception as exc:  # noqa: BLE001 - a poll failure must not kill the loop
            log.error("World Monitor poll failed (%s): %s", type(exc).__name__, exc)
            return []

        events, errors = parse_events(extract_records(response), self.fields)
        if errors and not events:
            log.error(
                "World Monitor returned %d records, none parseable — schema may have "
                "changed. First error: %s",
                len(errors),
                errors[0],
            )

        fresh = [e for e in events if e.event_id not in self._seen]
        for event in fresh:
            self._seen.add(event.event_id)
        if len(self._seen) > self.max_seen:
            self._seen = set(list(self._seen)[-self.max_seen // 2 :])
        return fresh

    def stream(
        self,
        sleep: Callable[[float], None],
        interval_seconds: float = 60.0,
        max_polls: int | None = None,
    ) -> Iterator[OsintEvent]:
        """
        Poll loop as a generator. `sleep` is injected so tests drive it
        without wall-clock delay, and so an asyncio caller can supply its own.
        """
        polls = 0
        while max_polls is None or polls < max_polls:
            yield from self.poll()
            polls += 1
            if max_polls is None or polls < max_polls:
                sleep(interval_seconds)
