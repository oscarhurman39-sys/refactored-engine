"""
Event corpus: capture real alerts to disk so replay runs on evidence.

Why this exists
---------------
`replay.py` can only falsify the OSINT premise if it is fed real, timestamped
alerts. This module builds that corpus and — more importantly — tells you what
the upstream schema actually looks like, so `FieldMap` can be set from
observation rather than from guesswork.

Backfill vs accrual
-------------------
None of the World Monitor tools exposed by the SDK take a date range
(`conflict_events(country=, min_fatalities=, limit=)`, `news_intelligence(
topic=, country=, alerts_only=)`, ...). They appear to return *recent* state.
`[Unverified]` — confirm against a live response.

If there is no backfill, a corpus can only be **accrued forward**: run
`fetch` on a schedule and append. That takes calendar time, which is a real
constraint on when the premise can be tested, not a detail.

Timestamp provenance
--------------------
An archive that records when an event *happened* rather than when it was
*published* makes replay indistinguishable from look-ahead — the backtest will
look excellent and mean nothing. `CorpusStats.timestamp_keys_seen` reports
which key each record's timestamp came from so this can be checked rather than
assumed.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .schema import OsintEvent, normalise_origins
from .worldmonitor import (
    DEFAULT_HEADLINE_KEYS,
    DEFAULT_ID_KEYS,
    DEFAULT_ORIGIN_KEYS,
    DEFAULT_SEVERITY_KEYS,
    DEFAULT_TIME_KEYS,
    DEFAULT_TRANSIT_KEYS,
    FieldMap,
    SchemaError,
    extract_records,
    parse_event,
)

DEFAULT_CORPUS = Path(
    os.environ.get("OSINT_CORPUS", Path.home() / ".cache" / "refactored-engine" / "corpus.jsonl")
)

# Tools worth sampling when probing. `news_intelligence(alerts_only=True)` is
# the closest thing in the SDK to a breaking-alerts feed.
PROBE_TOOLS: tuple[tuple[str, dict[str, Any]], ...] = (
    ("get_news_intelligence", {"alerts_only": True, "limit": 25}),
    ("get_conflict_events", {"limit": 25}),
    ("get_cyber_threats", {"limit": 25}),
    ("get_natural_disasters", {"limit": 25}),
    ("get_world_brief", {}),
)


# --------------------------------------------------------------------------
# Corpus storage
# --------------------------------------------------------------------------


@dataclass
class Corpus:
    """
    Append-only JSONL store of raw upstream payloads.

    Raw payloads are stored, never parsed events. When the FieldMap is
    corrected later, the whole history re-parses under the new mapping — which
    would be impossible if parsing were baked in at capture time.
    """

    path: Path = DEFAULT_CORPUS

    def __post_init__(self) -> None:
        self.path = Path(self.path)

    def _seen_ids(self, fields: FieldMap) -> set[str]:
        return {
            rec["event_id"]
            for rec in self.read_raw()
            if isinstance(rec.get("event_id"), str)
        }

    def read_raw(self) -> Iterator[dict[str, Any]]:
        """Yield every stored envelope. Malformed lines are skipped, not fatal."""
        if not self.path.exists():
            return
        with self.path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(record, dict):
                    yield record

    def append(
        self,
        payloads: Sequence[Mapping[str, Any]],
        source_tool: str,
        fields: FieldMap = FieldMap(),
        captured_at: datetime | None = None,
    ) -> int:
        """
        Append new payloads, skipping ones already captured. Returns the count
        written.

        `captured_at` is stamped by us and is the one timestamp we can fully
        trust — it is a lower bound on when the alert was actually knowable,
        and it is what should be used if upstream timestamp provenance turns
        out to be event-time rather than publication-time.
        """
        captured_at = captured_at or datetime.now(UTC)
        seen = self._seen_ids(fields)
        written = 0

        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            for payload in payloads:
                try:
                    event = parse_event(payload, fields)
                except (SchemaError, ValueError):
                    continue
                if event.event_id in seen:
                    continue
                seen.add(event.event_id)
                handle.write(
                    json.dumps(
                        {
                            "event_id": event.event_id,
                            "captured_at": captured_at.isoformat(),
                            "source_tool": source_tool,
                            "payload": dict(payload),
                        },
                        default=str,
                    )
                    + "\n"
                )
                written += 1
        return written

    def events(
        self, fields: FieldMap = FieldMap(), use_capture_time: bool = False
    ) -> list[OsintEvent]:
        """
        Re-parse the corpus into events under the given FieldMap.

        `use_capture_time=True` overrides each event's upstream timestamp with
        the moment we observed it. Slower and more conservative, and the only
        safe option if upstream timestamps turn out to be event-time.
        """
        out: list[OsintEvent] = []
        for record in self.read_raw():
            payload = record.get("payload")
            if not isinstance(payload, Mapping):
                continue
            try:
                event = parse_event(payload, fields)
            except (SchemaError, ValueError):
                continue
            if use_capture_time:
                captured = record.get("captured_at")
                try:
                    stamp = datetime.fromisoformat(str(captured))
                except (TypeError, ValueError):
                    continue
                if stamp.tzinfo is None:
                    stamp = stamp.replace(tzinfo=UTC)
                event = OsintEvent(
                    event_id=event.event_id,
                    timestamp=stamp,
                    headline=event.headline,
                    origins=event.origins,
                    severity=event.severity,
                    raw=event.raw,
                    chokepoint=event.chokepoint,
                    transit_count=event.transit_count,
                    country=event.country,
                )
            out.append(event)
        out.sort(key=lambda e: e.timestamp)
        return out


# --------------------------------------------------------------------------
# Schema probe
# --------------------------------------------------------------------------


@dataclass
class ProbeReport:
    """What a live sample actually contained, versus what we guessed."""

    tool: str
    record_count: int
    all_keys: Counter = field(default_factory=Counter)
    matched: dict[str, list[str]] = field(default_factory=dict)
    unmatched_roles: list[str] = field(default_factory=list)
    parse_failures: list[str] = field(default_factory=list)
    origin_counts: Counter = field(default_factory=Counter)
    sample: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def render(self) -> str:
        lines = [f"\n{'=' * 70}", f"TOOL: {self.tool}", "=" * 70]
        if self.error:
            lines.append(f"  ERROR: {self.error}")
            return "\n".join(lines)

        lines.append(f"  records returned: {self.record_count}")
        if not self.record_count:
            lines.append("  (nothing to inspect)")
            return "\n".join(lines)

        lines.append("\n  keys present (key: n records):")
        lines += [f"    {k:<28} {n}" for k, n in self.all_keys.most_common(40)]

        lines.append("\n  FieldMap resolution:")
        for role, keys in sorted(self.matched.items()):
            lines.append(f"    {role:<16} -> {', '.join(keys)}")
        for role in sorted(self.unmatched_roles):
            lines.append(f"    {role:<16} -> *** NO CANDIDATE KEY MATCHED ***")

        if self.origin_counts:
            lines.append("\n  distinct origin types per record:")
            for count, n in sorted(self.origin_counts.items()):
                flag = "  <-- would PASS the 5-origin gate" if count >= 5 else ""
                lines.append(f"    {count} origin(s): {n} record(s){flag}")

        if self.parse_failures:
            lines.append(f"\n  parse failures: {len(self.parse_failures)}")
            for message in self.parse_failures[:3]:
                lines.append(f"    - {message}")

        if self.sample:
            lines.append("\n  first record:")
            body = json.dumps(self.sample, indent=2, default=str)[:1500]
            lines += [f"    {ln}" for ln in body.splitlines()]

        return "\n".join(lines)


ROLE_CANDIDATES: dict[str, Sequence[str]] = {
    "id_keys": DEFAULT_ID_KEYS,
    "time_keys": DEFAULT_TIME_KEYS,
    "headline_keys": DEFAULT_HEADLINE_KEYS,
    "origin_keys": DEFAULT_ORIGIN_KEYS,
    "severity_keys": DEFAULT_SEVERITY_KEYS,
    "transit_keys": DEFAULT_TRANSIT_KEYS,
}


def probe_tool(
    client: Any, tool: str, arguments: Mapping[str, Any], fields: FieldMap = FieldMap()
) -> ProbeReport:
    """
    Call one tool and report what came back against our guessed FieldMap.

    A role listed under `unmatched_roles` is one where the guess is wrong and
    the real key must be read off the `keys present` list and set explicitly.
    """
    try:
        response = client.call_tool(tool, dict(arguments))
    except Exception as exc:  # noqa: BLE001 - probing is diagnostic, report don't raise
        return ProbeReport(tool=tool, record_count=0, error=f"{type(exc).__name__}: {exc}")

    records = extract_records(response)
    report = ProbeReport(tool=tool, record_count=len(records))
    if not records:
        return report

    report.sample = dict(records[0])
    for record in records:
        report.all_keys.update(record.keys())

    present = set(report.all_keys)
    for role, candidates in ROLE_CANDIDATES.items():
        hits = [key for key in candidates if key in present]
        if hits:
            report.matched[role] = hits
        else:
            report.unmatched_roles.append(role)

    for record in records:
        try:
            event = parse_event(record, fields)
        except (SchemaError, ValueError) as exc:
            report.parse_failures.append(str(exc))
            continue
        report.origin_counts[event.origin_count] += 1

    # Surface origin depth even when the origins key itself was not matched,
    # by counting whatever list-shaped fields are present.
    if not report.origin_counts:
        for record in records:
            best = max(
                (len(normalise_origins(v)) for v in record.values()),
                default=0,
            )
            report.origin_counts[best] += 1

    return report


def probe(client: Any, tools: Sequence[tuple[str, dict[str, Any]]] = PROBE_TOOLS) -> str:
    """Probe several tools and render one report. Read this, then set FieldMap."""
    sections = ["\nWorld Monitor schema probe", "=" * 70]

    try:
        listing = client.list_tools()
        names = [t.get("name") for t in (listing or {}).get("tools", []) if isinstance(t, dict)]
        sections.append(f"\ntools/list ({len(names)}): {', '.join(str(n) for n in names) or 'n/a'}")
    except Exception as exc:  # noqa: BLE001
        sections.append(f"\ntools/list failed: {type(exc).__name__}: {exc}")

    for tool, arguments in tools:
        sections.append(probe_tool(client, tool, arguments).render())

    sections.append(
        "\n"
        + "=" * 70
        + "\nNEXT: for every role marked NO CANDIDATE KEY MATCHED, read the real\n"
        "key off the 'keys present' list and set it explicitly:\n\n"
        "    FieldMap(id_keys=('alertId',), time_keys=('publishedAt',),\n"
        "             origin_keys=('corroboratedBy',))\n\n"
        "Check whether the time key is PUBLICATION time or EVENT time. If it is\n"
        "event time, pass use_capture_time=True to Corpus.events() — otherwise\n"
        "replay is indistinguishable from look-ahead.\n"
    )
    return "\n".join(sections)


# --------------------------------------------------------------------------
# Fetch
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class FetchSummary:
    fetched: int
    written: int
    per_tool: dict[str, int]
    errors: dict[str, str]

    def render(self) -> str:
        lines = [f"fetched {self.fetched} record(s), {self.written} new"]
        lines += [f"  {tool}: {n}" for tool, n in sorted(self.per_tool.items())]
        lines += [f"  ERROR {tool}: {msg}" for tool, msg in sorted(self.errors.items())]
        return "\n".join(lines)


def fetch_once(
    client: Any,
    corpus: Corpus,
    tools: Sequence[tuple[str, dict[str, Any]]] = PROBE_TOOLS,
    fields: FieldMap = FieldMap(),
    now: datetime | None = None,
) -> FetchSummary:
    """
    One capture pass. Safe to run on a schedule — the corpus dedupes by
    event id, so re-running never double-counts.
    """
    fetched = written = 0
    per_tool: dict[str, int] = {}
    errors: dict[str, str] = {}

    for tool, arguments in tools:
        try:
            response = client.call_tool(tool, dict(arguments))
        except Exception as exc:  # noqa: BLE001 - one bad tool must not abort the pass
            errors[tool] = f"{type(exc).__name__}: {exc}"
            continue
        records = extract_records(response)
        fetched += len(records)
        new = corpus.append(records, source_tool=tool, fields=fields, captured_at=now)
        per_tool[tool] = new
        written += new

    return FetchSummary(fetched=fetched, written=written, per_tool=per_tool, errors=errors)


@dataclass(frozen=True)
class CorpusStats:
    total: int
    parseable: int
    corroborated: int
    earliest: datetime | None
    latest: datetime | None
    timestamp_keys_seen: Counter
    source_tools: Counter

    def render(self) -> str:
        lines = [
            f"corpus records:      {self.total}",
            f"  parseable:         {self.parseable}",
            f"  >=5 origins:       {self.corroborated}",
        ]
        if self.earliest and self.latest:
            span = (self.latest - self.earliest).days
            lines.append(f"  span:              {self.earliest.date()} -> {self.latest.date()} ({span}d)")
        lines.append(f"  timestamp keys:    {dict(self.timestamp_keys_seen)}")
        lines.append(f"  source tools:      {dict(self.source_tools)}")
        if self.corroborated < 20:
            lines.append(
                f"\n  Only {self.corroborated} fully-corroborated event(s). Replay needs "
                "20-50+\n  before a result means anything. Keep accruing."
            )
        return "\n".join(lines)


def corpus_stats(corpus: Corpus, fields: FieldMap = FieldMap()) -> CorpusStats:
    """
    Describe the corpus, including which key each timestamp came from — the
    provenance check that decides whether replay is honest.
    """
    total = parseable = corroborated = 0
    stamps: list[datetime] = []
    time_keys: Counter = Counter()
    tools: Counter = Counter()

    for record in corpus.read_raw():
        total += 1
        tools[str(record.get("source_tool", "?"))] += 1
        payload = record.get("payload")
        if not isinstance(payload, Mapping):
            continue
        for key in fields.time_keys:
            if key in payload and payload[key] is not None:
                time_keys[key] += 1
                break
        try:
            event = parse_event(payload, fields)
        except (SchemaError, ValueError):
            continue
        parseable += 1
        stamps.append(event.timestamp)
        if event.origin_count >= 5:
            corroborated += 1

    return CorpusStats(
        total=total,
        parseable=parseable,
        corroborated=corroborated,
        earliest=min(stamps) if stamps else None,
        latest=max(stamps) if stamps else None,
        timestamp_keys_seen=time_keys,
        source_tools=tools,
    )


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def _client(api_key: str | None):
    try:
        from worldmonitor_sdk import Client
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError("pip install worldmonitor-sdk") from exc
    # Key falls through to WORLDMONITOR_API_KEY / WM_API_KEY if not passed.
    return Client(api_key=api_key)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["probe", "fetch", "stats"])
    parser.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    parser.add_argument(
        "--api-key",
        default=None,
        help="prefer the WORLDMONITOR_API_KEY env var; a key on the command line "
        "lands in your shell history",
    )
    args = parser.parse_args(argv)

    corpus = Corpus(Path(args.corpus))

    if args.command == "stats":
        print(corpus_stats(corpus).render())
        return 0

    client = _client(args.api_key)

    if args.command == "probe":
        print(probe(client))
        return 0

    summary = fetch_once(client, corpus)
    print(summary.render())
    print()
    print(corpus_stats(corpus).render())
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
