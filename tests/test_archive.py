"""
Archive tests.

Where possible these drive the *real* `worldmonitor_sdk.Client` through its
documented `transport` injection hook rather than a hand-rolled mock, so the
JSON-RPC envelope handling is verified against the actual SDK rather than
against our idea of it. The tests skip cleanly when the SDK is absent, so CI
stays dependency-light.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import pytest

from engine.osint.archive import (
    Corpus,
    corpus_stats,
    fetch_once,
    probe,
    probe_tool,
)
from engine.osint.worldmonitor import FieldMap

FIVE_ORIGINS = ["news", "military", "siren", "keyword_velocity", "official"]


def record(event_id: str, minute: int = 0, origins=None) -> dict:
    return {
        "id": event_id,
        "timestamp": f"2024-03-06T15:{minute:02d}:00Z",
        "title": f"Event {event_id}",
        "origins": FIVE_ORIGINS if origins is None else origins,
        "severity": 80,
    }


class FakeClient:
    """Minimal stand-in with the SDK's call_tool / list_tools signatures."""

    def __init__(self, by_tool: dict, tools: list[str] | None = None):
        self.by_tool = by_tool
        self.tools = tools if tools is not None else list(by_tool)
        self.calls: list[str] = []

    def call_tool(self, name, arguments=None, **kwargs):
        self.calls.append(name)
        value = self.by_tool.get(name)
        if isinstance(value, Exception):
            raise value
        return value if value is not None else {"events": []}

    def list_tools(self):
        return {"tools": [{"name": n} for n in self.tools]}


@pytest.fixture
def corpus(tmp_path) -> Corpus:
    return Corpus(tmp_path / "corpus.jsonl")


# --------------------------------------------------------------------------
# Corpus storage
# --------------------------------------------------------------------------


def test_append_writes_new_records(corpus):
    written = corpus.append([record("a"), record("b", 1)], source_tool="t")
    assert written == 2
    assert len(list(corpus.read_raw())) == 2


def test_append_dedupes_across_runs(corpus):
    """Safe to run on a schedule: re-fetching the same alerts adds nothing."""
    corpus.append([record("a"), record("b", 1)], source_tool="t")
    written = corpus.append([record("a"), record("b", 1), record("c", 2)], source_tool="t")
    assert written == 1
    assert len(list(corpus.read_raw())) == 3


def test_append_skips_unparseable_records(corpus):
    written = corpus.append([record("a"), {"garbage": True}], source_tool="t")
    assert written == 1


def test_corpus_stores_raw_payloads_not_parsed_events(corpus):
    """
    Storing raw is what makes a FieldMap correction retroactive. If parsing
    happened at capture time, fixing the mapping later could not recover the
    history.
    """
    corpus.append([{"alertId": "z", "firedAt": "2024-03-06T15:00:00Z", "srcs": FIVE_ORIGINS}],
                  source_tool="t",
                  fields=FieldMap(id_keys=("alertId",), time_keys=("firedAt",)))

    stored = list(corpus.read_raw())[0]["payload"]
    assert stored["alertId"] == "z"
    assert stored["srcs"] == FIVE_ORIGINS

    # Re-parse the same history under a corrected mapping.
    events = corpus.events(
        FieldMap(id_keys=("alertId",), time_keys=("firedAt",), origin_keys=("srcs",))
    )
    assert len(events) == 1
    assert events[0].origin_count == 5


def test_events_are_returned_in_time_order(corpus):
    corpus.append([record("c", 30), record("a", 0), record("b", 15)], source_tool="t")
    assert [e.event_id for e in corpus.events()] == ["a", "b", "c"]


def test_use_capture_time_overrides_upstream_timestamp(corpus):
    """
    The defence against event-time archives: fall back to when *we* saw it,
    which is a lower bound on when it was knowable.
    """
    captured = datetime(2024, 3, 7, 9, 0, tzinfo=UTC)
    corpus.append([record("a")], source_tool="t", captured_at=captured)

    upstream = corpus.events()[0]
    observed = corpus.events(use_capture_time=True)[0]

    assert upstream.timestamp == datetime(2024, 3, 6, 15, 0, tzinfo=UTC)
    assert observed.timestamp == captured
    assert observed.timestamp > upstream.timestamp


def test_missing_corpus_file_is_empty_not_an_error(tmp_path):
    assert list(Corpus(tmp_path / "nope.jsonl").read_raw()) == []
    assert Corpus(tmp_path / "nope.jsonl").events() == []


def test_corrupt_line_does_not_poison_the_corpus(corpus):
    corpus.append([record("a")], source_tool="t")
    with corpus.path.open("a", encoding="utf-8") as handle:
        handle.write("{not json\n\n")
    corpus.append([record("b", 1)], source_tool="t")

    assert [e.event_id for e in corpus.events()] == ["a", "b"]


# --------------------------------------------------------------------------
# Fetch
# --------------------------------------------------------------------------


def test_fetch_once_writes_and_summarises(corpus):
    client = FakeClient({"tool_a": {"events": [record("a"), record("b", 1)]}})
    summary = fetch_once(client, corpus, tools=[("tool_a", {})])

    assert summary.fetched == 2
    assert summary.written == 2
    assert summary.per_tool == {"tool_a": 2}
    assert not summary.errors


def test_fetch_continues_after_one_tool_fails(corpus):
    client = FakeClient(
        {
            "broken": ConnectionError("upstream down"),
            "working": {"events": [record("a")]},
        }
    )
    summary = fetch_once(client, corpus, tools=[("broken", {}), ("working", {})])

    assert summary.written == 1
    assert "broken" in summary.errors
    assert "ConnectionError" in summary.errors["broken"]


def test_repeated_fetches_accrue_without_duplicating(corpus):
    client = FakeClient({"t": {"events": [record("a")]}})
    first = fetch_once(client, corpus, tools=[("t", {})])
    second = fetch_once(client, corpus, tools=[("t", {})])

    assert first.written == 1
    assert second.written == 0


# --------------------------------------------------------------------------
# Probe — the thing that replaces guessing with observing
# --------------------------------------------------------------------------


def test_probe_reports_matched_roles():
    client = FakeClient({"t": {"events": [record("a")]}})
    report = probe_tool(client, "t", {})

    assert report.record_count == 1
    assert "id" in report.matched["id_keys"]
    assert "timestamp" in report.matched["time_keys"]
    assert "origins" in report.matched["origin_keys"]
    assert report.origin_counts[5] == 1


def test_probe_flags_roles_whose_key_we_guessed_wrong():
    """This is the whole point: name the roles that need a FieldMap override."""
    client = FakeClient(
        {"t": {"events": [{"alertId": "x", "firedAt": "2024-03-06T15:00:00Z"}]}}
    )
    report = probe_tool(client, "t", {})

    assert "id_keys" in report.unmatched_roles
    assert "time_keys" in report.unmatched_roles
    assert "origin_keys" in report.unmatched_roles
    assert "alertId" in report.all_keys
    assert "firedAt" in report.all_keys


def test_probe_records_parse_failures():
    client = FakeClient({"t": {"events": [{"nothing": "useful"}]}})
    report = probe_tool(client, "t", {})
    assert report.parse_failures


def test_probe_reports_transport_errors_without_raising():
    client = FakeClient({"t": TimeoutError("slow")})
    report = probe_tool(client, "t", {})
    assert report.error is not None
    assert "TimeoutError" in report.error
    assert "TimeoutError" in report.render()


def test_probe_render_calls_out_the_five_origin_gate():
    client = FakeClient({"t": {"events": [record("a"), record("b", 1, origins=["news"])]}})
    text = probe_tool(client, "t", {}).render()
    assert "would PASS the 5-origin gate" in text


def test_probe_survives_a_failing_tools_list():
    class NoListing(FakeClient):
        def list_tools(self):
            raise ConnectionError("no")

    text = probe(NoListing({"t": {"events": [record("a")]}}), tools=[("t", {})])
    assert "tools/list failed" in text
    assert "NEXT:" in text


# --------------------------------------------------------------------------
# Stats / provenance
# --------------------------------------------------------------------------


def test_stats_report_corroboration_depth(corpus):
    corpus.append(
        [record("a"), record("b", 1), record("c", 2, origins=["news"])], source_tool="t"
    )
    stats = corpus_stats(corpus)

    assert stats.total == 3
    assert stats.parseable == 3
    assert stats.corroborated == 2


def test_stats_report_which_timestamp_key_was_used(corpus):
    """Provenance check: event-time vs publication-time decides replay validity."""
    corpus.append([record("a")], source_tool="t")
    corpus.append(
        [{"id": "b", "published_at": "2024-03-06T16:00:00Z", "origins": FIVE_ORIGINS}],
        source_tool="t",
    )
    stats = corpus_stats(corpus)

    assert stats.timestamp_keys_seen["timestamp"] == 1
    assert stats.timestamp_keys_seen["published_at"] == 1


def test_stats_warn_when_the_corpus_is_too_small(corpus):
    corpus.append([record("a")], source_tool="t")
    assert "Keep accruing" in corpus_stats(corpus).render()


def test_stats_span_is_reported(corpus):
    corpus.append(
        [
            {"id": "a", "timestamp": "2024-03-01T00:00:00Z", "origins": FIVE_ORIGINS},
            {"id": "b", "timestamp": "2024-04-01T00:00:00Z", "origins": FIVE_ORIGINS},
        ],
        source_tool="t",
    )
    assert "31d" in corpus_stats(corpus).render()


# --------------------------------------------------------------------------
# Against the real SDK client (skipped when not installed)
# --------------------------------------------------------------------------


sdk = pytest.importorskip("worldmonitor_sdk", reason="worldmonitor-sdk not installed")


def rpc_transport(payload: dict):
    """
    Fake transport matching the SDK's documented contract:
    (request_dict, timeout) -> (status, content_type, text)
    """

    def transport(request, timeout):
        body = {"jsonrpc": "2.0", "id": 1, "result": payload}
        return 200, "application/json", json.dumps(body)

    return transport


def test_real_sdk_client_drives_the_probe():
    """
    Verifies the MCP envelope handling against the actual SDK rather than our
    mock of it — `call_tool` returns the unwrapped `result`, and the probe
    must find the records inside whatever shape that is.
    """
    client = sdk.Client(
        api_key="test-key",
        transport=rpc_transport({"content": [{"type": "text", "text": json.dumps({"events": [record("a")]})}]}),
    )
    report = probe_tool(client, "get_conflict_events", {"limit": 5})

    assert report.error is None
    assert report.record_count == 1
    assert report.origin_counts[5] == 1


def test_real_sdk_client_drives_a_fetch(corpus):
    client = sdk.Client(
        api_key="test-key",
        transport=rpc_transport({"events": [record("a"), record("b", 1)]}),
    )
    summary = fetch_once(client, corpus, tools=[("get_news_intelligence", {})])

    assert summary.written == 2
    assert [e.event_id for e in corpus.events()] == ["a", "b"]


def test_real_sdk_auth_error_is_reported_not_raised():
    """A missing/rejected key must show up as a readable probe error."""

    def failing(request, timeout):
        body = {
            "jsonrpc": "2.0",
            "id": 1,
            "error": {"code": -32001, "message": "authentication required"},
        }
        return 200, "application/json", json.dumps(body)

    client = sdk.Client(transport=failing)
    report = probe_tool(client, "get_conflict_events", {})

    assert report.error is not None
    assert "auth" in report.error.lower()


def test_corpus_to_replay_round_trip(corpus):
    """
    End to end: SDK -> corpus -> events -> replay -> positions. This is the
    path that turns the OSINT premise into a measurable claim.
    """
    from engine.data import synthetic_ohlcv
    from engine.osint.replay import replay_events
    from engine.osint.schema import AssetClass

    bars = synthetic_ohlcv(bars=300, seed=5, start="2024-01-01")
    target = bars.index[200]

    client = sdk.Client(
        api_key="k",
        transport=rpc_transport(
            {
                "events": [
                    {
                        "id": "live-1",
                        "timestamp": target.to_pydatetime()
                        .replace(hour=15, tzinfo=UTC)
                        .isoformat(),
                        "title": "Corroborated escalation",
                        "origins": FIVE_ORIGINS,
                        "severity": 90,
                    }
                ]
            }
        ),
    )
    fetch_once(client, corpus, tools=[("get_news_intelligence", {})])

    result = replay_events(bars, corpus.events(), "SPY", AssetClass.EQUITY, hold_bars=3)
    assert result.accepted == 1
    assert result.positions.iloc[201] == 1.0
    assert result.positions.iloc[:201].eq(0.0).all()


def test_capture_time_fallback_shifts_the_replay_entry(corpus):
    """
    If upstream timestamps turn out to be event-time, use_capture_time moves
    the entry later — never earlier. Entering earlier would be look-ahead.
    """
    from engine.data import synthetic_ohlcv
    from engine.osint.replay import replay_events
    from engine.osint.schema import AssetClass

    bars = synthetic_ohlcv(bars=300, seed=5, start="2024-01-01")
    event_bar, capture_bar = bars.index[200], bars.index[203]

    corpus.append(
        [
            {
                "id": "late",
                "timestamp": event_bar.to_pydatetime().replace(hour=15, tzinfo=UTC).isoformat(),
                "origins": FIVE_ORIGINS,
                "severity": 90,
            }
        ],
        source_tool="t",
        captured_at=capture_bar.to_pydatetime().replace(hour=15, tzinfo=UTC),
    )

    optimistic = replay_events(bars, corpus.events(), "SPY", AssetClass.EQUITY, hold_bars=2)
    conservative = replay_events(
        bars, corpus.events(use_capture_time=True), "SPY", AssetClass.EQUITY, hold_bars=2
    )

    first_optimistic = optimistic.positions.to_numpy().nonzero()[0][0]
    first_conservative = conservative.positions.to_numpy().nonzero()[0][0]
    assert first_conservative > first_optimistic


def test_captured_at_is_never_before_the_event(corpus):
    """Sanity on our own stamp: we cannot observe an alert before it exists."""
    corpus.append([record("a")], source_tool="t", captured_at=datetime(2024, 3, 6, 15, 30, tzinfo=UTC))
    raw = list(corpus.read_raw())[0]
    captured = datetime.fromisoformat(raw["captured_at"])
    assert captured - datetime(2024, 3, 6, 15, 0, tzinfo=UTC) == timedelta(minutes=30)
