"""
Schema, adapter and end-to-end pipeline tests.

The theme is fail-closed. Every ambiguous or malformed input must make the
system *more* conservative, never less. An unparseable payload that quietly
became a tradeable signal is the failure mode that costs money.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import pytest

from engine.osint.gates import GateConfig
from engine.osint.pipeline import AgentState, MarketContext, ResearchAgent
from engine.osint.schema import (
    AssetClass,
    Decision,
    Direction,
    OsintEvent,
    TradeSignal,
    normalise_origins,
    validate_broker_payload,
)
from engine.osint.worldmonitor import (
    FieldMap,
    SchemaError,
    WorldMonitorPoller,
    extract_records,
    parse_event,
    parse_events,
)

NOW = datetime(2024, 3, 6, 15, 0, tzinfo=UTC)  # Wednesday, NYSE open
FIVE_ORIGINS = ("news", "military", "siren", "keyword_velocity", "official")


def make_event(**overrides) -> OsintEvent:
    kwargs = {
        "event_id": "evt-1",
        "timestamp": NOW,
        "headline": "Escalation reported",
        "origins": FIVE_ORIGINS,
        "severity": 0.8,
    }
    kwargs.update(overrides)
    return OsintEvent(**kwargs)


def equity_context(**overrides) -> MarketContext:
    kwargs = {
        "symbol": "SPY",
        "asset_class": AssetClass.EQUITY,
        "price": 500.0,
        "atr": 6.0,
    }
    kwargs.update(overrides)
    return MarketContext(**kwargs)


# --------------------------------------------------------------------------
# TradeSignal invariants — a signal cannot exist without a stop
# --------------------------------------------------------------------------


def base_signal_kwargs(**overrides):
    kwargs = {
        "signal_id": "sig-1",
        "asset_class": AssetClass.EQUITY,
        "symbol": "SPY",
        "direction": Direction.LONG,
        "confidence_score": 0.8,
        "recommended_stop": 0.02,
        "decision": Decision.PASS,
        "issued_at": NOW,
        "source_event_id": "evt-1",
    }
    kwargs.update(overrides)
    return kwargs


@pytest.mark.parametrize("bad_stop", [None, 0.0, -0.01, 0.9, float("nan"), float("inf"), True])
def test_signal_cannot_be_built_without_a_sane_stop(bad_stop):
    with pytest.raises(ValueError, match="recommended_stop"):
        TradeSignal(**base_signal_kwargs(recommended_stop=bad_stop))


def test_queued_signal_must_carry_a_release_time():
    with pytest.raises(ValueError, match="release_at"):
        TradeSignal(**base_signal_kwargs(decision=Decision.QUEUE))


def test_signal_rejects_naive_timestamp():
    with pytest.raises(ValueError, match="timezone-aware"):
        TradeSignal(**base_signal_kwargs(issued_at=datetime(2024, 3, 6, 15, 0)))


def test_signal_rejects_out_of_range_confidence():
    with pytest.raises(ValueError, match="confidence"):
        TradeSignal(**base_signal_kwargs(confidence_score=1.4))


def test_payload_carries_the_documented_keys():
    signal = TradeSignal(**base_signal_kwargs())
    payload = signal.to_payload()
    assert {"asset_class", "direction", "confidence_score", "recommended_stop"} <= set(payload)
    assert payload["asset_class"] == "equity"
    assert payload["recommended_stop"] == 0.02


# --------------------------------------------------------------------------
# Broker-side validation (the bus can deliver anything)
# --------------------------------------------------------------------------


def test_broker_validation_accepts_a_good_payload():
    validate_broker_payload(TradeSignal(**base_signal_kwargs()).to_payload())


def test_broker_validation_rejects_missing_stop():
    payload = TradeSignal(**base_signal_kwargs()).to_payload()
    del payload["recommended_stop"]
    with pytest.raises(ValueError, match="missing required keys"):
        validate_broker_payload(payload)


def test_broker_validation_rejects_queued_signal():
    """A queued signal reaching the broker is a bug — it must not execute."""
    payload = TradeSignal(
        **base_signal_kwargs(decision=Decision.QUEUE, release_at=NOW + timedelta(hours=6))
    ).to_payload()
    with pytest.raises(ValueError, match="only 'pass' is executable"):
        validate_broker_payload(payload)


def test_broker_validation_rejects_stringified_stop():
    """JSON round-trips can turn a float into a string; a string is not a stop."""
    payload = TradeSignal(**base_signal_kwargs()).to_payload()
    payload["recommended_stop"] = "0.02"
    with pytest.raises(ValueError, match="numeric"):
        validate_broker_payload(payload)


def test_broker_validation_survives_json_round_trip():
    payload = json.loads(json.dumps(TradeSignal(**base_signal_kwargs()).to_payload()))
    validate_broker_payload(payload)


# --------------------------------------------------------------------------
# Event schema
# --------------------------------------------------------------------------


def test_event_rejects_naive_timestamp():
    with pytest.raises(ValueError, match="timezone-aware"):
        OsintEvent("e", datetime(2024, 3, 6), "h", FIVE_ORIGINS, 0.5)


def test_event_rejects_blank_id():
    with pytest.raises(ValueError, match="event_id"):
        OsintEvent("", NOW, "h", FIVE_ORIGINS, 0.5)


@pytest.mark.parametrize(
    "value,expected",
    [
        (None, ()),
        ("news", ("news",)),
        (["news", "military"], ("news", "military")),
        ({"news": 3, "military": 1}, ("news", "military")),
        ([{"type": "news"}, {"source": "siren"}], ("news", "siren")),
        (12345, ()),
        ([1, 2, 3], ()),
    ],
)
def test_origin_normalisation(value, expected):
    assert normalise_origins(value) == expected


# --------------------------------------------------------------------------
# World Monitor adapter
# --------------------------------------------------------------------------


def test_parse_event_maps_a_plausible_payload():
    event = parse_event(
        {
            "id": "wm-42",
            "timestamp": "2024-03-06T15:00:00Z",
            "title": "Strait transit halted",
            "origins": ["news", "military", "ais", "official", "keyword"],
            "severity": 85,
            "transit_count": 12,
            "chokepoint": "Hormuz",
        }
    )
    assert event.event_id == "wm-42"
    assert event.origin_count == 5
    assert event.severity == pytest.approx(0.85)  # 0-100 rescaled to 0-1
    assert event.transit_count == 12.0
    assert event.timestamp.tzinfo is not None


def test_parse_event_requires_an_id():
    with pytest.raises(SchemaError, match="no id field"):
        parse_event({"timestamp": "2024-03-06T15:00:00Z"})


def test_parse_event_requires_a_parseable_timestamp():
    with pytest.raises(SchemaError, match="timestamp"):
        parse_event({"id": "x", "timestamp": "last tuesday"})


def test_unknown_origin_field_degrades_to_zero_not_to_a_pass():
    """
    The live schema is unverified. If the origins key is renamed upstream,
    the event must arrive with zero corroboration and be rejected — never
    default to 'assume corroborated'.
    """
    event = parse_event({"id": "x", "timestamp": "2024-03-06T15:00:00Z", "wibble": ["a"] * 9})
    assert event.origin_count == 0

    decision = ResearchAgent().evaluate(event, equity_context(), Direction.LONG, now=NOW)
    assert decision.decision is Decision.REJECT
    assert decision.rejected_by == "corroboration"


def test_missing_severity_is_low_confidence_not_high():
    assert parse_event({"id": "x", "timestamp": "2024-03-06T15:00:00Z"}).severity == 0.0


@pytest.mark.parametrize(
    "raw,expected", [(0.5, 0.5), (7, 0.7), (85, 0.85), (-3, 0.0), (9999, 1.0), ("0.4", 0.4)]
)
def test_severity_rescaling(raw, expected):
    event = parse_event({"id": "x", "timestamp": "2024-03-06T15:00:00Z", "severity": raw})
    assert event.severity == pytest.approx(expected)


def test_epoch_milliseconds_are_detected():
    ms = parse_event({"id": "x", "timestamp": 1709737200000})
    s = parse_event({"id": "x", "timestamp": 1709737200})
    assert ms.timestamp == s.timestamp


def test_parse_events_skips_bad_records_without_aborting():
    events, errors = parse_events(
        [
            {"id": "a", "timestamp": "2024-03-06T15:00:00Z"},
            {"no_id": True},
            {"id": "b", "timestamp": "2024-03-06T15:05:00Z"},
        ]
    )
    assert [e.event_id for e in events] == ["a", "b"]
    assert len(errors) == 1


@pytest.mark.parametrize(
    "response",
    [
        [{"id": "a"}],
        {"events": [{"id": "a"}]},
        {"data": [{"id": "a"}]},
        {"results": [{"id": "a"}]},
        {"content": [{"type": "text", "text": '{"events": [{"id": "a"}]}'}]},
    ],
)
def test_extract_records_handles_common_envelopes(response):
    assert extract_records(response) == [{"id": "a"}]


@pytest.mark.parametrize("response", [None, {}, "nonsense", 42, {"content": [{"text": "{{{"}]}])
def test_extract_records_returns_empty_on_junk(response):
    assert extract_records(response) == []


def test_field_map_can_be_overridden_for_the_real_schema():
    fields = FieldMap(id_keys=("alertId",), time_keys=("firedAt",), origin_keys=("corroboratedBy",))
    event = parse_event(
        {"alertId": "z1", "firedAt": "2024-03-06T15:00:00Z", "corroboratedBy": ["a", "b", "c"]},
        fields,
    )
    assert event.event_id == "z1"
    assert event.origin_count == 3


# --------------------------------------------------------------------------
# Poller
# --------------------------------------------------------------------------


class FakeClient:
    """Stands in for worldmonitor_sdk.Client — same call_tool signature."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0

    def call_tool(self, name, arguments=None, **kwargs):
        self.calls += 1
        if not self.responses:
            return {"events": []}
        return self.responses.pop(0)


def test_poller_yields_each_event_once():
    payload = {"events": [{"id": "a", "timestamp": "2024-03-06T15:00:00Z"}]}
    poller = WorldMonitorPoller(client=FakeClient([payload, payload, payload]))

    assert [e.event_id for e in poller.poll()] == ["a"]
    assert poller.poll() == []  # same event again -> not re-emitted
    assert poller.poll() == []


def test_poller_survives_a_transport_error():
    """A failed poll must not kill the loop — the next one should still work."""

    class Flaky:
        def __init__(self):
            self.n = 0

        def call_tool(self, name, arguments=None, **kwargs):
            self.n += 1
            if self.n == 1:
                raise ConnectionError("upstream down")
            return {"events": [{"id": "a", "timestamp": "2024-03-06T15:00:00Z"}]}

    poller = WorldMonitorPoller(client=Flaky())
    assert poller.poll() == []
    assert [e.event_id for e in poller.poll()] == ["a"]


def test_poller_stream_uses_injected_sleep():
    slept: list[float] = []
    payloads = [
        {"events": [{"id": "a", "timestamp": "2024-03-06T15:00:00Z"}]},
        {"events": [{"id": "b", "timestamp": "2024-03-06T15:01:00Z"}]},
    ]
    poller = WorldMonitorPoller(client=FakeClient(payloads))
    events = list(poller.stream(sleep=slept.append, interval_seconds=30, max_polls=2))

    assert [e.event_id for e in events] == ["a", "b"]
    assert slept == [30]  # slept between polls, not after the last


# --------------------------------------------------------------------------
# ResearchAgent end to end
# --------------------------------------------------------------------------


def test_fully_corroborated_event_produces_an_executable_signal():
    decision = ResearchAgent().evaluate(make_event(), equity_context(), Direction.LONG, now=NOW)

    assert decision.decision is Decision.PASS
    signal = decision.signal
    assert signal is not None
    assert signal.executable_now
    assert signal.recommended_stop == pytest.approx(6.0 * 1.5 / 500.0)
    validate_broker_payload(signal.to_payload())


def test_four_of_five_corroboration_produces_nothing():
    event = make_event(origins=FIVE_ORIGINS[:4])
    decision = ResearchAgent().evaluate(event, equity_context(), Direction.LONG, now=NOW)
    assert decision.signal is None
    assert decision.rejected_by == "corroboration"


def test_no_atr_produces_no_signal():
    decision = ResearchAgent().evaluate(
        make_event(), equity_context(atr=None), Direction.LONG, now=NOW
    )
    assert decision.signal is None
    assert decision.rejected_by == "stop_loss"


def test_gate_chain_stops_at_the_first_rejection():
    """The audit log should name one cause, not a wall of consequences."""
    stale = make_event(timestamp=NOW - timedelta(days=1), origins=())
    decision = ResearchAgent().evaluate(stale, equity_context(), Direction.LONG, now=NOW)
    assert decision.rejected_by == "staleness"
    assert [g.name for g in decision.gate_log] == ["staleness"]


def test_weekend_fx_signal_is_queued_with_a_release_time():
    saturday = datetime(2024, 3, 9, 12, 0, tzinfo=UTC)
    event = make_event(timestamp=saturday)
    context = MarketContext(symbol="EURUSD", asset_class=AssetClass.FX, price=1.08, atr=0.006)

    decision = ResearchAgent().evaluate(event, context, Direction.LONG, now=saturday)

    assert decision.decision is Decision.QUEUE
    assert decision.signal is not None
    assert decision.signal.release_at is not None
    assert not decision.signal.executable_now
    with pytest.raises(ValueError):
        validate_broker_payload(decision.signal.to_payload())


def test_same_event_twice_only_fires_once():
    agent, state = ResearchAgent(), AgentState()
    event = make_event()

    first = agent.evaluate(event, equity_context(), Direction.LONG, now=NOW, state=state)
    second = agent.evaluate(event, equity_context(), Direction.LONG, now=NOW, state=state)

    assert first.decision is Decision.PASS
    assert second.rejected_by == "dedupe"


def test_daily_budget_stops_a_cascading_story():
    config = GateConfig(max_signals_per_day=2)
    agent, state = ResearchAgent(config=config), AgentState()

    results = [
        agent.evaluate(
            make_event(event_id=f"evt-{i}"), equity_context(), Direction.LONG, now=NOW, state=state
        )
        for i in range(4)
    ]

    assert [r.decision for r in results[:2]] == [Decision.PASS, Decision.PASS]
    assert all(r.rejected_by == "budget" for r in results[2:])


def test_budget_resets_on_a_new_day():
    config = GateConfig(max_signals_per_day=1)
    agent, state = ResearchAgent(config=config), AgentState()

    day1 = agent.evaluate(make_event(event_id="a"), equity_context(), Direction.LONG, NOW, state)
    assert day1.decision is Decision.PASS

    tomorrow = NOW + timedelta(days=1)
    day2 = agent.evaluate(
        make_event(event_id="b", timestamp=tomorrow),
        equity_context(),
        Direction.LONG,
        tomorrow,
        state,
    )
    assert day2.decision is Decision.PASS


def test_commodity_requires_the_chokepoint_anomaly():
    baseline = [100.0] * 20 + [90.0, 110.0] * 10
    context = MarketContext(
        symbol="BZ=F",
        asset_class=AssetClass.COMMODITY,
        price=82.0,
        atr=1.4,
        chokepoint_baseline=baseline,
    )
    agent = ResearchAgent()

    normal = agent.evaluate(
        make_event(transit_count=98.0), context, Direction.LONG, now=NOW, state=AgentState()
    )
    assert normal.rejected_by == "chokepoint"

    anomaly = agent.evaluate(
        make_event(transit_count=40.0), context, Direction.LONG, now=NOW, state=AgentState()
    )
    assert anomaly.decision is Decision.PASS


def test_equity_signals_skip_the_chokepoint_gate():
    decision = ResearchAgent().evaluate(make_event(), equity_context(), Direction.LONG, now=NOW)
    assert "chokepoint" not in [g.name for g in decision.gate_log]


def test_confidence_is_capped_below_certainty():
    event = make_event(origins=FIVE_ORIGINS + ("extra", "more"), severity=1.0)
    decision = ResearchAgent().evaluate(event, equity_context(), Direction.LONG, now=NOW)
    assert decision.signal is not None
    assert decision.signal.confidence_score <= 0.95


def test_agent_rejects_a_naive_clock():
    with pytest.raises(ValueError, match="timezone-aware"):
        ResearchAgent().evaluate(
            make_event(), equity_context(), Direction.LONG, now=datetime(2024, 3, 6, 15, 0)
        )


def test_evaluation_is_deterministic():
    """Same event + same clock -> same decision. This is what makes replay valid."""
    a = ResearchAgent().evaluate(make_event(), equity_context(), Direction.LONG, now=NOW)
    b = ResearchAgent().evaluate(make_event(), equity_context(), Direction.LONG, now=NOW)
    assert a.signal is not None and b.signal is not None
    assert a.signal.to_payload() == b.signal.to_payload()
