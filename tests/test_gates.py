"""
Gate tests.

Every gate gets at least one proof that it PASSES when it should and one
proof that it REJECTS when it should. A gate that has only ever been seen to
pass is not a gate.
"""

from __future__ import annotations

from datetime import UTC, datetime, time, timedelta

import pytest

from engine.osint.gates import (
    CRYPTO_SESSION,
    FX_SESSION,
    US_EQUITY_SESSION,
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
from engine.osint.schema import AssetClass, Decision, OsintEvent

CONFIG = GateConfig()
NOW = datetime(2024, 3, 6, 14, 0, tzinfo=UTC)  # a Wednesday


def make_event(**overrides) -> OsintEvent:
    kwargs = {
        "event_id": "evt-1",
        "timestamp": NOW,
        "headline": "Strait closure reported",
        "origins": ("news", "military", "siren", "keyword_velocity", "official"),
        "severity": 0.8,
    }
    kwargs.update(overrides)
    return OsintEvent(**kwargs)


# --------------------------------------------------------------------------
# Corroboration
# --------------------------------------------------------------------------


def test_corroboration_passes_at_five_distinct_origins():
    assert gate_corroboration(make_event(), CONFIG).decision is Decision.PASS


def test_corroboration_rejects_four_origins():
    event = make_event(origins=("news", "military", "siren", "official"))
    result = gate_corroboration(event, CONFIG)
    assert result.decision is Decision.REJECT
    assert "4/5" in result.reason


def test_duplicate_origins_do_not_corroborate():
    """Five copies of the same wire story is one source, not five."""
    event = make_event(origins=("news", "news", "News", " news ", "NEWS"))
    result = gate_corroboration(event, CONFIG)
    assert result.decision is Decision.REJECT
    assert result.detail["origin_count"] == 1


def test_corroboration_fails_closed_on_missing_origins():
    """If the adapter could not read origins, that is a reject, not a pass."""
    assert gate_corroboration(make_event(origins=()), CONFIG).decision is Decision.REJECT


def test_corroboration_ignores_blank_origins():
    event = make_event(origins=("news", "", "  ", "military"))
    assert gate_corroboration(event, CONFIG).detail["origin_count"] == 2


# --------------------------------------------------------------------------
# Staleness
# --------------------------------------------------------------------------


def test_staleness_passes_fresh_event():
    event = make_event(timestamp=NOW - timedelta(seconds=30))
    assert gate_staleness(event, NOW, CONFIG).decision is Decision.PASS


def test_staleness_rejects_old_event():
    event = make_event(timestamp=NOW - timedelta(hours=2))
    result = gate_staleness(event, NOW, CONFIG)
    assert result.decision is Decision.REJECT
    assert "old" in result.reason


def test_staleness_rejects_future_timestamp():
    """A future-dated event means clock skew or a bad feed — never trade it."""
    event = make_event(timestamp=NOW + timedelta(minutes=10))
    result = gate_staleness(event, NOW, CONFIG)
    assert result.decision is Decision.REJECT
    assert "future" in result.reason


# --------------------------------------------------------------------------
# Dedupe
# --------------------------------------------------------------------------


def test_dedupe_passes_unseen_event():
    assert gate_dedupe(make_event(), set()).decision is Decision.PASS


def test_dedupe_rejects_repeat():
    result = gate_dedupe(make_event(event_id="evt-9"), {"evt-9"})
    assert result.decision is Decision.REJECT


# --------------------------------------------------------------------------
# Chokepoint
# --------------------------------------------------------------------------


def test_chokepoint_passes_on_a_two_sigma_transit_drop():
    baseline = [100.0] * 20 + [90.0, 110.0] * 10  # mean 100, non-zero std
    result = gate_chokepoint(40.0, baseline, CONFIG)
    assert result.decision is Decision.PASS
    assert result.detail["z"] < -2.0


def test_chokepoint_rejects_a_mild_drop():
    baseline = [100.0] * 20 + [90.0, 110.0] * 10
    result = gate_chokepoint(95.0, baseline, CONFIG)
    assert result.decision is Decision.REJECT


def test_chokepoint_rejects_a_transit_surge():
    """A *rise* in transits is not a bullish-crude supply shock."""
    baseline = [100.0] * 20 + [90.0, 110.0] * 10
    result = gate_chokepoint(400.0, baseline, CONFIG)
    assert result.decision is Decision.REJECT
    assert result.detail["z"] > 0


def test_chokepoint_rejects_short_baseline():
    """A 2-sigma move against 5 samples is noise, not an anomaly."""
    result = gate_chokepoint(10.0, [100.0, 101.0, 99.0, 100.0, 100.0], CONFIG)
    assert result.decision is Decision.REJECT
    assert "samples" in result.reason


def test_chokepoint_rejects_zero_variance_baseline():
    """Constant baseline -> division by zero -> must not become an infinite z."""
    result = gate_chokepoint(10.0, [100.0] * 40, CONFIG)
    assert result.decision is Decision.REJECT
    assert "variance" in result.reason


def test_chokepoint_rejects_missing_transit_count():
    assert gate_chokepoint(None, [100.0] * 40, CONFIG).decision is Decision.REJECT


def test_chokepoint_ignores_nan_baseline_entries():
    baseline = [float("nan")] * 5 + [100.0] * 20 + [90.0, 110.0] * 10
    result = gate_chokepoint(40.0, baseline, CONFIG)
    assert result.decision is Decision.PASS
    assert result.detail["baseline_n"] == 40


# --------------------------------------------------------------------------
# Stop-loss
# --------------------------------------------------------------------------


def test_stop_is_atr_multiple_over_price():
    stop = compute_atr_stop(atr=2.0, price=100.0, config=CONFIG)
    assert stop == pytest.approx(2.0 * CONFIG.atr_stop_multiple / 100.0)


def test_stop_is_clamped_to_bounds():
    assert compute_atr_stop(atr=0.0001, price=100.0) == CONFIG.min_stop_pct
    assert compute_atr_stop(atr=50.0, price=100.0) == CONFIG.max_stop_pct


@pytest.mark.parametrize(
    "atr,price",
    [
        (None, 100.0),
        (2.0, None),
        (float("nan"), 100.0),
        (2.0, float("inf")),
        (-1.0, 100.0),
        (0.0, 100.0),
        (2.0, 0.0),
    ],
)
def test_stop_gate_rejects_uncomputable_stop(atr, price):
    """No computable stop means no signal. Never a market order without one."""
    assert compute_atr_stop(atr, price) is None
    assert gate_stop_loss(atr, price, CONFIG).decision is Decision.REJECT


def test_stop_gate_passes_with_valid_atr():
    result = gate_stop_loss(atr=1.5, price=80.0, config=CONFIG)
    assert result.decision is Decision.PASS
    assert result.detail["stop_pct"] > 0


# --------------------------------------------------------------------------
# Sessions
# --------------------------------------------------------------------------


def test_us_equity_open_during_rth():
    # Wednesday 14:00 UTC == 09:00 New York, before the 09:30 open
    assert gate_session(AssetClass.EQUITY, NOW).decision is Decision.QUEUE
    at_open = datetime(2024, 3, 6, 15, 0, tzinfo=UTC)  # 10:00 NY
    assert gate_session(AssetClass.EQUITY, at_open).decision is Decision.PASS


def test_equity_signal_out_of_hours_is_queued_not_rejected():
    night = datetime(2024, 3, 6, 2, 0, tzinfo=UTC)
    result = gate_session(AssetClass.EQUITY, night)
    assert result.decision is Decision.QUEUE
    assert result.detail["release_at"] > night


def test_crypto_is_always_open():
    """24/7 window: open == close must mean 24 hours, not zero."""
    for moment in (
        datetime(2024, 3, 9, 3, 0, tzinfo=UTC),  # Saturday
        datetime(2024, 3, 10, 23, 59, tzinfo=UTC),  # Sunday
        NOW,
    ):
        assert CRYPTO_SESSION.is_open(moment)
        assert gate_session(AssetClass.CRYPTO, moment).decision is Decision.PASS


def test_fx_runs_continuously_through_the_week():
    # Wednesday mid-morning London: inside Tuesday 22:00 -> Wednesday 22:00
    assert FX_SESSION.is_open(datetime(2024, 3, 6, 10, 0, tzinfo=UTC))
    # Friday 23:00 London: the week has closed
    assert not FX_SESSION.is_open(datetime(2024, 3, 8, 23, 0, tzinfo=UTC))
    # Saturday: shut
    assert not FX_SESSION.is_open(datetime(2024, 3, 9, 12, 0, tzinfo=UTC))
    # Sunday 23:00 London: the new week has opened
    assert FX_SESSION.is_open(datetime(2024, 3, 10, 23, 0, tzinfo=UTC))


def test_fx_weekend_signal_queues_until_sunday_open():
    """The architecture doc's core requirement: hold FX until 22:00, not now."""
    saturday = datetime(2024, 3, 9, 12, 0, tzinfo=UTC)
    result = gate_session(AssetClass.FX, saturday)
    assert result.decision is Decision.QUEUE

    release = result.detail["release_at"]
    assert FX_SESSION.is_open(release)
    assert release > saturday
    assert (release - saturday) < timedelta(days=2)


def test_session_respects_dst_by_name_not_offset():
    """
    The weekly FX open is 22:00 *London*, which is 22:00 UTC in winter and
    21:00 UTC in summer. The same UTC wall-clock instant must therefore give
    opposite answers either side of the DST switch. Hardcoding a UTC offset
    would silently break twice a year.
    """
    # Sunday 7 Jan 2024, GMT: 21:30 UTC == 21:30 London -> still shut
    assert not FX_SESSION.is_open(datetime(2024, 1, 7, 21, 30, tzinfo=UTC))
    # Sunday 7 Jul 2024, BST: the same 21:30 UTC == 22:30 London -> open
    assert FX_SESSION.is_open(datetime(2024, 7, 7, 21, 30, tzinfo=UTC))

    # And the converse either side of the boundary.
    assert FX_SESSION.is_open(datetime(2024, 1, 7, 22, 30, tzinfo=UTC))
    assert not FX_SESSION.is_open(datetime(2024, 7, 7, 20, 30, tzinfo=UTC))


def test_next_open_returns_now_when_already_open():
    open_moment = datetime(2024, 3, 6, 15, 0, tzinfo=UTC)
    assert US_EQUITY_SESSION.next_open(open_moment) == open_moment


def test_unconfigured_asset_class_rejects():
    result = gate_session(AssetClass.EQUITY, NOW, sessions={})
    assert result.decision is Decision.REJECT


def test_window_duration_handles_wrap_and_full_day():
    assert US_EQUITY_SESSION.duration == timedelta(hours=6, minutes=30)
    assert FX_SESSION.duration == timedelta(days=1)
    assert CRYPTO_SESSION.duration == timedelta(days=1)
    overnight = SessionWindow(tz="UTC", open_time=time(20, 0), close_time=time(4, 0))
    assert overnight.duration == timedelta(hours=8)


# --------------------------------------------------------------------------
# Budget
# --------------------------------------------------------------------------


def test_budget_passes_within_limits():
    assert gate_budget(0, 0, CONFIG).decision is Decision.PASS


def test_budget_rejects_at_daily_cap():
    result = gate_budget(CONFIG.max_signals_per_day, 0, CONFIG)
    assert result.decision is Decision.REJECT
    assert "daily" in result.reason


def test_budget_rejects_at_concurrent_cap():
    result = gate_budget(0, CONFIG.max_open_signals, CONFIG)
    assert result.decision is Decision.REJECT
    assert "concurrent" in result.reason
