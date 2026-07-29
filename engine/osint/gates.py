"""
Risk gates. Every gate is a pure function: (event/state, config) -> GateResult.

Pure means testable, and testable means these can be proven to reject the
things they claim to reject. A gate that has never been shown to fire is not
a gate, it's a comment.

Gate order matters — cheapest and most decisive first:
  1. staleness      (the event is old news; price already moved)
  2. dedupe         (same event fired twice)
  3. corroboration  (5 independent origin types)
  4. chokepoint     (commodity only: >=2 sigma transit anomaly)
  5. stop-loss      (ATR-derived hard stop, or no signal)
  6. session        (market hours / liquidity -> PASS or QUEUE)
  7. budget         (daily signal cap, so one cascading story can't fire 40 orders)
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, time, timedelta
from zoneinfo import ZoneInfo

from .schema import AssetClass, Decision, GateResult, OsintEvent

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class SessionWindow:
    """
    A tradeable window for an asset class, expressed in a named timezone.

    The architecture doc says "hold Forex signals until the market opens at
    22:00". 22:00 in *which* zone matters: the FX week opens Sunday evening
    Sydney time, which is 22:00 London in winter but 21:00 London in summer.
    Pinning the zone by name lets the OS's tz database handle DST instead of
    hardcoding an offset that silently drifts twice a year.
    """

    tz: str
    open_time: time
    close_time: time
    open_weekdays: frozenset[int] = frozenset({0, 1, 2, 3, 4})  # Mon=0

    # A window is modelled as: on each allowed weekday, trading opens at
    # `open_time` and runs for `duration`. `open_time == close_time` therefore
    # means a full 24 hours, not zero — that distinction is what makes FX
    # (Sun 22:00 straight through to Fri 22:00) and crypto (always) expressible.

    @property
    def duration(self) -> timedelta:
        base = datetime(2000, 1, 1)
        delta = datetime.combine(base, self.close_time) - datetime.combine(
            base, self.open_time
        )
        if delta <= timedelta(0):
            delta += timedelta(days=1)
        return delta

    def _starts_near(self, local: datetime) -> list[datetime]:
        """Window start instants that could still be live at `local`."""
        zone = ZoneInfo(self.tz)
        starts = []
        # A window is at most 24h long, so only today's and yesterday's can
        # still be open now.
        for offset in (1, 0):
            day = local - timedelta(days=offset)
            if day.weekday() not in self.open_weekdays:
                continue
            starts.append(datetime.combine(day.date(), self.open_time, tzinfo=zone))
        return starts

    def is_open(self, moment: datetime) -> bool:
        local = moment.astimezone(ZoneInfo(self.tz))
        return any(
            start <= local < start + self.duration for start in self._starts_near(local)
        )

    def next_open(self, moment: datetime, horizon_days: int = 9) -> datetime | None:
        """
        First instant at or after `moment` at which trading is possible.

        Returns `moment` itself when the window is already open, so callers
        can use it unconditionally.
        """
        if self.is_open(moment):
            return moment

        zone = ZoneInfo(self.tz)
        local = moment.astimezone(zone)
        for day_offset in range(horizon_days):
            day = local + timedelta(days=day_offset)
            if day.weekday() not in self.open_weekdays:
                continue
            candidate = datetime.combine(day.date(), self.open_time, tzinfo=zone)
            if candidate >= local:
                return candidate.astimezone(UTC)
        return None


# FX opens Sunday evening and runs continuously to Friday close. Modelled as
# a wrapping daily window on Sun-Fri so the 22:00 rule from the architecture
# doc is expressible without hardcoding a UTC offset.
FX_SESSION = SessionWindow(
    tz="Europe/London",
    open_time=time(22, 0),
    close_time=time(22, 0),
    open_weekdays=frozenset({6, 0, 1, 2, 3}),  # Sun-Thu opens; runs into next day
)

US_EQUITY_SESSION = SessionWindow(
    tz="America/New_York",
    open_time=time(9, 30),
    close_time=time(16, 0),
)

# Brent/WTI pit-equivalent liquid hours. Outside these the spread on retail
# CFDs widens enough to eat a 1.5% stop before the thesis is even tested.
COMMODITY_SESSION = SessionWindow(
    tz="Europe/London",
    open_time=time(8, 0),
    close_time=time(21, 0),
)

CRYPTO_SESSION = SessionWindow(
    tz="UTC",
    open_time=time(0, 0),
    close_time=time(0, 0),
    open_weekdays=frozenset({0, 1, 2, 3, 4, 5, 6}),
)

DEFAULT_SESSIONS: dict[AssetClass, SessionWindow] = {
    AssetClass.FX: FX_SESSION,
    AssetClass.EQUITY: US_EQUITY_SESSION,
    AssetClass.INDEX: US_EQUITY_SESSION,
    AssetClass.COMMODITY: COMMODITY_SESSION,
    AssetClass.CRYPTO: CRYPTO_SESSION,
}


@dataclass(frozen=True)
class GateConfig:
    min_origins: int = 5
    max_event_age_seconds: float = 900.0  # 15 min; older = price already moved
    chokepoint_sigma: float = 2.0
    chokepoint_min_baseline: int = 30  # z-scores on tiny samples are noise
    atr_stop_multiple: float = 1.5
    min_stop_pct: float = 0.002  # 20 bps floor: tighter than this is spread noise
    max_stop_pct: float = 0.05
    max_signals_per_day: int = 6
    max_open_signals: int = 3


# --------------------------------------------------------------------------
# Gates
# --------------------------------------------------------------------------


def gate_staleness(
    event: OsintEvent, now: datetime, config: GateConfig = GateConfig()
) -> GateResult:
    """An alert you receive 40 minutes late is a price you already paid."""
    age = event.age_seconds(now)
    if age < 0:
        return GateResult(
            "staleness",
            Decision.REJECT,
            f"event timestamp is {abs(age):.0f}s in the future — clock skew or bad feed",
            {"age_seconds": age},
        )
    if age > config.max_event_age_seconds:
        return GateResult(
            "staleness",
            Decision.REJECT,
            f"event is {age:.0f}s old, limit {config.max_event_age_seconds:.0f}s",
            {"age_seconds": age},
        )
    return GateResult("staleness", Decision.PASS, f"age {age:.0f}s", {"age_seconds": age})


def gate_dedupe(event: OsintEvent, seen_event_ids: Iterable[str]) -> GateResult:
    """
    Feeds re-emit. A story that updates five times is one event, not five
    signals — without this, a developing story sizes you 5x into one thesis.
    """
    seen = set(seen_event_ids)
    if event.event_id in seen:
        return GateResult(
            "dedupe",
            Decision.REJECT,
            f"event_id {event.event_id!r} already processed",
            {"event_id": event.event_id},
        )
    return GateResult("dedupe", Decision.PASS, "unseen event", {"event_id": event.event_id})


def gate_corroboration(event: OsintEvent, config: GateConfig = GateConfig()) -> GateResult:
    """
    The 5-point corroboration gate.

    Counts *distinct* origin types. Five copies of the same wire story is one
    origin, not five. Fails closed: if the adapter could not extract origins,
    origin_count is 0 and this rejects.
    """
    count = event.origin_count
    if count < config.min_origins:
        return GateResult(
            "corroboration",
            Decision.REJECT,
            f"{count}/{config.min_origins} distinct origin types",
            {"origin_count": count, "origins": sorted(set(event.origins))},
        )
    return GateResult(
        "corroboration",
        Decision.PASS,
        f"{count}/{config.min_origins} distinct origin types",
        {"origin_count": count, "origins": sorted(set(event.origins))},
    )


def gate_chokepoint(
    transit_count: float | None,
    baseline: Sequence[float],
    config: GateConfig = GateConfig(),
) -> GateResult:
    """
    Chokepoint baseline delta for commodity trades.

    Requires the current AIS transit count to be at least `chokepoint_sigma`
    standard deviations *below* the rolling baseline mean — a drop in transits
    is the bullish-crude signal; a rise is not.

    Guards that matter:
      - a baseline shorter than `chokepoint_min_baseline` gives a meaningless
        z-score, so it rejects rather than passing on noise
      - zero variance rejects (division by zero would otherwise be +/-inf)
      - sample std (ddof=1), because the baseline is a sample, not a population
    """
    if transit_count is None or not math.isfinite(transit_count):
        return GateResult(
            "chokepoint", Decision.REJECT, "no transit count on event", {}
        )

    clean = [b for b in baseline if b is not None and math.isfinite(b)]
    n = len(clean)
    if n < config.chokepoint_min_baseline:
        return GateResult(
            "chokepoint",
            Decision.REJECT,
            f"baseline has {n} samples, need {config.chokepoint_min_baseline} "
            "for a meaningful z-score",
            {"baseline_n": n},
        )

    mean = sum(clean) / n
    var = sum((x - mean) ** 2 for x in clean) / (n - 1)
    std = math.sqrt(var)
    if std <= 0:
        return GateResult(
            "chokepoint",
            Decision.REJECT,
            "baseline has zero variance — z-score undefined",
            {"baseline_n": n, "mean": mean},
        )

    z = (transit_count - mean) / std
    detail = {"z": z, "mean": mean, "std": std, "baseline_n": n, "observed": transit_count}

    if z > -config.chokepoint_sigma:
        return GateResult(
            "chokepoint",
            Decision.REJECT,
            f"transit z={z:+.2f}, need <= -{config.chokepoint_sigma:.1f} "
            "(a *drop* in transits is the signal)",
            detail,
        )
    return GateResult(
        "chokepoint", Decision.PASS, f"transit z={z:+.2f} anomaly confirmed", detail
    )


def compute_atr_stop(
    atr: float | None, price: float | None, config: GateConfig = GateConfig()
) -> float | None:
    """
    ATR-derived hard stop as a fraction of price. Returns None when it cannot
    be computed — the caller must treat None as 'no signal', never as 'no stop'.
    """
    if atr is None or price is None:
        return None
    if not (math.isfinite(atr) and math.isfinite(price)):
        return None
    if atr <= 0 or price <= 0:
        return None
    stop = (atr * config.atr_stop_multiple) / price
    if not math.isfinite(stop) or stop <= 0:
        return None
    return min(max(stop, config.min_stop_pct), config.max_stop_pct)


def gate_stop_loss(
    atr: float | None, price: float | None, config: GateConfig = GateConfig()
) -> GateResult:
    """
    Hard stop-loss injection. No computable ATR stop -> no signal, full stop.

    This is the gate that stops a volatility spike from being traded with a
    stop sized for a calm market.
    """
    stop = compute_atr_stop(atr, price, config)
    if stop is None:
        return GateResult(
            "stop_loss",
            Decision.REJECT,
            f"cannot compute ATR stop (atr={atr!r}, price={price!r})",
            {"atr": atr, "price": price},
        )
    return GateResult(
        "stop_loss",
        Decision.PASS,
        f"stop {stop:.2%} of price",
        {"atr": atr, "price": price, "stop_pct": stop},
    )


def gate_session(
    asset_class: AssetClass,
    now: datetime,
    sessions: dict[AssetClass, SessionWindow] | None = None,
) -> GateResult:
    """
    Market hours / spread filter.

    Returns QUEUE rather than REJECT when the market is merely shut: the
    thesis may still be valid at the open. Rejecting outright throws away
    information; executing anyway pays the illiquid-hours spread. Queueing is
    the only honest third option.
    """
    # `is None`, not `or`: an explicitly empty table means "nothing is
    # configured, reject everything", which `or` would silently turn into
    # "use the defaults" — the wrong way round for a safety check.
    table = DEFAULT_SESSIONS if sessions is None else sessions
    window = table.get(asset_class)
    if window is None:
        return GateResult(
            "session",
            Decision.REJECT,
            f"no session window configured for {asset_class.value}",
            {},
        )
    if window.is_open(now):
        return GateResult(
            "session", Decision.PASS, f"{asset_class.value} session open", {"tz": window.tz}
        )

    release = window.next_open(now)
    if release is None:
        return GateResult(
            "session",
            Decision.REJECT,
            f"no {asset_class.value} session open within the search horizon",
            {"tz": window.tz},
        )
    return GateResult(
        "session",
        Decision.QUEUE,
        f"{asset_class.value} shut; queued until {release.isoformat()}",
        {"tz": window.tz, "release_at": release},
    )


def gate_budget(
    signals_today: int,
    open_signals: int,
    config: GateConfig = GateConfig(),
) -> GateResult:
    """
    Risk budget. Not in the original architecture doc, added because it is the
    failure mode that actually empties accounts: one cascading geopolitical
    story generating a stream of individually-valid signals, each sized as if
    it were the only position on.
    """
    if signals_today >= config.max_signals_per_day:
        return GateResult(
            "budget",
            Decision.REJECT,
            f"daily signal cap reached ({signals_today}/{config.max_signals_per_day})",
            {"signals_today": signals_today},
        )
    if open_signals >= config.max_open_signals:
        return GateResult(
            "budget",
            Decision.REJECT,
            f"concurrent position cap reached ({open_signals}/{config.max_open_signals})",
            {"open_signals": open_signals},
        )
    return GateResult(
        "budget",
        Decision.PASS,
        f"{signals_today}/{config.max_signals_per_day} today, "
        f"{open_signals}/{config.max_open_signals} open",
        {"signals_today": signals_today, "open_signals": open_signals},
    )
