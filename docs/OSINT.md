# OSINT event archetype (Bot 7)

Event-driven trading on corroborated geopolitical intelligence, built to the
same standard as every other archetype in this repo: **prove it on history
before it touches money.**

## What was verified, and what wasn't

| Claim | Status |
|---|---|
| `worldmonitor-sdk` exists on PyPI | **Verified** — v0.1.1, MIT, stdlib-only, zero dependencies |
| The SDK can *subscribe* to a breaking-alerts stream | **False** — it is synchronous request/response. `Client` exposes `call_tool`, `get`, and curated helpers (`world_brief`, `conflict_events`, `maritime_activity`, …). There is no subscribe, stream, or websocket method. `WorldMonitorPoller` therefore **polls**. |
| `pip install asyncio` is needed | **False** — `asyncio` is in the standard library. The PyPI package of that name is an abandoned 3.4-era backport that shadows it. Do not install it. |
| The live alert payload has a 5-corroboration-origins field | **Unverified** — `worldmonitor.app` is unreachable from the build environment, so the real field names could not be inspected. Everything downstream fails closed on an unrecognised schema. |
| A corroborated alert predicts a tradeable price move | **Unverified, and the whole point of the replay layer.** By the time five independent sources agree, the move may already be in the price. Nothing here assumes otherwise. |

Before this goes anywhere near an order, confirm the real field names against
a live response and set them explicitly on `FieldMap`.

## The gate chain

`ResearchAgent.evaluate()` runs gates in order and **stops at the first
rejection**, so the audit log names one cause rather than a wall of
consequences.

| # | Gate | Rejects when |
|---|---|---|
| 1 | `staleness` | event older than 15 min, or timestamped in the future (clock skew) |
| 2 | `dedupe` | the same `event_id` has already fired |
| 3 | `corroboration` | fewer than 5 **distinct** origin types |
| 4 | `chokepoint` *(commodity only)* | transit count is not ≥2σ **below** a ≥30-sample baseline |
| 5 | `stop_loss` | no computable ATR stop |
| 6 | `budget` | daily or concurrent signal cap reached |
| 7 | `session` | → **QUEUE**, not reject, when the market is merely shut |

Three of these were not in the original architecture doc and were added
because they are the failure modes that actually empty accounts:

- **`dedupe`** — feeds re-emit. A developing story that updates five times
  would otherwise size you 5× into one thesis.
- **`staleness`** — an alert received 40 minutes late is a price you already
  paid.
- **`budget`** — one cascading geopolitical story generates a stream of
  individually-valid signals, each sized as if it were the only position on.

## Design decisions worth knowing

**A signal cannot exist without a stop.** `TradeSignal.__post_init__` rejects
a missing, non-finite, or absurd `recommended_stop`. The execution bots don't
have to *remember* to read it — a payload without one fails to construct.
`validate_broker_payload()` re-checks at the broker boundary, because a signal
that arrived as JSON over a bus no longer carries dataclass guarantees.

**Sessions are named timezones, not offsets.** The doc says "hold Forex until
22:00". 22:00 *where* matters: 22:00 Europe/London is 22:00 UTC in winter and
21:00 UTC in summer. `SessionWindow` pins the zone by name so the OS tz
database handles DST instead of an offset that silently drifts twice a year.
`zoneinfo` (stdlib) is used rather than `pytz` — one fewer dependency, and
`pytz` needs `.localize()` to be correct anyway.

**Out-of-hours is QUEUE, not REJECT.** Rejecting throws away information;
executing anyway pays the illiquid-hours spread. Queueing with a release
timestamp is the honest third option, and `executable_now` is False until
then.

**Unknown severity means low confidence, never high.** Upstream may encode
severity as 0–1, 0–10, or 0–100. `_normalise_severity` rescales what it
recognises and returns `0.0` for anything it doesn't.

## Running it

```bash
pip install -r requirements.txt

# Offline end-to-end: synthetic events -> gates -> positions -> harness
python -m engine.report

# Against real prices (needs yfinance)
python -m engine.report --ticker SPY --start 2018-01-01

# Watch the gates bite: 3 origins instead of 5 -> nothing passes
python -m engine.report --origins 3
```

The synthetic events in `engine.report` are a **plumbing exercise**. They
prove the chain runs; they say nothing about whether OSINT trading works.
That requires archived real alerts with real timestamps.

## Building the event corpus

`engine/osint/archive.py`. Three commands, in order.

### 1. Probe — replace guessing with observing

```bash
export WORLDMONITOR_API_KEY=wm_...      # not on the command line; shell history
python -m engine.osint.archive probe
```

Calls the candidate tools, dumps every key that actually came back, and
reports which `FieldMap` roles resolved and which didn't:

```
  FieldMap resolution:
    id_keys          -> id
    time_keys        -> published_at
    origin_keys      -> *** NO CANDIDATE KEY MATCHED ***

  distinct origin types per record:
    1 origin(s): 18 record(s)
    5 origin(s): 2 record(s)  <-- would PASS the 5-origin gate
```

Every role marked `NO CANDIDATE KEY MATCHED` is one where the guess is wrong.
Read the real key off the `keys present` list and set it explicitly:

```python
FieldMap(id_keys=("alertId",), time_keys=("publishedAt",), origin_keys=("corroboratedBy",))
```

The `distinct origin types` histogram is the number to look at hardest. If
almost nothing reaches 5, the strategy will almost never fire — which is
itself the answer, and cheaper to learn here than after building execution.

### 2. Fetch — accrue the corpus

```bash
python -m engine.osint.archive fetch     # safe to re-run; dedupes by event id
python -m engine.osint.archive stats
```

**Backfill may not be possible.** No SDK tool takes a date range — they return
recent state. `[Unverified]` until you run the probe. If there is no backfill,
the corpus can only be **accrued forward** by running `fetch` on a schedule,
and 20–50 corroborated events will take real calendar time to collect. That is
a constraint on when the premise can be tested, not a detail. Put it on cron:

```
*/30 * * * * cd /path/to/refactored-engine && python -m engine.osint.archive fetch
```

Raw payloads are stored, never parsed events — so when you correct the
`FieldMap`, the entire history re-parses under the new mapping.

### 3. Replay against real prices

```python
from engine.osint.archive import Corpus
from engine.osint.replay import replay_events
from engine.osint.schema import AssetClass
from engine.data import load_ohlcv
from engine.report import compare

corpus = Corpus()
events = corpus.events(fields=MY_VERIFIED_FIELDMAP)
bars = load_ohlcv("BZ=F", start="2024-01-01")     # Brent

result = replay_events(bars, events, "BZ=F", AssetClass.COMMODITY, hold_bars=5)
print(result.accepted, result.rejection_reasons)

print(compare(bars["Close"], result.positions, lag=0).to_table())   # lag=0: replay already delays entry
```

### The provenance check that decides whether any of this is honest

`stats` reports which key each timestamp came from:

```
  timestamp keys:    {'published_at': 41, 'occurred_at': 3}
```

If that key is when the event **happened** rather than when it was
**published**, replay is indistinguishable from look-ahead and the backtest
will look excellent and mean nothing. The defence:

```python
corpus.events(use_capture_time=True)   # use when WE saw it, not when it happened
```

`captured_at` is stamped locally on every record and is a lower bound on when
the alert was knowable. It only ever moves entries **later**, never earlier —
verified in `tests/test_archive.py`.

## Live polling sketch

```python
from worldmonitor_sdk import Client
from engine.osint import ResearchAgent, WorldMonitorPoller, AgentState, MarketContext
from engine.osint.schema import AssetClass, Direction, validate_broker_payload

poller = WorldMonitorPoller(client=Client(api_key="wm_..."),
                            tool_name="get_conflict_events")
agent, state = ResearchAgent(), AgentState()

import time
for event in poller.stream(sleep=time.sleep, interval_seconds=60):
    context = MarketContext(symbol="BZ=F", asset_class=AssetClass.COMMODITY,
                            price=..., atr=..., chokepoint_baseline=...)
    decision = agent.evaluate(event, context, Direction.LONG, state=state)
    if decision.signal and decision.signal.executable_now:
        payload = decision.signal.to_payload()
        validate_broker_payload(payload)   # raises rather than sending naked
        # ... hand to execution bot
    else:
        print(f"{event.event_id}: blocked by {decision.rejected_by}")
```

The SDK is blocking. Calling it from an asyncio loop requires
`run_in_executor` or it will stall the loop.

## The standing guardrail

This is research. A backtest that looks profitable is a hypothesis, not a
result, and event-driven strategies are unusually good at looking profitable
in backtest — event timestamps are frequently recorded *after* the market
already moved, which is indistinguishable from look-ahead unless the archive
timestamps are the moment of *publication*, not of the event.

If the replay says NO EDGE, that is the finding. Report it and move on.
