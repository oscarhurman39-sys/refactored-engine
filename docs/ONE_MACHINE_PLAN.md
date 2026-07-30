# One Machine: unifying the bots, the UI and the engine

Audience: DeepSeek, implementing on top of `2c9dcb3`. This is the architecture
plan for folding the six strategy archetypes and the old dashboards into the
current engine as a single system, rather than three parallel ones.

Read `SALVAGE_AND_STRATEGY_PLAN.md` first — it inventories what exists on the
unmerged branches and what is worth porting. This document answers a different
question: what shape does the combined thing take.

---

## The decision that settles everything else

There are two incompatible strategy paradigms in this repository:

| | Old bots (branches, repo root) | Current engine |
|---|---|---|
| Interface | `generate_signals(data) -> pd.Series` | `propose(hourly, four_hourly, market) -> TradeProposal \| None` |
| Numbers | float / pandas | `Decimal` / strict pydantic |
| Sees | the whole history at once | only `hourly[:i]` |
| Look-ahead risk | high — the future is in the array | structurally hard |
| Speed | very fast (one vectorised pass) | ~330 bars/s (measured) |

**The bots adapt to the engine, not the reverse.** The vectorised form is faster
and more convenient, and that convenience is precisely what makes look-ahead
easy to leak: when the whole series is in your hand, a single `.mean()` or
`.shift(-1)` silently uses the future. The event-driven form cannot see bar
`i+1` because it is not in the list. That property is the entire value of this
project, and it is not worth trading for speed.

The cost is real and must be planned around: see Part 3.

## The second decision: what "running together" means

Six bots cannot all trade live at once. The risk config sets
`one_position_per_instrument: True` and `maximum_trades_per_risk_day: 2`, and
the safety model assumes one strategy owns the instrument. Six concurrent
archetypes would mean six positions in gold, which is six times the intended
risk wearing the word "diversification".

So:

- **The Lab is where archetypes compete.** All six run over the same bars, in
  REPLAY, as many times as you like. This is the research surface.
- **The Console runs at most one.** Exactly one archetype — or one explicit,
  reviewed ensemble treated as a single strategy — is promoted to PAPER. This
  is the operational surface.

That split is the answer to "one machine": one application, one database, one
strategy registry, two surfaces with different jobs. Not one screen.

---

## Part 1 — The spine already exists

Nothing here is a rewrite. The engine already has the single spine both
surfaces need:

```
XAUUSD H1 (CSV in REPLAY, MT5 feed in PAPER)
  → strategy registry            refactored_engine/strategies/base.py
    → SafetyPipeline             risk controller, sizing, stops, daily limits
      → append-only SQLite       every proposal, decision, intent, fill, error
        → FastAPI app            refactored_engine/app/api.py
```

Both surfaces read the same audit database. The Lab reads replay runs; the
Console reads live runtime state. That is why this is a merge and not a
rebuild — and why the work below is mostly adapters and views.

---

## Part 2 — Porting the six archetypes

### The mapping is not one-to-one. Three of the six are not strategies.

This is the most important finding in this document, and it is easy to get
wrong by assuming six bots means six `StrategyProtocol` implementations.

**Bot 5 (volatility targeting) cannot be a strategy.** It is a position-sizing
rule, and strategies in this engine are forbidden from sizing — `TradeProposal`
carries no quantity, and `RiskController` owns that decision so that no
strategy can widen risk by being clever. Vol targeting therefore belongs in the
risk layer, as a sizing modifier alongside the existing ATR-based sizing (which
already scales size inversely with volatility, so part of it is done). The old
branch's own docstring is honest about this: *"this is a position-sizing rule,
not an alpha source… On pure GBM, Sharpe is identical to buy-and-hold."*
Implement it as a `RiskConfig` option, and prove it changes the size series and
not the entry timing.

**Bot 4 (pairs / stat-arb) is structurally blocked.** `load_hourly_csv` and the
`instrument` config are single-instrument, end to end. Gold has real candidates
(the gold/silver ratio, miners, AUD/USD), and the old branch had Engle-Granger
cointegration testing worth reusing — but multi-asset ingestion must be built
first: a second bar series, a second instrument spec, and a spread series the
risk layer can stop out on. That is a project, not a port. Do not start here
despite it being the most interesting one.

**Bot 6 (ML) needs retraining inside the event loop.** The vectorised version
retrains every N bars on the visible history. In the event-driven engine that
means the strategy holds model state and refits on a cadence, which is
allowed but must be tested for train/serve skew — the branch hit exactly that
bug and fixed it (`5a6e099`). Build it last, and report the train-versus-test
gap as the headline number rather than the return.

**Bots 1, 2, 3 port cleanly** as `StrategyProtocol` implementations. Bot 2
(mean reversion) is already done — `strategies/mean_reversion.py`, landed, with
tests, as the proof the registry works. Bots 1 (trend) and 3 (breakout) are
straightforward, and there is a specific reason to build them as *separate*
strategies rather than reusing `cautious_gold_v1`: that strategy is a breakout
**conjoined** with a trend filter, so splitting it into its two halves is an
ablation. If trend-only matches the conjunction, the breakout adds nothing.
That is the highest-information single experiment available.

### Porting recipe

For each archetype, in `refactored_engine/strategies/<name>.py`:

1. Implement `strategy_id`, `strategy_version`, `required_hourly_bars`, and
   `propose(...)`. Use `strategies/mean_reversion.py` as the template.
2. Compute indicators from the passed lists only. Never import the full series.
3. Raise on a future bar, exactly as the existing strategies do:
   `if latest.completed_at_utc > market.event_time_utc: raise ValueError(...)`.
4. Return a mandatory stop. No quantity, ever.
5. Register it in `strategies/base.py:build_strategy`.
6. Write the failure mode into the class docstring *before* running it. If you
   cannot name the regime that breaks it, you do not understand it yet.
7. Add a test file mirroring `tests/replay/test_mean_reversion.py`: direction,
   no-signal case, stop and target geometry, future-bar rejection, session
   window, warmup, and one end-to-end replay.

---

## Part 3 — The speed problem, measured

Measured on this machine after the incremental-aggregation fix in `2c9dcb3`:

| Bars | Time | Throughput |
|---|---|---|
| 600 | 1.75s | 342 bars/s |
| 2,000 | 5.48s | 365 bars/s |
| 6,000 | 18.4s | 327 bars/s |

Throughput is now flat. Before the fix it degraded from 302 to 186 bars/s as
history grew, because the replay loop re-aggregated the whole four-hour history
on every bar — quadratic. That is fixed; do not reintroduce it.

What that means for the Lab, at ~330 bars/s:

- 5 years of H1 gold ≈ 30,000 bars ≈ **90 seconds per run**
- A full campaign — 6 archetypes × 5 walk-forward folds × 5 parameter values
  ≈ 150 runs ≈ **under 4 hours**

**Design consequence: the Lab is a batch queue with progress, not a
click-and-wait form.** This is the single biggest UI requirement and the old
`bot_lab.html` already had the right shape for it — it POSTs a run and polls for
status rather than blocking. Keep that pattern.

### The next optimisation, if needed

Profiling shows the remaining hot spot is `Database.get_state`, called 15,236
times in a 3,000-bar replay (~40% of runtime), because `DailyRiskLedger`
re-reads its state from SQLite on every bar via `load_or_create` / `update_peak`.

**Do not fix this by caching naively.** That state is what makes the risk day,
loss streak and drawdown high-water mark survive a restart, which is a safety
property. If you optimise it, the requirement is: cache within a single replay
run only, keep the persisted write path unchanged, and prove with a test that a
mid-replay interruption still reconstructs the same ledger state. Expect roughly
another 1.6× if done correctly. It is optional — 4 hours for a full campaign is
tolerable for a research batch.

---

## Part 4 — The comparison runner

The missing piece between "six archetypes exist" and "the Lab shows which wins".
Add `refactored_engine/backtest/archetype_comparison.py`:

```
compare_archetypes(
    config, bars, strategy_ids, *, spread_points, ...
) -> dict
```

Requirements, each of which exists because of a way this can lie:

1. **Identical inputs.** Same bars, same costs, same spread, same window, same
   starting balance for every archetype. Assert it rather than assuming it.
2. **Look-ahead check first, and bail.** Run the ported
   `assert_no_lookahead` (Tier 1 item 2 in the salvage plan) per archetype
   *before* computing any metric, and if it fails, record the failure and emit
   no performance numbers for that archetype. Follow the old `run_bots.py`
   ordering: a leaky strategy must never produce a Sharpe that anyone can be
   tempted by.
3. **One trial counter for the whole campaign.** Every archetype and every
   parameter value is a trial. Persist a running count and feed it to
   `deflated_sharpe_diagnostic`. A per-run count understates the correction and
   is how a campaign fools itself.
4. **Regime table as the headline output**, not the ranking. The useful result
   is *under what conditions each won and lost*. Two archetypes that are
   structural opposites should win in different regimes. **If they all look
   profitable over the same bars, suspect the harness before believing any of
   them** — that is a harness bug signature, not six edges.
5. **Emit `fragility_verdict` per archetype**, and never a "best" field. The
   verdict is deliberately one-way: it can say FRAGILE, it cannot certify an
   edge. Do not add a ranking key that implies otherwise.
6. **Write one comparison record** to the audit database with the manifest hash
   of every constituent run, so the Lab renders stored results rather than
   recomputing, and so any displayed number is traceable to inputs.

---

## Part 5 — The UI

### What exists, honestly

- **Current FastAPI console** (`app/api.py`, `app/dashboard.py`) — real,
  operational, token-protected. Health, research freshness, risk ceiling,
  positions, reconciliation, pause/resume, emergency stop. This is the Console
  and it stays.
- **`static/bot_lab.html`** (branch, 948 lines) — a real Plotly client with the
  right async shape, against the Flask backend being replaced. Its wart: the
  parameter sliders are decorative and the UI admits it. **A lab that looks
  tunable and is not is worse than one with no sliders** — either wire them to
  the run request or remove them.
- **`templates/index.html`** (branch, ~1950 lines) — real backend, but
  duplicates the Console's job.
- **`static/agent-room.html`** (branch, 1045 lines) — an isometric canvas
  diorama with a literal `MOCK DATA` badge in the DOM, no `fetch(` anywhere,
  and hardcoded string verdicts. The visual concept is good; there is no system
  underneath it.

### The target: one app, two surfaces, one database

**Surface 1 — Console** (PAPER / LIVE). Keep as is. Add nothing research-shaped
to it. Its job is: is this safe right now, and how do I stop it. Three rules
carried over from the branch's own audit-fix commit, which fixed real bugs:

1. A null metric must never render green. The branch bug was `(m.cagr||0)>=0`
   coercing unknown to a positive result; use an explicit null check and render
   unknown as grey.
2. A skipped or inapplicable gate must display as `SKIP`, visually distinct from
   pass and fail.
3. The data window (start, end, bar count) must always appear beside a Sharpe,
   so a ratio is never shown without its sample size.

**Surface 2 — Lab** (REPLAY). New routes on the same FastAPI app:

| Route | Job |
|---|---|
| `GET /lab` | the page |
| `GET /lab/archetypes` | registry contents, warmup, docstring failure mode |
| `POST /lab/compare` | enqueue a comparison; return a job id |
| `GET /lab/jobs/{id}` | progress and status, for polling |
| `GET /lab/comparisons` | stored comparison records |
| `GET /lab/comparisons/{id}` | one record: per-archetype metrics, regime table, verdicts, manifest hashes |

Rendering rules that keep the Lab honest:

- Show the **fragility verdict and trade count next to every equity curve**.
  An equity curve alone is the most persuasive and least informative artifact in
  trading; never display one on its own.
- Show the **benchmark's** Sharpe and drawdown on the same axes as the
  strategy's, and label `beats_benchmark_risk_adjusted` explicitly. Note beside
  it that the benchmark is a gross price path excluding the overnight financing
  a held CFD would pay.
- A leaky archetype shows **only** its look-ahead failure. No metrics.
- Show the **campaign trial count** on the page, always visible. It is the
  number that stops a campaign quietly overfitting.

**The agent room becomes a view, not a system.** Reframed as a live rendering of
real registry and comparison state — which archetypes exist, which is promoted
to the Console, what each proposed on the last bar, which gate blocked it. That
is a genuinely useful visualisation *of the Lab*, it reuses the artwork, and
every value on screen comes from the database. Build it after the Lab returns
real data, delete the mock generator, and keep no code path that can render a
number the database did not produce.

**Promotion is an explicit, audited action.** Moving an archetype from Lab to
Console is a decision, not a config edit: it must record which comparison
record justified it, who promoted it, and the manifest hash of the run. Model it
on the existing `ResearchPolicyApprovalConfig` / `PolicyApprovalVerifier`
pattern — reviewed, hash-bound, expiring — because the failure mode is
identical: a number that looked good once silently becoming standing authority
to trade.

---

## Part 6 — Order of work

Each step leaves the suite green and is independently verifiable.

1. **Port `assert_no_lookahead`** (salvage plan Tier 1 item 2), adapted to
   `propose()`. Nothing else in this plan is trustworthy without it.
2. **Port the realistic data generators** (Tier 1 item 1) and re-point the
   replay fixtures at GARCH and regime-switching series. Expect some existing
   tests to get harder — that is the point.
3. **Bots 1 and 3** as separate strategies, giving the trend/breakout ablation.
4. **The comparison runner** (Part 4), with the look-ahead gate and the campaign
   trial counter.
5. **Sample-adequacy conditions** into `fragility_verdict` (Tier 1 item 6):
   duration and regime coverage, not just trade count.
6. **The Lab surface** (Part 5) against stored comparison records.
7. **Vol targeting in the risk layer** (not as a strategy).
8. **The agent room as a view** over real state.
9. **Multi-asset ingestion**, then pairs — a project of its own.
10. **ML archetype last**, most sceptically, train-versus-test gap as the
    headline.

The thing that must not happen: building the Lab UI before step 1 exists. A
polished interface over a harness that cannot detect look-ahead produces
confident nonsense faster, which is strictly worse than having no interface at
all.

---

## What this is not

This plan produces a research machine that can compare strategies honestly and
operate one of them on a demo account under hard safety controls. It does not
produce a profitable trading bot, and no step above should be read as progress
toward one. The gap between a clean backtest and live profit is where most
retail systems die, and nothing in this architecture closes it — it only makes
the gap measurable instead of invisible.
